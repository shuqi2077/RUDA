import math
import sys
import torch
from torch._prims_common import suggest_memory_format
from . import _C
from ._ops import _dtypes, _registry, addmm, fill_, mm, sum_dim


def _parameters(values, rank, name, *, default=None, minimum=0):
    values = tuple(values)
    if not values and default is not None:
        values = default
    if len(values) == 1:
        values = values * rank
    if len(values) != rank or any(v < minimum or v > 2147483647 for v in values):
        raise RuntimeError(f"invalid {name} for {rank} spatial dimensions")
    return values


def _matching(a, *others):
    if a.dtype not in _dtypes:
        raise RuntimeError("RUDA spatial operators require float32, float16, bfloat16 or float64")
    for other in others:
        if other is not None and (other.device != a.device or other.dtype != a.dtype):
            raise RuntimeError("RUDA spatial tensors must have matching devices and dtypes")


def _empty(shape, a, dtype=None):
    return torch.empty(shape, device=a.device, dtype=a.dtype if dtype is None else dtype, memory_format=suggest_memory_format(a))


def _math_inputs(values, shapes):
    dtype=values[0].dtype
    def indexable(t):
        return (all(type(d) is int and 0<=d<=2**32-1 for d in (*t.shape,*t.stride())) and t.numel()<=2**32-1
                and sum(max(size-1,0)*stride for size,stride in zip(t.shape,t.stride()))<=2**32-1)
    if (dtype in (torch.float16,torch.bfloat16) and getattr(sys.modules[__package__],'_spatial_accumulate_available',False)
            and all(t.dtype==dtype and indexable(t) for t in values)
            and all(all(type(d) is int and 0<=d<=2**32-1 for d in shape) and math.prod(shape)<=2**32-1 for shape in shapes)):
        return values
    math_dtype=torch.float64 if dtype==torch.float64 else torch.float32
    return tuple(t.to(math_dtype) for t in values)


def _conv_shape(a, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    _matching(a, weight, bias)
    rank = a.ndim - 2
    if rank not in (1, 2, 3) or weight.ndim != a.ndim:
        raise RuntimeError("convolution requires batched 1D, 2D or 3D input and matching weight rank")
    stride = _parameters(stride, rank, "convolution stride", minimum=1)
    padding = _parameters(padding, rank, "convolution padding")
    dilation = _parameters(dilation, rank, "convolution dilation", minimum=1)
    output_padding = _parameters(output_padding, rank, "convolution output_padding")
    if groups <= 0 or any(s <= 0 for s in a.shape[1:]) or any(s <= 0 for s in weight.shape):
        raise RuntimeError("convolution groups, channels, spatial sizes and kernel sizes must be positive")
    if transposed:
        if a.shape[1] != weight.shape[0] or weight.shape[0] % groups:
            raise RuntimeError("transposed convolution channels do not match grouped weights")
        if any(o >= s and o >= d for o, s, d in zip(output_padding, stride, dilation)):
            raise RuntimeError("output_padding must be smaller than stride or dilation")
        channels = weight.shape[1] * groups
        spatial = tuple((v - 1) * s - 2 * p + d * (k - 1) + o + 1
                        for v, k, s, p, d, o in zip(a.shape[2:], weight.shape[2:], stride, padding, dilation, output_padding))
    else:
        if any(output_padding):
            raise RuntimeError("output_padding is only supported for transposed convolution")
        if a.shape[1] != weight.shape[1] * groups or weight.shape[0] % groups:
            raise RuntimeError("convolution channels do not match grouped weights")
        channels = weight.shape[0]
        spatial = tuple((v + 2 * p - d * (k - 1) - 1) // s + 1
                        for v, k, s, p, d in zip(a.shape[2:], weight.shape[2:], stride, padding, dilation))
    if any(v <= 0 for v in spatial):
        raise RuntimeError("convolution output spatial dimensions must be positive")
    if bias is not None and tuple(bias.shape) != (channels,):
        raise RuntimeError("convolution bias must have one value per output channel")
    return (a.shape[0], channels, *spatial), (*stride, *padding, *dilation, *output_padding, groups)


def _run_conv(op, a, b, shape, params, dtype=None):
    result = _empty(shape, a, dtype)
    if result.numel():
        _C.spatial(op, a, b, result, params)
    return result


def _try_direct_gemm_conv2d(a, weight, bias, shape, stride, padding, dilation, groups):
    """Fast path for 1x1 projections and non-overlapping ViT/SAM/CLIP patch embeddings.

    Routes eligible FP16/BF16 ``ruda`` 2D convolutions directly through ``ruBLAS``
    tiled Tensor Core ``mm``/``addmm``, avoiding full-image FP32 output buffers
    and non-multiple-of-32 channel modulo indexing in ``spatial_gemm``.
    """
    if (
        a.ndim != 4
        or groups != 1
        or a.device.type != "ruda"
        or a.dtype not in (torch.float16, torch.bfloat16)
        or a.is_conj()
        or a.is_neg()
        or weight.is_conj()
        or weight.is_neg()
        or (bias is not None and (bias.is_conj() or bias.is_neg()))
        or padding != (0, 0)
        or dilation != (1, 1)
    ):
        return None

    n, ic, h, w = a.shape
    oc, _, kh, kw = weight.shape
    _, _, oh, ow = shape
    m = n * oh * ow
    k_dim = ic * kh * kw
    if m == 0 or max(m, oc, k_dim) > 2**31 - 1:
        return None

    is_pointwise = (kh, kw) == (1, 1) and stride == (1, 1)
    is_patch_embed = (kh, kw) == stride and (kh > 1 or kw > 1)
    if not (is_pointwise or is_patch_embed):
        return None

    out_fmt = suggest_memory_format(a)
    if is_pointwise:
        if a.is_contiguous(memory_format=torch.channels_last):
            x_2d = a.permute(0, 2, 3, 1).reshape(m, ic)
        else:
            x_2d = a.permute(0, 2, 3, 1).contiguous().reshape(m, ic)
    else:
        src = a if (h == oh * kh and w == ow * kw) else a[:, :, : oh * kh, : ow * kw]
        x_2d = (
            src.reshape(n, ic, oh, kh, ow, kw)
            .permute(0, 2, 4, 1, 3, 5)
            .contiguous()
            .reshape(m, k_dim)
        )

    w_t = weight.contiguous().reshape(oc, k_dim).t()
    y_2d = addmm(bias.contiguous(), x_2d, w_t) if bias is not None else mm(x_2d, w_t)
    return y_2d.reshape(n, oh, ow, oc).permute(0, 3, 1, 2).contiguous(memory_format=out_fmt)


def convolution(a, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    shape, params = _conv_shape(a, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
    if not transposed and a.ndim == 4:
        fast = _try_direct_gemm_conv2d(
            a, weight, bias, shape, params[0:2], params[2:4], params[4:6], params[8]
        )
        if fast is not None:
            return fast
    math_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    x,w=_math_inputs((a,weight),(shape,))
    result = _run_conv(3 if transposed else 0, x, w, shape, params, math_dtype)
    if bias is not None:
        result = result + bias.to(math_dtype).view(1, -1, *((1,) * (a.ndim - 2)))
    return result.to(a.dtype).contiguous(memory_format=suggest_memory_format(a))


def _convolution(a, weight, bias, stride, padding, dilation, transposed, output_padding, groups,
                 benchmark, deterministic, cudnn_enabled, allow_tf32=True):
    return convolution(a, weight, bias, stride, padding, dilation, transposed, output_padding, groups)


def convolution_backward(grad, a, weight, bias_sizes, stride, padding, dilation, transposed,
                         output_padding, groups, output_mask):
    shape, params = _conv_shape(a, weight, None, stride, padding, dilation, transposed, output_padding, groups)
    _matching(a, grad)
    if tuple(grad.shape) != shape or len(output_mask) != 3:
        raise RuntimeError("invalid convolution gradient shape or output mask")
    if output_mask[2] and bias_sizes is not None and tuple(bias_sizes) != (shape[1],):
        raise RuntimeError("invalid convolution bias gradient shape")
    math_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    x, w, dy = _math_inputs((a,weight,grad),(a.shape,weight.shape,shape))
    dx = dw = db = None
    if a.shape[0] == 0:
        if output_mask[0]:
            dx = _empty(a.shape, a)
        if output_mask[1]:
            dw = fill_(_empty(weight.shape, weight), 0)
        if output_mask[2]:
            db = fill_(torch.empty((shape[1],), device=a.device, dtype=a.dtype), 0)
        return dx, dw, db
    if output_mask[0]:
        if transposed:
            rank = a.ndim - 2
            forward_params = (*params[:3 * rank], *((0,) * rank), groups)
            dx_shape, _ = _conv_shape(dy, w, None, stride, padding, dilation, False, (0,), groups)
            value = _run_conv(0, dy, w, dx_shape, forward_params, math_dtype)
            for axis in range(2, a.ndim):
                value = value.narrow(axis, 0, a.shape[axis])
        else:
            value = _run_conv(1, dy, w, a.shape, params, math_dtype)
        dx = value.to(a.dtype).contiguous(memory_format=suggest_memory_format(a))
    if output_mask[1]:
        value = _run_conv(2, dy if transposed else x, x if transposed else dy, weight.shape, params, math_dtype)
        dw = value.to(weight.dtype).contiguous(memory_format=suggest_memory_format(weight))
    if output_mask[2]:
        if transposed:
            db = torch.empty((shape[1],), device=a.device, dtype=math_dtype)
            _C.spatial(8, dy, dy, db, (0,))
            db = db.to(a.dtype)
        else:
            db = sum_dim(dy, (0, *range(2, dy.ndim))).to(a.dtype)
    return dx, dw, db


def _pool_shape(a, kernel_size, stride, padding, ceil_mode, divisor_override):
    _matching(a)
    if a.ndim not in (3, 4) or any(s <= 0 for s in a.shape[-3:]):
        raise RuntimeError("avg_pool2d requires nonempty channels and spatial dimensions in a 3D or 4D input")
    kernel = _parameters(kernel_size, 2, "pooling kernel", minimum=1)
    stride = _parameters(stride, 2, "pooling stride", default=kernel, minimum=1)
    padding = _parameters(padding, 2, "pooling padding")
    if any(p > k // 2 for p, k in zip(padding, kernel)):
        raise RuntimeError("pooling padding must not exceed half the kernel size")
    if divisor_override == 0:
        raise RuntimeError("average pooling divisor must be nonzero")
    spatial = []
    for size, k, s, p in zip(a.shape[-2:], kernel, stride, padding):
        out = (size + 2 * p - k + (s - 1 if ceil_mode else 0)) // s + 1
        if ceil_mode and (out - 1) * s >= size + p:
            out -= 1
        if out <= 0:
            raise RuntimeError("pooling output spatial dimensions must be positive")
        spatial.append(out)
    return (*a.shape[:-2], *spatial), (*kernel, *stride, *padding)


def avg_pool2d(a, kernel_size, stride=(), padding=(0,), ceil_mode=False, count_include_pad=True, divisor_override=None):
    shape, params = _pool_shape(a, kernel_size, stride, padding, ceil_mode, divisor_override)
    x = a.float()
    if a.ndim == 3:
        x = x.unsqueeze(0)
    result = _empty(shape if a.ndim == 4 else (1, *shape), x)
    if result.numel():
        _C.spatial(4, x, x, result, (*params, int(count_include_pad), int(ceil_mode), divisor_override or 0))
    return (result if a.ndim == 4 else result.squeeze(0)).to(a.dtype)


def avg_pool2d_backward(grad, a, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override):
    shape, params = _pool_shape(a, kernel_size, stride, padding, ceil_mode, divisor_override)
    _matching(a, grad)
    if tuple(grad.shape) != shape:
        raise RuntimeError("average pooling gradient shape does not match the forward output")
    x, dy = a.float(), grad.float()
    if a.ndim == 3:
        x, dy = x.unsqueeze(0), dy.unsqueeze(0)
    result = _empty(x.shape, x)
    if result.numel():
        _C.spatial(5, x, dy, result, (*params, int(count_include_pad), int(ceil_mode), divisor_override or 0))
    return (result if a.ndim == 4 else result.squeeze(0)).to(a.dtype)


for name, function in {
    "convolution": convolution,
    "_convolution": _convolution,
    "_convolution.deprecated": _convolution,
    "convolution_backward": convolution_backward,
}.items():
    _registry.impl(name, function)
