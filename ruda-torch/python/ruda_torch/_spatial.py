import math
import os
import sys
import torch
from torch._prims_common import suggest_memory_format
from . import _C
from ._ops import _dtypes, _registry, addmm, bmm, fill_, mm, sum_dim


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


def _im2col_conv2d_config(a=None):
    mode = os.environ.get("RUDA_TORCH_CONV_IM2COL", "auto").strip().lower()
    if mode in ("0", "false", "no", "off"):
        return None, 0
    forced = mode in ("1", "true", "yes", "on", "all", "force")
    if not forced and a is not None:
        from .math_backend import _nvidia
        pkg = sys.modules.get(__package__)
        if not _nvidia() and getattr(pkg, "active_backend", lambda: "cuda")() == "cuda":
            get_cap = getattr(pkg, "get_device_capability", None)
            if callable(get_cap):
                try:
                    major, _ = get_cap(a.device)
                    # Pre-Ampere (SM70/SM75) lacks cp.async/mma.m16n8k16 in pure-Rust ruBLAS;
                    # keep fused implicit-GEMM spatial_gemm unless math_backend("nvidia") is active.
                    if major < 8:
                        return None, 0
                except Exception:
                    pass
    eligible_dtypes = (
        (torch.float16, torch.bfloat16, torch.float32)
        if forced
        else (torch.float16, torch.bfloat16)
    )
    try:
        mb = int(os.environ.get("RUDA_TORCH_CONV_IM2COL_MB", "128"))
    except ValueError:
        mb = 128
    max_bytes = max(8, mb) * 1024 * 1024
    return eligible_dtypes, max_bytes


def _pack_nhwc_cols_from_nhwc(a_nhwc, kh, kw, stride, padding, dilation, oh, ow):
    """Pack contiguous NHWC [cn, h, w, ic] into contiguous [cn * oh * ow, kh * kw * ic]."""
    cn, h, w, ic = a_nhwc.shape
    sh, sw = stride
    ph, pw = padding
    dh, dw_dil = dilation
    h_pad = h + 2 * ph
    w_pad = w + 2 * pw
    if ph == 0 and pw == 0:
        a_pad = a_nhwc if a_nhwc.is_contiguous() else a_nhwc.contiguous()
    else:
        src = a_nhwc if a_nhwc.is_contiguous() else a_nhwc.contiguous()
        a_pad = torch.zeros((cn, h_pad, w_pad, ic), device=a_nhwc.device, dtype=a_nhwc.dtype)
        a_pad[:, ph : ph + h, pw : pw + w, :].copy_(src)

    base_off = a_pad.storage_offset()
    s_n = h_pad * w_pad * ic
    s_h = w_pad * ic
    if dw_dil == 1:
        cols_buf = torch.empty((cn, oh, ow, kh, kw * ic), device=a_nhwc.device, dtype=a_nhwc.dtype)
        for ky in range(kh):
            row_view = torch.as_strided(
                a_pad,
                size=(cn, oh, ow, kw * ic),
                stride=(s_n, sh * s_h, sw * ic, 1),
                storage_offset=base_off + (ky * dh) * s_h,
            )
            cols_buf[:, :, :, ky, :].copy_(row_view)
    else:
        cols_buf = torch.empty((cn, oh, ow, kh, kw, ic), device=a_nhwc.device, dtype=a_nhwc.dtype)
        for ky in range(kh):
            for kx in range(kw):
                tap_view = torch.as_strided(
                    a_pad,
                    size=(cn, oh, ow, ic),
                    stride=(s_n, sh * s_h, sw * ic, 1),
                    storage_offset=base_off + ((ky * dh) * w_pad + (kx * dw_dil)) * ic,
                )
                cols_buf[:, :, :, ky, kx, :].copy_(tap_view)
    return cols_buf.view(cn * oh * ow, kh * kw * ic)


def _pack_nhwc_cols(a_slice, kh, kw, stride, padding, dilation, oh, ow):
    """Pack NCHW [cn, ic, h, w] into contiguous [cn * oh * ow, kh * kw * ic]."""
    return _pack_nhwc_cols_from_nhwc(
        a_slice.permute(0, 2, 3, 1), kh, kw, stride, padding, dilation, oh, ow
    )


def _try_im2col_gemm_conv2d(a, weight, bias, shape, stride, padding, dilation, groups):
    """General 2D Conv (3x3, 5x5, strided, dilated, grouped) via native GPU im2col + ruBLAS Tensor Core GEMM."""
    pkg = sys.modules.get(__package__)
    if not getattr(pkg, "_scientific_available", False):
        return None
    eligible_dtypes, max_bytes = _im2col_conv2d_config(a)
    if eligible_dtypes is None or max_bytes <= 0:
        return None
    if (
        a.ndim != 4
        or a.device.type != "ruda"
        or a.dtype not in eligible_dtypes
        or a.is_conj()
        or a.is_neg()
        or weight.is_conj()
        or weight.is_neg()
        or (bias is not None and (bias.is_conj() or bias.is_neg()))
    ):
        return None

    n, ic, h, w = a.shape
    oc, ic_g, kh, kw = weight.shape
    _, _, oh, ow = shape
    spatial_out = oh * ow
    k_dim = ic_g * kh * kw
    if n <= 0 or spatial_out <= 0 or k_dim <= 0 or oc <= 0:
        return None
    if groups > 1 and (oc % groups != 0 or ic != ic_g * groups):
        return None

    elem_size = a.element_size()
    total_cols_per_sample = ic * kh * kw * spatial_out
    sample_col_bytes = total_cols_per_sample * elem_size
    sample_in_bytes = ic * h * w * elem_size
    if (
        sample_col_bytes > max_bytes
        or sample_col_bytes > 2**31 - 1
        or sample_in_bytes > 2**31 - 1
        or max(spatial_out, oc, k_dim) > 2**31 - 1
    ):
        return None

    chunk_n = max(
        1,
        min(
            n,
            max_bytes // max(sample_col_bytes, 1),
            (2**31 - 1) // max(sample_col_bytes, sample_in_bytes, spatial_out, 1),
        ),
    )
    im2col_params = (kh, kw, dilation[0], dilation[1], padding[0], padding[1], stride[0], stride[1])
    out_fmt = suggest_memory_format(a)
    use_nhwc_pack = groups == 1 and kh * kw <= 25

    if use_nhwc_pack:
        w_t = weight.permute(2, 3, 1, 0).contiguous().reshape(k_dim, oc)
        bias_c = bias.contiguous() if bias is not None else None
    elif groups == 1:
        w_t = weight.contiguous().reshape(oc, k_dim).t().contiguous()
        bias_c = bias.contiguous() if bias is not None else None
    else:
        oc_g = oc // groups
        w_g = weight.contiguous().reshape(groups, oc_g, k_dim).transpose(1, 2).contiguous()
        bias_c = bias.view(1, oc, 1, 1) if bias is not None else None

    def _run_chunk(a_slice):
        cn = a_slice.shape[0]
        if use_nhwc_pack:
            cols_2d = _pack_nhwc_cols(a_slice, kh, kw, stride, padding, dilation, oh, ow)
            y_2d = addmm(bias_c, cols_2d, w_t) if bias_c is not None else mm(cols_2d, w_t)
            return y_2d.reshape(cn, oh, ow, oc).permute(0, 3, 1, 2)
        a_c = a_slice.contiguous()
        cols = torch.empty((cn, ic * kh * kw, spatial_out), device=a.device, dtype=a.dtype)
        _C.scientific_call(335, [a_c, cols], im2col_params, [])
        if groups == 1:
            cols_2d = cols.permute(0, 2, 1).contiguous().reshape(cn * spatial_out, k_dim)
            y_2d = addmm(bias_c, cols_2d, w_t) if bias_c is not None else mm(cols_2d, w_t)
            return y_2d.reshape(cn, oh, ow, oc).permute(0, 3, 1, 2)
        cols_g = (
            cols.reshape(cn, groups, k_dim, spatial_out)
            .permute(1, 0, 3, 2)
            .contiguous()
            .reshape(groups, cn * spatial_out, k_dim)
        )
        y_g = bmm(cols_g, w_g)
        y_c = y_g.reshape(groups, cn, oh, ow, oc_g).permute(1, 0, 4, 2, 3).reshape(cn, oc, oh, ow)
        return y_c + bias_c if bias_c is not None else y_c

    if chunk_n >= n:
        return _run_chunk(a).contiguous(memory_format=out_fmt)

    out = torch.empty(shape, device=a.device, dtype=a.dtype, memory_format=out_fmt)
    for b0 in range(0, n, chunk_n):
        b1 = min(n, b0 + chunk_n)
        out[b0:b1].copy_(_run_chunk(a[b0:b1]))
    return out


def _try_im2col_gemm_conv2d_backward(grad, a, weight, shape, stride, padding, dilation, groups, output_mask):
    """2D Conv backward (dx, dw, db) via ruBLAS Tensor Core GEMM + native GPU im2col/col2im."""
    pkg = sys.modules.get(__package__)
    if not getattr(pkg, "_scientific_available", False):
        return None
    eligible_dtypes, max_bytes = _im2col_conv2d_config(a)
    if eligible_dtypes is None or max_bytes <= 0:
        return None
    if (
        a.ndim != 4
        or groups < 1
        or a.shape[0] <= 0
        or a.device.type != "ruda"
        or a.dtype not in eligible_dtypes
        or a.is_conj()
        or a.is_neg()
        or weight.is_conj()
        or weight.is_neg()
        or grad.is_conj()
        or grad.is_neg()
    ):
        return None

    n, ic, h, w = a.shape
    oc, ic_g, kh, kw = weight.shape
    _, _, oh, ow = shape
    spatial_out = oh * ow
    k_dim = ic_g * kh * kw
    if spatial_out <= 0 or k_dim <= 0 or oc <= 0 or oc % groups != 0 or ic != ic_g * groups:
        return None

    is_pointwise = (
        groups == 1
        and (kh, kw) == (1, 1)
        and stride == (1, 1)
        and padding == (0, 0)
        and dilation == (1, 1)
    )
    elem_size = a.element_size()
    if is_pointwise and max(n * spatial_out, oc, ic) <= 2**31 - 1:
        dy_2d = grad.permute(0, 2, 3, 1).contiguous().reshape(n * spatial_out, oc)
        dx = dw = db = None
        if output_mask[0]:
            w_2d = weight.contiguous().reshape(oc, ic)
            dx = (
                mm(dy_2d, w_2d)
                .reshape(n, oh, ow, ic)
                .permute(0, 3, 1, 2)
                .contiguous(memory_format=suggest_memory_format(a))
            )
        if output_mask[1]:
            x_2d = a.permute(0, 2, 3, 1).contiguous().reshape(n * spatial_out, ic)
            dw = (
                mm(dy_2d.t().contiguous(), x_2d)
                .reshape(weight.shape)
                .contiguous(memory_format=suggest_memory_format(weight))
            )
        if output_mask[2]:
            db = sum_dim(grad, (0, 2, 3)).to(a.dtype)
        return dx, dw, db

    total_cols_per_sample = ic * kh * kw * spatial_out
    sample_col_bytes = total_cols_per_sample * elem_size
    sample_in_bytes = ic * h * w * elem_size
    if (
        sample_col_bytes > max_bytes
        or sample_col_bytes > 2**31 - 1
        or sample_in_bytes > 2**31 - 1
        or max(spatial_out, oc, k_dim, ic * kh * kw) > 2**31 - 1
    ):
        return None

    chunk_n = max(
        1,
        min(
            n,
            max_bytes // max(sample_col_bytes, 1),
            (2**31 - 1) // max(sample_col_bytes, sample_in_bytes, spatial_out, 1),
        ),
    )
    im2col_params = (kh, kw, dilation[0], dilation[1], padding[0], padding[1], stride[0], stride[1])
    oc_g = oc // groups
    use_nhwc_pack = groups == 1 and kh * kw <= 25
    if use_nhwc_pack:
        w_mat = weight.permute(0, 2, 3, 1).contiguous().reshape(oc, k_dim) if output_mask[0] else None
    else:
        w_mat = (
            weight.contiguous().reshape(oc, k_dim)
            if groups == 1
            else weight.contiguous().reshape(groups, oc_g, k_dim)
        )
    dx = dw = db = None

    if output_mask[0]:
        dx_out = torch.empty(a.shape, device=a.device, dtype=a.dtype) if chunk_n < n else None
    if output_mask[1]:
        dw_acc_shape = (oc, k_dim) if groups == 1 else (groups, oc_g, k_dim)
        dw_acc = torch.zeros(dw_acc_shape, device=a.device, dtype=torch.float32) if chunk_n < n else None

    sh, sw = stride
    ph, pw = padding
    dh, dw_dil = dilation
    h_pad = h + 2 * ph
    w_pad = w + 2 * pw
    overlap_taps = (kh - 1) * dh >= sh or (kw - 1) * dw_dil >= sw
    can_full_conv_dx = (
        use_nhwc_pack
        and output_mask[0]
        and stride == (1, 1)
        and (kh - 1) * dh >= ph
        and (kw - 1) * dw_dil >= pw
        and oc * kh * kw * h * w * elem_size <= max_bytes
    )
    w_dx_full = (
        weight.flip((2, 3)).permute(2, 3, 0, 1).contiguous().reshape(kh * kw * oc, ic)
        if can_full_conv_dx
        else None
    )

    if output_mask[0] or output_mask[1]:
        for b0 in range(0, n, chunk_n):
            b1 = min(n, b0 + chunk_n)
            cn = b1 - b0
            if use_nhwc_pack:
                dy_nhwc = grad[b0:b1].permute(0, 2, 3, 1).contiguous()
                dy_2d = dy_nhwc.view(cn * spatial_out, oc)
                if output_mask[0]:
                    if can_full_conv_dx:
                        dy_cols = _pack_nhwc_cols_from_nhwc(
                            dy_nhwc,
                            kh,
                            kw,
                            (1, 1),
                            ((kh - 1) * dh - ph, (kw - 1) * dw_dil - pw),
                            dilation,
                            h,
                            w,
                        )
                        dx_c = mm(dy_cols, w_dx_full).view(cn, h, w, ic).permute(0, 3, 1, 2)
                    else:
                        dcols = mm(dy_2d, w_mat).view(cn, oh, ow, kh, kw, ic)
                        dx_acc_dt = torch.float32 if overlap_taps else a.dtype
                        dx_pad = torch.zeros((cn, h_pad, w_pad, ic), device=a.device, dtype=dx_acc_dt)
                        y_end_base = (oh - 1) * sh + 1
                        x_end_base = (ow - 1) * sw + 1
                        for ky in range(kh):
                            ys = slice(ky * dh, ky * dh + y_end_base, sh)
                            for kx in range(kw):
                                xs = slice(kx * dw_dil, kx * dw_dil + x_end_base, sw)
                                dx_pad[:, ys, xs, :].add_(dcols[:, :, :, ky, kx, :])
                        dx_c = dx_pad[:, ph : ph + h, pw : pw + w, :].to(a.dtype).permute(0, 3, 1, 2)
                    if dx_out is None:
                        dx = dx_c.contiguous(memory_format=suggest_memory_format(a))
                    else:
                        dx_out[b0:b1].copy_(dx_c)
                if output_mask[1]:
                    cols_2d = _pack_nhwc_cols(a[b0:b1], kh, kw, stride, padding, dilation, oh, ow)
                    dw_c = mm(dy_2d.t().contiguous(), cols_2d)
                    if dw_acc is None:
                        dw = (
                            dw_c.view(oc, kh, kw, ic)
                            .permute(0, 3, 1, 2)
                            .contiguous(memory_format=suggest_memory_format(weight))
                        )
                    else:
                        dw_acc.add_(dw_c.float())
            elif groups == 1:
                dy_2d = grad[b0:b1].permute(0, 2, 3, 1).contiguous().reshape(cn * spatial_out, oc)
                if output_mask[0]:
                    dcols_2d = mm(dy_2d, w_mat)
                    dcols = dcols_2d.reshape(cn, spatial_out, k_dim).permute(0, 2, 1).contiguous()
                    dx_c = torch.empty((cn, ic, h, w), device=a.device, dtype=a.dtype)
                    _C.scientific_call(336, [dcols, dx_c], im2col_params, [])
                    if dx_out is None:
                        dx = dx_c.contiguous(memory_format=suggest_memory_format(a))
                    else:
                        dx_out[b0:b1].copy_(dx_c)
                if output_mask[1]:
                    a_c = a[b0:b1].contiguous()
                    cols = torch.empty((cn, k_dim, spatial_out), device=a.device, dtype=a.dtype)
                    _C.scientific_call(335, [a_c, cols], im2col_params, [])
                    cols_2d = cols.permute(0, 2, 1).contiguous().reshape(cn * spatial_out, k_dim)
                    dw_c = mm(dy_2d.t().contiguous(), cols_2d)
                    if dw_acc is None:
                        dw = dw_c.reshape(weight.shape).contiguous(memory_format=suggest_memory_format(weight))
                    else:
                        dw_acc.add_(dw_c.float())
            else:
                dy_g = (
                    grad[b0:b1]
                    .reshape(cn, groups, oc_g, spatial_out)
                    .permute(1, 0, 3, 2)
                    .contiguous()
                    .reshape(groups, cn * spatial_out, oc_g)
                )
                if output_mask[0]:
                    dcols_g = bmm(dy_g, w_mat)
                    dcols = (
                        dcols_g.reshape(groups, cn, spatial_out, k_dim)
                        .permute(1, 0, 3, 2)
                        .contiguous()
                        .reshape(cn, ic * kh * kw, spatial_out)
                    )
                    dx_c = torch.empty((cn, ic, h, w), device=a.device, dtype=a.dtype)
                    _C.scientific_call(336, [dcols, dx_c], im2col_params, [])
                    if dx_out is None:
                        dx = dx_c.contiguous(memory_format=suggest_memory_format(a))
                    else:
                        dx_out[b0:b1].copy_(dx_c)
                if output_mask[1]:
                    a_c = a[b0:b1].contiguous()
                    cols = torch.empty((cn, ic * kh * kw, spatial_out), device=a.device, dtype=a.dtype)
                    _C.scientific_call(335, [a_c, cols], im2col_params, [])
                    cols_g = (
                        cols.reshape(cn, groups, k_dim, spatial_out)
                        .permute(1, 0, 3, 2)
                        .contiguous()
                        .reshape(groups, cn * spatial_out, k_dim)
                    )
                    dw_c = bmm(dy_g.transpose(1, 2).contiguous(), cols_g)
                    if dw_acc is None:
                        dw = dw_c.reshape(weight.shape).contiguous(memory_format=suggest_memory_format(weight))
                    else:
                        dw_acc.add_(dw_c.float())
        if output_mask[0] and dx_out is not None:
            dx = dx_out.contiguous(memory_format=suggest_memory_format(a))
        if output_mask[1] and dw_acc is not None:
            if use_nhwc_pack:
                dw = (
                    dw_acc.to(weight.dtype)
                    .view(oc, kh, kw, ic)
                    .permute(0, 3, 1, 2)
                    .contiguous(memory_format=suggest_memory_format(weight))
                )
            else:
                dw = dw_acc.to(weight.dtype).reshape(weight.shape).contiguous(memory_format=suggest_memory_format(weight))

    if output_mask[2]:
        db = sum_dim(grad, (0, 2, 3)).to(a.dtype)
    return dx, dw, db


def _try_col2im_gemm_conv_transpose2d(
    a, weight, bias, shape, stride, padding, dilation, output_padding, groups
):
    """2D ConvTranspose forward via ruBLAS Tensor Core GEMM + native GPU col2im."""
    pkg = sys.modules.get(__package__)
    if not getattr(pkg, "_scientific_available", False):
        return None
    eligible_dtypes, max_bytes = _im2col_conv2d_config(a)
    if eligible_dtypes is None or max_bytes <= 0:
        return None
    if (
        a.ndim != 4
        or groups < 1
        or a.device.type != "ruda"
        or a.dtype not in eligible_dtypes
        or a.is_conj()
        or a.is_neg()
        or weight.is_conj()
        or weight.is_neg()
        or (bias is not None and (bias.is_conj() or bias.is_neg()))
    ):
        return None

    n, ic, ih, iw = a.shape
    w_ic, oc_g, kh, kw = weight.shape
    _, oc, oh, ow = shape
    if w_ic != ic or ic % groups != 0 or oc != oc_g * groups or n <= 0:
        return None
    if (
        (oh + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1 != ih
        or (ow + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1 != iw
    ):
        return None

    spatial_in = ih * iw
    spatial_out = oh * ow
    ic_g = ic // groups
    k_out = oc_g * kh * kw
    total_cols_per_sample = oc * kh * kw * spatial_in
    elem_size = a.element_size()
    sample_col_bytes = total_cols_per_sample * elem_size
    sample_out_bytes = oc * spatial_out * elem_size
    if (
        spatial_in <= 0
        or spatial_out <= 0
        or k_out <= 0
        or sample_col_bytes > max_bytes
        or sample_col_bytes > 2**31 - 1
        or sample_out_bytes > 2**31 - 1
        or max(spatial_in, spatial_out, ic, oc * kh * kw) > 2**31 - 1
    ):
        return None

    out_fmt = suggest_memory_format(a)
    is_pointwise = (
        groups == 1
        and (kh, kw) == (1, 1)
        and stride == (1, 1)
        and padding == (0, 0)
        and dilation == (1, 1)
        and output_padding == (0, 0)
    )
    if is_pointwise and max(n * spatial_in, ic, oc) <= 2**31 - 1:
        x_2d = a.permute(0, 2, 3, 1).contiguous().reshape(n * spatial_in, ic)
        w_2d = weight.contiguous().reshape(ic, oc)
        y_2d = addmm(bias.contiguous(), x_2d, w_2d) if bias is not None else mm(x_2d, w_2d)
        return y_2d.reshape(n, ih, iw, oc).permute(0, 3, 1, 2).contiguous(memory_format=out_fmt)

    chunk_n = max(
        1,
        min(
            n,
            max_bytes // max(sample_col_bytes, 1),
            (2**31 - 1) // max(sample_col_bytes, sample_out_bytes, spatial_in, 1),
        ),
    )
    im2col_params = (kh, kw, dilation[0], dilation[1], padding[0], padding[1], stride[0], stride[1])
    w_mat = (
        weight.contiguous().reshape(ic, oc * kh * kw)
        if groups == 1
        else weight.contiguous().reshape(groups, ic_g, k_out)
    )
    bias_c = bias.view(1, oc, 1, 1) if bias is not None else None

    def _run_chunk(a_slice):
        cn = a_slice.shape[0]
        if groups == 1:
            a_2d = a_slice.permute(0, 2, 3, 1).contiguous().reshape(cn * spatial_in, ic)
            cols_2d = mm(a_2d, w_mat)
            cols = cols_2d.reshape(cn, spatial_in, oc * kh * kw).permute(0, 2, 1).contiguous()
        else:
            a_g = (
                a_slice.reshape(cn, groups, ic_g, spatial_in)
                .permute(1, 0, 3, 2)
                .contiguous()
                .reshape(groups, cn * spatial_in, ic_g)
            )
            cols_g = bmm(a_g, w_mat)
            cols = (
                cols_g.reshape(groups, cn, spatial_in, k_out)
                .permute(1, 0, 3, 2)
                .contiguous()
                .reshape(cn, oc * kh * kw, spatial_in)
            )
        y_c = torch.empty((cn, oc, oh, ow), device=a.device, dtype=a.dtype)
        _C.scientific_call(336, [cols, y_c], im2col_params, [])
        return y_c + bias_c if bias_c is not None else y_c

    if chunk_n >= n:
        return _run_chunk(a).contiguous(memory_format=out_fmt)

    out = torch.empty(shape, device=a.device, dtype=a.dtype, memory_format=out_fmt)
    for b0 in range(0, n, chunk_n):
        b1 = min(n, b0 + chunk_n)
        out[b0:b1].copy_(_run_chunk(a[b0:b1]))
    return out


def _try_im2col_gemm_conv_transpose2d_backward(
    grad, a, weight, shape, stride, padding, dilation, output_padding, groups, output_mask
):
    """2D ConvTranspose backward (dx, dw, db) via native GPU im2col + ruBLAS Tensor Core GEMM."""
    pkg = sys.modules.get(__package__)
    if not getattr(pkg, "_scientific_available", False):
        return None
    eligible_dtypes, max_bytes = _im2col_conv2d_config(a)
    if eligible_dtypes is None or max_bytes <= 0:
        return None
    if (
        a.ndim != 4
        or groups < 1
        or a.shape[0] <= 0
        or a.device.type != "ruda"
        or a.dtype not in eligible_dtypes
        or a.is_conj()
        or a.is_neg()
        or weight.is_conj()
        or weight.is_neg()
        or grad.is_conj()
        or grad.is_neg()
    ):
        return None

    n, ic, ih, iw = a.shape
    w_ic, oc_g, kh, kw = weight.shape
    _, oc, oh, ow = shape
    if w_ic != ic or ic % groups != 0 or oc != oc_g * groups:
        return None
    if (
        (oh + 2 * padding[0] - dilation[0] * (kh - 1) - 1) // stride[0] + 1 != ih
        or (ow + 2 * padding[1] - dilation[1] * (kw - 1) - 1) // stride[1] + 1 != iw
    ):
        return None

    spatial_in = ih * iw
    spatial_out = oh * ow
    ic_g = ic // groups
    k_out = oc_g * kh * kw
    total_cols_per_sample = oc * kh * kw * spatial_in
    elem_size = a.element_size()
    sample_col_bytes = total_cols_per_sample * elem_size
    sample_out_bytes = oc * spatial_out * elem_size
    if (
        spatial_in <= 0
        or spatial_out <= 0
        or k_out <= 0
        or sample_col_bytes > max_bytes
        or sample_col_bytes > 2**31 - 1
        or sample_out_bytes > 2**31 - 1
        or max(spatial_in, spatial_out, ic, oc * kh * kw) > 2**31 - 1
    ):
        return None

    chunk_n = max(
        1,
        min(
            n,
            max_bytes // max(sample_col_bytes, 1),
            (2**31 - 1) // max(sample_col_bytes, sample_out_bytes, spatial_in, 1),
        ),
    )
    im2col_params = (kh, kw, dilation[0], dilation[1], padding[0], padding[1], stride[0], stride[1])
    dx = dw = db = None

    if output_mask[0]:
        dx_out = torch.empty(a.shape, device=a.device, dtype=a.dtype) if chunk_n < n else None
        w_t = (
            weight.contiguous().reshape(ic, oc * kh * kw).t().contiguous()
            if groups == 1
            else weight.contiguous().reshape(groups, ic_g, k_out).transpose(1, 2).contiguous()
        )
    if output_mask[1]:
        dw_acc_shape = (ic, oc * kh * kw) if groups == 1 else (groups, ic_g, k_out)
        dw_acc = torch.zeros(dw_acc_shape, device=a.device, dtype=torch.float32) if chunk_n < n else None

    if output_mask[0] or output_mask[1]:
        for b0 in range(0, n, chunk_n):
            b1 = min(n, b0 + chunk_n)
            cn = b1 - b0
            dy_c = grad[b0:b1].contiguous()
            dcols = torch.empty((cn, oc * kh * kw, spatial_in), device=a.device, dtype=a.dtype)
            _C.scientific_call(335, [dy_c, dcols], im2col_params, [])
            if groups == 1:
                dcols_2d = dcols.permute(0, 2, 1).contiguous().reshape(cn * spatial_in, oc * kh * kw)
                if output_mask[0]:
                    dx_c = mm(dcols_2d, w_t).reshape(cn, ih, iw, ic).permute(0, 3, 1, 2)
                    if dx_out is None:
                        dx = dx_c.contiguous(memory_format=suggest_memory_format(a))
                    else:
                        dx_out[b0:b1].copy_(dx_c)
                if output_mask[1]:
                    a_t = a[b0:b1].permute(1, 0, 2, 3).contiguous().reshape(ic, cn * spatial_in)
                    dw_c = mm(a_t, dcols_2d)
                    if dw_acc is None:
                        dw = dw_c.reshape(weight.shape).contiguous(memory_format=suggest_memory_format(weight))
                    else:
                        dw_acc.add_(dw_c.float())
            else:
                dcols_g = (
                    dcols.reshape(cn, groups, k_out, spatial_in)
                    .permute(1, 0, 3, 2)
                    .contiguous()
                    .reshape(groups, cn * spatial_in, k_out)
                )
                if output_mask[0]:
                    dx_g = bmm(dcols_g, w_t)
                    dx_c = dx_g.reshape(groups, cn, ih, iw, ic_g).permute(1, 0, 4, 2, 3).reshape(cn, ic, ih, iw)
                    if dx_out is None:
                        dx = dx_c.contiguous(memory_format=suggest_memory_format(a))
                    else:
                        dx_out[b0:b1].copy_(dx_c)
                if output_mask[1]:
                    a_gt = (
                        a[b0:b1]
                        .reshape(cn, groups, ic_g, spatial_in)
                        .permute(1, 2, 0, 3)
                        .contiguous()
                        .reshape(groups, ic_g, cn * spatial_in)
                    )
                    dw_c = bmm(a_gt, dcols_g)
                    if dw_acc is None:
                        dw = dw_c.reshape(weight.shape).contiguous(memory_format=suggest_memory_format(weight))
                    else:
                        dw_acc.add_(dw_c.float())
        if output_mask[0] and dx_out is not None:
            dx = dx_out.contiguous(memory_format=suggest_memory_format(a))
        if output_mask[1] and dw_acc is not None:
            dw = dw_acc.to(weight.dtype).reshape(weight.shape).contiguous(memory_format=suggest_memory_format(weight))

    if output_mask[2]:
        db = sum_dim(grad, (0, 2, 3)).to(a.dtype)
    return dx, dw, db


def _depth_tap_bounds(in_d: int, out_d: int, td: int, sd: int, pd: int, dd: int) -> tuple[int, int, int] | None:
    """Valid output depth interval [od_min, od_max] and corresponding id_min for Conv3d tap ``td``."""
    lower_num = pd - td * dd
    od_min = 0 if lower_num <= 0 else (lower_num + sd - 1) // sd
    upper_num = in_d - 1 + pd - td * dd
    if upper_num < 0:
        return None
    od_max = min(out_d - 1, upper_num // sd)
    if od_min > od_max:
        return None
    id_min = od_min * sd - pd + td * dd
    return od_min, od_max, id_min


def _try_tensorcore_conv3d(a, weight, bias, shape, stride, padding, dilation, transposed, output_padding, groups):
    """3D Conv & ConvTranspose3d fast path for Video Diffusion VAEs via tap-batched 2D Tensor Core GEMM."""
    pkg = sys.modules.get(__package__)
    if not getattr(pkg, "_scientific_available", False):
        return None
    eligible_dtypes, max_bytes = _im2col_conv2d_config()
    if eligible_dtypes is None or max_bytes <= 0:
        return None
    kd = weight.shape[2]
    if (
        a.ndim != 5
        or kd > 9
        or a.shape[0] <= 0
        or a.device.type != "ruda"
        or a.dtype not in eligible_dtypes
        or a.is_conj()
        or a.is_neg()
        or weight.is_conj()
        or weight.is_neg()
        or (bias is not None and (bias.is_conj() or bias.is_neg()))
    ):
        return None

    n, ic, in_d, ih, iw = a.shape
    _, oc, out_d, oh, ow = shape
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    opd, oph, opw = output_padding
    out_fmt = suggest_memory_format(a)

    if not transposed:
        if kd == 1 and sd == 1 and pd == 0:
            a_2d = a.permute(0, 2, 1, 3, 4).contiguous().reshape(n * in_d, ic, ih, iw)
            w_2d = weight[:, :, 0, :, :]
            shape_2d = (n * out_d, oc, oh, ow)
            y_2d = _try_direct_gemm_conv2d(a_2d, w_2d, bias, shape_2d, (sh, sw), (ph, pw), (dh, dw), groups)
            if y_2d is None:
                y_2d = _try_im2col_gemm_conv2d(a_2d, w_2d, bias, shape_2d, (sh, sw), (ph, pw), (dh, dw), groups)
            if y_2d is None:
                return None
            return y_2d.reshape(n, out_d, oc, oh, ow).permute(0, 2, 1, 3, 4).contiguous(memory_format=out_fmt)

        acc = torch.zeros(shape, device=a.device, dtype=torch.float32 if a.dtype in (torch.float16, torch.bfloat16) else a.dtype)
        if bias is not None:
            acc.add_(bias.to(acc.dtype).view(1, oc, 1, 1, 1))
        for td in range(kd):
            bounds = _depth_tap_bounds(in_d, out_d, td, sd, pd, dd)
            if bounds is None:
                continue
            od_min, od_max, id_min = bounds
            frames = od_max - od_min + 1
            a_2d = (
                a[:, :, id_min : id_min + frames * sd : sd, :, :]
                .permute(0, 2, 1, 3, 4)
                .contiguous()
                .reshape(n * frames, ic, ih, iw)
            )
            w_2d = weight[:, :, td, :, :]
            shape_2d = (n * frames, oc, oh, ow)
            y_2d = _try_direct_gemm_conv2d(a_2d, w_2d, None, shape_2d, (sh, sw), (ph, pw), (dh, dw), groups)
            if y_2d is None:
                y_2d = _try_im2col_gemm_conv2d(a_2d, w_2d, None, shape_2d, (sh, sw), (ph, pw), (dh, dw), groups)
            if y_2d is None:
                return None
            acc[:, :, od_min : od_max + 1, :, :].add_(
                y_2d.to(acc.dtype).reshape(n, frames, oc, oh, ow).permute(0, 2, 1, 3, 4)
            )
        return acc.to(a.dtype).contiguous(memory_format=out_fmt)

    # ConvTranspose3d
    if (out_d + 2 * pd - dd * (kd - 1) - 1) // sd + 1 != in_d and opd >= sd:
        return None
    acc = torch.zeros(shape, device=a.device, dtype=torch.float32 if a.dtype in (torch.float16, torch.bfloat16) else a.dtype)
    if bias is not None:
        acc.add_(bias.to(acc.dtype).view(1, oc, 1, 1, 1))
    for td in range(kd):
        bounds = _depth_tap_bounds(out_d, in_d, td, sd, pd, dd)
        if bounds is None:
            continue
        id_min, id_max, od_min = bounds
        frames = id_max - id_min + 1
        a_2d = (
            a[:, :, id_min : id_max + 1, :, :]
            .permute(0, 2, 1, 3, 4)
            .contiguous()
            .reshape(n * frames, ic, ih, iw)
        )
        w_2d = weight[:, :, td, :, :]
        shape_2d = (n * frames, oc, oh, ow)
        y_2d = _try_col2im_gemm_conv_transpose2d(
            a_2d, w_2d, None, shape_2d, (sh, sw), (ph, pw), (dh, dw), (oph, opw), groups
        )
        if y_2d is None:
            return None
        acc[:, :, od_min : od_min + frames * sd : sd, :, :].add_(
            y_2d.to(acc.dtype).reshape(n, frames, oc, oh, ow).permute(0, 2, 1, 3, 4)
        )
    return acc.to(a.dtype).contiguous(memory_format=out_fmt)


def _try_tensorcore_conv3d_backward(
    grad, a, weight, shape, stride, padding, dilation, transposed, output_padding, groups, output_mask
):
    """3D Conv & ConvTranspose3d backward fast path via tap-batched 2D Tensor Core GEMM."""
    pkg = sys.modules.get(__package__)
    if not getattr(pkg, "_scientific_available", False):
        return None
    eligible_dtypes, max_bytes = _im2col_conv2d_config(a)
    if eligible_dtypes is None or max_bytes <= 0:
        return None
    kd = weight.shape[2]
    if (
        a.ndim != 5
        or kd > 9
        or a.shape[0] <= 0
        or a.device.type != "ruda"
        or a.dtype not in eligible_dtypes
        or a.is_conj()
        or a.is_neg()
        or weight.is_conj()
        or weight.is_neg()
        or grad.is_conj()
        or grad.is_neg()
    ):
        return None

    n, ic, in_d, ih, iw = a.shape
    _, oc, out_d, oh, ow = shape
    sd, sh, sw = stride
    pd, ph, pw = padding
    dd, dh, dw = dilation
    opd, oph, opw = output_padding
    acc_dtype = torch.float32 if a.dtype in (torch.float16, torch.bfloat16) else a.dtype

    dx_acc = torch.zeros(a.shape, device=a.device, dtype=acc_dtype) if output_mask[0] else None
    dw = torch.zeros_like(weight) if output_mask[1] else None

    if not transposed:
        if output_mask[0] or output_mask[1]:
            for td in range(kd):
                bounds = _depth_tap_bounds(in_d, out_d, td, sd, pd, dd)
                if bounds is None:
                    continue
                od_min, od_max, id_min = bounds
                frames = od_max - od_min + 1
                dy_2d = (
                    grad[:, :, od_min : od_max + 1, :, :]
                    .permute(0, 2, 1, 3, 4)
                    .contiguous()
                    .reshape(n * frames, oc, oh, ow)
                )
                a_2d = (
                    a[:, :, id_min : id_min + frames * sd : sd, :, :]
                    .permute(0, 2, 1, 3, 4)
                    .contiguous()
                    .reshape(n * frames, ic, ih, iw)
                )
                w_2d = weight[:, :, td, :, :]
                res = _try_im2col_gemm_conv2d_backward(
                    dy_2d,
                    a_2d,
                    w_2d,
                    (n * frames, oc, oh, ow),
                    (sh, sw),
                    (ph, pw),
                    (dh, dw),
                    groups,
                    (output_mask[0], output_mask[1], False),
                )
                if res is None:
                    return None
                dx_2d, dw_2d, _ = res
                if output_mask[0] and dx_acc is not None and dx_2d is not None:
                    dx_acc[:, :, id_min : id_min + frames * sd : sd, :, :].add_(
                        dx_2d.to(acc_dtype).reshape(n, frames, ic, ih, iw).permute(0, 2, 1, 3, 4)
                    )
                if output_mask[1] and dw is not None and dw_2d is not None:
                    dw[:, :, td, :, :].copy_(dw_2d)
    else:
        if (out_d + 2 * pd - dd * (kd - 1) - 1) // sd + 1 != in_d and opd >= sd:
            return None
        if output_mask[0] or output_mask[1]:
            for td in range(kd):
                bounds = _depth_tap_bounds(out_d, in_d, td, sd, pd, dd)
                if bounds is None:
                    continue
                id_min, id_max, od_min = bounds
                frames = id_max - id_min + 1
                dy_2d = (
                    grad[:, :, od_min : od_min + frames * sd : sd, :, :]
                    .permute(0, 2, 1, 3, 4)
                    .contiguous()
                    .reshape(n * frames, oc, oh, ow)
                )
                a_2d = (
                    a[:, :, id_min : id_max + 1, :, :]
                    .permute(0, 2, 1, 3, 4)
                    .contiguous()
                    .reshape(n * frames, ic, ih, iw)
                )
                w_2d = weight[:, :, td, :, :]
                res = _try_im2col_gemm_conv_transpose2d_backward(
                    dy_2d,
                    a_2d,
                    w_2d,
                    (n * frames, oc, oh, ow),
                    (sh, sw),
                    (ph, pw),
                    (dh, dw),
                    (oph, opw),
                    groups,
                    (output_mask[0], output_mask[1], False),
                )
                if res is None:
                    return None
                dx_2d, dw_2d, _ = res
                if output_mask[0] and dx_acc is not None and dx_2d is not None:
                    dx_acc[:, :, id_min : id_max + 1, :, :].add_(
                        dx_2d.to(acc_dtype).reshape(n, frames, ic, ih, iw).permute(0, 2, 1, 3, 4)
                    )
                if output_mask[1] and dw is not None and dw_2d is not None:
                    dw[:, :, td, :, :].copy_(dw_2d)

    dx = dx_acc.to(a.dtype).contiguous(memory_format=suggest_memory_format(a)) if dx_acc is not None else None
    if dw is not None:
        dw = dw.contiguous(memory_format=suggest_memory_format(weight))
    db = sum_dim(grad, (0, 2, 3, 4), dtype=acc_dtype).to(a.dtype) if output_mask[2] else None
    return dx, dw, db


def convolution(a, weight, bias, stride, padding, dilation, transposed, output_padding, groups):
    shape, params = _conv_shape(a, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
    if not transposed and a.ndim == 4:
        fast = _try_direct_gemm_conv2d(
            a, weight, bias, shape, params[0:2], params[2:4], params[4:6], params[8]
        )
        if fast is not None:
            return fast
        fast_im2col = _try_im2col_gemm_conv2d(
            a, weight, bias, shape, params[0:2], params[2:4], params[4:6], params[8]
        )
        if fast_im2col is not None:
            return fast_im2col
    elif transposed and a.ndim == 4:
        fast_tr = _try_col2im_gemm_conv_transpose2d(
            a, weight, bias, shape, params[0:2], params[2:4], params[4:6], params[6:8], params[8]
        )
        if fast_tr is not None:
            return fast_tr
    elif a.ndim == 5:
        fast_3d = _try_tensorcore_conv3d(
            a,
            weight,
            bias,
            shape,
            params[0:3],
            params[3:6],
            params[6:9],
            transposed,
            params[9:12],
            params[12],
        )
        if fast_3d is not None:
            return fast_3d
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
    if not transposed and a.ndim == 4:
        fast_bwd = _try_im2col_gemm_conv2d_backward(
            grad, a, weight, shape, params[0:2], params[2:4], params[4:6], params[8], output_mask
        )
        if fast_bwd is not None:
            return fast_bwd
    elif transposed and a.ndim == 4:
        fast_tr_bwd = _try_im2col_gemm_conv_transpose2d_backward(
            grad, a, weight, shape, params[0:2], params[2:4], params[4:6], params[6:8], params[8], output_mask
        )
        if fast_tr_bwd is not None:
            return fast_tr_bwd
    elif a.ndim == 5:
        fast_3d_bwd = _try_tensorcore_conv3d_backward(
            grad,
            a,
            weight,
            shape,
            params[0:3],
            params[3:6],
            params[6:9],
            transposed,
            params[9:12],
            params[12],
            output_mask,
        )
        if fast_3d_bwd is not None:
            return fast_3d_bwd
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
        if getattr(sys.modules.get(__package__), "_scientific_available", False):
            db = sum_dim(dy, (0, *range(2, dy.ndim)), dtype=math_dtype).to(a.dtype)
        elif transposed:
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
