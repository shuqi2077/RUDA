"""Native RUDA GEMM, fused half GEMM, expert GEMM and triangular solves.

By default complex GEMM uses split-component GPU arithmetic and standard
interleaved complex PyTorch storage externally. These are operation APIs, not
a cuBLAS ABI clone. Gradients are first order; no CPU numerical fallback exists.
"""
from __future__ import annotations
import torch
from . import _C
from .math_backend import _nvidia, get_math_backend, math_backend

__all__ = ["gemm", "fused_gemm", "grouped_gemm", "triangular_solve"]

def _tensor(value, name):
    from .device_api import is_valid_ruda_tensor_device
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a Tensor")
    if not is_valid_ruda_tensor_device(value.device, _C):
        raise ValueError(f"{name} requires native ruda:0 storage")
    if value.is_conj():
        value = value.resolve_conj()
    if value.is_neg():
        value = value.resolve_neg()
    return value

def _scalar(value):
    if isinstance(value, torch.Tensor):
        raise TypeError("BLAS alpha/beta must be host scalar parameters, not tensors")
    return complex(value)

def _first_order():
    if torch.is_grad_enabled():
        from ._autograd_mode import is_higher_order_autograd_enabled
        if not is_higher_order_autograd_enabled():
            raise RuntimeError("RUDA BLAS supports first-order differentiation only; use ruda_torch.higher_order_autograd() for create_graph=True")


def _sum_to_shape(value: torch.Tensor, target_shape: tuple[int, ...], conjugate: bool = False) -> torch.Tensor:
    if conjugate and value.is_complex():
        value = value.conj()
    while value.ndim > len(target_shape):
        value = value.sum(dim=0)
    for axis, (cur, tgt) in enumerate(zip(value.shape, target_shape)):
        if tgt == 1 and cur != 1:
            value = value.sum(dim=axis, keepdim=True)
    return value

def _raw_gemm(a, b, c=None, *, alpha=1, beta=0, ta=False, tb=False, ca=False, cb=False, math=0, strategy=0):
    alpha, beta = _scalar(alpha), _scalar(beta)
    if _nvidia():
        from ._vendor_blas import gemm
        return gemm(a,b,c,alpha=alpha,beta=beta,ta=ta,tb=tb,ca=ca,cb=cb,math=math,strategy=strategy)
    return _C.blas_gemm(a, b, c, alpha.real, alpha.imag, beta.real, beta.imag,
                        bool(ta), bool(tb), bool(ca), bool(cb), math, strategy)

def _reduce(tensor, shape, conjugate=False):
    return _C.blas_reduce_to(tensor, list(shape), bool(conjugate))

def _scale(tensor, value):
    value = _scalar(value)
    return _C.blas_scale(tensor, value.real, value.imag)


def _saved_backend(function):
    def implementation(ctx,*args):
        with math_backend(ctx.math_backend):
            return function(ctx,*args)
    return implementation


def _raw_triangular(a,b,left,upper,transpose,unit,alpha):
    if _nvidia():
        from ._vendor_blas import triangular
        return triangular(a,b,left,upper,transpose,unit,alpha)
    return _C.blas_triangular(a,b,left,upper,transpose,unit,alpha)


def _raw_fused(a,b,bias,activation,strategy,out_dtype):
    if not _nvidia():
        return _C.blas_fused(a,b,bias,activation,strategy,int(out_dtype==torch.float32))
    if strategy!=0:
        raise ValueError('explicit fused RUDA strategies require math_backend("ruda")')
    if a.ndim!=2 or b.ndim!=2 or bias.ndim!=1 or a.shape[1]!=b.shape[0] or bias.shape[0]!=b.shape[1]:
        raise ValueError('fused GEMM requires [M,K],[K,N],bias[N]')
    if a.dtype not in (torch.float16,torch.bfloat16) or b.dtype!=a.dtype or bias.dtype not in (a.dtype,torch.float32):
        raise ValueError('fused GEMM requires half/BF16 inputs and matching or F32 bias')
    from ._vendor_blas import gemm
    # NVIDIA GEMM accumulates into FP32; device epilogues precede the one final
    # output cast. This route does not claim a cuBLASLt fused-epilogue launch.
    z = gemm(a,b,out_dtype=torch.float32)+bias.to(torch.float32)
    if activation==1:
        z = torch.where(z>0,z,torch.zeros_like(z))
    elif activation==2:
        z = 0.5*z*(1+(0.7978845608028654*(z+0.044715*z*z*z)).tanh())
    return z.to(out_dtype)

class _Gemm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, c, alpha, beta, ta, tb, ca, cb, math, strategy):
        ctx.math_backend = get_math_backend()
        ctx.save_for_backward(a, b)
        ctx.options = (alpha, beta, ta, tb, ca, cb, math, strategy)
        ctx.c_shape = None if c is None else tuple(c.shape)
        ctx.set_materialize_grads(False)
        return _raw_gemm(a, b, c, alpha=alpha, beta=beta, ta=ta, tb=tb, ca=ca, cb=cb, math=math, strategy=strategy)

    @staticmethod
    @_saved_backend
    def backward(ctx, grad):
        _first_order()
        if grad is None:
            return (None,) * 11
        a, b = ctx.saved_tensors
        alpha, beta, ta, tb, ca, cb, math, strategy = ctx.options
        if torch.is_grad_enabled():
            op_a = a.transpose(-2, -1) if ta else a
            op_a = op_a.conj() if (ca and op_a.is_complex()) else op_a
            op_b = b.transpose(-2, -1) if tb else b
            op_b = op_b.conj() if (cb and op_b.is_complex()) else op_b
            da = db = dc = None
            if ctx.needs_input_grad[0]:
                g_a = torch.matmul(grad, op_b.transpose(-2, -1).conj() if op_b.is_complex() else op_b.transpose(-2, -1))
                if alpha != 1:
                    g_a = g_a * (alpha.conjugate() if g_a.is_complex() else alpha.real)
                if ta:
                    g_a = g_a.transpose(-2, -1)
                da = _sum_to_shape(g_a, tuple(a.shape), ca)
            if ctx.needs_input_grad[1]:
                g_b = torch.matmul(op_a.transpose(-2, -1).conj() if op_a.is_complex() else op_a.transpose(-2, -1), grad)
                if alpha != 1:
                    g_b = g_b * (alpha.conjugate() if g_b.is_complex() else alpha.real)
                if tb:
                    g_b = g_b.transpose(-2, -1)
                db = _sum_to_shape(g_b, tuple(b.shape), cb)
            if ctx.c_shape is not None and ctx.needs_input_grad[2]:
                g_c = grad * (beta.conjugate() if grad.is_complex() else beta.real)
                dc = _sum_to_shape(g_c, ctx.c_shape)
            return da, db, dc, None, None, None, None, None, None, None, None
        da = db = dc = None
        if ctx.needs_input_grad[0]:
            da = _raw_gemm(grad, b, alpha=alpha.conjugate(), tb=not tb, cb=not cb, math=math, strategy=strategy)
            if ta:
                da = da.transpose(-2, -1)
            da = _reduce(da, a.shape, ca)
        if ctx.needs_input_grad[1]:
            db = _raw_gemm(a, grad, alpha=alpha.conjugate(), ta=not ta, ca=not ca, math=math, strategy=strategy)
            if tb:
                db = db.transpose(-2, -1)
            db = _reduce(db, b.shape, cb)
        if ctx.c_shape is not None and ctx.needs_input_grad[2]:
            dc = _reduce(_scale(grad, beta.conjugate()), ctx.c_shape)
        return da, db, dc, None, None, None, None, None, None, None, None

def gemm(a, b, c=None, *, alpha=1, beta=0, transpose_a=False, transpose_b=False,
         conjugate_a=False, conjugate_b=False, f32_math="strict", strategy="auto"):
    """alpha*op(a)@op(b)+beta*c, batch-broadcast F32/F64/C64/C128 matrices.

    Transpose and conjugate are independent flags. C has exact result shape;
    beta != 0 requires C. Scalar parameters follow operand real precision.
    Complex arithmetic retains component precision. The default backend uses
    native scalar GPU GEMM; the NVIDIA backend uses cuBLAS with strategy='auto'.
    Explicit 'scalar' selects a RUDA kernel and requires the RUDA backend.
    """
    a, b = _tensor(a, "a"), _tensor(b, "b")
    if c is not None:
        c = _tensor(c, "c")
    if a.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
        raise ValueError("gemm requires FP32/FP64/complex64/complex128")
    if strategy not in ("auto", "scalar") or f32_math not in ("strict", "tf32"):
        raise ValueError("strategy must be auto/scalar and f32_math strict/tf32")
    return _Gemm.apply(a, b, c, _scalar(alpha), _scalar(beta), bool(transpose_a), bool(transpose_b),
                       bool(conjugate_a), bool(conjugate_b), int(f32_math == "tf32"), int(strategy == "scalar"))

class _Fused(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, bias, activation, strategy, out_dtype):
        ctx.math_backend = get_math_backend()
        ctx.save_for_backward(a, b, bias)
        ctx.options = activation, strategy
        ctx.set_materialize_grads(False)
        return _raw_fused(a,b,bias,activation,strategy,out_dtype)

    @staticmethod
    @_saved_backend
    def backward(ctx, grad):
        _first_order()
        if grad is None:
            return (None,) * 6
        a, b, bias = ctx.saved_tensors
        activation, strategy = ctx.options
        if torch.is_grad_enabled():
            al = a.detach().requires_grad_(bool(ctx.needs_input_grad[0]))
            bl = b.detach().requires_grad_(bool(ctx.needs_input_grad[1]))
            cl = bias.detach().requires_grad_(bool(ctx.needs_input_grad[2]))
            z_ref = torch.matmul(al.float(), bl.float()) + cl.float()
            if activation == 1:
                z_ref = torch.relu(z_ref)
            elif activation == 2:
                z_ref = 0.5 * z_ref * (1.0 + (0.7978845608028654 * (z_ref + 0.044715 * z_ref * z_ref * z_ref)).tanh())
            z_ref = z_ref.to(grad.dtype)
            targets = [t for t, use in ((al, ctx.needs_input_grad[0]), (bl, ctx.needs_input_grad[1]), (cl, ctx.needs_input_grad[2])) if use]
            if not targets:
                return (None,) * 6
            computed = iter(torch.autograd.grad(z_ref, targets, grad, create_graph=True))
            da = next(computed) if ctx.needs_input_grad[0] else None
            db = next(computed) if ctx.needs_input_grad[1] else None
            dbias = next(computed) if ctx.needs_input_grad[2] else None
            return da, db, dbias, None, None, None
        # Recompute FP32 pre-activation with the same GEMM path, without storing
        # an extra pre-activation matrix in the fused forward.
        z = _raw_fused(a,b,bias,0,strategy,torch.float32)
        dz = grad.to(torch.float32)
        if activation == 1:
            dz = dz * (z > 0).to(torch.float32)
        elif activation == 2:
            t = (0.7978845608028654 * (z + 0.044715 * z * z * z)).tanh()
            dz = dz * (0.5 * (1 + t) + 0.5 * z * (1 - t*t) * 0.7978845608028654 * (1 + 0.134145*z*z))
        da = db = dbias = None
        if ctx.needs_input_grad[0]:
            da = _raw_gemm(dz, b.to(torch.float32), tb=True).to(a.dtype)
        if ctx.needs_input_grad[1]:
            db = _raw_gemm(a.to(torch.float32), dz, ta=True).to(b.dtype)
        if ctx.needs_input_grad[2]:
            dbias = _reduce(dz, bias.shape).to(bias.dtype)
        return da, db, dbias, None, None, None

def fused_gemm(a, b, bias, *, activation="none", strategy="auto", out_dtype=None):
    """FP16/BF16 [M,K]@[K,N]+bias[N], fused before one output rounding.

    GELU is the cuBLASLt tanh formula. Bias/output may use FP32 or input storage;
    explicit tensor_core errors on unsupported hardware rather than falling
    back. Auto may use a supported GPU scalar kernel. No CPU fallback.
    """
    a, b, bias = _tensor(a, "a"), _tensor(b, "b"), _tensor(bias, "bias")
    acts = {"none": 0, "relu": 1, "gelu": 2}
    strategies = {"auto": 0, "scalar": 1, "tensor_core": 2}
    if activation not in acts or strategy not in strategies:
        raise ValueError("invalid fused GEMM activation or strategy")
    if out_dtype is not None and out_dtype not in (a.dtype, torch.float32):
        raise ValueError("fused GEMM output must use input storage or FP32")
    return _Fused.apply(a, b, bias, acts[activation], strategies[strategy], a.dtype if out_dtype is None else out_dtype)

def grouped_gemm(x, weights, row_experts, *, strategy="auto"):
    """[M,K] times selected [E,N,K] experts, arbitrary row order, int32/int64 IDs.

    Negative/out-of-range IDs are padding: zero outputs and zero gradient
    contribution. Forward auto/tensor_core uses device regrouping plus CMMA;
    explicit unsupported TensorCore is an error. First-order gradients are
    deterministic GPU FP32 reductions rounded once to parameter storage.
    """
    strategies = {"auto": 0, "scalar": 1, "tensor_core": 2}
    if strategy not in strategies:
        raise ValueError("invalid grouped GEMM strategy")
    from ._grouped_ops import forward
    return forward(_tensor(x, "x"), _tensor(weights, "weights"),
                   _tensor(row_experts, "row_experts"), strategies[strategy])

class _Triangular(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, left, upper, transpose, unit, alpha):
        ctx.math_backend = get_math_backend()
        y = _raw_triangular(a,b,left,upper,transpose,unit,alpha)
        ctx.save_for_backward(a, y)
        ctx.options = left, upper, transpose, unit, alpha
        ctx.b_shape = tuple(b.shape)
        ctx.set_materialize_grads(False)
        return y

    @staticmethod
    @_saved_backend
    def backward(ctx, grad):
        _first_order()
        if grad is None:
            return (None,) * 7
        a, y = ctx.saved_tensors
        left, upper, transpose, unit, alpha = ctx.options
        if alpha == 0:
            return (torch.zeros_like(a) if ctx.needs_input_grad[0] else None,
                    torch.zeros(ctx.b_shape, dtype=a.dtype, device=a.device) if ctx.needs_input_grad[1] else None,
                    None, None, None, None, None)
        h = _raw_triangular(a,grad,left,upper,not transpose,unit,1.0)
        da = db = None
        if ctx.needs_input_grad[0]:
            da = _raw_gemm(h, y, alpha=-1, tb=True) if left else _raw_gemm(y, h, alpha=-1, ta=True)
            if transpose:
                da = da.transpose(-2, -1)
            da = torch.triu(da, diagonal=int(unit)) if upper else torch.tril(da, diagonal=-int(unit))
            da = _reduce(da, a.shape)
        if ctx.needs_input_grad[1]:
            db = _reduce(_scale(h, alpha), ctx.b_shape)
        return da, db, None, None, None, None, None

def triangular_solve(a, b, *, left=True, upper=True, transpose=False, unit_diagonal=False, alpha=1.0):
    """F32/F64 op(A) X = alpha B or X op(A) = alpha B, broadcast batches.

    Opposite-triangle and unit-diagonal values are not read. A zero nonunit
    pivot follows IEEE division semantics. Gradients ignore the unused triangle
    and, for unit_diagonal, the diagonal. This API returns X, not a legacy tuple.
    """
    if isinstance(alpha, torch.Tensor) or isinstance(alpha, complex):
        raise TypeError("triangular solve alpha must be a real host scalar")
    return _Triangular.apply(_tensor(a, "a"), _tensor(b, "b"), bool(left), bool(upper),
                              bool(transpose), bool(unit_diagonal), float(alpha))

def aten_matmul(a, b):
    """ATen integration adapter for F32/F64/complex vector or matrix matmul."""
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul operands must be at least one-dimensional")
    av, bv = a.ndim == 1, b.ndim == 1
    result = gemm(a.unsqueeze(-2) if av else a, b.unsqueeze(-1) if bv else b)
    if av:
        result = result.squeeze(-2)
    if bv:
        result = result.squeeze(-1)
    return result

def aten_solve_triangular(a, b, *, upper, left=True, unitriangular=False):
    return triangular_solve(a, b, upper=upper, left=left, unit_diagonal=unitriangular)

class _Addmm(_Gemm):
    @staticmethod
    def forward(ctx, a, b, c, alpha, beta, ta, tb, ca, cb, math, strategy):
        if a.ndim != 2 or b.ndim != 2:
            raise ValueError("addmm matrix operands must be two-dimensional")
        shape = (a.shape[0], b.shape[1])
        output = _Gemm.forward(ctx, a, b, c.expand(shape), alpha, beta, ta, tb, ca, cb, math, strategy)
        ctx.c_shape = tuple(c.shape)
        return output

def aten_addmm(c, a, b, *, beta=1, alpha=1):
    """ATen addmm adapter with broadcast C and native broadcast VJP reduction."""
    return _Addmm.apply(_tensor(a, "a"), _tensor(b, "b"), _tensor(c, "input"),
                         _scalar(alpha), _scalar(beta), False, False, False, False, 0, 0)
