"""Native fixed-address forward with a same-device, first-order backward.

Backward recomputes from per-forward snapshots; neither CPU transfers nor a
hidden CPU execution fallback are used. This is not native backward capture.
"""
import torch
import struct
from ._graph_spec import NO_WEIGHT, UNARY_CODES


def _silu(x):
    return x / (1.0 + (-x).exp())


def forward_values(layout, inputs, device=None):
    """Storage-rounded expressions for backward recomputation, in node order."""
    values = list(inputs)
    if device is None and values:device=values[0].device
    for i, scalar in enumerate(layout.scalars):
        op, a, b = layout.words[3*i:3*i+3]
        if op in (160,161,172):
            spec=layout.specs[layout.inputs+i];dtype=getattr(torch,spec.dtype)
            target=values[a].device if a!=NO_WEIGHT else device
            if target is None:raise ValueError('factory-root recomputation needs an explicit device')
            if op==160:out=torch.full(spec.shape,scalar,dtype=dtype,device=target)
            elif op==161:
                step=b if b<2**31 else b-2**32
                out=torch.arange(int(scalar),int(scalar)+spec.shape[0]*step,step,dtype=dtype,device=target)
            else:
                from . import _C
                step=struct.unpack('<f',struct.pack('<I',b))[0]
                out=torch.empty(spec.shape,dtype=dtype,device=target)
                first=torch.full((),scalar,dtype=torch.float32,device=target)
                increment=torch.full((),step,dtype=torch.float32,device=target)
                _C.execute(108,first,increment,out,0.0)
            values.append(out)
            continue
        left = values[a]
        x = left.float()
        y = None if b == NO_WEIGHT or op==161 else values[b].float()
        if op == 0:
            out = left.clone()
        elif op == 1:
            out = (x + scalar*y).to(left.dtype)
        elif op == 2:
            out = (x*y).to(left.dtype)
        elif op == 4:
            out = torch.ops.aten.threshold_backward.default(left,values[b],scalar)
        elif op == 14:
            out = _silu(x).to(left.dtype)
        elif op == 101:
            activation = _silu(x).to(left.dtype)
            out = (activation.float()*y).to(left.dtype)
        elif op == 100:
            norm = x*torch.rsqrt((x*x).mean(-1, keepdim=True)+scalar)
            out = (norm if y is None else norm*y).to(left.dtype)
        elif op in UNARY_CODES.values():
            name = next(name for name, code in UNARY_CODES.items() if code == op)
            out = getattr(torch.ops.aten, name).default(x).to(left.dtype)
        elif op in (7, 30):
            out = (torch.mm(x, y) if op == 7 else torch.bmm(x, y)).to(left.dtype)
        elif op == 8: out = (x / y).to(left.dtype)
        elif op in (15, 16, 18):
            name = {15:'silu_backward', 16:'sigmoid_backward', 18:'tanh_backward'}[op]
            out = getattr(torch.ops.aten, name).default(x, y).to(left.dtype)
        elif op in (109,110,111):
            out = ({109: lambda: x+scalar, 110: lambda: x*scalar,
                    111: lambda: x/scalar}[op]()).to(left.dtype)
        elif op in (102,103):
            out = (torch.softmax(x, int(scalar)) if op == 102 else
                   torch.log_softmax(x, int(scalar))).to(left.dtype)
        elif op in (106,107):
            fn = torch.ops.aten._softmax_backward_data if op == 106 else torch.ops.aten._log_softmax_backward_data
            out = fn.default(x, y, int(scalar), x.dtype).to(left.dtype)
        elif op in (104,105):
            dims = tuple(d for d in range(x.ndim) if int(scalar) & (1 << d))
            out = (x.sum(dims, keepdim=True) if op == 104 else x.mean(dims, keepdim=True)).to(left.dtype)
        elif op == 112:
            out = left.reshape(layout.specs[layout.inputs+i].shape).clone()
        elif op == 113:
            axes = tuple((int(scalar)>>(3*d))&7 for d in range(left.ndim))
            out = left.permute(axes).contiguous().clone()
        elif op == 114:
            out = left.to(getattr(torch,layout.specs[layout.inputs+i].dtype),copy=True)
        elif op == 115:
            out = left.expand(layout.specs[layout.inputs+i].shape).contiguous().clone()
        elif op in (116,117,118):
            out = (x+scalar*y if op == 116 else x*y if op == 117 else x/y).to(left.dtype)
        elif op in (119,120):
            dims = tuple(d for d in range(x.ndim) if int(scalar)&(1<<d))
            out = (x.sum(dims) if op == 119 else x.mean(dims)).to(left.dtype)
        elif op in (57,121,122,123,124):
            if op == 121: out = torch.pow(x,y)
            elif op == 122: out = torch.div(x,y,rounding_mode='floor')
            elif op == 57: out = torch.div(x,y,rounding_mode='trunc')
            elif op == 123: out = torch.fmod(x,y)
            else: out = torch.remainder(x,y)
            out = out.to(left.dtype)
        elif op==146:
            out=torch.masked_fill(left,values[b],scalar)
        elif op==147:
            out=torch.where(left,values[b],values[int(scalar)])
        elif 148<=op<=159:
            name=('eq','ne','lt','le','gt','ge')[(op-148)%6]
            right=values[b] if op<154 else (int(scalar) if not left.is_floating_point() else scalar)
            out=getattr(torch,name)(left,right)
        elif op in (162,163):
            out=(torch.tril if op==162 else torch.triu)(left,int(scalar))
        elif 164<=op<=171:
            name=('logical_not','logical_and','logical_or','logical_xor','bitwise_not','bitwise_and','bitwise_or','bitwise_xor')[op-164]
            out=getattr(torch,name)(left) if op in (164,168) else getattr(torch,name)(left,values[b])
        elif 212<=op<=216:
            code=int(scalar);shape=layout.specs[layout.inputs+i].shape
            if op==215:
                source=(1,)*(len(shape)-left.ndim)+tuple(left.shape)
                out=left.repeat(tuple(0 if size==0 else target//size for size,target in zip(source,shape)))
            elif op==216:
                axis=None if code==-1 else code;size=left.numel() if axis is None else left.shape[axis]
                count=0 if size==0 else shape[0 if axis is None else axis]//size
                out=torch.repeat_interleave(left,count,dim=axis)
            else:
                axis=code&7;start=(code>>3)&2047;step=code>>14
                if op==212:out=torch.ops.aten.slice_copy.Tensor(left,axis,start,min(left.shape[axis],start+shape[axis]*step),step)
                elif op==213:out=torch.ops.aten.slice_backward.default(left,shape,axis,start,min(shape[axis],start+left.shape[axis]*step),step)
                else:out=torch.ops.aten.slice_scatter.default(left,values[b],axis,start,min(shape[axis],start+values[b].shape[axis]*step),step)
        elif op in (140,141,142,143,144,145):
            code=int(scalar);axis=code if op==142 else code&7;start=code>>3
            shape=layout.specs[layout.inputs+i].shape
            if op==140:out=torch.ops.aten.slice_copy.Tensor(left,axis,start,start+shape[axis],1)
            elif op==141:out=torch.ops.aten.select_copy.int(left,axis,start)
            elif op==142:out=torch.cat((left,values[b]),axis)
            elif op==143:out=torch.ops.aten.slice_backward.default(left,shape,axis,start,start+left.shape[axis],1)
            elif op==144:out=torch.ops.aten.select_backward.default(left,shape,axis,start)
            else:out=torch.ops.aten.slice_scatter.default(left,values[b],axis,start,start+values[b].shape[axis],1)
        elif op == 134:
            out = torch.index_select(left,int(scalar),values[b])
        elif op == 135:
            out = torch.gather(left,int(scalar),values[b].long())
        elif op == 136:
            out = torch.ops.aten.embedding.default(left,values[b])
        elif op in (137,138):
            out = torch.ops.aten.embedding_dense_backward.default(left,values[b],layout.specs[layout.inputs+i].shape[0],int(scalar),op==138)
        elif op == 139:
            shape=layout.specs[layout.inputs+i].shape
            source=torch.zeros(shape,dtype=left.dtype,device=left.device)
            out = torch.ops.aten.gather_backward.default(left,source,int(scalar),values[b].long(),False)
        elif op in (129,130,131,132,133):
            stored = torch.full((),scalar,dtype=left.dtype,device=left.device).float()
            if op == 129:
                if scalar == 0: out = torch.pow(x,0.)
                elif scalar == 1: out = x.clone()
                elif scalar == 2: out = x*x
                elif scalar == 3: out = x*x*x
                elif scalar == 0.5: out = x.sqrt()
                elif scalar == -0.5: out = x.rsqrt()
                elif scalar == -1: out = x.reciprocal()
                else: out = torch.pow(x,stored)
            elif op == 130: out = torch.div(x,stored,rounding_mode='floor')
            elif op == 131: out = torch.fmod(x,stored)
            elif op == 132: out = torch.remainder(x,stored)
            else: out = torch.div(x,stored,rounding_mode='trunc')
            out = out.to(left.dtype)
        else:
            raise RuntimeError(f'unsupported training graph opcode: {op}')
        values.append(out)
    return values


def backward_values(layout, inputs, grad_outputs, device=None):
    """First-order vector-Jacobian product, including fan-out and repeated edges.

    Intermediate gradients accumulate in their corresponding storage dtype.
    In particular, fused SiLU-mul keeps the original low-precision cast boundary.
    """
    if any(op not in (0,1,2,14,100,101) for op in layout.words[::3]):
        # Legacy graphs keep their tested storage-rounded hand derivatives.
        # New operations use same-device autograd; the model compiler separately
        # captures these derivatives through AOTAutograd, not this bridge.
        with torch.enable_grad():
            leaves = tuple(value.detach().requires_grad_(value.is_floating_point()) for value in inputs)
            values = forward_values(layout, leaves, device)
            selected = [(values[i], grad) for i, grad in
                        zip(layout.output_indices, grad_outputs, strict=True)
                        if grad is not None and values[i].requires_grad]
            differentiable=tuple(leaf for leaf in leaves if leaf.requires_grad)
            if not selected or not differentiable: return (None,) * len(leaves)
            gradients=iter(torch.autograd.grad(tuple(v for v,g in selected), differentiable,
                tuple(g for v,g in selected), allow_unused=True))
            return tuple(next(gradients) if leaf.requires_grad else None for leaf in leaves)
    values = forward_values(layout, inputs, device)
    gradients = [None]*len(values)

    def add(index, value):
        value = value.to(values[index].dtype)
        previous = gradients[index]
        gradients[index] = value if previous is None else previous+value

    for index, gradient in zip(layout.output_indices, grad_outputs, strict=True):
        if gradient is not None:
            add(index, gradient)
    for i in range(len(layout.scalars)-1, -1, -1):
        gradient = gradients[layout.inputs+i]
        if gradient is None:
            continue
        op, a, b = layout.words[3*i:3*i+3]
        scalar = layout.scalars[i]
        g, x = gradient.float(), values[a].float()
        if op == 0:
            add(a, g)
        elif op == 1:
            add(a, g)
            add(b, g*scalar)
        elif op == 2:
            add(a, g*values[b].float())
            add(b, g*x)
        elif op in (14, 101):
            sigmoid = 1.0/(1.0+(-x).exp())
            derivative = sigmoid*(1.0+x*(1.0-sigmoid))
            if op == 14:
                add(a, g*derivative)
            else:
                activation = _silu(x).to(values[a].dtype)
                activation_grad = (g*values[b].float()).to(values[a].dtype).float()
                add(a, activation_grad*derivative)
                add(b, g*activation.float())
        elif op == 100:
            inv = torch.rsqrt((x*x).mean(-1, keepdim=True)+scalar)
            weighted = g if b == NO_WEIGHT else g*values[b].float()
            dot = (weighted*x).mean(-1, keepdim=True)
            add(a, inv*(weighted-x*inv*inv*dot))
            if b != NO_WEIGHT:
                weight_grad = g*x*inv
                axes = tuple(range(x.ndim-1))
                if axes:
                    weight_grad = weight_grad.sum(axes)
                add(b, weight_grad)
        else:
            raise RuntimeError(f'unsupported training graph opcode: {op}')
    return tuple(gradients[:layout.inputs])


class _FirstOrderOnlyGuard(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grad):
        return grad

    @staticmethod
    def backward(ctx, grad_out):
        raise RuntimeError(
            'StaticGraph supports first-order gradients only unless higher_order=True '
            'or ruda_torch.higher_order_autograd() is active'
        )


class StaticGraphFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, graph, eager, *inputs):
        graph._check()
        graph._check_bindings()
        ctx.layout = graph._layout
        ctx.device = graph._device
        ctx.higher_order = bool(getattr(graph, '_higher_order', False))
        ctx.input_count = len(inputs)
        ctx.set_materialize_grads(False)
        # Originals provide version guards; snapshots protect against subsequent
        # native workspace replays. Do not mutate a leaf before its backward pass.
        snapshots = tuple(t.detach().clone() for t in inputs)
        ctx.save_for_backward(*inputs, *snapshots)
        graph._native.run(eager)
        # Outputs must not alias buffers overwritten by the next native replay.
        return tuple(graph._tensors[i].clone() for i in graph._layout.output_indices)

    @staticmethod
    def backward(ctx, *grad_outputs):
        saved = ctx.saved_tensors  # Also checks the original input versions.
        snapshots = saved[ctx.input_count:]
        needed = ctx.needs_input_grad[2:]
        if torch.is_grad_enabled():
            from ._autograd_mode import is_higher_order_autograd_enabled
            if not (ctx.higher_order or is_higher_order_autograd_enabled()):
                with torch.no_grad():
                    gradients = backward_values(ctx.layout, snapshots, grad_outputs, ctx.device)
                guarded = []
                for g, use in zip(gradients, needed, strict=True):
                    if not use or g is None:
                        guarded.append(None)
                    elif g.is_floating_point() or g.is_complex():
                        guarded.append(_FirstOrderOnlyGuard.apply(g.detach().requires_grad_(True)))
                    else:
                        guarded.append(g)
                return (None, None, *guarded)
            leaves = tuple(
                value.detach().requires_grad_(bool(use and value.is_floating_point()))
                for value, use in zip(snapshots, needed, strict=True)
            )
            values = forward_values(ctx.layout, leaves, ctx.device)
            selected = [
                (values[i], grad)
                for i, grad in zip(ctx.layout.output_indices, grad_outputs, strict=True)
                if grad is not None and values[i].requires_grad
            ]
            differentiable = tuple(leaf for leaf in leaves if leaf.requires_grad)
            if not selected or not differentiable:
                return (None, None, *((None,) * len(leaves)))
            computed = iter(
                torch.autograd.grad(
                    tuple(v for v, _ in selected),
                    differentiable,
                    tuple(g for _, g in selected),
                    create_graph=True,
                    allow_unused=True,
                )
            )
            return (
                None,
                None,
                *(next(computed) if leaf.requires_grad else None for leaf in leaves),
            )
        gradients = backward_values(ctx.layout, snapshots, grad_outputs, ctx.device)
        return (None, None, *(g if use else None for g, use in zip(gradients, needed, strict=True)))
