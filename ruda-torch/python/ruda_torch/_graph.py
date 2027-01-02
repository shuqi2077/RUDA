"""Native fixed-address subgraphs with opt-in training and portable multi-backend replay."""
from collections.abc import Mapping
import math
import os
from threading import RLock
import torch
import sys
from . import _C
from .device_api import is_valid_ruda_tensor_device, normalize_device_index, query_device_count
from ._graph_spec import DTYPE_BYTES, GraphOp, TensorSpec, MATH_BINARY_CODES, MATH_SCALAR_CODES, INDEX_CODES, TRANSFORM_CODES, PREDICATE_CODES, FACTORY_CODES, MASK_CODES, FP8_DTYPES
from ._graph_opt import prepare_plan


class _PortableNativeGraph:
    """Device-resident preallocated StaticGraph executor for minimal/non-CUDA plugins."""

    def __init__(self, tensors, layout, device, tracked: bool):
        self._tensors = tensors
        self._layout = layout
        self._device = device
        self._tracked = bool(tracked)
        self._closed = False
        self.edge_count = max(len(layout.scalars) - 1, 0)
        self.stream_id = 0

    def run(self, _eager: bool = False) -> None:
        if self._closed:
            raise RuntimeError("StaticGraph is closed")
        from ._graph_autograd import forward_values
        inputs = self._tensors[: self._layout.inputs]
        values = forward_values(self._layout, inputs, device=self._device)
        for idx in self._layout.output_indices:
            self._tensors[idx].copy_(values[idx])

    def synchronize(self) -> None:
        if self._closed:
            raise RuntimeError("StaticGraph is closed")
        pkg = sys.modules.get(__package__)
        sync_fn = getattr(pkg, "synchronize", None)
        if callable(sync_fn):
            sync_fn(self._device)
        else:
            _C.synchronize()

    def query(self) -> bool:
        self.synchronize()
        return True

    def query_completion(self) -> bool:
        if not self._tracked:
            raise RuntimeError("query_completion requires track_completion=True")
        self.synchronize()
        return True

    def wait_completion(self) -> None:
        if not self._tracked:
            raise RuntimeError("wait_completion requires track_completion=True")
        self.synchronize()

    def close(self) -> None:
        if not self._closed:
            self.synchronize()
            self._tensors = ()
            self._closed = True


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    running = 1
    for idx in range(len(shape) - 1, -1, -1):
        strides[idx] = running
        running *= max(int(shape[idx]), 1)
    return tuple(strides)


class GraphWorkspacePool:
    """Reusable per-device workspace slab pool shared across non-concurrent StaticGraph buckets.

    Each distinct storage root slot inside a single ``StaticGraph`` acquires its own
    dedicated ``StorageImpl`` slab (preserving ``StaticGraph``'s strict no-alias-within-graph
    safety contract), while different batch-size bucket ``StaticGraph``s reuse the exact
    same physical GPU slabs so total workspace VRAM equals ``1x`` max-bucket workspace.
    """

    def __init__(self, device):
        count = query_device_count(_C)
        dev_idx = normalize_device_index(device, allow_none=False, count=count, c_ext=_C)
        self.device = torch.device('ruda', dev_idx)
        self._slabs: list[torch.Tensor] = []
        self._lock = RLock()
        self._closed = False

    def acquire_slot(self, slot_index: int, shape: tuple[int, ...], dtype_name: str) -> torch.Tensor:
        with self._lock:
            if self._closed:
                raise RuntimeError('GraphWorkspacePool is closed')
            elem_bytes = DTYPE_BYTES[dtype_name]
            numel = math.prod(shape)
            nbytes = numel * elem_bytes
            alloc_bytes = max(((nbytes + 255) // 256) * 256, 256)
            while len(self._slabs) <= slot_index:
                self._slabs.append(torch.empty((0,), dtype=torch.uint8, device=self.device))
            slab = self._slabs[slot_index]
            if slab.numel() < alloc_bytes:
                slab = torch.empty((alloc_bytes,), dtype=torch.uint8, device=self.device)
                self._slabs[slot_index] = slab
            torch_dtype = getattr(torch, dtype_name)
            if nbytes == 0:
                return slab.as_strided((0,), (1,), 0).view(torch_dtype).as_strided(
                    shape, _contiguous_strides(shape), 0
                )
            raw = slab.as_strided((nbytes,), (1,), 0)
            typed = raw.view(torch_dtype)
            return typed.as_strided(shape, _contiguous_strides(shape), 0)

    @property
    def num_slabs(self) -> int:
        with self._lock:
            return len(self._slabs)

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return sum(int(s.numel()) for s in self._slabs)

    def close(self) -> None:
        with self._lock:
            self._slabs.clear()
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

class StaticGraph:
    """Prepare once, update input CONTENTS, replay into reused native outputs.

    Only contiguous ruda:0 FP32/FP16/BF16 tensors and explicit graph API 3
    pointwise, matrix, keepdim-reduction, softmax/backward, last-axis RMSNorm
    and storage-rounded SiLU-mul nodes are accepted. See _graph_spec.CODES
    and plan_layout for exact node/metadata contracts. No broadcasting,
    pointer rebinding or hidden CPU path. All scalars are
    fixed at build. optimize=True prunes unused nodes and fuses single-use SiLU
    on the left of mul. reuse_workspace=True reuses equal-specification scratch
    allocations after their final consumer. Requested outputs remain distinct.
    Both options are opt-in; this is not automatic model capture or a global pool.

    Replays must use the creation stream. Synchronization follows RUDA_TORCH_ASYNC
    (default unchanged). External concurrent writes must be ordered explicitly.
    training=True enables a custom autograd bridge for all accepted GraphOps:
    forward uses the native graph, backward recomputes with same-device PyTorch
    operations. Backward/optimizer steps are NOT native graph capture. Only
    first-order gradients are supported. Training returns independent results
    and snapshots inputs for each forward, using additional memory. Do not
    modify parameters or inputs until their backward pass has completed.

    In inference mode results alias buffers overwritten on the next run. Clone
    a result before reuse when persistence is required. close() waits for the
    owning queue; retained output tensors remain valid after close.
    """
    @classmethod
    def from_model(cls, model, **options):
        """Return a callable CompiledModel/CompiledFunction, not a fixed-input graph.

        PyTorch captures model forward/backward; eligible subgraphs use this
        class internally. Other operations stay on their original device.
        Call the result with new inputs normally, rather than using replay().
        """
        from .compiler import compile
        return compile(model, **options)

    def __init__(self, inputs, nodes, *, outputs=None, infer_dependencies=False,
                 track_completion=False, optimize=False, reuse_workspace=False, training=False,
                 higher_order=False, portable: bool | str = False,
                 device=None, workspace_pool: GraphWorkspacePool | None = None):
        from . import _graph_available
        env_portable = os.environ.get("RUDA_TORCH_PORTABLE_GRAPH", "").strip().lower() in ("1", "true", "yes", "on")
        if portable == "auto":
            use_portable = not _graph_available
        elif type(portable) is bool:
            use_portable = portable or (not _graph_available and env_portable)
        else:
            raise TypeError("portable must be bool or 'auto'")
        if not _graph_available and not use_portable:
            raise RuntimeError('native static graph API unavailable; rebuild Rust and C++ extensions')
        if not isinstance(inputs,Mapping): raise TypeError('inputs must be a name-to-tensor mapping')
        if type(training) is not bool or type(higher_order) is not bool: raise TypeError('training and higher_order must be bool')
        count=query_device_count(_C)
        metadata={}
        for name,t in inputs.items():
            if not isinstance(t,torch.Tensor): raise TypeError('inputs must contain torch.Tensor values')
            if not is_valid_ruda_tensor_device(t.device,_C):
                raise ValueError('StaticGraph accepts native ruda:0 tensors, not CPU/CUDA tensors')
            if t.requires_grad and not training:
                raise ValueError('StaticGraph is inference-only unless training=True; requires_grad inputs need StaticGraph(training=True)')
            if t.layout!=torch.strided or not t.is_contiguous():
                raise ValueError('StaticGraph requires contiguous dense tensors')
            metadata[name]=TensorSpec(tuple(t.shape),str(t.dtype).removeprefix('torch.'))
        if device is None:
            if not inputs:raise ValueError('a graph without inputs requires an explicit ruda:0 device')
            device=next(iter(inputs.values())).device
        device=torch.device(device)
        if not is_valid_ruda_tensor_device(device,_C):raise ValueError('StaticGraph requires ruda:0')
        dev_idx=normalize_device_index(device,count=count,c_ext=_C)
        device=torch.device('ruda',dev_idx)
        for t in inputs.values():
            if normalize_device_index(t.device,count=count,c_ext=_C)!=dev_idx:
                raise ValueError('StaticGraph inputs must all reside on the same RUDA device')
        if type(infer_dependencies) is not bool or type(track_completion) is not bool:
            raise TypeError('graph options must be booleans')
        layout_api=1 if use_portable else int(getattr(sys.modules[__package__],'_graph_layout_available',False))
        empty_api=1 if use_portable else int(getattr(sys.modules[__package__],'_graph_empty_available',False))
        root_api=1 if use_portable else int(getattr(sys.modules[__package__],'_graph_root_available',False))
        scale_api=1 if use_portable else int(getattr(sys.modules[__package__],'_graph_scale_available',False))
        native=getattr(sys.modules[__package__],'_native',None)
        matmul_version=getattr(native,'ruda_torch_graph_matmul_layout_api_version',None)
        matmul_layout_api=0 if use_portable else min(getattr(_C,'graph_matmul_layout_api_version',0),
                              matmul_version() if matmul_version is not None else 0,6)
        plan=prepare_plan(metadata,nodes,outputs,optimize=optimize,reuse_workspace=reuse_workspace,
                          layout_api=layout_api,empty_api=empty_api,root_api=root_api,scale_api=scale_api,
                          matmul_layout_api=matmul_layout_api if not training else 0,
                          rotary_api=int(not use_portable and not training and getattr(sys.modules[__package__],'_graph_rotary_available',False)),
                          product_reduce_api=int(not use_portable and not training and getattr(sys.modules[__package__],'_graph_product_reduce_available',False)),
                          abs_extremum_api=int(not use_portable and not training and getattr(sys.modules[__package__],'_graph_abs_extremum_available',False)),
                          group_mask_api=int(not use_portable and not training and getattr(sys.modules[__package__],'_graph_group_mask_available',False)))
        layout=plan.layout
        if not use_portable:
            if 225 in layout.words[::3]:
                if not getattr(sys.modules[__package__],'_graph_paged_rotary_available',False):
                    raise RuntimeError('native graph paged KV rotary API 2 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('paged KV rotary graph nodes are inference-only')
            if any(code in (223,224) for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_paged_kv_available',False):
                    raise RuntimeError('native graph paged KV API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('paged KV decode graph nodes are inference-only')
            if any(code in (221,222) for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_tp_twoshot_available',False):
                    raise RuntimeError('native graph TP two-shot all-reduce API 2 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('TP all-reduce graph nodes are inference-only')
            if any(code in (219,220) for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_tp_available',False):
                    raise RuntimeError('native graph TP all-reduce API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('TP all-reduce graph nodes are inference-only')
            if any(212<=code<=216 for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_transform_available',False):
                    raise RuntimeError('native graph transform API 1 required; rebuild Rust and C++ extensions')
            if 210 in layout.words[::3]:
                if not getattr(sys.modules[__package__],'_graph_group_mask_available',False):
                    raise RuntimeError('native graph group mask API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('group mask graph nodes require AOT autograd or inference mode')
            if any(code in (208,209) for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_abs_extremum_available',False):
                    raise RuntimeError('native graph absolute extremum API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('absolute extremum graph nodes require AOT autograd or inference mode')
            if any(203<=code<=206 for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_product_reduce_available',False):
                    raise RuntimeError('native graph product reduction API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('product reduction graph nodes require AOT autograd or inference mode')
            if any(code in (201,202) for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_rotary_available',False):
                    raise RuntimeError('native graph rotary API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('rotary graph nodes require AOT autograd or inference mode')
            if any(code in (194,195) for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_segment_available',False):
                    raise RuntimeError('native graph segment scan API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('segment scan graph nodes require AOT autograd or inference mode')
            if 193 in layout.words[::3]:
                if not getattr(sys.modules[__package__],'_graph_pack_available',False):
                    raise RuntimeError('native graph byte packing API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('byte packing graph nodes require AOT autograd or inference mode')
            if any(189<=code<=192 for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_extremum_available',False):
                    raise RuntimeError('native graph extremum API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('extremum graph nodes require AOT autograd or inference mode')
            if any(spec.dtype in FP8_DTYPES for spec in layout.specs):
                if not getattr(sys.modules[__package__],'_graph_fp8_available',False):
                    raise RuntimeError('native graph FP8 API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('FP8 graph nodes require AOT autograd or inference mode')
            if any(174<=code<=188 for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_activation_available',False):
                    raise RuntimeError('native graph activation API 1 required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('activation graph nodes require AOT autograd or inference mode')
            if any(code in (173,207,211,217,218) or 196<=code<=200 for code in layout.words[::3]):
                required=6 if 218 in layout.words[::3] else 5 if 217 in layout.words[::3] else 4 if 211 in layout.words[::3] else 3 if 207 in layout.words[::3] else 2 if any(196<=code<=200 for code in layout.words[::3]) else 1
                if matmul_layout_api<required:
                    raise RuntimeError(f'native graph matmul layout API {required} required; rebuild Rust and C++ extensions')
                if training:
                    raise ValueError('transposed matrix graph nodes require AOT autograd or inference mode')
            if any(code in (*FACTORY_CODES.values(),*MASK_CODES.values()) for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_factory_available',False):
                    raise RuntimeError('native graph factory API 1 required; rebuild Rust and C++ extensions')
            if (any(code in (*INDEX_CODES.values(),*TRANSFORM_CODES.values(),*PREDICATE_CODES.values()) for code in layout.words[::3])
                    or any(spec.dtype not in ('float32','float16','bfloat16') for spec in layout.specs)):
                if not getattr(sys.modules[__package__],'_graph_index_available',False):
                    raise RuntimeError('native graph index API 1 required; rebuild Rust and C++ extensions')
            if any(code>=112 for code in layout.words[::3]) or any(not spec.shape for spec in layout.specs):
                from . import _graph_layout_available
                if not _graph_layout_available:
                    raise RuntimeError('native graph layout API 1 required; rebuild Rust and C++ extensions')
            math_codes = {*MATH_BINARY_CODES.values(), *MATH_SCALAR_CODES.values()}
            if any(code in math_codes for code in layout.words[::3]):
                if not getattr(sys.modules[__package__],'_graph_math_available',False):
                    raise RuntimeError('native graph math API 1 required; rebuild Rust and C++ extensions')
        self._inputs=tuple(inputs.values())
        self._input_bindings=tuple(self._binding(t) for t in self._inputs)
        self._training=training
        self._higher_order=higher_order
        self._portable=use_portable
        self._replay_lock=RLock()
        # Native handles are fixed-address detached views, not new allocations.
        if workspace_pool is not None:
            if not isinstance(workspace_pool, GraphWorkspacePool):
                raise TypeError('workspace_pool must be a GraphWorkspacePool')
            if training:
                raise ValueError('workspace_pool is supported for inference StaticGraph only')
            if workspace_pool.device != device:
                raise ValueError('workspace_pool device does not match StaticGraph device')
        tensors=[t.detach() for t in self._inputs] if training else list(self._inputs)
        self._device=device
        self._workspace_pool=workspace_pool
        pool_slot=0
        for i in range(layout.inputs,len(layout.specs)):
            spec=layout.specs[i]
            root=plan.storage_roots[i]
            if root==i:
                if workspace_pool is not None:
                    tensors.append(workspace_pool.acquire_slot(pool_slot, spec.shape, spec.dtype))
                    pool_slot+=1
                else:
                    tensors.append(torch.empty(spec.shape,dtype=getattr(torch,spec.dtype),device=device))
            else:
                tensors.append(tensors[root])
        self._plan=plan
        self._optimize=optimize
        self._reuse_workspace=reuse_workspace
        self._layout=layout
        self._tensors=tuple(tensors)
        if use_portable:
            self._native=_PortableNativeGraph(self._tensors,layout,device,track_completion)
        else:
            self._native=_C.NativeStaticGraph(self._tensors,layout.inputs,layout.words,layout.scalars,
                                              track_completion,infer_dependencies)
        self._closed=False
        self._outputs={layout.names[i]:self._tensors[i] for i in layout.output_indices}
        self._track_completion=track_completion

    def _check(self):
        if self._closed: raise RuntimeError('StaticGraph is closed')

    @staticmethod
    def _binding(t):
        return (t.data_ptr(), tuple(t.shape), tuple(t.stride()), t.dtype, t.device)

    def _check_bindings(self):
        if tuple(self._binding(t) for t in self._inputs) != self._input_bindings:
            raise RuntimeError('StaticGraph input binding changed (storage/shape/stride); rebuild the graph')

    def _run(self, eager):
        with self._replay_lock:
            self._check()
            self._check_bindings()
            if self._training:
                from ._graph_autograd import StaticGraphFunction
                result=StaticGraphFunction.apply(self,eager,*self._inputs)
                return dict(zip((self._layout.names[i] for i in self._layout.output_indices),
                                result, strict=True))
            self._native.run(eager)
            return dict(self._outputs)

    def replay(self):
        """Submit native forward; training results own storage and an autograd edge."""
        return self._run(False)

    def run_eager(self):
        """Preallocated control: same kernels/scalars, one final sync policy.

        For comparison, not a compatibility fallback. This enqueues every kernel
        normally instead of launching the graph; numerical expressions are equal.
        """
        return self._run(True)

    def synchronize(self): self._check(); self._native.synchronize()
    def query(self): self._check(); return self._native.query()
    def query_completion(self): self._check(); return self._native.query_completion()
    def wait_completion(self): self._check(); self._native.wait_completion()

    @property
    def info(self):
        return {'training':self._training,
                'backward_execution':'same-device-eager' if self._training else None,
                'nodes':len(self._layout.scalars),'edges':self._native.edge_count,
                'stream_id':self._native.stream_id,'workspace_bytes':self._plan.workspace_bytes,
                'logical_workspace_bytes':self._layout.workspace_bytes,
                'unoptimized_workspace_bytes':self._plan.original_workspace_bytes,
                'workspace_allocations':self._plan.workspace_allocations,
                'unoptimized_nodes':self._plan.original_nodes,
                'eliminated_outputs':self._plan.eliminated_outputs,
                'fused_activations':self._plan.fused_activations,
                'optimize':self._optimize,'reuse_workspace':self._reuse_workspace,
                'outputs':tuple(self._layout.names[i] for i in self._layout.output_indices),'tracked_completion':self._track_completion,
                'portable':self._portable,'higher_order':self._higher_order,
                'device':str(self._device),'base_abi':10,'graph_api':3,'closed':self._closed}

    def close(self):
        with self._replay_lock:
            if not self._closed:
                self._native.close(); self._closed=True
                self._tensors=(); self._outputs={}; self._inputs=()

    def __enter__(self): self._check(); return self
    def __exit__(self,*_): self.close()


class PortableStaticGraph(StaticGraph):
    """Multi-backend preallocated StaticGraph that falls back cleanly when NativeStaticGraph is absent."""

    def __init__(self, inputs, nodes, **kwargs):
        kwargs.setdefault("portable", "auto")
        super().__init__(inputs, nodes, **kwargs)
