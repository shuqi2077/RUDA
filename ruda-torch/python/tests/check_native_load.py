import ctypes
import importlib.util
from pathlib import Path
import sys

import torch

root = Path(__file__).resolve().parents[1]
extension = next(p for p in root.glob('build/lib*/ruda_torch/_C*') if p.suffix in ('.so', '.pyd'))
package = extension.parent
spec = importlib.util.spec_from_file_location('_C', extension)
cpp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cpp)
assert cpp.abi_version == 10 and cpp.factory_api_version == 1
for name in ('index.Tensor', 'index.Tensor_out', 'set_.source_Storage', 'set_.source_Storage_storage_offset', 'resize_',
             'normal_', 'arange.start_out'):
    assert torch._C._dispatch_has_kernel_for_dispatch_key('aten::'+name, 'PrivateUse1'), name

library = package / ('ruda_torch_native.dll' if sys.platform == 'win32' else 'libruda_torch_native.so')
native = ctypes.CDLL(str(library))
assert cpp.indexing_api_version == 1
for name, version in (('abi', 10), ('factory_api', 1), ('indexing_api', 1), ('backend_api', 1)):
    function = getattr(native, 'ruda_torch_'+name+'_version')
    function.restype = ctypes.c_uint32
    assert function() == version
for name in ('arange', 'normal', 'advanced_index', 'shutdown', 'backend_name', 'dlpack_device_type', 'import_external'):
    assert getattr(native, 'ruda_torch_'+name)
native.ruda_torch_backend_name.restype = ctypes.c_char_p
native.ruda_torch_dlpack_device_type.restype = ctypes.c_int32
assert native.ruda_torch_backend_name().decode('utf-8') in ('cuda', 'rocm', 'metal', 'wgpu', 'cpu', 'ascend')
assert native.ruda_torch_dlpack_device_type() in (1, 2, 7, 8, 10, 12, 15)
assert cpp.backend_plugin_api_version == 1
for fn_name in ('initialize_backend_plugin', 'export_dlpack', 'import_dlpack', 'import_external_pointer'):
    assert hasattr(cpp, fn_name), fn_name

generator = cpp.default_generator().manual_seed(1729)
state = generator.get_state()
generator.manual_seed(42)
generator.set_state(state)
assert generator.initial_seed() == 1729
assert torch.equal(generator.clone_state().get_state(), state)
for name in ('_fused_training_ops', 'rotary', 'fused_cross_entropy', 'lora_epilogue', '_dense_ops'):
    spec = importlib.util.spec_from_file_location('_schema_check_' + name, root / 'ruda_torch' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
cpp.initialize_fused_autograd_dispatch()
for name in ('training_rms', 'training_layer', 'training_silu', 'rotary_qk', 'cross_entropy', 'dense_attention'):
    for direction in ('forward', 'backward'):
        assert torch._C._dispatch_has_kernel_for_dispatch_key('ruda::' + name + '_' + direction, 'PrivateUse1')
        assert torch._C._dispatch_has_kernel_for_dispatch_key('ruda::' + name + '_' + direction, 'AutogradPrivateUse1')
print('C++ registrations, native factory exports and generator state passed; no GPU execution')
