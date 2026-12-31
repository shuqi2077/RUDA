"""One-line import shim redirecting ``torch.cuda`` calls onto ``ruda:0``.

Usage::

    import torch
    import ruda_torch.contrib.transfer_to_ruda  # or: from ruda_torch.contrib import transfer_to_ruda

Importing this module activates :func:`ruda_torch.transfer_to_ruda` with default
options. Call :func:`ruda_torch.restore_cuda` to revert the global redirection.
"""

from .. import cuda_compat as _cuda_compat

if not _cuda_compat.is_cuda_compat_enabled():
    _cuda_compat.transfer_to_ruda()

from ..cuda_compat import (  # noqa: E402,F401
    cuda_compat,
    is_cuda_compat_enabled,
    remap_cuda_device,
    restore_cuda,
    suspend_cuda_compat,
    transfer_to_ruda,
)
