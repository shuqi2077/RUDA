"""Multi-backend cdylib plugin discovery and loader for ``ruda_torch``.

Supports built-in compiled backends (``cuda``, ``rocm``, ``metal``, ``wgpu``, ``cpu``)
as well as out-of-tree hardware plugins (such as ``rust-ascend`` or custom accelerator
cdylibs) registered via:

1. ``RUDA_TORCH_LIBRARY=/path/to/plugin.{so,dll,dylib}``
2. ``RUDA_TORCH_BACKEND=<name>`` + ``RUDA_TORCH_PLUGIN_DIRS=/dir1:/dir2``
3. Packaged ``ruda_torch/plugins/`` or sidecar ``libruda_torch_native_<name>.so``
4. Python packaging entry points under group ``ruda_torch.backends``
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import importlib.metadata
import os
from pathlib import Path
import sys
from typing import Callable


DLPACK_DEVICE_NAMES: dict[int, str] = {
    1: "cpu",
    2: "cuda",
    7: "vulkan",
    8: "metal",
    10: "rocm",
    12: "ext_dev",
    15: "webgpu",
}


def shared_lib_name(stem: str) -> str:
    if sys.platform == "win32":
        return f"{stem}.dll"
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    return f"lib{stem}.so"


@dataclass(frozen=True)
class BackendPluginInfo:
    name: str
    library_path: Path
    dlpack_device_type: int
    abi_version: int
    supports_external_import: bool


_REGISTERED_PLUGINS: dict[str, Path] = {}
_ENTRY_POINTS_LOADED = False


def register_backend_plugin(name: str, library_path: str | os.PathLike[str]) -> Path:
    """Register an external ``ruda_torch`` backend plugin shared library by name."""
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("backend plugin name must be non-empty")
    resolved = Path(library_path).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"RUDA backend plugin library not found: {resolved}")
    _REGISTERED_PLUGINS[normalized] = resolved
    return resolved


def _discover_entry_point_plugins() -> None:
    global _ENTRY_POINTS_LOADED
    if _ENTRY_POINTS_LOADED:
        return
    _ENTRY_POINTS_LOADED = True
    try:
        eps = importlib.metadata.entry_points(group="ruda_torch.backends")
    except Exception:
        return
    for ep in eps:
        name = ep.name.strip().lower()
        if name in _REGISTERED_PLUGINS:
            continue
        try:
            provider: Callable[[], str | os.PathLike[str]] | str | os.PathLike[str] = ep.load()
            candidate = provider() if callable(provider) else provider
            path = Path(candidate).expanduser().resolve()
            if path.is_file():
                _REGISTERED_PLUGINS[name] = path
        except Exception:
            continue


def _candidate_search_dirs(package_dir: Path, workspace_root: Path) -> list[Path]:
    dirs: list[Path] = []
    env_dirs = os.environ.get("RUDA_TORCH_PLUGIN_DIRS", "").strip()
    if env_dirs:
        for item in env_dirs.split(os.pathsep):
            if item.strip():
                dirs.append(Path(item.strip()).expanduser())
    dirs.append(package_dir / "plugins")
    dirs.append(package_dir)
    for profile in ("release", "debug"):
        dirs.append(workspace_root / "target" / profile)
    return dirs


def _candidate_filenames_for_backend(backend: str) -> list[str]:
    alias_stems = {
        "cuda": ["ruda_torch_native_cuda", "ruda_torch_native"],
        "rocm": ["ruda_torch_native_rocm", "ruda_torch_native_hip", "ruda_torch_native"],
        "hip": ["ruda_torch_native_rocm", "ruda_torch_native_hip", "ruda_torch_native"],
        "metal": ["ruda_torch_native_metal", "ruda_torch_native"],
        "wgpu": ["ruda_torch_native_wgpu", "ruda_torch_native"],
        "cpu": ["ruda_torch_native_cpu", "ruda_torch_native"],
        "ascend": ["rust_ascend_torch", "ruda_torch_native_ascend", "ruda_torch_ascend"],
        "cann": ["rust_ascend_torch", "ruda_torch_native_ascend", "ruda_torch_ascend"],
    }
    stems = alias_stems.get(
        backend,
        [
            f"{backend}_torch_plugin",
            f"ruda_torch_native_{backend}",
            f"ruda_torch_{backend}",
            f"{backend}_torch",
        ],
    )
    out: list[str] = []
    for stem in stems:
        out.append(shared_lib_name(stem))
        if sys.platform == "darwin":
            out.append(f"lib{stem}.so")
    return out


def discover_backend_libraries(package_dir: Path, workspace_root: Path) -> dict[str, Path]:
    """Return a map of discovered backend names to shared library paths."""
    _discover_entry_point_plugins()
    found: dict[str, Path] = dict(_REGISTERED_PLUGINS)
    search_dirs = _candidate_search_dirs(package_dir, workspace_root)

    # Check explicit per-backend environment variables RUDA_TORCH_<NAME>_LIBRARY
    for key, val in os.environ.items():
        if key.startswith("RUDA_TORCH_") and key.endswith("_LIBRARY") and key != "RUDA_TORCH_LIBRARY":
            bname = key[len("RUDA_TORCH_") : -len("_LIBRARY")].strip().lower()
            if bname and val.strip():
                p = Path(val.strip()).expanduser()
                if p.is_file():
                    found[bname] = p.resolve()

    known_backends = ("cuda", "rocm", "metal", "wgpu", "cpu", "ascend")
    for bname in known_backends:
        if bname in found:
            continue
        for directory in search_dirs:
            if not directory.is_dir():
                continue
            for fname in _candidate_filenames_for_backend(bname):
                # Do not blindly alias generic ruda_torch_native.{so,dll} to every backend;
                # inspect its actual compiled backend name only as fallback.
                if fname == shared_lib_name("ruda_torch_native") and bname != "default":
                    continue
                candidate = directory / fname
                if candidate.is_file():
                    found[bname] = candidate.resolve()
                    break
            if bname in found:
                break

    # Also scan plugins/ directory for any custom *_torch_plugin or libruda_torch_native_*
    plugins_dir = package_dir / "plugins"
    if plugins_dir.is_dir():
        for item in sorted(plugins_dir.iterdir()):
            if not item.is_file():
                continue
            name = item.name
            if name.endswith((".so", ".dll", ".dylib")):
                stem = item.stem
                if stem.startswith("lib"):
                    stem = stem[3:]
                for prefix in ("ruda_torch_native_", "ruda_torch_"):
                    if stem.startswith(prefix):
                        tag = stem[len(prefix) :].lower()
                        if tag and tag not in found:
                            found[tag] = item.resolve()
                if stem.endswith("_torch_plugin"):
                    tag = stem[: -len("_torch_plugin")].lower()
                    if tag and tag not in found:
                        found[tag] = item.resolve()
    return found


def resolve_native_library(package_dir: Path, workspace_root: Path) -> Path:
    """Select the native backend shared library according to environment & installed plugins."""
    explicit = os.environ.get("RUDA_TORCH_LIBRARY", "").strip()
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"RUDA_TORCH_LIBRARY points to missing file: {path}")
        return path.resolve()

    requested = os.environ.get("RUDA_TORCH_BACKEND", "auto").strip().lower() or "auto"
    if requested == "hip":
        requested = "rocm"
    elif requested == "cann":
        requested = "ascend"

    discovered = discover_backend_libraries(package_dir, workspace_root)
    default_filename = shared_lib_name("ruda_torch_native")
    if sys.platform == "darwin" and not (package_dir / default_filename).is_file():
        so_fallback = "libruda_torch_native.so"
        if (package_dir / so_fallback).is_file():
            default_filename = so_fallback

    packaged_default = package_dir / default_filename
    target_release = workspace_root / "target" / "release" / default_filename
    target_debug = workspace_root / "target" / "debug" / default_filename
    default_candidates = [p for p in (packaged_default, target_release, target_debug) if p.is_file()]

    if requested == "auto":
        if default_candidates:
            return default_candidates[0].resolve()
        for priority in ("cuda", "rocm", "metal", "ascend", "wgpu", "cpu"):
            if priority in discovered:
                return discovered[priority]
        if discovered:
            return next(iter(discovered.values()))
        return packaged_default

    if requested in discovered:
        return discovered[requested]

    # Check custom plugin search dirs for arbitrary plugin name
    for directory in _candidate_search_dirs(package_dir, workspace_root):
        if not directory.is_dir():
            continue
        for fname in _candidate_filenames_for_backend(requested):
            if fname == shared_lib_name("ruda_torch_native"):
                continue
            cand = directory / fname
            if cand.is_file():
                return cand.resolve()

    # Lastly, check if the default compiled library already matches `requested`
    if default_candidates:
        return default_candidates[0].resolve()

    raise RuntimeError(
        f"Requested RUDA_TORCH_BACKEND={requested!r}, but no matching backend plugin library was found. "
        f"Discovered plugins: {sorted(discovered.keys())}. Set RUDA_TORCH_LIBRARY=/path/to/plugin "
        f"or RUDA_TORCH_PLUGIN_DIRS=/path/to/dir."
    )


def load_native_cdll(library_path: Path) -> ctypes.CDLL:
    """Load a RUDA backend ``cdylib``, preloading ROCm runtime libs or falling back to ``RTLD_LAZY`` when absent."""
    req = os.environ.get("RUDA_TORCH_BACKEND", "").strip().lower()
    is_rocm_candidate = req in ("rocm", "hip") or any(
        tag in library_path.name.lower() for tag in ("_rocm", "_hip")
    )
    if is_rocm_candidate and sys.platform != "win32":
        rocm_roots = [
            os.environ.get("ROCM_PATH", "").strip(),
            os.environ.get("HIP_PATH", "").strip(),
            "/opt/rocm",
        ]
        hip_loaded = False
        for soname in ("libamdhip64.so", "libamdhip64.so.6", "libamdhip64.so.7"):
            candidates = [soname] + [
                str(Path(root) / "lib" / soname) for root in rocm_roots if root
            ]
            for cand in candidates:
                try:
                    ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                    hip_loaded = True
                    break
                except OSError:
                    continue
            if hip_loaded:
                break
        if hip_loaded:
            for rtc in ("libhiprtc.so", "libhiprtc.so.6", "libhiprtc.so.7"):
                for cand in [rtc] + [str(Path(root) / "lib" / rtc) for root in rocm_roots if root]:
                    try:
                        ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                        break
                    except OSError:
                        continue
            os.environ["RUDA_TORCH_ROCM_RUNTIME_LOADED"] = "1"
        else:
            os.environ.pop("RUDA_TORCH_ROCM_RUNTIME_LOADED", None)

    try:
        return ctypes.CDLL(str(library_path))
    except OSError as exc:
        lazy_flag = getattr(os, "RTLD_LAZY", None)
        if lazy_flag is not None and "hip" in str(exc).lower():
            return ctypes.CDLL(str(library_path), mode=lazy_flag)
        raise


def inspect_loaded_backend(native_lib: ctypes.CDLL, library_path: Path) -> BackendPluginInfo:
    """Query ABI and backend metadata from a loaded native ``cdylib``."""
    native_lib.ruda_torch_abi_version.restype = ctypes.c_uint32
    abi = int(native_lib.ruda_torch_abi_version())

    name = "cuda"
    dlpack_type = 2
    supports_import = False

    if hasattr(native_lib, "ruda_torch_backend_api_version"):
        native_lib.ruda_torch_backend_api_version.restype = ctypes.c_uint32
        if int(native_lib.ruda_torch_backend_api_version()) >= 1:
            if hasattr(native_lib, "ruda_torch_backend_name"):
                native_lib.ruda_torch_backend_name.restype = ctypes.c_char_p
                raw = native_lib.ruda_torch_backend_name()
                if raw:
                    name = raw.decode("utf-8", errors="replace").strip().lower()
            if hasattr(native_lib, "ruda_torch_dlpack_device_type"):
                native_lib.ruda_torch_dlpack_device_type.restype = ctypes.c_int32
                dlpack_type = int(native_lib.ruda_torch_dlpack_device_type())
            supports_import = hasattr(native_lib, "ruda_torch_import_external")

    requested = os.environ.get("RUDA_TORCH_BACKEND", "auto").strip().lower() or "auto"
    norm_req = {"hip": "rocm", "cann": "ascend"}.get(requested, requested)
    if norm_req not in ("auto", "") and norm_req != name and not os.environ.get("RUDA_TORCH_LIBRARY"):
        raise RuntimeError(
            f"RUDA_TORCH_BACKEND={requested!r} was requested, but loaded library {library_path} "
            f"is compiled for backend {name!r}. Provide the {requested!r} plugin cdylib via "
            f"RUDA_TORCH_PLUGIN_DIRS or RUDA_TORCH_LIBRARY."
        )

    return BackendPluginInfo(
        name=name,
        library_path=library_path,
        dlpack_device_type=dlpack_type,
        abi_version=abi,
        supports_external_import=supports_import,
    )


def plugin_header_path() -> Path:
    """Return the path to ``ruda_torch_plugin.h`` for building external C/C++/Rust plugins."""
    pkg_header = Path(__file__).resolve().parent / "include" / "ruda_torch_plugin.h"
    if pkg_header.is_file():
        return pkg_header
    repo_header = Path(__file__).resolve().parents[2] / "include" / "ruda_torch_plugin.h"
    return repo_header
