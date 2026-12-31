use ruda_core::backtrace::BackTrace;
use ruda_compiler::cpp::formatter::format_cpp;
use ruda_compiler::cpp::{cuda::arch::CudaArchitecture, shared::CompilationOptions};
use ruda::runtime::{
    compiler::CompilationError,
    validation::{validate_ruda_dim, validate_units},
};

use super::storage::gpu::GpuResource;
use crate::{CudaCompiler, execution::stream::Stream};
use crate::{
    CudaComputeKernel,
    install::{cccl_include_path, include_path},
};
use ruda_kernel::dsl::{
    compilation_cache::CompilationCache,
    hash::StableHash,
    server::ResourceLimitError,
    {ir::DeviceProperties, prelude::*},
};
use super::profile::EventProfiler;
use ruda::runtime::{compiler::RudaTask, logging::ServerLogger};
use cudarc::driver::DriverError;
use cudarc::driver::sys::CUfunc_st;
use cudarc::driver::sys::{CUctx_st, CUfunction_attribute, CUtensorMap};
use std::collections::HashMap;
use std::ffi::CString;
use std::ffi::c_char;
use std::sync::Arc;
use std::{ffi::CStr, os::raw::c_void};

use ruda_core::cache::CacheOption;
use ruda::runtime::compiler::{CompilationArtifacts, CompilationRecording};

#[derive(Debug)]
pub(crate) struct CudaContext {
    backend: crate::compiler_backend::CompilerBackend,
    launch_arguments: launch::LaunchArguments,
    pub context: *mut CUctx_st,
    pub module_names: HashMap<KernelId, CompiledKernel>,
    ptx_cache: Option<CompilationCache<StableHash, PtxCacheEntry>>,
    artifacts: CompilationArtifacts<PtxCacheEntry>,
    cache_generation: Option<u32>,
    retired_modules: Vec<CompiledKernel>,
    pub timestamps: EventProfiler,
    pub arch: CudaArchitecture,
    pub compilation_options: CompilationOptions,
    pub properties: DeviceProperties,
}

#[derive(Debug)]
pub struct CompiledKernel {
    pub(crate) io: Option<ruda_core::kernel::KernelIo>,
    ruda_dim: RudaDim,
    shared_mem_bytes: usize,
    func: *mut CUfunc_st,
    // Retained with the function; unload only after shutdown synchronization.
    module: cudarc::driver::sys::CUmodule,
    dynamic_metadata_index: Option<usize>,
}

#[derive(Debug, serde::Serialize, serde::Deserialize, PartialEq, Eq, Clone)]
pub struct PtxCacheEntry {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    io: Option<ruda_core::kernel::KernelIo>,
    entrypoint_name: String,
    shared_mem_bytes: usize,
    ptx: Vec<std::ffi::c_char>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dynamic_metadata_index: Option<usize>,
}

impl CudaContext {
    pub fn new(
        compilation_options: CompilationOptions,
        properties: DeviceProperties,
        context: *mut CUctx_st,
        arch: CudaArchitecture,
        backend: crate::compiler_backend::CompilerBackend,
    ) -> Self {
        jit_init::initialize(backend, arch.version);
        #[cfg(feature = "direct-ptx")]
        let compilation_options = {
            let mut options = compilation_options;
            if matches!(backend, crate::compiler_backend::CompilerBackend::DirectPtx { .. }) {
                options.supports_features.grid_constants = true;
            }
            options
        };
        let artifacts = CompilationArtifacts::new("cuda-ptx", &properties.identity.fingerprint);
        let cache_generation = artifacts.enabled().then(ruda_core::environment::generation);
        Self {
            backend,
            launch_arguments: launch::LaunchArguments::default(),
            context,
            module_names: HashMap::new(),
            ptx_cache: {
                use ruda::runtime::config::RuntimeConfig;
                let config = ruda::runtime::config::RudaRuntimeConfig::get();
                let disabled_by_env = std::env::var("RUDA_PTX_CACHE")
                    .ok()
                    .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"));
                if !artifacts.enabled() && !disabled_by_env {
                    let root = std::env::var_os("RUDA_PTX_CACHE_DIR")
                        .filter(|v| !v.is_empty())
                        .map(std::path::PathBuf::from)
                        .or_else(|| config.compilation.cache.as_ref().map(|c| c.root()))
                        .or_else(|| {
                            std::env::var_os("XDG_CACHE_HOME")
                                .filter(|v| !v.is_empty())
                                .map(|v| std::path::PathBuf::from(v).join("ruda"))
                        })
                        .or_else(|| {
                            std::env::var_os("HOME")
                                .filter(|v| !v.is_empty())
                                .map(|v| std::path::PathBuf::from(v).join(".cache").join("ruda"))
                        })
                        .or_else(|| {
                            std::env::var_os("LOCALAPPDATA")
                                .or_else(|| std::env::var_os("USERPROFILE"))
                                .filter(|v| !v.is_empty())
                                .map(|v| std::path::PathBuf::from(v).join(".cache").join("ruda"))
                        })
                        .unwrap_or_else(|| std::env::temp_dir().join("ruda-cache"));
                    let backend_tag = match backend {
                        #[cfg(feature = "direct-ptx")]
                        crate::compiler_backend::CompilerBackend::DirectPtx { version } => {
                            format!("direct-ptx-{}.{}-sm{}", version.0, version.1, arch.version)
                        }
                        crate::compiler_backend::CompilerBackend::Nvrtc => {
                            format!("nvrtc-sm{}", arch.version)
                        }
                    };
                    let fp_hash = ruda_core::hash::StableHasher::hash_one(&(
                        &properties.identity.fingerprint,
                        &backend_tag,
                    ));
                    let cache_name = format!("ptx-sm{}-{:016x}", arch.version, fp_hash as u64);
                    let cache_version = format!(
                        "{}-{:032x}",
                        env!("CARGO_PKG_VERSION"),
                        ruda::runtime::compiler::build_id_hash()
                    );
                    Some(CompilationCache::new(
                        "ptx",
                        CacheOption::default()
                            .name(cache_name)
                            .version(cache_version)
                            .root(root),
                    ))
                } else {
                    None
                }
            },
            arch,
            timestamps: EventProfiler::default(),
            compilation_options,
            properties,
            artifacts,
            cache_generation,
            retired_modules: Vec::new(),
        }
    }

    pub(super) fn refresh_compilation_environment(&mut self) {
        let Some(generation) = self.cache_generation else { return; };
        let current = ruda_core::environment::generation();
        if generation != current {
            self.retired_modules.extend(self.module_names.drain().map(|(_, kernel)| kernel));
            self.cache_generation = Some(current);
        }
    }

    /// Switches the current CUDA context to this context.
    pub fn unsafe_set_current(&self) -> Result<(), DriverError> {
        // SAFETY: `self.context` is a valid CUDA context obtained from `primary_ctx::retain`
        // during server initialization and remains valid for the server's lifetime.
        unsafe { cudarc::driver::result::ctx::set_current(self.context) }
    }
}

mod compilation;
mod jit_init;
#[cfg(feature = "direct-ptx")]
mod direct_ptx;
mod launch;

mod module_config;

impl Drop for CudaContext {
    fn drop(&mut self) {
        if self.module_names.is_empty() && self.retired_modules.is_empty() { return; }
        // This wait is ONLY at runtime destruction, never per operator.
        // Do not unload executable code while queued kernels may still use it.
        unsafe {
            use cudarc::driver::sys::*;
            let mut previous = std::ptr::null_mut();
            if cuCtxGetCurrent(&mut previous) != CUresult::CUDA_SUCCESS {
                log::warn!("Cannot obtain current context for RUDA module shutdown"); return;
            }
            if cuCtxSetCurrent(self.context) != CUresult::CUDA_SUCCESS {
                log::warn!("Cannot select context for RUDA module shutdown"); return;
            }
            let synchronized = cuCtxSynchronize();
            if synchronized == CUresult::CUDA_SUCCESS {
                for kernel in self.module_names.drain().map(|(_, kernel)| kernel)
                    .chain(self.retired_modules.drain(..))
                {
                    let status = cuModuleUnload(kernel.module);
                    if status != CUresult::CUDA_SUCCESS {
                        log::warn!("RUDA module unload failed: {status:?}");
                    }
                }
            } else {
                // A failed wait does not prove that executable code is idle.
                // Leave cleanup to context teardown rather than risk unloading
                // code still in use, and make the exceptional leak visible.
                log::warn!("RUDA shutdown synchronization failed; modules retained: {synchronized:?}");
            }
            if cuCtxSetCurrent(previous) != CUresult::CUDA_SUCCESS {
                log::warn!("Cannot restore previous context after RUDA module shutdown");
            }
        }
    }
}
