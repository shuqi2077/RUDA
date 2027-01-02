// SPDX-License-Identifier: LicenseRef-ApacheNC-2.0
// Public C plugin contract for external RUDA PyTorch hardware backends (`ruda_torch`).
//
// An external hardware runtime (such as `rust-ascend` or a custom accelerator driver)
// compiles as a standalone shared library (`cdylib` / `.so` / `.dll` / `.dylib`) exporting
// the ABI v10 core symbols below plus optional capability extensions, and registers with
// `ruda_torch.register_backend_plugin(name, path)` or `RUDA_TORCH_BACKEND=<name>`.

#ifndef RUDA_TORCH_PLUGIN_H_
#define RUDA_TORCH_PLUGIN_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RUDA_TORCH_ABI_VERSION 10u
#define RUDA_TORCH_BACKEND_API_VERSION 1u

// DLPack device_type constants used by `ruda_torch_dlpack_device_type()`
#define RUDA_DLPACK_CPU 1
#define RUDA_DLPACK_CUDA 2
#define RUDA_DLPACK_VULKAN 7
#define RUDA_DLPACK_METAL 8
#define RUDA_DLPACK_ROCM 10
#define RUDA_DLPACK_EXT_DEV 12
#define RUDA_DLPACK_WEBGPU 15

typedef struct RudaTorchDescriptor {
  void* allocation;
  size_t offset_bytes;
  size_t rank;
  const size_t* shape;
  const size_t* strides;
  uint32_t dtype;
} RudaTorchDescriptor;

typedef void (*RudaTorchExternalDeleter)(void* context);

// Core ABI v10 required exports
uint32_t ruda_torch_abi_version(void);
const char* ruda_torch_error(void);
int32_t ruda_torch_alloc(size_t bytes, void** out_allocation, uint64_t* out_device_ptr);
int32_t ruda_torch_free(void* allocation);
int32_t ruda_torch_sync(void);
int32_t ruda_torch_shutdown(void);
int32_t ruda_torch_fill(const RudaTorchDescriptor* out, uint64_t bits);
int32_t ruda_torch_execute(
    uint32_t op,
    const RudaTorchDescriptor* a,
    const RudaTorchDescriptor* b,
    const RudaTorchDescriptor* out,
    float scalar);
int32_t ruda_torch_transfer(const RudaTorchDescriptor* desc, uint8_t* host, bool upload);
int32_t ruda_torch_spatial(
    uint32_t op,
    const RudaTorchDescriptor* a,
    const RudaTorchDescriptor* b,
    const RudaTorchDescriptor* out,
    const int64_t* params,
    size_t count);
int32_t ruda_torch_addmm(
    const RudaTorchDescriptor* bias,
    const RudaTorchDescriptor* a,
    const RudaTorchDescriptor* b,
    const RudaTorchDescriptor* out,
    float alpha,
    float beta);
int32_t ruda_torch_layer_norm(
    const RudaTorchDescriptor* input,
    const RudaTorchDescriptor* weight,
    const RudaTorchDescriptor* bias,
    const RudaTorchDescriptor* out,
    const RudaTorchDescriptor* mean,
    const RudaTorchDescriptor* rstd,
    float epsilon);
int32_t ruda_torch_rms_norm(
    const RudaTorchDescriptor* input,
    const RudaTorchDescriptor* weight,
    const RudaTorchDescriptor* out,
    float epsilon);
int32_t ruda_torch_stream(
    uint32_t op,
    uint64_t stream,
    uint64_t object,
    uint32_t flags,
    uint64_t* out_result);
uint64_t ruda_torch_counter(uint32_t index);

// Multi-device runtime API v1 (optional)
uint32_t ruda_torch_device_runtime_api_version(void);
int32_t ruda_torch_device_runtime(
    uint32_t op,
    uint32_t device,
    uint64_t arg,
    uint64_t* out_value);

// Multi-backend identification & zero-copy DLPack import API v1 (optional)
uint32_t ruda_torch_backend_api_version(void);
const char* ruda_torch_backend_name(void);
int32_t ruda_torch_dlpack_device_type(void);
int32_t ruda_torch_import_external(
    uint64_t device_ptr,
    size_t bytes,
    uint32_t device_ordinal,
    RudaTorchExternalDeleter deleter,
    void* deleter_ctx,
    void** out_allocation);

#ifdef __cplusplus
}
#endif

#endif  // RUDA_TORCH_PLUGIN_H_
