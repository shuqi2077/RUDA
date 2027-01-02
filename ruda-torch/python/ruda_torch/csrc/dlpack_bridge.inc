// Zero-copy DLPack (v0.8 & v1.0+) PyCapsule export/import and external device-pointer wrapping.

struct RudaDLPackVersion {
  uint32_t major;
  uint32_t minor;
};

struct RudaDLDevice {
  int32_t device_type;
  int32_t device_id;
};

struct RudaDLDataType {
  uint8_t code;
  uint8_t bits;
  uint16_t lanes;
};

struct RudaDLTensor {
  void* data;
  RudaDLDevice device;
  int32_t ndim;
  RudaDLDataType dtype;
  int64_t* shape;
  int64_t* strides;
  uint64_t byte_offset;
};

struct RudaDLManagedTensor {
  RudaDLTensor dl_tensor;
  void* manager_ctx;
  void (*deleter)(RudaDLManagedTensor* self);
};

struct RudaDLManagedTensorVersioned {
  RudaDLPackVersion version;
  void* manager_ctx;
  void (*deleter)(RudaDLManagedTensorVersioned* self);
  uint64_t flags;
  RudaDLTensor dl_tensor;
};

constexpr uint64_t kRudaDLPackFlagReadOnly = (1ULL << 0);
constexpr uint64_t kRudaDLPackFlagIsCopied = (1ULL << 1);

using ExternalDeleterFn = void (*)(void*);
using ImportExternalFn = int (*)(uint64_t, size_t, uint32_t, ExternalDeleterFn, void*, void**);
using DlpackDeviceTypeFn = int32_t (*)();
using BackendNameFn = const char* (*)();

ImportExternalFn import_external_native = nullptr;
DlpackDeviceTypeFn dlpack_device_type_native = nullptr;
BackendNameFn backend_name_native = nullptr;

int32_t active_dlpack_device_type() noexcept {
  return dlpack_device_type_native ? dlpack_device_type_native() : 2;  // default kDLCUDA = 2
}

const char* active_backend_name() noexcept {
  return backend_name_native ? backend_name_native() : "cuda";
}

RudaDLDataType scalar_type_to_dlpack(c10::ScalarType st) {
  switch (st) {
    case at::kFloat:
      return {2, 32, 1};
    case at::kDouble:
      return {2, 64, 1};
    case at::kHalf:
      return {2, 16, 1};
    case at::kBFloat16:
      return {4, 16, 1};
    case at::kChar:
      return {0, 8, 1};
    case at::kShort:
      return {0, 16, 1};
    case at::kInt:
      return {0, 32, 1};
    case at::kLong:
      return {0, 64, 1};
    case at::kByte:
      return {1, 8, 1};
    case at::kBool:
      return {6, 8, 1};
    case at::kComplexHalf:
      return {5, 32, 1};
    case at::kComplexFloat:
      return {5, 64, 1};
    case at::kComplexDouble:
      return {5, 128, 1};
    case at::ScalarType::Float8_e4m3fn:
      return {8, 8, 1};
    case at::ScalarType::Float8_e5m2:
      return {10, 8, 1};
    default:
      TORCH_CHECK(false, "Unsupported dtype for RUDA DLPack export: ", st);
  }
}

c10::ScalarType dlpack_to_scalar_type(RudaDLDataType dt) {
  TORCH_CHECK(dt.lanes == 1, "RUDA DLPack import does not support multi-lane vector dtypes (lanes=", dt.lanes, ")");
  switch (dt.code) {
    case 0:  // kDLInt
      if (dt.bits == 8) return at::kChar;
      if (dt.bits == 16) return at::kShort;
      if (dt.bits == 32) return at::kInt;
      if (dt.bits == 64) return at::kLong;
      break;
    case 1:  // kDLUInt
      if (dt.bits == 8) return at::kByte;
      if (dt.bits == 1) return at::kBool;
      break;
    case 2:  // kDLFloat
      if (dt.bits == 16) return at::kHalf;
      if (dt.bits == 32) return at::kFloat;
      if (dt.bits == 64) return at::kDouble;
      break;
    case 4:  // kDLBfloat
      if (dt.bits == 16) return at::kBFloat16;
      break;
    case 5:  // kDLComplex
      if (dt.bits == 32) return at::kComplexHalf;
      if (dt.bits == 64) return at::kComplexFloat;
      if (dt.bits == 128) return at::kComplexDouble;
      break;
    case 6:  // kDLBool
      if (dt.bits == 8 || dt.bits == 1) return at::kBool;
      break;
    case 8:  // kDLFloat8_e4m3fn
      if (dt.bits == 8) return at::ScalarType::Float8_e4m3fn;
      break;
    case 10:  // kDLFloat8_e5m2
      if (dt.bits == 8) return at::ScalarType::Float8_e5m2;
      break;
    default:
      break;
  }
  TORCH_CHECK(false, "Unsupported DLPack dtype (code=", int(dt.code), ", bits=", int(dt.bits), ")");
}

struct RudaDLPackExportContext {
  at::Tensor owner;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides;
  RudaDLManagedTensor legacy{};
  RudaDLManagedTensorVersioned versioned{};
};

void delete_legacy_dlpack(RudaDLManagedTensor* self) {
  if (!self || !self->manager_ctx) return;
  auto* ctx = static_cast<RudaDLPackExportContext*>(self->manager_ctx);
  self->manager_ctx = nullptr;
  delete ctx;
}

void delete_versioned_dlpack(RudaDLManagedTensorVersioned* self) {
  if (!self || !self->manager_ctx) return;
  auto* ctx = static_cast<RudaDLPackExportContext*>(self->manager_ctx);
  self->manager_ctx = nullptr;
  delete ctx;
}

void unconsumed_legacy_capsule_destructor(PyObject* cap) {
  if (!PyCapsule_IsValid(cap, "dltensor")) return;
  auto* managed = static_cast<RudaDLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
  if (managed && managed->deleter) {
    managed->deleter(managed);
  }
}

void unconsumed_versioned_capsule_destructor(PyObject* cap) {
  if (!PyCapsule_IsValid(cap, "dltensor_versioned")) return;
  auto* managed = static_cast<RudaDLManagedTensorVersioned*>(
      PyCapsule_GetPointer(cap, "dltensor_versioned"));
  if (managed && managed->deleter) {
    managed->deleter(managed);
  }
}

pybind11::object export_ruda_dlpack(
    const at::Tensor& input,
    int32_t dl_device_type,
    int32_t dl_device_id,
    bool versioned,
    bool is_copied) {
  TORCH_CHECK(!input.is_conj() && !input.is_neg(),
              "materialize conjugate/negative view bits before exporting DLPack");
  auto* ctx = new RudaDLPackExportContext();
  ctx->owner = input;
  const auto sizes = ctx->owner.sizes();
  const auto st = ctx->owner.strides();
  ctx->shape.assign(sizes.begin(), sizes.end());
  ctx->strides.assign(st.begin(), st.end());

  RudaDLTensor dlt{};
  dlt.data = ctx->owner.data_ptr();
  dlt.device = {dl_device_type, dl_device_id};
  dlt.ndim = static_cast<int32_t>(ctx->shape.size());
  dlt.dtype = scalar_type_to_dlpack(ctx->owner.scalar_type());
  dlt.shape = ctx->shape.empty() ? nullptr : ctx->shape.data();
  dlt.strides = ctx->strides.empty() ? nullptr : ctx->strides.data();
  dlt.byte_offset = 0;

  PyObject* capsule = nullptr;
  if (versioned) {
    ctx->versioned.version = {1, 0};
    ctx->versioned.manager_ctx = ctx;
    ctx->versioned.deleter = delete_versioned_dlpack;
    ctx->versioned.flags = is_copied ? kRudaDLPackFlagIsCopied : 0ULL;
    ctx->versioned.dl_tensor = dlt;
    capsule = PyCapsule_New(&ctx->versioned, "dltensor_versioned",
                            unconsumed_versioned_capsule_destructor);
  } else {
    ctx->legacy.dl_tensor = dlt;
    ctx->legacy.manager_ctx = ctx;
    ctx->legacy.deleter = delete_legacy_dlpack;
    capsule = PyCapsule_New(&ctx->legacy, "dltensor",
                            unconsumed_legacy_capsule_destructor);
  }
  if (!capsule) {
    delete ctx;
    throw pybind11::error_already_set();
  }
  return pybind11::reinterpret_steal<pybind11::object>(capsule);
}

struct RudaDLPackImportDeleterCtx {
  RudaDLManagedTensor* legacy = nullptr;
  RudaDLManagedTensorVersioned* versioned = nullptr;
};

void invoke_dlpack_import_deleter(void* raw) {
  auto* ctx = static_cast<RudaDLPackImportDeleterCtx*>(raw);
  if (!ctx) return;
  if (ctx->versioned && ctx->versioned->deleter) {
    ctx->versioned->deleter(ctx->versioned);
  } else if (ctx->legacy && ctx->legacy->deleter) {
    ctx->legacy->deleter(ctx->legacy);
  }
  delete ctx;
}

struct RudaPythonOwnerDeleterCtx {
  PyObject* owner = nullptr;
};

void invoke_python_owner_deleter(void* raw) {
  auto* ctx = static_cast<RudaPythonOwnerDeleterCtx*>(raw);
  if (!ctx) return;
  if (ctx->owner) {
    pybind11::gil_scoped_acquire gil;
    Py_DECREF(ctx->owner);
  }
  delete ctx;
}

at::Tensor import_ruda_dlpack_capsule(
    pybind11::object capsule_obj,
    int64_t logical_device,
    std::optional<bool> copy_opt) {
  PyObject* cap = capsule_obj.ptr();
  bool is_versioned = false;
  RudaDLManagedTensor* legacy = nullptr;
  RudaDLManagedTensorVersioned* ver = nullptr;

  if (PyCapsule_IsValid(cap, "dltensor_versioned")) {
    is_versioned = true;
    ver = static_cast<RudaDLManagedTensorVersioned*>(
        PyCapsule_GetPointer(cap, "dltensor_versioned"));
    TORCH_CHECK(ver != nullptr, "null dltensor_versioned pointer");
    TORCH_CHECK(ver->version.major <= 1,
                "Unsupported DLPack major version ", ver->version.major);
  } else if (PyCapsule_IsValid(cap, "dltensor")) {
    legacy = static_cast<RudaDLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
    TORCH_CHECK(legacy != nullptr, "null dltensor pointer");
  } else {
    const char* cname = PyCapsule_GetName(cap);
    if (cname && (std::strcmp(cname, "used_dltensor") == 0 ||
                  std::strcmp(cname, "used_dltensor_versioned") == 0)) {
      TORCH_CHECK(false, "DLPack capsule has already been consumed");
    }
    TORCH_CHECK(false, "Expected a valid 'dltensor' or 'dltensor_versioned' PyCapsule");
  }

  const RudaDLTensor& dlt = is_versioned ? ver->dl_tensor : legacy->dl_tensor;
  TORCH_CHECK(dlt.ndim >= 0, "DLPack ndim must be non-negative");
  const auto scalar_type = dlpack_to_scalar_type(dlt.dtype);
  const auto code = dtype_code(scalar_type);
  (void)code;
  const size_t elem_size = c10::elementSize(scalar_type);

  std::vector<int64_t> sizes(static_cast<size_t>(dlt.ndim));
  for (int32_t i = 0; i < dlt.ndim; ++i) {
    TORCH_CHECK(dlt.shape != nullptr && dlt.shape[i] >= 0, "invalid DLPack shape");
    sizes[static_cast<size_t>(i)] = dlt.shape[i];
  }

  std::vector<int64_t> strides(static_cast<size_t>(dlt.ndim));
  if (dlt.strides != nullptr) {
    for (int32_t i = 0; i < dlt.ndim; ++i) {
      TORCH_CHECK(dlt.strides[i] >= 0, "RUDA DLPack import does not support negative strides");
      strides[static_cast<size_t>(i)] = dlt.strides[i];
    }
  } else {
    int64_t running = 1;
    for (int32_t i = dlt.ndim - 1; i >= 0; --i) {
      strides[static_cast<size_t>(i)] = running;
      running *= std::max<int64_t>(1, sizes[static_cast<size_t>(i)]);
    }
  }

  int64_t numel = 1;
  for (int64_t s : sizes) {
    numel *= s;
  }

  size_t span_elems = 0;
  if (numel > 0) {
    span_elems = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
      if (sizes[i] > 1) {
        span_elems += static_cast<size_t>(sizes[i] - 1) * static_cast<size_t>(strides[i]);
      }
    }
  }
  const size_t span_bytes = span_elems * elem_size;
  uint8_t* base_ptr = static_cast<uint8_t*>(dlt.data) + dlt.byte_offset;

  const auto dev_idx = resolve_device_index(
      c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(logical_device)));
  const int32_t backend_dl_type = active_dlpack_device_type();
  const bool same_device_kind = (dlt.device.device_type == backend_dl_type);
  const bool force_copy = copy_opt.has_value() && copy_opt.value();

  if (!same_device_kind && copy_opt.has_value() && !copy_opt.value()) {
    PyErr_SetString(PyExc_BufferError,
                    "Zero-copy DLPack import requested (copy=False), but source DLDevice type "
                    "differs from active RUDA backend");
    throw pybind11::error_already_set();
  }

  // True Zero-Copy Direct Device Import!
  if (same_device_kind && !force_copy && import_external_native != nullptr) {
    ScopedDeviceIndex scope(dev_idx);
    auto* deleter_ctx = new RudaDLPackImportDeleterCtx{legacy, ver};
    void* alloc_handle = nullptr;
    int rc = import_external_native(
        reinterpret_cast<uint64_t>(base_ptr),
        span_bytes,
        static_cast<uint32_t>(dev_idx),
        invoke_dlpack_import_deleter,
        deleter_ctx,
        &alloc_handle);
    if (rc != 0) {
      delete deleter_ctx;
      check(rc);
    }

    PyCapsule_SetName(cap, is_versioned ? "used_dltensor_versioned" : "used_dltensor");
    PyCapsule_SetDestructor(cap, nullptr);

    c10::DataPtr data_ptr(
        static_cast<void*>(base_ptr),
        alloc_handle,
        release,
        c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
    c10::Storage storage(
        c10::Storage::use_byte_size_t(),
        span_bytes,
        std::move(data_ptr),
        &allocator,
        /*resizable=*/false);
    auto options = at::TensorOptions().dtype(scalar_type).device(
        c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
    auto out = at::empty({0}, options);
    set_storage_offset(out, std::move(storage), 0, sizes, strides);
    return out;
  }

  // Explicit copy or cross-device kDLCPU -> RUDA upload path
  if (dlt.device.device_type == 1) {  // kDLCPU
    ScopedDeviceIndex scope(dev_idx);
    auto cpu_view = at::from_blob(
        static_cast<void*>(base_ptr),
        sizes,
        strides,
        at::TensorOptions().dtype(scalar_type).device(at::kCPU));
    auto out = at::empty_strided(
        sizes,
        strides,
        at::TensorOptions().dtype(scalar_type).device(
            c10::Device(c10::DeviceType::PrivateUse1, dev_idx)));
    if (numel > 0) {
      auto cpu_contig = cpu_view.contiguous();
      if (out.is_contiguous()) {
        Argument out_arg(out, /*physical=*/true);
        check(transfer_native(&out_arg.desc, cpu_contig.data_ptr(), true));
      } else {
        auto tmp = at::empty(
            sizes,
            at::TensorOptions().dtype(scalar_type).device(
                c10::Device(c10::DeviceType::PrivateUse1, dev_idx)));
        {
          Argument tmp_arg(tmp, /*physical=*/true);
          check(transfer_native(&tmp_arg.desc, cpu_contig.data_ptr(), true));
        }
        Argument tmp_arg(tmp, /*physical=*/true);
        Argument out_arg(out, /*physical=*/true);
        check(execute_native(0, &tmp_arg.desc, &tmp_arg.desc, &out_arg.desc, 0.0f));
      }
    }
    PyCapsule_SetName(cap, is_versioned ? "used_dltensor_versioned" : "used_dltensor");
    PyCapsule_SetDestructor(cap, nullptr);
    if (is_versioned && ver->deleter) {
      ver->deleter(ver);
    } else if (!is_versioned && legacy->deleter) {
      legacy->deleter(legacy);
    }
    return out;
  }

  // Same-device explicit copy=True
  if (same_device_kind && force_copy && import_external_native != nullptr) {
    auto borrowed = import_ruda_dlpack_capsule(capsule_obj, logical_device, false);
    auto copied = at::empty_strided(
        sizes,
        strides,
        at::TensorOptions().dtype(scalar_type).device(
            c10::Device(c10::DeviceType::PrivateUse1, dev_idx)));
    if (numel > 0) {
      Argument src_arg(borrowed, /*physical=*/true);
      Argument dst_arg(copied, /*physical=*/true);
      check(execute_native(0, &src_arg.desc, &src_arg.desc, &dst_arg.desc, 0.0f));
    }
    return copied;
  }

  TORCH_CHECK(false,
              "Cannot import DLPack tensor from DLDevice(type=", dlt.device.device_type,
              ", id=", dlt.device.device_id, ") into RUDA backend '", active_backend_name(),
              "' (dlpack_device_type=", backend_dl_type, ")");
}

at::Tensor import_ruda_external_pointer(
    uint64_t raw_ptr,
    const std::vector<int64_t>& sizes,
    const std::vector<int64_t>& strides,
    at::ScalarType scalar_type,
    int64_t logical_device,
    pybind11::object owner) {
  TORCH_CHECK(import_external_native != nullptr,
              "Active RUDA backend plugin does not support zero-copy external pointer import");
  TORCH_CHECK(strides.size() == sizes.size(), "sizes and strides rank mismatch");
  const auto dev_idx = resolve_device_index(
      c10::Device(c10::DeviceType::PrivateUse1, static_cast<c10::DeviceIndex>(logical_device)));
  const auto code = dtype_code(scalar_type);
  (void)code;
  const size_t elem_size = c10::elementSize(scalar_type);
  int64_t numel = 1;
  for (int64_t s : sizes) {
    TORCH_CHECK(s >= 0, "negative shape dimension");
    numel *= s;
  }
  size_t span_elems = 0;
  if (numel > 0) {
    span_elems = 1;
    for (size_t i = 0; i < sizes.size(); ++i) {
      TORCH_CHECK(strides[i] >= 0, "negative stride is unsupported");
      if (sizes[i] > 1) {
        span_elems += static_cast<size_t>(sizes[i] - 1) * static_cast<size_t>(strides[i]);
      }
    }
  }
  const size_t span_bytes = span_elems * elem_size;
  ScopedDeviceIndex scope(dev_idx);

  PyObject* owner_ptr = owner.is_none() ? nullptr : owner.ptr();
  if (owner_ptr) Py_INCREF(owner_ptr);
  auto* deleter_ctx = new RudaPythonOwnerDeleterCtx{owner_ptr};
  void* alloc_handle = nullptr;
  int rc = import_external_native(
      raw_ptr,
      span_bytes,
      static_cast<uint32_t>(dev_idx),
      invoke_python_owner_deleter,
      deleter_ctx,
      &alloc_handle);
  if (rc != 0) {
    if (owner_ptr) Py_DECREF(owner_ptr);
    delete deleter_ctx;
    check(rc);
  }

  c10::DataPtr data_ptr(
      reinterpret_cast<void*>(raw_ptr),
      alloc_handle,
      release,
      c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
  c10::Storage storage(
      c10::Storage::use_byte_size_t(),
      span_bytes,
      std::move(data_ptr),
      &allocator,
      /*resizable=*/false);
  auto options = at::TensorOptions().dtype(scalar_type).device(
      c10::Device(c10::DeviceType::PrivateUse1, dev_idx));
  auto out = at::empty({0}, options);
  set_storage_offset(out, std::move(storage), 0, sizes, strides);
  return out;
}
