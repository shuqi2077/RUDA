"""Host-safe tests for multi-backend plugin discovery, ABI metadata, and DLPack interop."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

import torch

import ruda_torch


class TestBackendPluginsAndDLPack(unittest.TestCase):
    def test_backend_metadata_and_plugin_header(self):
        info = ruda_torch.backend_info()
        self.assertEqual(info.abi_version, 10)
        self.assertEqual(ruda_torch.active_backend(), info.name)
        self.assertIn(info.name, ("cuda", "rocm", "metal", "wgpu", "cpu", "ascend"))
        self.assertEqual(ruda_torch.dlpack_device_type(), info.dlpack_device_type)
        self.assertIn(info.dlpack_device_type, ruda_torch.DLPACK_DEVICE_NAMES)

        backends = ruda_torch.available_backends()
        self.assertIn(info.name, backends)
        self.assertTrue(backends[info.name].is_file())

        header = ruda_torch.plugin_header_path()
        self.assertTrue(header.is_file(), f"missing plugin header: {header}")
        header_text = header.read_text(encoding="utf-8")
        self.assertIn("ruda_torch_import_external", header_text)
        self.assertIn("RUDA_TORCH_ABI_VERSION", header_text)

    def test_register_backend_plugin_validation(self):
        with self.assertRaises(ValueError):
            ruda_torch.register_backend_plugin("  ", __file__)
        with self.assertRaises(FileNotFoundError):
            ruda_torch.register_backend_plugin("nonexistent", "/no/such/lib_plugin.so")

        with tempfile.NamedTemporaryFile(suffix=".so", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            registered = ruda_torch.register_backend_plugin("custom_test_npu", tmp_path)
            self.assertEqual(registered, tmp_path.resolve())
            self.assertIn("custom_test_npu", ruda_torch.available_backends())
        finally:
            ruda_torch._backends._REGISTERED_PLUGINS.pop("custom_test_npu", None)
            tmp_path.unlink(missing_ok=True)

    def test_cpu_dlpack_hooks_preserve_pytorch_behavior(self):
        # Ensure installing RUDA's Tensor.__dlpack__ hook leaves native CPU tensors 100% intact
        cpu_tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        self.assertEqual(cpu_tensor.__dlpack_device__(), (1, 0))
        restored = torch.from_dlpack(cpu_tensor)
        self.assertEqual(restored.data_ptr(), cpu_tensor.data_ptr())
        self.assertTrue(torch.equal(restored, cpu_tensor))

        sliced = cpu_tensor[:, 1:3]
        restored_slice = torch.from_dlpack(sliced)
        self.assertEqual(restored_slice.data_ptr(), sliced.data_ptr())
        self.assertEqual(restored_slice.stride(), sliced.stride())
        self.assertTrue(torch.equal(restored_slice, sliced))

    def test_cross_device_copy_false_raises_buffer_error_when_backend_differs(self):
        if ruda_torch.dlpack_device_type() != 1:
            cpu_tensor = torch.ones((2, 2), dtype=torch.float32)
            with self.assertRaises(BufferError):
                ruda_torch.from_dlpack(cpu_tensor, copy=False)

    def test_perfetto_profiler_and_ruccl_jsonl_merger(self):
        import json
        with tempfile.TemporaryDirectory() as tmpdir:
            tdir = Path(tmpdir)
            j0 = tdir / "rank0.jsonl"
            j0.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "timestamp_unix_ns": 5_000_500_000,
                        "duration_ns": 200_000,
                        "rank": 0,
                        "world_size": 2,
                        "transport": "rdma",
                        "operation": "send",
                        "opcode": "all_to_all",
                        "element_type": "bf16",
                        "peer_rank": 1,
                        "rail": 0,
                        "tag": 11,
                        "element_count": 65536,
                        "input_bytes": 131072,
                        "output_bytes": 0,
                        "success": True,
                        "error": None,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_json = tdir / "timeline.json"
            with ruda_torch.PerfettoProfiler(out_json, rank=0, world_size=2) as prof:
                prof.ingest_ruccl_jsonl([j0])
                with prof.record_region("moe_dispatch_step", layer=3):
                    _ = 1 + 1
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(parsed["displayTimeUnit"], "ns")
            events = parsed["traceEvents"]
            self.assertTrue(any(e.get("cat") == "ruccl.p2p" and e["args"]["transport"] == "ibverbs_gpudirect_rdma" for e in events))
            self.assertTrue(any(e.get("name") == "moe_dispatch_step" for e in events))


if __name__ == "__main__":
    unittest.main()
