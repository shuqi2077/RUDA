"""Unit tests for Triton 3.x TMA tensor descriptors, histogram, gather, cat, LUT constants, and inline asm."""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ruda_triton.lower import lower
from ruda_triton.ttir import parse_module, parse_type


class Triton3LoweringTests(unittest.TestCase):
    def test_parse_tensordesc_type(self):
        ty = parse_type("!tt.tensordesc<tensor<64x128xf16>>")
        self.assertTrue(ty.is_tensor_desc)
        self.assertTrue(ty.is_block_ptr)
        self.assertFalse(ty.is_tensor)
        self.assertEqual(ty.pointee, "f16")
        self.assertEqual(ty.block_shape, (64, 128))

        ty_enc = parse_type("!tt.tensordesc<tensor<32x64xbf16, #shared>>")
        self.assertTrue(ty_enc.is_tensor_desc)
        self.assertEqual(ty_enc.pointee, "bf16")
        self.assertEqual(ty_enc.block_shape, (32, 64))

    def test_lower_tma_make_load_store_and_reduce_in_loop(self):
        ttir = """
        module {
          tt.func public @tma_copy_kernel(%in_ptr: !tt.ptr<f32>, %out_ptr: !tt.ptr<f32>, %m: i32, %n: i32, %sm: i64, %sn: i64) {
            %c0 = arith.constant 0 : i32
            %c16 = arith.constant 16 : i32
            %c32 = arith.constant 32 : i32
            %in_desc = tt.make_tensor_descriptor %in_ptr, [%m, %n], [%sm, %sn] : <f32>, !tt.tensordesc<tensor<16x16xf32>>
            %out_desc = tt.make_tensor_descriptor %out_ptr, [%m, %n], [%sm, %sn] : <f32>, !tt.tensordesc<tensor<16x16xf32>>
            %final_desc = scf.for %row = %c0 to %c32 step %c16 iter_args(%d = %in_desc) -> (!tt.tensordesc<tensor<16x16xf32>>) : i32 {
              %tile = tt.descriptor_load %d[%row, %c0] : !tt.tensordesc<tensor<16x16xf32>> -> tensor<16x16xf32>
              tt.descriptor_store %out_desc[%row, %c0], %tile : !tt.tensordesc<tensor<16x16xf32>>, tensor<16x16xf32>
              tt.descriptor_reduce %out_desc[%row, %c0], %tile {kind = "add"} : !tt.tensordesc<tensor<16x16xf32>>, tensor<16x16xf32>
              scf.yield %d : !tt.tensordesc<tensor<16x16xf32>>
            }
            tt.return
          }
        }
        """
        func = parse_module(ttir)
        self.assertEqual(func.name, "tma_copy_kernel")
        kernel, arg_kinds = lower(ttir, num_warps=4)
        self.assertEqual(kernel["num_ptrs"], 2)
        self.assertEqual(len(arg_kinds), 6)
        self.assertTrue(any(stmt["k"] == "loop" for stmt in kernel["body"]))

    def test_lower_tma_gather_and_scatter_and_argument_descriptor(self):
        ttir = """
        module {
          tt.func public @tma_gather_scatter(%desc: !tt.tensordesc<tensor<1x16xf16>>, %out_desc: !tt.tensordesc<tensor<1x16xf16>>) {
            %c0 = arith.constant 0 : i32
            %rows = arith.constant dense<[0, 2, 4, 6, 1, 3, 5, 7]> : tensor<8xi32>
            %tile = tt.descriptor_gather %desc[%rows, %c0] : (!tt.tensordesc<tensor<1x16xf16>>, tensor<8xi32>, i32) -> tensor<8x16xf16>
            tt.descriptor_scatter %out_desc[%rows, %c0], %tile : !tt.tensordesc<tensor<1x16xf16>>, tensor<8xi32>, i32, tensor<8x16xf16>
            tt.return
          }
        }
        """
        kernel, _ = lower(ttir, num_warps=4)
        self.assertEqual(kernel["num_ptrs"], 2)
        self.assertEqual(len(kernel["scalars"]), 8)
        self.assertGreater(len(kernel["shared"]), 0)

    def test_lower_histogram_gather_cat_unsplat_and_inline_asm(self):
        ttir = """
        module {
          tt.func public @triton3_misc(%out_ptr: !tt.ptr<i32>, %f_ptr: !tt.ptr<f32>) {
            %a = arith.constant dense<[0, 1, 2, 1]> : tensor<4xi32>
            %b = arith.constant dense<[3, 2, 1, 0]> : tensor<4xi32>
            %cat = tt.cat %a, %b {axis = 0 : i32} : (tensor<4xi32>, tensor<4xi32>) -> tensor<8xi32>
            %idx = arith.constant dense<[7, 0, 3, 2]> : tensor<4xi32>
            %g = tt.gather %cat[%idx] {axis = 0 : i32} : (tensor<8xi32>, tensor<4xi32>) -> tensor<4xi32>
            %h = tt.histogram %g : tensor<4xi32> -> tensor<4xi32>
            %one = arith.constant dense<5> : tensor<1xi32>
            %sc = tt.unsplat %one : tensor<1xi32> -> i32
            tt.store %out_ptr, %sc : !tt.ptr<i32>
            %fx = arith.constant dense<1.25> : tensor<4xf32>
            %fy = tt.elementwise_inline_asm "mov.b32 $0, $1;" {constraints = "=r,r", packed_element = 1 : i32, pure = true} %fx : tensor<4xf32> -> tensor<4xf32>
            %fmin = arith.constant dense<0.0> : tensor<4xf32>
            %fmax = arith.constant dense<1.0> : tensor<4xf32>
            %fc = tt.clampf %fy, %fmin, %fmax {propagateNan = "all"} : tensor<4xf32>
            %r = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32>
            %splat_ptr = tt.splat %f_ptr : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
            %ptrs = tt.addptr %splat_ptr, %r : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
            tt.store %ptrs, %fc : tensor<4x!tt.ptr<f32>>
            tt.return
          }
        }
        """
        kernel, _ = lower(ttir, num_warps=1)
        self.assertEqual(kernel["num_ptrs"], 2)
        flat_json = str(kernel["body"])
        self.assertIn("mov.b32 $0, $1;", flat_json)


if __name__ == "__main__":
    unittest.main()
