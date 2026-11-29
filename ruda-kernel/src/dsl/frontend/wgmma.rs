//! SM90 warpgroup matrix multiply (`wgmma`) and register reconfiguration intrinsics.
//!
//! Every function here is executed by all 128 threads of a warpgroup (four consecutive warps
//! starting at a multiple of 128 threads). Only the direct PTX backend lowers them.
use alloc::vec;
use ruda_core::ir::{CoopMma, Instruction, Tcgen05Op};
use ruda_kernel_macros::intrinsic;
use crate::dsl::prelude::*;

/// Descriptor of a K-major, 128-byte swizzled shared tile whose 8-row groups are 1024 bytes
/// apart (the layout written by a 128B-swizzled TMA load with a 128-byte inner box).
#[ruda]
pub fn descriptor<I: Numeric>(source: &Slice<I>) -> u64 {
    intrinsic!(|scope| {
        let (buffer, offset) = source.__to_raw_parts();
        let out = scope.create_local(u64::as_type(scope));
        scope.register(Instruction::new(CoopMma::Blackwell { kind: Tcgen05Op::WgmmaDescriptor, args: vec![buffer, offset] }, *out));
        out.into()
    })
}

/// `accumulator(64 x n) (+)= A(64 x 16) * B(16 x n)`; F16 (`bf16 = false`) or BF16 inputs,
/// F32 accumulation. `accumulator` must hold `n / 2` elements and only be indexed with
/// compile-time constants so that it stays in registers.
#[ruda]
pub fn mma(accumulator: &mut Array<f32>, a: u64, b: u64, accumulate: bool, #[comptime] n: u32, #[comptime] bf16: bool) {
    intrinsic!(|scope| {
        let registers = *accumulator.expand;
        scope.register(Instruction::new(CoopMma::Blackwell { kind: Tcgen05Op::Wgmma { n, kind: bf16 as u32 },
            args: vec![registers, *a.expand, *b.expand, *accumulate.expand] }, registers));
    })
}

#[ruda]
pub fn fence() {
    intrinsic!(|scope| {
        let out = scope.create_local(u32::as_type(scope));
        scope.register(Instruction::new(CoopMma::Blackwell { kind: Tcgen05Op::WgmmaFence, args: vec![] }, *out));
    })
}

#[ruda]
pub fn commit() {
    intrinsic!(|scope| {
        let out = scope.create_local(u32::as_type(scope));
        scope.register(Instruction::new(CoopMma::Blackwell { kind: Tcgen05Op::WgmmaCommit, args: vec![] }, *out));
    })
}

/// Waits until at most `pending` committed groups are still executing.
#[ruda]
pub fn wait(#[comptime] pending: u32) {
    intrinsic!(|scope| {
        let out = scope.create_local(u32::as_type(scope));
        scope.register(Instruction::new(CoopMma::Blackwell { kind: Tcgen05Op::WgmmaWait { pending }, args: vec![] }, *out));
    })
}

/// Raises (`increase`) or lowers the per-thread register budget of the calling warpgroup.
#[ruda]
pub fn set_max_registers(#[comptime] count: u32, #[comptime] increase: bool) {
    intrinsic!(|scope| {
        let out = scope.create_local(u32::as_type(scope));
        scope.register(Instruction::new(CoopMma::Blackwell { kind: Tcgen05Op::SetMaxRegisters { count, increase }, args: vec![] }, *out));
    })
}
