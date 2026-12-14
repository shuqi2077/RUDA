use super::*;
use ruda_core::ir::Tcgen05Op;

/// `wgmma.mma_async` is SM90a only; SM100 replaces it with tcgen05.
fn supports_wgmma(target: &crate::ptx::PtxTarget) -> bool {
    target.sm == 90 && target.version >= (8, 0)
}

/// `setmaxnreg` exists on the architecture-specific SM90a/SM100a/SM103a targets.
fn supports_setmaxnreg(target: &crate::ptx::PtxTarget) -> bool {
    match target.sm {
        90 => target.version >= (8, 0),
        100 => target.version >= (8, 6),
        103 => target.version >= (8, 8),
        _ => false,
    }
}

#[cfg(test)]
mod target_tests {
    use super::*;
    use crate::ptx::PtxTarget;

    #[test]
    fn warpgroup_target_versions() {
        for (sm, version, wgmma, setmaxnreg) in [
            (90, (7, 8), false, false), (90, (8, 0), true, true),
            (89, (8, 7), false, false), (100, (8, 7), false, true),
            (100, (8, 5), false, false), (120, (8, 8), false, false),
        ] {
            let target = PtxTarget { sm, version };
            assert_eq!(supports_wgmma(&target), wgmma);
            assert_eq!(supports_setmaxnreg(&target), setmaxnreg);
        }
    }
}

impl Emitter {
    pub(super) fn warpgroup(&mut self, out: Variable, kind: Tcgen05Op, args: Vec<Variable>) -> Result<()> {
        let supported = if matches!(kind, Tcgen05Op::SetMaxRegisters { .. }) {
            supports_setmaxnreg(&self.target)
        } else { supports_wgmma(&self.target) };
        if !supported {
            return Err(unsupported(match kind {
                Tcgen05Op::SetMaxRegisters { .. } => "setmaxnreg requires SM90a/SM100a/SM103a",
                _ => "wgmma requires SM90a and PTX >= 8.0",
            }));
        }
        self.architecture_specific = true;
        let arity = match kind {
            Tcgen05Op::WgmmaDescriptor | Tcgen05Op::WgmmaDescriptorStrided { .. } => 2,
            Tcgen05Op::Wgmma { .. }
            | Tcgen05Op::WgmmaKind { .. }
            | Tcgen05Op::WgmmaFp8 { .. }
            | Tcgen05Op::WgmmaRegA { .. } => 4,
            _ => 0,
        };
        if args.len() != arity { return Err(invalid("warpgroup operand count mismatch")); }
        match kind {
            Tcgen05Op::WgmmaDescriptor => {
                if !matches!(Scalar::memory_element(args[0].ty)?.bytes(), 1 | 2 | 4) {
                    return Err(invalid("SM90 descriptor requires 8/16/32-bit shared storage"));
                }
                let (address, space) = self.matrix_address(args[0], args[1], Some(1), false)?;
                if space != "shared" { return Err(invalid("SM90 descriptor requires shared storage")); }
                let dst = self.destination(out)?;
                self.line(format!("shr.u64 {dst}, {address}, 4;"));
                self.line(format!("and.b64 {dst}, {dst}, 16383;"));
                // K-major, 128-byte swizzle: leading offset unused (1), 1024-byte stride
                // between 8-row core-matrix groups, layout type 1 (SWIZZLE_128B) in bits 62..63.
                let bits = (1u64 << 16) | (64u64 << 32) | (1u64 << 62);
                self.line(format!("or.b64 {dst}, {dst}, {bits};"));
                return Ok(());
            }
            Tcgen05Op::WgmmaDescriptorStrided { lbo, sbo, swizzle } => {
                if !matches!(Scalar::memory_element(args[0].ty)?.bytes(), 1 | 2 | 4) {
                    return Err(invalid("SM90 descriptor requires 8/16/32-bit shared storage"));
                }
                if swizzle > 3 || lbo % 16 != 0 || sbo % 16 != 0 || (lbo >> 4) >= (1 << 14) || (sbo >> 4) >= (1 << 14) {
                    return Err(invalid("SM90 descriptor offsets must be 16-byte multiples below 256 KiB and swizzle <= 3"));
                }
                let (address, space) = self.matrix_address(args[0], args[1], Some(1), false)?;
                if space != "shared" { return Err(invalid("SM90 descriptor requires shared storage")); }
                let dst = self.destination(out)?;
                self.line(format!("shr.u64 {dst}, {address}, 4;"));
                self.line(format!("and.b64 {dst}, {dst}, 16383;"));
                let bits = (u64::from(lbo >> 4) << 16)
                    | (u64::from(sbo >> 4) << 32)
                    | (u64::from(swizzle) << 62);
                self.line(format!("or.b64 {dst}, {dst}, {bits};"));
                return Ok(());
            }
            Tcgen05Op::Wgmma { n, kind } => {
                if kind > 1 {
                    return Err(invalid("invalid SM90 wgmma shape or kind"));
                }
                self.emit_wgmma_shared(out, &args, n, kind, false, false)?;
                return Ok(());
            }
            Tcgen05Op::WgmmaKind { n, kind, a_mn, b_mn } => {
                self.emit_wgmma_shared(out, &args, n, kind, a_mn, b_mn)?;
                return Ok(());
            }
            Tcgen05Op::WgmmaFp8 { n, e5m2_a, e5m2_b } => {
                let registers = self.wgmma_accumulator(out, args[0], n)?;
                let a = self.value(args[1])?;
                let b = self.value(args[2])?;
                let accumulate = self.value(args[3])?;
                let elem_a = if e5m2_a { "e5m2" } else { "e4m3" };
                let elem_b = if e5m2_b { "e5m2" } else { "e4m3" };
                self.line(format!(
                    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{elem_a}.{elem_b} {{{}}}, {a}, {b}, {accumulate}, 1, 1;",
                    registers.join(", ")
                ));
                return Ok(());
            }
            Tcgen05Op::WgmmaRegA { n, kind, b_mn } => {
                let registers = self.wgmma_accumulator(out, args[0], n)?;
                let a_regs = self.matrix_read_registers(args[1], 4)?;
                let b = self.value(args[2])?;
                let accumulate = self.value(args[3])?;
                match kind {
                    0 | 1 => {
                        let element = if kind == 1 { "bf16" } else { "f16" };
                        self.line(format!(
                            "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{element}.{element} {{{}}}, {{{}}}, {b}, {accumulate}, 1, 1, {};",
                            registers.join(", "),
                            a_regs.join(", "),
                            u32::from(b_mn)
                        ));
                    }
                    3 | 4 => {
                        if b_mn {
                            return Err(invalid("SM90 FP8 wgmma requires K-major B descriptor"));
                        }
                        let element = if kind == 4 { "e5m2" } else { "e4m3" };
                        self.line(format!(
                            "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{element}.{element} {{{}}}, {{{}}}, {b}, {accumulate}, 1, 1;",
                            registers.join(", "),
                            a_regs.join(", ")
                        ));
                    }
                    _ => return Err(invalid("invalid SM90 register-A wgmma kind")),
                }
                return Ok(());
            }
            Tcgen05Op::WgmmaFence => self.line("wgmma.fence.sync.aligned;"),
            Tcgen05Op::WgmmaCommit => self.line("wgmma.commit_group.sync.aligned;"),
            Tcgen05Op::WgmmaWait { pending } => {
                if pending > 7 { return Err(invalid("wgmma.wait_group supports at most 7 pending groups")); }
                self.line(format!("wgmma.wait_group.sync.aligned {pending};"));
            }
            Tcgen05Op::SetMaxRegisters { count, increase } => {
                if !(24..=256).contains(&count) || count % 8 != 0 {
                    return Err(invalid("setmaxnreg count must be a multiple of 8 in 24..=256"));
                }
                self.register_reconfiguration = true;
                let action = if increase { "inc" } else { "dec" };
                self.line(format!("setmaxnreg.{action}.sync.aligned.u32 {count};"));
            }
            _ => return Err(invalid("tcgen05 operation routed to the warpgroup lowering")),
        }
        let dst = self.destination(out)?;
        self.line(format!("mov.u32 {dst}, 0;"));
        Ok(())
    }

    fn wgmma_accumulator(&mut self, out: Variable, acc: Variable, n: u32) -> Result<Vec<String>> {
        if !(8..=256).contains(&n) || n % 8 != 0 {
            return Err(invalid("invalid SM90 wgmma shape or kind"));
        }
        if out != acc {
            return Err(invalid("wgmma updates its accumulator in place"));
        }
        if Scalar::of(acc.ty.with_vector_size(1))? != Scalar::F32 {
            return Err(invalid("wgmma accumulator must hold F32 elements"));
        }
        let registers = self
            .array_registers(acc)?
            .ok_or_else(|| invalid("wgmma accumulator must be a constant-indexed register array"))?;
        if registers.len() != (n / 2) as usize {
            return Err(invalid("wgmma accumulator length must be n / 2"));
        }
        Ok(registers)
    }

    fn emit_wgmma_shared(
        &mut self,
        out: Variable,
        args: &[Variable],
        n: u32,
        kind: u32,
        a_mn: bool,
        b_mn: bool,
    ) -> Result<()> {
        let registers = self.wgmma_accumulator(out, args[0], n)?;
        let a = self.value(args[1])?;
        let b = self.value(args[2])?;
        let accumulate = self.value(args[3])?;
        match kind {
            0 | 1 => {
                let element = if kind == 1 { "bf16" } else { "f16" };
                self.line(format!(
                    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{element}.{element} {{{}}}, {a}, {b}, {accumulate}, 1, 1, {}, {};",
                    registers.join(", "),
                    u32::from(a_mn),
                    u32::from(b_mn)
                ));
            }
            2 => {
                if a_mn || b_mn {
                    return Err(invalid("SM90 TF32 wgmma requires K-major operands"));
                }
                self.line(format!(
                    "wgmma.mma_async.sync.aligned.m64n{n}k8.f32.tf32.tf32 {{{}}}, {a}, {b}, {accumulate}, 1, 1;",
                    registers.join(", ")
                ));
            }
            3 | 4 => {
                if a_mn || b_mn {
                    return Err(invalid("SM90 FP8 wgmma requires K-major operands"));
                }
                let element = if kind == 4 { "e5m2" } else { "e4m3" };
                self.line(format!(
                    "wgmma.mma_async.sync.aligned.m64n{n}k32.f32.{element}.{element} {{{}}}, {a}, {b}, {accumulate}, 1, 1;",
                    registers.join(", ")
                ));
            }
            _ => return Err(invalid("invalid SM90 wgmma shape or kind")),
        }
        Ok(())
    }
}
