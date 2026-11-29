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
            Tcgen05Op::WgmmaDescriptor => 2,
            Tcgen05Op::Wgmma { .. } => 4,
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
            Tcgen05Op::Wgmma { n, kind } => {
                if n < 8 || n > 256 || n % 8 != 0 || kind > 1 {
                    return Err(invalid("invalid SM90 wgmma shape or kind"));
                }
                if out != args[0] {
                    return Err(invalid("wgmma updates its accumulator in place"));
                }
                if Scalar::of(args[0].ty.with_vector_size(1))? != Scalar::F32 {
                    return Err(invalid("wgmma accumulator must hold F32 elements"));
                }
                let registers = self.array_registers(args[0])?
                    .ok_or_else(|| invalid("wgmma accumulator must be a constant-indexed register array"))?;
                if registers.len() != (n / 2) as usize {
                    return Err(invalid("wgmma accumulator length must be n / 2"));
                }
                let a = self.value(args[1])?;
                let b = self.value(args[2])?;
                let accumulate = self.value(args[3])?;
                let element = if kind == 1 { "bf16" } else { "f16" };
                self.line(format!(
                    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.{element}.{element} {{{}}}, {a}, {b}, {accumulate}, 1, 1, 0, 0;",
                    registers.join(", ")
                ));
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
}
