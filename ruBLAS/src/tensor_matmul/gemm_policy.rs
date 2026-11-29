/// Tensor-core family a GEMM plan targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorCore {
    /// Synchronous `mma.sync` pipeline (SM80+).
    Mma,
    /// SM90 warpgroup MMA (`wgmma`) with a TMA producer warpgroup.
    Hopper,
    /// SM100 tensor-memory MMA (`tcgen05`) with TMA, MMA and epilogue warps.
    Blackwell,
}

#[derive(Clone, Copy, Debug)]
pub struct GemmPlan {
    pub blackwell: bool,
    pub hopper: bool,
    pub bm: usize,
    pub bn: usize,
    pub warp_rows: usize,
    pub warp_cols: usize,
    pub stages: usize,
    pub partitions: usize,
}
pub const SMALL_TILES: [[usize; 6]; 3] = [
    [16, 16, 64, 1, 2, 3],
    [32, 32, 64, 1, 2, 3],
    [127, 64, 64, 2, 2, 2],
];
pub const BLACKWELL_MIN_M: usize = 65;
pub const BLACKWELL_WIDE_MIN_M: usize = 512;
/// Smallest M for the SM90 warpgroup path (two 64-row consumer warpgroups per tile).
pub const HOPPER_MIN_M: usize = 65;
pub const SPLIT_WAVES: usize = 2;
pub const BLACKWELL_SPLIT_WAVES: usize = 1;
pub const MAX_SPLITS: usize = 16;
pub const MIN_PARTITION_K: usize = 256;
pub const SPARSE_PARTITION_K: usize = 128;
/// Shared-memory ring depth of the asynchronous (TMA-fed) kernels: 128 x 64 A and bn x 64 B
/// 16-bit tiles per stage, about 192 KiB in total for both tile widths.
pub const fn async_stages(bn: usize) -> usize {
    if bn >= 256 { 4 } else { 6 }
}
pub fn plan(m: usize, n: usize, k: usize, batches: usize, sms: usize,
    blackwell: bool, allow_split: bool) -> GemmPlan {
    plan_for(m, n, k, batches, sms, if blackwell { TensorCore::Blackwell } else { TensorCore::Mma }, allow_split)
}
pub fn plan_for(m: usize, n: usize, k: usize, batches: usize, sms: usize,
    core: TensorCore, allow_split: bool) -> GemmPlan {
    let core = match core {
        TensorCore::Blackwell if m < BLACKWELL_MIN_M => TensorCore::Mma,
        TensorCore::Hopper if m < HOPPER_MIN_M => TensorCore::Mma,
        core => core,
    };
    let asynchronous = core != TensorCore::Mma;
    let (bm, bn, warp_rows, warp_cols, stages) = if asynchronous {
        let wide = m >= BLACKWELL_WIDE_MIN_M && n >= 256
            && m.div_ceil(128) * n.div_ceil(256) * batches >= sms.max(1);
        let bn = if wide {256} else {128};
        (128, bn, 1, 4, async_stages(bn))
    } else if let Some(t) = SMALL_TILES.iter().find(|t| m <= t[0]) {
        (t[1], t[2], t[3], t[4], t[5])
    } else if n >= 2 * k {
        (128, 128, 2, 4, 3)
    } else {
        (128, 64, 2, 2, 3)
    };
    let tiles = m.div_ceil(bm) * n.div_ceil(bn) * batches;
    let minimum_k = if tiles.saturating_mul(4) < sms {SPARSE_PARTITION_K} else {MIN_PARTITION_K};
    let mut partitions = 1;
    let waves = if asynchronous {BLACKWELL_SPLIT_WAVES} else {SPLIT_WAVES};
    if allow_split && tiles > 0 && sms > 0 && k % 64 == 0 {
        while partitions < MAX_SPLITS && tiles * partitions < sms * waves
            && k % (64 * partitions * 2) == 0 && k / (partitions * 2) >= minimum_k {
            partitions *= 2;
        }
    }
    GemmPlan {blackwell: core == TensorCore::Blackwell, hopper: core == TensorCore::Hopper,
        bm, bn, warp_rows, warp_cols, stages, partitions}
}
impl GemmPlan {
    pub fn shared_bytes(self) -> usize {
        // Asynchronous kernels: 1024-byte aligned A/B rings plus mbarriers and the TMEM slot.
        (self.bm + self.bn) * 64 * 2 * self.stages
            + if self.blackwell || self.hopper {2048} else {self.stages * 8}
    }
}
#[cfg(feature = "ptx-export")]
pub fn export_policy() -> String {
    format!("{{\"small_tiles\":{:?},\"blackwell_min_m\":{},\"wide_min_m\":{},\"split_waves\":{},\"blackwell_split_waves\":{},\"max_splits\":{},\"minimum_k\":{},\"sparse_k\":{}}}",
        SMALL_TILES, BLACKWELL_MIN_M, BLACKWELL_WIDE_MIN_M, SPLIT_WAVES, BLACKWELL_SPLIT_WAVES, MAX_SPLITS,
        MIN_PARTITION_K, SPARSE_PARTITION_K)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asynchronous_plans_fit_shared_memory_and_split_evenly() {
        for core in [TensorCore::Hopper, TensorCore::Blackwell] {
            for (m, n, k) in [(65, 64, 64), (512, 4096, 4096), (4096, 4096, 4096), (128, 5120, 2048), (8192, 256, 8)] {
                let plan = plan_for(m, n, k, 1, 132, core, true);
                assert_eq!(plan.hopper, core == TensorCore::Hopper);
                assert_eq!(plan.blackwell, core == TensorCore::Blackwell);
                assert!(plan.shared_bytes() <= 227 * 1024, "{plan:?}");
                assert!(matches!(plan.bn, 128 | 256));
                if plan.partitions > 1 { assert_eq!(k % (64 * plan.partitions), 0); }
            }
            let small = plan_for(64, 4096, 4096, 1, 132, core, true);
            assert!(!small.hopper && !small.blackwell);
        }
    }
}
