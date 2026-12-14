//! SM90 (H100/H200) persistent warp-specialized GEMM on `wgmma.mma_async`.
use ruda_kernel::dsl as kernel_dsl;
use ruda_kernel::{dsl::prelude::*, tensor::RudaTensor};
use super::blackwell::{AsyncOperands, async_operands, async_partition_k};

#[ruda]
fn load_tile<I: Float>(barrier: &barrier::Barrier, source: &TensorMap<I, Tiled>, target: &mut SliceMut<I>,
    batch: i32, row: i32, column: i32, #[comptime] batched: bool) {
    if comptime!(batched) { barrier.tma_load_3d(source, target, batch, row, column); }
    else { barrier.tma_load_2d(source, target, row, column); }
}

/// `out = alpha * A @ B^T + beta * bias` (epilogue optional) for K-major F16/BF16 operands.
///
/// Roles (384 threads, three warpgroups): warpgroup 0 lowers its register budget and one thread
/// streams 128 x 64 A and `bn` x 64 B stages through 128B-swizzled TMA into a `stages`-deep
/// ring; warpgroups 1 and 2 raise their budget and each accumulate a 64 x `bn` half of the
/// 128 x `bn` tile with `wgmma.m64n{bn}k16` (FP32 accumulators in registers), keeping one MMA
/// group in flight while releasing the previous stage. Consumers then store their fragment as
/// two-element vectors (`n % 2 == 0`) and continue with the next persistent tile while the
/// producer already refills the ring. K and M/N tails are zero-filled by TMA.
#[ruda(launch)]
pub fn hopper_gemm<I: Float, O: Float>(
    lhs: &TensorMap<I, Tiled>, rhs: &TensorMap<I, Tiled>, out: &mut Array<Vector<O, Const<2>>>, bias: &Array<O>,
    m: u32, n: u32, k: u32, partition_k: u32, workers: u32,
    alpha: f32, beta: f32, bias_row: usize, bias_column: usize,
    #[define(I)] _input: StorageType, #[define(O)] _output: StorageType,
    #[comptime] bn: usize, #[comptime] stages: usize, #[comptime] bf16: bool,
    #[comptime] partitions: usize, #[comptime] epilogue: bool, #[comptime] use_bias: bool,
    #[comptime] batch_shape: Vec<usize>, #[comptime] batch_a: Vec<usize>, #[comptime] batch_b: Vec<usize>,
) {
    let mut a = SharedMemory::<I>::new_aligned(128 * 64 * stages, 1024usize);
    let mut b = SharedMemory::<I>::new_aligned(bn * 64 * stages, 1024usize);
    let mut full = Sequence::<Shared<barrier::Barrier>>::new();
    let mut empty = Sequence::<Shared<barrier::Barrier>>::new();
    #[unroll]
    for _ in 0usize..stages {
        full.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
        // Released by all 256 consumer threads once their wgmma reads of the stage completed.
        empty.push(barrier::Barrier::shared(256u32, UNIT_POS == 0));
    }
    sync_async_proxy_shared();
    sync_ruda();
    let group = UNIT_POS / 128;
    let count_m = (m as usize + 127) / 128;
    let count_n = (n as usize + bn - 1) / bn;
    let tiles = count_m * count_n;
    let partition = RUDA_POS_Z as usize;
    let batch = RUDA_POS_Y as usize;
    let mut remaining = batch;
    let mut left_batch = 0usize;
    let mut right_batch = 0usize;
    #[unroll]
    for step in 0usize..batch_shape.len() {
        let axis = comptime!(batch_shape.len() - 1 - step);
        let coordinate = remaining % comptime!(batch_shape[axis]);
        remaining /= comptime!(batch_shape[axis]);
        left_batch += coordinate * comptime!(batch_a[axis]);
        right_batch += coordinate * comptime!(batch_b[axis]);
    }
    let start_k = partition * partition_k as usize;
    let mut span_k = k as usize;
    if comptime!(partitions > 1) { span_k = partition_k as usize; }
    let tiles_k = (span_k + 63) / 64;
    let cycles = (tiles_k + stages - 1) / stages;
    if group == 0u32 {
        wgmma::set_max_registers(40u32, false);
        if UNIT_POS == 0u32 {
            let mut tile = RUDA_POS_X as usize;
            let mut iteration = 0usize;
            while tile < tiles {
                let first = tile / (count_n * 8) * 8;
                let mut height = 8usize;
                if count_m - first < height { height = count_m - first; }
                let local = tile % (count_n * 8);
                let row = (first + local % height) * 128;
                let column = (local / height) * bn;
                for cycle in 0usize..cycles {
                    #[unroll]
                    for stage in 0usize..stages {
                        let step = cycle * stages + stage;
                        if step < tiles_k {
                            let uses = iteration * ((tiles_k + stages - 1 - stage) / stages) + cycle;
                            if uses > 0 { empty[stage].wait_parity(((uses - 1) & 1) as u32); }
                            full[stage].arrive_and_expect_tx(1u32, comptime!(((128 + bn) * 64 * 2) as u32));
                            load_tile(&full[stage], lhs, &mut a.slice_mut(stage * 128 * 64, (stage + 1) * 128 * 64),
                                left_batch as i32, row as i32, (start_k + step * 64) as i32, comptime!(!batch_shape.is_empty()));
                            load_tile(&full[stage], rhs, &mut b.slice_mut(stage * bn * 64, (stage + 1) * bn * 64),
                                right_batch as i32, column as i32, (start_k + step * 64) as i32, comptime!(!batch_shape.is_empty()));
                        }
                    }
                }
                iteration += 1;
                tile += workers as usize;
            }
        }
    } else {
        wgmma::set_max_registers(232u32, true);
        let consumer = (group - 1) as usize;
        let thread = (UNIT_POS % 128) as usize;
        // m64nNk16 accumulator fragment: warp w owns rows 16w..16w+15, lane l row l / 4 (+ 8)
        // and columns 8j + 2 (l % 4) (+ 1) for every j < n / 8.
        let fragment_row = consumer * 64 + (thread / 32) * 16 + (thread % 32) / 4;
        let pair = (thread % 4) * 2;
        let base = (batch * partitions + partition) * m as usize;
        let mut accumulator = Array::<f32>::new(comptime!(bn / 2));
        let mut tile = RUDA_POS_X as usize;
        let mut iteration = 0usize;
        while tile < tiles {
            let first = tile / (count_n * 8) * 8;
            let mut height = 8usize;
            if count_m - first < height { height = count_m - first; }
            let local = tile % (count_n * 8);
            let row = (first + local % height) * 128;
            let column = (local / height) * bn;
            for cycle in 0usize..cycles {
                #[unroll]
                for stage in 0usize..stages {
                    let step = cycle * stages + stage;
                    if step < tiles_k {
                        let uses = iteration * ((tiles_k + stages - 1 - stage) / stages) + cycle;
                        full[stage].wait_parity((uses & 1) as u32);
                        wgmma::fence();
                        #[unroll]
                        for inner in 0usize..4 {
                            let offset_a = stage * 128 * 64 + consumer * 64 * 64 + inner * 16;
                            let offset_b = stage * bn * 64 + inner * 16;
                            let ad = wgmma::descriptor(&a.slice(offset_a, offset_a + 8));
                            let bd = wgmma::descriptor(&b.slice(offset_b, offset_b + 8));
                            wgmma::mma(&mut accumulator, ad, bd, step != 0 || inner != 0, comptime!(bn as u32), bf16);
                        }
                        wgmma::commit();
                        // Everything but this stage's group has retired: release the previous stage.
                        wgmma::wait(1u32);
                        if step > 0 {
                            #[unroll]
                            for prior in 0usize..stages {
                                if comptime!((prior + 1) % stages == stage) { empty[prior].arrive(); }
                            }
                        }
                    }
                }
            }
            wgmma::wait(0u32);
            #[unroll]
            for stage in 0usize..stages {
                if (tiles_k - 1) % stages == stage { empty[stage].arrive(); }
            }
            #[unroll]
            for j in 0usize..comptime!(bn / 8) {
                let col = column + j * 8 + pair;
                if col < n as usize {
                    #[unroll]
                    for upper in 0usize..2 {
                        let r = row + fragment_row + upper * 8;
                        if r < m as usize {
                            let mut result = Vector::<O, Const<2>>::empty();
                            #[unroll]
                            for i in 0usize..2 {
                                let mut value = accumulator[j * 4 + upper * 2 + i];
                                if comptime!(epilogue) {
                                    value = alpha * value;
                                    if comptime!(use_bias) {
                                        value += beta * f32::cast_from(bias[r * bias_row + (col + i) * bias_column]);
                                    }
                                }
                                result[i] = O::cast_from(value);
                            }
                            out[((base + r) * n as usize + col) / 2] = result;
                        }
                    }
                }
            }
            iteration += 1;
            tile += workers as usize;
        }
    }
}

pub(super) fn prepare<R: Runtime>(lhs: RudaTensor<R>, rhs: RudaTensor<R>, out: RudaTensor<R>,
    epilogue: Option<(RudaTensor<R>, f32, f32)>, plan: super::gemm_policy::GemmPlan) -> PreparedKernel<R> {
    let AsyncOperands { left, right, m, n, k, batches, batch_shape, batch_a, batch_b, input, bf16 } =
        async_operands(lhs, rhs, plan.bn);
    let client = out.client.clone();
    let sms = client.properties().hardware.num_streaming_multiprocessors.unwrap_or(1) as usize;
    let workers = (m.div_ceil(128) * n.div_ceil(plan.bn)).min(sms.max(1));
    let output: StorageType = out.dtype.into();
    let has_epilogue = epilogue.is_some();
    let (bias, alpha, beta) = epilogue.unwrap_or_else(|| (out.clone(), 1.0, 0.0));
    let (bias_row, bias_column) = (bias.meta.strides()[0], bias.meta.strides()[1]);
    hopper_gemm::prepare::<R>(&client, RudaCount::Static(workers as u32, batches as u32, plan.partitions as u32),
        RudaDim::new_1d(384), left, right, out.into_array_arg(), bias.into_array_arg(),
        m as u32, n as u32, k as u32, async_partition_k(k, plan.partitions) as u32, workers as u32,
        alpha, beta, bias_row, bias_column, input, output, plan.bn, plan.stages, bf16,
        plan.partitions, has_epilogue, has_epilogue && beta != 0.0, batch_shape, batch_a, batch_b)
}

/// Persistent warp-specialized SM90 FP8 GEMM (`E4M3` / `E5M2` mixed or homogeneous) on
/// `wgmma.mma_async.sync.aligned.m64n{bn}k32.f32.{e4m3,e5m2}.{e4m3,e5m2}`.
///
/// Each 128B-swizzled TMA stage transfers `128 x 128` A bytes and `bn x 128` B bytes (same
/// shared-memory footprint per stage as `128 x 64` 16-bit tiles, doubling K throughput).
/// `alpha` folds `scale_a * scale_b * user_alpha`.
#[ruda(launch)]
pub fn hopper_fp8_gemm<A: Float, B: Float, O: Float>(
    lhs: &TensorMap<A, Tiled>, rhs: &TensorMap<B, Tiled>, out: &mut Array<Vector<O, Const<2>>>, bias: &Array<O>,
    m: u32, n: u32, k: u32, partition_k: u32, workers: u32,
    alpha: f32, beta: f32, bias_row: usize, bias_column: usize,
    #[define(A)] _lhs_ty: StorageType, #[define(B)] _rhs_ty: StorageType, #[define(O)] _output: StorageType,
    #[comptime] bn: usize, #[comptime] stages: usize, #[comptime] e5m2_a: bool, #[comptime] e5m2_b: bool,
    #[comptime] partitions: usize, #[comptime] epilogue: bool, #[comptime] use_bias: bool,
    #[comptime] batch_shape: Vec<usize>, #[comptime] batch_a: Vec<usize>, #[comptime] batch_b: Vec<usize>,
) {
    let mut a = SharedMemory::<A>::new_aligned(128 * 128 * stages, 1024usize);
    let mut b = SharedMemory::<B>::new_aligned(bn * 128 * stages, 1024usize);
    let mut full = Sequence::<Shared<barrier::Barrier>>::new();
    let mut empty = Sequence::<Shared<barrier::Barrier>>::new();
    #[unroll]
    for _ in 0usize..stages {
        full.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
        empty.push(barrier::Barrier::shared(256u32, UNIT_POS == 0));
    }
    sync_async_proxy_shared();
    sync_ruda();
    let group = UNIT_POS / 128;
    let count_m = (m as usize + 127) / 128;
    let count_n = (n as usize + bn - 1) / bn;
    let tiles = count_m * count_n;
    let partition = RUDA_POS_Z as usize;
    let batch = RUDA_POS_Y as usize;
    let mut remaining = batch;
    let mut left_batch = 0usize;
    let mut right_batch = 0usize;
    #[unroll]
    for step in 0usize..batch_shape.len() {
        let axis = comptime!(batch_shape.len() - 1 - step);
        let coordinate = remaining % comptime!(batch_shape[axis]);
        remaining /= comptime!(batch_shape[axis]);
        left_batch += coordinate * comptime!(batch_a[axis]);
        right_batch += coordinate * comptime!(batch_b[axis]);
    }
    let start_k = partition * partition_k as usize;
    let mut span_k = k as usize;
    if comptime!(partitions > 1) { span_k = partition_k as usize; }
    let tiles_k = (span_k + 127) / 128;
    let cycles = (tiles_k + stages - 1) / stages;
    if group == 0u32 {
        wgmma::set_max_registers(40u32, false);
        if UNIT_POS == 0u32 {
            let mut tile = RUDA_POS_X as usize;
            let mut iteration = 0usize;
            while tile < tiles {
                let first = tile / (count_n * 8) * 8;
                let mut height = 8usize;
                if count_m - first < height { height = count_m - first; }
                let local = tile % (count_n * 8);
                let row = (first + local % height) * 128;
                let column = (local / height) * bn;
                for cycle in 0usize..cycles {
                    #[unroll]
                    for stage in 0usize..stages {
                        let step = cycle * stages + stage;
                        if step < tiles_k {
                            let uses = iteration * ((tiles_k + stages - 1 - stage) / stages) + cycle;
                            if uses > 0 { empty[stage].wait_parity(((uses - 1) & 1) as u32); }
                            full[stage].arrive_and_expect_tx(1u32, comptime!(((128 + bn) * 128) as u32));
                            load_tile(&full[stage], lhs, &mut a.slice_mut(stage * 128 * 128, (stage + 1) * 128 * 128),
                                left_batch as i32, row as i32, (start_k + step * 128) as i32, comptime!(!batch_shape.is_empty()));
                            load_tile(&full[stage], rhs, &mut b.slice_mut(stage * bn * 128, (stage + 1) * bn * 128),
                                right_batch as i32, column as i32, (start_k + step * 128) as i32, comptime!(!batch_shape.is_empty()));
                        }
                    }
                }
                iteration += 1;
                tile += workers as usize;
            }
        }
    } else {
        wgmma::set_max_registers(232u32, true);
        let consumer = (group - 1) as usize;
        let thread = (UNIT_POS % 128) as usize;
        let fragment_row = consumer * 64 + (thread / 32) * 16 + (thread % 32) / 4;
        let pair = (thread % 4) * 2;
        let base = (batch * partitions + partition) * m as usize;
        let mut accumulator = Array::<f32>::new(comptime!(bn / 2));
        let mut tile = RUDA_POS_X as usize;
        let mut iteration = 0usize;
        while tile < tiles {
            let first = tile / (count_n * 8) * 8;
            let mut height = 8usize;
            if count_m - first < height { height = count_m - first; }
            let local = tile % (count_n * 8);
            let row = (first + local % height) * 128;
            let column = (local / height) * bn;
            for cycle in 0usize..cycles {
                #[unroll]
                for stage in 0usize..stages {
                    let step = cycle * stages + stage;
                    if step < tiles_k {
                        let uses = iteration * ((tiles_k + stages - 1 - stage) / stages) + cycle;
                        full[stage].wait_parity((uses & 1) as u32);
                        wgmma::fence();
                        #[unroll]
                        for inner in 0usize..4 {
                            let offset_a = stage * 128 * 128 + consumer * 64 * 128 + inner * 32;
                            let offset_b = stage * bn * 128 + inner * 32;
                            let ad = wgmma::descriptor(&a.slice(offset_a, offset_a + 16));
                            let bd = wgmma::descriptor(&b.slice(offset_b, offset_b + 16));
                            wgmma::mma_fp8(&mut accumulator, ad, bd, step != 0 || inner != 0, comptime!(bn as u32), e5m2_a, e5m2_b);
                        }
                        wgmma::commit();
                        wgmma::wait(1u32);
                        if step > 0 {
                            #[unroll]
                            for prior in 0usize..stages {
                                if comptime!((prior + 1) % stages == stage) { empty[prior].arrive(); }
                            }
                        }
                    }
                }
            }
            wgmma::wait(0u32);
            #[unroll]
            for stage in 0usize..stages {
                if (tiles_k - 1) % stages == stage { empty[stage].arrive(); }
            }
            #[unroll]
            for j in 0usize..comptime!(bn / 8) {
                let col = column + j * 8 + pair;
                if col < n as usize {
                    #[unroll]
                    for upper in 0usize..2 {
                        let r = row + fragment_row + upper * 8;
                        if r < m as usize {
                            let mut result = Vector::<O, Const<2>>::empty();
                            #[unroll]
                            for i in 0usize..2 {
                                let mut value = accumulator[j * 4 + upper * 2 + i];
                                if comptime!(epilogue) {
                                    value = alpha * value;
                                    if comptime!(use_bias) {
                                        value += beta * f32::cast_from(bias[r * bias_row + (col + i) * bias_column]);
                                    }
                                }
                                result[i] = O::cast_from(value);
                            }
                            out[((base + r) * n as usize + col) / 2] = result;
                        }
                    }
                }
            }
            iteration += 1;
            tile += workers as usize;
        }
    }
}
