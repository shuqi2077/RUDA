use ruda_kernel::dsl as kernel_dsl;
use ruda_kernel::{dsl::prelude::*, tensor::RudaTensor};
use ruda_core::tensor::{DType, Metadata};
use super::gemm_policy::TensorCore;

#[ruda]
fn load_tile<I: Float>(barrier: &barrier::Barrier, source: &TensorMap<I, Tiled>, target: &mut SliceMut<I>,
    batch: i32, row: i32, column: i32, #[comptime] batched: bool) {
    if comptime!(batched) { barrier.tma_load_3d(source, target, batch, row, column); }
    else { barrier.tma_load_2d(source, target, row, column); }
}

#[ruda(launch)]
pub fn blackwell_gemm<I: Float, O: Float>(
    lhs: &TensorMap<I, Tiled>, rhs: &TensorMap<I, Tiled>, out: &mut Array<O>, bias: &Array<O>,
    m: u32, n: u32, k: u32, partition_k: u32, workers: u32,
    alpha: f32, beta: f32, bias_row: usize, bias_column: usize,
    #[define(I)] _input: StorageType, #[define(O)] _output: StorageType,
    #[comptime] bn: usize, #[comptime] stages: usize, #[comptime] bf16: bool,
    #[comptime] partitions: usize, #[comptime] epilogue: bool, #[comptime] use_bias: bool,
    #[comptime] batch_shape: Vec<usize>, #[comptime] batch_a: Vec<usize>, #[comptime] batch_b: Vec<usize>,
) {
    let mut a = SharedMemory::<I>::new_aligned(128 * 64 * stages, 1024usize);
    let mut b = SharedMemory::<I>::new_aligned(bn * 64 * stages, 1024usize);
    let mut transpose = SharedMemory::<f32>::new_aligned(128usize * 33, 128usize);
    let mut allocation = SharedMemory::<u32>::new(1usize);
    let mut ready = Sequence::<Shared<barrier::Barrier>>::new();
    let mut complete = Sequence::<Shared<barrier::Barrier>>::new();
    #[unroll]
    for _ in 0usize..stages {
        ready.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
        complete.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
    }
    sync_async_proxy_shared();
    if UNIT_POS < 32 {
        tcgen05::allocate(&mut allocation.slice_mut(0usize, 1usize), bn as u32);
        tcgen05::relinquish();
    }
    sync_ruda();
    let address = allocation[0];
    let count_m = (m as usize + 127) / 128;
    let count_n = (n as usize + bn - 1) / bn;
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
    let tiles_k = span_k / 64;
    let mut tile = RUDA_POS_X as usize;
    let mut tile_iteration = 0usize;
    while tile < count_m * count_n {
        let group = tile / (count_n * 8) * 8;
        let mut height = 8usize;
        if count_m - group < height { height = count_m - group; }
        let local = tile % (count_n * 8);
        let row = (group + local % height) * 128;
        let column = (local / height) * bn;
        if UNIT_POS == 0 {
            for cycle in 0usize..((tiles_k + stages - 1) / stages) {
                #[unroll]
                for stage in 0usize..stages {
                    let step = cycle * stages + stage;
                    if step < tiles_k {
                        if cycle > 0 {
                            let prior = tile_iteration * ((tiles_k + stages - 1 - stage) / stages);
                            complete[stage].wait_parity(((prior + cycle - 1) & 1) as u32);
                        }
                        ready[stage].arrive_and_expect_tx(1u32, ((128 + bn) * 64 * 2) as u32);
                        load_tile(&ready[stage], lhs, &mut a.slice_mut(stage*128*64, (stage+1)*128*64), left_batch as i32, row as i32, (start_k + step*64) as i32, comptime!(!batch_shape.is_empty()));
                        load_tile(&ready[stage], rhs, &mut b.slice_mut(stage*bn*64, (stage+1)*bn*64), right_batch as i32, column as i32, (start_k + step*64) as i32, comptime!(!batch_shape.is_empty()));
                    }
                }
            }
        } else if UNIT_POS == 32 {
            for cycle in 0usize..((tiles_k + stages - 1) / stages) {
                #[unroll]
                for stage in 0usize..stages {
                    let step = cycle * stages + stage;
                    if step < tiles_k {
                        let prior = tile_iteration * ((tiles_k + stages - 1 - stage) / stages);
                        let phase = ((prior + cycle) & 1) as u32;
                        ready[stage].wait_parity(phase);
                        tcgen05::fence(false);
                        #[unroll]
                        for inner in 0usize..4 {
                            let ad = tcgen05::descriptor(&a.slice(stage*128*64 + inner*16, stage*128*64 + inner*16 + 8));
                            let bd = tcgen05::descriptor(&b.slice(stage*bn*64 + inner*16, stage*bn*64 + inner*16 + 8));
                            tcgen05::mma(address, ad, bd, step != 0 || inner != 0, bn as u32, bf16);
                        }
                        tcgen05::commit(&complete[stage]);
                    }
                }
            }
            #[unroll]
            for stage in 0usize..stages {
                if stage < tiles_k {
                    let completed = (tile_iteration + 1) * ((tiles_k + stages - 1 - stage) / stages) - 1;
                    complete[stage].wait_parity((completed & 1) as u32);
                }
            }
            tcgen05::fence(true);
        }
        sync_ruda();
        tcgen05::fence(false);
        #[unroll]
        for chunk in 0usize..(bn / 32) {
            let registers = tcgen05::load(address + ((UNIT_POS / 32 * 32) << 16) + (chunk * 32) as u32);
            #[unroll]
            for component in 0usize..32 {
                transpose[UNIT_POS as usize * 33 + component] = registers[component];
            }
            sync_ruda();
            #[unroll]
            for copy in 0usize..32 {
                let position = UNIT_POS as usize + copy * 128;
                let r = row + position / 32;
                let c = column + chunk * 32 + position % 32;
                if r < m as usize && c < n as usize {
                    let mut value = transpose[(position / 32) * 33 + position % 32];
                    if comptime!(epilogue) {
                        value = alpha * value;
                        if comptime!(use_bias) { value += beta * f32::cast_from(bias[r * bias_row + c * bias_column]); }
                    }
                    out[((batch * partitions + partition) * m as usize + r) * n as usize + c] = O::cast_from(value);
                }
            }
            if comptime!(chunk + 1 == bn / 32) { tcgen05::fence(true); }
            sync_ruda();
        }
        // Each stage completes ceil((tiles_k-stage)/stages) barrier phases per tile.
        tile_iteration += 1;
        tile += workers as usize;
    }
    tcgen05::fence(true);
    sync_ruda();
    if UNIT_POS < 32 { tcgen05::deallocate(address, bn as u32); }
}

/// Persistent warp-specialized SM100 GEMM, `out = alpha * A @ B^T + beta * bias` (epilogue
/// optional), with both operands K-major and 128B-swizzled through TMA.
///
/// Roles (192 threads): warp 0 lane 0 streams A/B stages through TMA, warp 1 lane 0 issues
/// `tcgen05.mma`, warps 2..5 drain TMEM (warp `w` owns TMEM lanes `32 * (w % 4)`). The FP32
/// accumulator is double-buffered in TMEM (2 x `bn` columns), so the epilogue of tile `t`
/// overlaps the main loop of tile `t + 1`. K and M/N tails are zero-filled by TMA, so `k` only
/// needs the 16-byte row alignment TMA requires. Each epilogue thread owns one output row and
/// writes 8-element vectors (`n % 8 == 0`).
#[ruda(launch)]
pub fn blackwell_gemm_ws<I: Float, O: Float>(
    lhs: &TensorMap<I, Tiled>, rhs: &TensorMap<I, Tiled>, out: &mut Array<Vector<O, Const<8>>>, bias: &Array<O>,
    m: u32, n: u32, k: u32, partition_k: u32, workers: u32,
    alpha: f32, beta: f32, bias_row: usize, bias_column: usize,
    #[define(I)] _input: StorageType, #[define(O)] _output: StorageType,
    #[comptime] bn: usize, #[comptime] stages: usize, #[comptime] bf16: bool,
    #[comptime] partitions: usize, #[comptime] epilogue: bool, #[comptime] use_bias: bool,
    #[comptime] batch_shape: Vec<usize>, #[comptime] batch_a: Vec<usize>, #[comptime] batch_b: Vec<usize>,
) {
    let mut a = SharedMemory::<I>::new_aligned(128 * 64 * stages, 1024usize);
    let mut b = SharedMemory::<I>::new_aligned(bn * 64 * stages, 1024usize);
    let mut allocation = SharedMemory::<u32>::new(1usize);
    let mut full = Sequence::<Shared<barrier::Barrier>>::new();
    let mut empty = Sequence::<Shared<barrier::Barrier>>::new();
    #[unroll]
    for _ in 0usize..stages {
        full.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
        empty.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
    }
    let accumulator_full_0 = barrier::Barrier::shared(1u32, UNIT_POS == 0);
    let accumulator_full_1 = barrier::Barrier::shared(1u32, UNIT_POS == 0);
    let accumulator_empty_0 = barrier::Barrier::shared(128u32, UNIT_POS == 0);
    let accumulator_empty_1 = barrier::Barrier::shared(128u32, UNIT_POS == 0);
    sync_async_proxy_shared();
    if UNIT_POS < 32 {
        tcgen05::allocate(&mut allocation.slice_mut(0usize, 1usize), comptime!((2 * bn) as u32));
        tcgen05::relinquish();
    }
    sync_ruda();
    let address = allocation[0];
    let warp = UNIT_POS / 32;
    let lane = UNIT_POS % 32;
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
    if warp == 0u32 {
        if lane == 0u32 {
            let mut tile = RUDA_POS_X as usize;
            let mut iteration = 0usize;
            while tile < tiles {
                let group = tile / (count_n * 8) * 8;
                let mut height = 8usize;
                if count_m - group < height { height = count_m - group; }
                let local = tile % (count_n * 8);
                let row = (group + local % height) * 128;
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
    } else if warp == 1u32 {
        if lane == 0u32 {
            let mut tile = RUDA_POS_X as usize;
            let mut iteration = 0usize;
            while tile < tiles {
                let buffer = iteration % 2;
                let round = iteration / 2;
                if round > 0 {
                    if buffer == 0 { accumulator_empty_0.wait_parity(((round - 1) & 1) as u32); }
                    else { accumulator_empty_1.wait_parity(((round - 1) & 1) as u32); }
                }
                tcgen05::fence(false);
                let target = address + (buffer * bn) as u32;
                for cycle in 0usize..cycles {
                    #[unroll]
                    for stage in 0usize..stages {
                        let step = cycle * stages + stage;
                        if step < tiles_k {
                            let uses = iteration * ((tiles_k + stages - 1 - stage) / stages) + cycle;
                            full[stage].wait_parity((uses & 1) as u32);
                            tcgen05::fence(false);
                            #[unroll]
                            for inner in 0usize..4 {
                                let ad = tcgen05::descriptor(&a.slice(stage * 128 * 64 + inner * 16, stage * 128 * 64 + inner * 16 + 8));
                                let bd = tcgen05::descriptor(&b.slice(stage * bn * 64 + inner * 16, stage * bn * 64 + inner * 16 + 8));
                                tcgen05::mma(target, ad, bd, step != 0 || inner != 0, bn as u32, bf16);
                            }
                            tcgen05::commit(&empty[stage]);
                        }
                    }
                }
                if buffer == 0 { tcgen05::commit(&accumulator_full_0); } else { tcgen05::commit(&accumulator_full_1); }
                iteration += 1;
                tile += workers as usize;
            }
        }
    } else {
        let quadrant = (warp % 4) as usize;
        let mut tile = RUDA_POS_X as usize;
        let mut iteration = 0usize;
        let base = (batch * partitions + partition) * m as usize;
        while tile < tiles {
            let group = tile / (count_n * 8) * 8;
            let mut height = 8usize;
            if count_m - group < height { height = count_m - group; }
            let local = tile % (count_n * 8);
            let row = (group + local % height) * 128 + quadrant * 32 + lane as usize;
            let column = (local / height) * bn;
            let buffer = iteration % 2;
            let round = iteration / 2;
            if buffer == 0 { accumulator_full_0.wait_parity((round & 1) as u32); }
            else { accumulator_full_1.wait_parity((round & 1) as u32); }
            tcgen05::fence(false);
            #[unroll]
            for chunk in 0usize..(bn / 32) {
                let values = tcgen05::load(address + ((quadrant as u32 * 32u32) << 16) + (buffer * bn + chunk * 32) as u32);
                #[unroll]
                for part in 0usize..4 {
                    let col = column + chunk * 32 + part * 8;
                    if row < m as usize && col < n as usize {
                        let mut result = Vector::<O, Const<8>>::empty();
                        #[unroll]
                        for i in 0usize..8 {
                            let mut value = values[part * 8 + i];
                            if comptime!(epilogue) {
                                value = alpha * value;
                                if comptime!(use_bias) {
                                    value += beta * f32::cast_from(bias[row * bias_row + (col + i) * bias_column]);
                                }
                            }
                            result[i] = O::cast_from(value);
                        }
                        out[((base + row) * n as usize + col) / 8] = result;
                    }
                }
            }
            tcgen05::fence(true);
            if buffer == 0 { accumulator_empty_0.arrive(); } else { accumulator_empty_1.arrive(); }
            iteration += 1;
            tile += workers as usize;
        }
    }
    sync_ruda();
    if UNIT_POS < 32 { tcgen05::deallocate(address, comptime!((2 * bn) as u32)); }
}

pub(super) fn batch_layout<R: Runtime>(tensor: &RudaTensor<R>, output_shape: &[usize], transposed: bool)
    -> Option<(usize, usize, Vec<usize>)> {
    let shape = tensor.meta.shape();
    let strides = tensor.meta.strides();
    let rank = shape.len();
    if rank < 2 || rank - 2 > output_shape.len() { return None; }
    let row_axis = rank - 2 + usize::from(transposed);
    let k_axis = rank - 1 - usize::from(transposed);
    let (rows, columns) = (shape[row_axis], shape[k_axis]);
    let row_stride = strides[row_axis];
    if rows == 0 || columns == 0 || strides[k_axis] != 1 || row_stride < columns || row_stride % 8 != 0
        || rows > i32::MAX as usize || columns > i32::MAX as usize
        || (row_stride as u64).checked_mul(2)? >= (1u64 << 40)
        || tensor.handle.offset_start.unwrap_or(0) % 16 != 0 { return None; }
    let mut batch_strides = vec![0; output_shape.len()];
    let padding = output_shape.len() - (rank - 2);
    for axis in 0..rank - 2 {
        if shape[axis] != 1 && shape[axis] != output_shape[padding + axis] { return None; }
        if shape[axis] != 1 { batch_strides[padding + axis] = strides[axis]; }
    }
    let mut unit = 0usize;
    for &stride in &batch_strides {
        let mut remainder = stride;
        while remainder != 0 { let next = unit % remainder; unit = remainder; remainder = next; }
    }
    let matrix_span = (rows - 1).checked_mul(row_stride)?.checked_add(columns)?;
    let matrix_pitch = rows.checked_mul(row_stride)?;
    if unit == 0 { unit = matrix_pitch; }
    if unit < matrix_pitch || unit % 8 != 0 || (unit as u64).checked_mul(2)? >= (1u64 << 40) { return None; }
    let span = output_shape.iter().zip(&batch_strides).try_fold(0usize, |span, (&size, &stride)|
        span.checked_add(size.checked_sub(1)?.checked_mul(stride)?))?;
    if span.checked_add(matrix_span)? > u32::MAX as usize { return None; }
    let planes = span / unit + 1;
    if planes > i32::MAX as usize { return None; }
    for stride in &mut batch_strides { *stride /= unit; }
    Some((planes, unit, batch_strides))
}

/// Output vector width of the warp-specialized asynchronous kernels.
pub(super) fn async_output_width(core: TensorCore) -> usize {
    if core == TensorCore::Blackwell { 8 } else { 2 }
}

fn vector_output<R: Runtime>(out: &RudaTensor<R>, n: usize, width: usize) -> bool {
    n % width == 0 && out.handle.offset_start.unwrap_or(0) % (width * out.dtype.size()) as u64 == 0
}

/// Asynchronous tensor-core GEMM for SM100 (`tcgen05`) and SM90 (`wgmma`) devices. Returns
/// `None` when the layout, shape or device does not qualify, so callers fall back to `mma.sync`.
pub(super) fn prepare_batched<R: Runtime>(lhs: &RudaTensor<R>, rhs: &RudaTensor<R>, out: &RudaTensor<R>,
    epilogue: Option<(RudaTensor<R>, f32, f32)>, allow_split: bool) -> Option<Vec<PreparedKernel<R>>> {
    let client = &out.client;
    let features = &client.features().matmul;
    let core = if features.tcgen05 { TensorCore::Blackwell } else if features.wgmma { TensorCore::Hopper } else { return None };
    let threads = if core == TensorCore::Blackwell { 192 } else { 384 };
    let h = &client.properties().hardware;
    let output_rank = out.meta.num_dims();
    if h.plane_size_min != 32 || h.plane_size_max != 32
        || h.max_units_per_ruda < threads || h.max_ruda_dim.0 < threads || output_rank < 2 { return None; }
    let batch_shape = &out.meta.shape()[..output_rank - 2];
    let (m, n) = (out.meta.shape()[output_rank - 2], out.meta.shape()[output_rank - 1]);
    let k = *lhs.meta.shape().last()?;
    let minimum_m = if core == TensorCore::Blackwell { super::gemm_policy::BLACKWELL_MIN_M } else { super::gemm_policy::HOPPER_MIN_M };
    if m < minimum_m || n < 64 || k == 0 || k % 8 != 0
        || epilogue.is_some() && !batch_shape.is_empty() { return None; }
    // The SM100 legacy kernel covers outputs that cannot use vector stores, but only full K tiles.
    if !vector_output(out, n, async_output_width(core)) && (core == TensorCore::Hopper || k % 64 != 0) { return None; }
    batch_layout(lhs, batch_shape, false)?;
    batch_layout(rhs, batch_shape, true)?;
    let batches = batch_shape.iter().try_fold(1usize, |value, &size| value.checked_mul(size))?;
    if batches == 0 || batches > h.max_ruda_count.1 as usize { return None; }
    let mut plan = super::gemm_policy::plan_for(m, n, k, batches,
        h.num_streaming_multiprocessors.unwrap_or(1) as usize, core, allow_split);
    if !(plan.blackwell || plan.hopper) || plan.shared_bytes() > h.max_shared_memory_size as usize { return None; }
    if out.meta.num_elements().checked_mul(plan.partitions).is_none_or(|size| size > u32::MAX as usize)
        || batches.checked_mul(plan.partitions)? > h.max_ruda_count.2 as usize
        || out.meta.num_elements().div_ceil(256) > h.max_ruda_count.0 as usize { plan.partitions = 1; }
    if out.meta.num_elements() > u32::MAX as usize { return None; }
    let expand = |source: &RudaTensor<R>| {
        let mut tensor = source.clone();
        let rank = source.meta.num_dims();
        let mut shape = batch_shape.to_vec();
        let mut strides = vec![0usize; batch_shape.len()];
        let padding = batch_shape.len() - (rank - 2);
        for axis in 0..rank - 2 {
            if source.meta.shape()[axis] != 1 { strides[padding + axis] = source.meta.strides()[axis]; }
        }
        shape.extend_from_slice(&source.meta.shape()[rank - 2..]);
        strides.extend_from_slice(&source.meta.strides()[rank - 2..]);
        *tensor.meta = Metadata::new(shape, strides);
        tensor
    };
    let lhs = expand(lhs);
    let rhs = expand(rhs);
    Some(if plan.partitions > 1 {
        super::mma_split_k::prepare_plan(lhs, rhs, out.clone(), epilogue, plan)
    } else if plan.hopper {
        vec![super::hopper::prepare(lhs, rhs, out.clone(), epilogue, plan)]
    } else { vec![prepare(lhs, rhs, out.clone(), epilogue, plan)] })
}

/// TMA operands of one asynchronous GEMM launch: K-major `A (m, k)` and `B (n, k)` maps with
/// 128 x 64 and `bn` x 64 boxes (plus a unit plane axis when batched) and the batch decomposition.
pub(super) struct AsyncOperands<R: Runtime> {
    pub(super) left: TensorMapArg<R, Tiled>,
    pub(super) right: TensorMapArg<R, Tiled>,
    pub(super) m: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) batches: usize,
    pub(super) batch_shape: Vec<usize>,
    pub(super) batch_a: Vec<usize>,
    pub(super) batch_b: Vec<usize>,
    pub(super) input: StorageType,
    pub(super) bf16: bool,
}

pub(super) fn async_operands<R: Runtime>(mut lhs: RudaTensor<R>, mut rhs: RudaTensor<R>, bn: usize) -> AsyncOperands<R> {
    let left_rank = lhs.meta.num_dims();
    let right_rank = rhs.meta.num_dims();
    let m = lhs.meta.shape()[left_rank - 2];
    let k = lhs.meta.shape()[left_rank - 1];
    let n = rhs.meta.shape()[right_rank - 1];
    let batch_rank = left_rank.max(right_rank) - 2;
    let mut batch_shape = vec![1usize; batch_rank];
    for tensor in [&lhs, &rhs] {
        let rank = tensor.meta.num_dims() - 2;
        for axis in 0..rank { batch_shape[batch_rank - rank + axis] = batch_shape[batch_rank - rank + axis].max(tensor.meta.shape()[axis]); }
    }
    let (planes_a, stride_a, batch_a) = batch_layout(&lhs, &batch_shape, false).expect("validated asynchronous GEMM lhs layout");
    let (planes_b, stride_b, batch_b) = batch_layout(&rhs, &batch_shape, true).expect("validated asynchronous GEMM rhs layout");
    let batches = batch_shape.iter().product::<usize>();
    let left_stride = lhs.meta.strides()[left_rank - 2];
    let right_stride = rhs.meta.strides()[right_rank - 1];
    let mut tile_a = vec![128, 64];
    let mut tile_b = vec![bn, 64];
    if batch_rank == 0 {
        *lhs.meta = Metadata::new([m, k], [left_stride, 1]);
        *rhs.meta = Metadata::new([n, k], [right_stride, 1]);
    } else {
        *lhs.meta = Metadata::new([planes_a, m, k], [stride_a, left_stride, 1]);
        *rhs.meta = Metadata::new([planes_b, n, k], [stride_b, right_stride, 1]);
        tile_a.insert(0, 1); tile_b.insert(0, 1);
    }
    let input: StorageType = lhs.dtype.into();
    let bf16 = lhs.dtype == DType::BF16;
    let left = TensorMapArg::<R, Tiled>::new(TiledArgs {tile_size: tile_a.into()}, lhs.into_tensor_arg(), input)
        .with_swizzle(TensorMapSwizzle::B128);
    let right = TensorMapArg::<R, Tiled>::new(TiledArgs {tile_size: tile_b.into()}, rhs.into_tensor_arg(), input)
        .with_swizzle(TensorMapSwizzle::B128);
    AsyncOperands { left, right, m, n, k, batches, batch_shape, batch_a, batch_b, input, bf16 }
}

/// Split-K partition length in K elements (a multiple of the 64-element stage).
pub(super) fn async_partition_k(k: usize, partitions: usize) -> usize {
    k.div_ceil(64).div_ceil(partitions.max(1)) * 64
}

pub(super) fn prepare<R: Runtime>(lhs: RudaTensor<R>, rhs: RudaTensor<R>, out: RudaTensor<R>,
    epilogue: Option<(RudaTensor<R>, f32, f32)>, plan: super::gemm_policy::GemmPlan) -> PreparedKernel<R> {
    let operands = async_operands(lhs, rhs, plan.bn);
    let AsyncOperands { left, right, m, n, k, batches, batch_shape, batch_a, batch_b, input, bf16 } = operands;
    let client = out.client.clone();
    let sms = client.properties().hardware.num_streaming_multiprocessors.unwrap_or(1) as usize;
    let workers = (m.div_ceil(128) * n.div_ceil(plan.bn)).min(sms.max(1));
    let output: StorageType = out.dtype.into();
    let vector = vector_output(&out, n, 8);
    let has_epilogue = epilogue.is_some();
    let (bias, alpha, beta) = epilogue.unwrap_or_else(|| (out.clone(), 1.0, 0.0));
    let (bias_row, bias_column) = (bias.meta.strides()[0], bias.meta.strides()[1]);
    let count = RudaCount::Static(workers as u32, batches as u32, plan.partitions as u32);
    if vector {
        blackwell_gemm_ws::prepare::<R>(&client, count, RudaDim::new_1d(192), left, right,
            out.into_array_arg(), bias.into_array_arg(),
            m as u32, n as u32, k as u32, async_partition_k(k, plan.partitions) as u32, workers as u32,
            alpha, beta, bias_row, bias_column, input, output, plan.bn, plan.stages, bf16,
            plan.partitions, has_epilogue, has_epilogue && beta != 0.0, batch_shape, batch_a, batch_b)
    } else {
        // Scalar-store fallback for widths that are not a multiple of eight (K % 64 == 0).
        blackwell_gemm::prepare::<R>(&client, count, RudaDim::new_1d(128), left, right,
            out.into_array_arg(), bias.into_array_arg(),
            m as u32, n as u32, k as u32, (k / plan.partitions) as u32, workers as u32,
            alpha, beta, bias_row, bias_column, input, output, plan.bn, 3, bf16,
            plan.partitions, has_epilogue, has_epilogue && beta != 0.0, batch_shape, batch_a, batch_b)
    }
}

/// Persistent warp-specialized SM100/SM103 FP8 GEMM (`E4M3` / `E5M2`) with double-buffered TMEM
/// accumulators (`2 x bn` columns) and 128B-swizzled TMA (`128 x 128` A and `bn x 128` B tiles).
///
/// Warp 0 lane 0 streams 128-element K stages via TMA, warp 1 lane 0 issues four `tcgen05.mma`
/// `kind::f8f6f4` (`k32`) instructions per stage, and warps 2..5 drain the completed TMEM buffer
/// concurrently with the next tile's main loop while applying `alpha` (`scale_a * scale_b`) and
/// optional `beta * bias`.
#[ruda(launch)]
pub fn blackwell_fp8_gemm_ws<A: Float, B: Float, O: Float>(
    lhs: &TensorMap<A, Tiled>, rhs: &TensorMap<B, Tiled>, out: &mut Array<Vector<O, Const<8>>>, bias: &Array<O>,
    m: u32, n: u32, k: u32, partition_k: u32, workers: u32,
    alpha: f32, beta: f32, bias_row: usize, bias_column: usize,
    #[define(A)] _lhs_ty: StorageType, #[define(B)] _rhs_ty: StorageType, #[define(O)] _output: StorageType,
    #[comptime] bn: usize, #[comptime] stages: usize, #[comptime] e5m2_a: bool, #[comptime] e5m2_b: bool,
    #[comptime] partitions: usize, #[comptime] epilogue: bool, #[comptime] use_bias: bool,
    #[comptime] batch_shape: Vec<usize>, #[comptime] batch_a: Vec<usize>, #[comptime] batch_b: Vec<usize>,
) {
    let mut a = SharedMemory::<A>::new_aligned(128 * 128 * stages, 1024usize);
    let mut b = SharedMemory::<B>::new_aligned(bn * 128 * stages, 1024usize);
    let mut allocation = SharedMemory::<u32>::new(1usize);
    let mut full = Sequence::<Shared<barrier::Barrier>>::new();
    let mut empty = Sequence::<Shared<barrier::Barrier>>::new();
    #[unroll]
    for _ in 0usize..stages {
        full.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
        empty.push(barrier::Barrier::shared(1u32, UNIT_POS == 0));
    }
    let accumulator_full_0 = barrier::Barrier::shared(1u32, UNIT_POS == 0);
    let accumulator_full_1 = barrier::Barrier::shared(1u32, UNIT_POS == 0);
    let accumulator_empty_0 = barrier::Barrier::shared(128u32, UNIT_POS == 0);
    let accumulator_empty_1 = barrier::Barrier::shared(128u32, UNIT_POS == 0);
    sync_async_proxy_shared();
    if UNIT_POS < 32 {
        tcgen05::allocate(&mut allocation.slice_mut(0usize, 1usize), comptime!((2 * bn) as u32));
        tcgen05::relinquish();
    }
    sync_ruda();
    let address = allocation[0];
    let warp = UNIT_POS / 32;
    let lane = UNIT_POS % 32;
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
    if warp == 0u32 {
        if lane == 0u32 {
            let mut tile = RUDA_POS_X as usize;
            let mut iteration = 0usize;
            while tile < tiles {
                let group = tile / (count_n * 8) * 8;
                let mut height = 8usize;
                if count_m - group < height { height = count_m - group; }
                let local = tile % (count_n * 8);
                let row = (group + local % height) * 128;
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
    } else if warp == 1u32 {
        if lane == 0u32 {
            let mut tile = RUDA_POS_X as usize;
            let mut iteration = 0usize;
            while tile < tiles {
                let buffer = iteration % 2;
                let round = iteration / 2;
                if round > 0 {
                    if buffer == 0 { accumulator_empty_0.wait_parity(((round - 1) & 1) as u32); }
                    else { accumulator_empty_1.wait_parity(((round - 1) & 1) as u32); }
                }
                tcgen05::fence(false);
                let target = address + (buffer * bn) as u32;
                for cycle in 0usize..cycles {
                    #[unroll]
                    for stage in 0usize..stages {
                        let step = cycle * stages + stage;
                        if step < tiles_k {
                            let uses = iteration * ((tiles_k + stages - 1 - stage) / stages) + cycle;
                            full[stage].wait_parity((uses & 1) as u32);
                            tcgen05::fence(false);
                            #[unroll]
                            for inner in 0usize..4 {
                                let ad = tcgen05::descriptor(&a.slice(stage * 128 * 128 + inner * 32, stage * 128 * 128 + inner * 32 + 16));
                                let bd = tcgen05::descriptor(&b.slice(stage * bn * 128 + inner * 32, stage * bn * 128 + inner * 32 + 16));
                                tcgen05::mma_fp8(target, ad, bd, step != 0 || inner != 0, bn as u32, e5m2_a, e5m2_b);
                            }
                            tcgen05::commit(&empty[stage]);
                        }
                    }
                }
                if buffer == 0 { tcgen05::commit(&accumulator_full_0); } else { tcgen05::commit(&accumulator_full_1); }
                iteration += 1;
                tile += workers as usize;
            }
        }
    } else {
        let quadrant = (warp % 4) as usize;
        let mut tile = RUDA_POS_X as usize;
        let mut iteration = 0usize;
        let base = (batch * partitions + partition) * m as usize;
        while tile < tiles {
            let group = tile / (count_n * 8) * 8;
            let mut height = 8usize;
            if count_m - group < height { height = count_m - group; }
            let local = tile % (count_n * 8);
            let row = (group + local % height) * 128 + quadrant * 32 + lane as usize;
            let column = (local / height) * bn;
            let buffer = iteration % 2;
            let round = iteration / 2;
            if buffer == 0 { accumulator_full_0.wait_parity((round & 1) as u32); }
            else { accumulator_full_1.wait_parity((round & 1) as u32); }
            tcgen05::fence(false);
            #[unroll]
            for chunk in 0usize..(bn / 32) {
                let values = tcgen05::load(address + ((quadrant as u32 * 32u32) << 16) + (buffer * bn + chunk * 32) as u32);
                #[unroll]
                for part in 0usize..4 {
                    let col = column + chunk * 32 + part * 8;
                    if row < m as usize && col < n as usize {
                        let mut result = Vector::<O, Const<8>>::empty();
                        #[unroll]
                        for i in 0usize..8 {
                            let mut value = values[part * 8 + i];
                            if comptime!(epilogue) {
                                value = alpha * value;
                                if comptime!(use_bias) {
                                    value += beta * f32::cast_from(bias[row * bias_row + (col + i) * bias_column]);
                                }
                            }
                            result[i] = O::cast_from(value);
                        }
                        out[((base + row) * n as usize + col) / 8] = result;
                    }
                }
            }
            tcgen05::fence(true);
            if buffer == 0 { accumulator_empty_0.arrive(); } else { accumulator_empty_1.arrive(); }
            iteration += 1;
            tile += workers as usize;
        }
    }
    sync_ruda();
    if UNIT_POS < 32 { tcgen05::deallocate(address, comptime!((2 * bn) as u32)); }
}

fn fp8_batch_layout<R: Runtime>(tensor: &RudaTensor<R>, output_shape: &[usize], transposed: bool)
    -> Option<(usize, usize, Vec<usize>)> {
    let shape = tensor.meta.shape();
    let strides = tensor.meta.strides();
    let rank = shape.len();
    if rank < 2 || rank - 2 > output_shape.len() { return None; }
    let row_axis = rank - 2 + usize::from(transposed);
    let k_axis = rank - 1 - usize::from(transposed);
    let (rows, columns) = (shape[row_axis], shape[k_axis]);
    let row_stride = strides[row_axis];
    // 1-byte FP8 TMA requires 16-byte row-stride alignment (`row_stride % 16 == 0`).
    if rows == 0 || columns == 0 || strides[k_axis] != 1 || row_stride < columns || row_stride % 16 != 0
        || rows > i32::MAX as usize || columns > i32::MAX as usize
        || (row_stride as u64) >= (1u64 << 40)
        || tensor.handle.offset_start.unwrap_or(0) % 16 != 0 { return None; }
    let mut batch_strides = vec![0; output_shape.len()];
    let padding = output_shape.len() - (rank - 2);
    for axis in 0..rank - 2 {
        if shape[axis] != 1 && shape[axis] != output_shape[padding + axis] { return None; }
        if shape[axis] != 1 { batch_strides[padding + axis] = strides[axis]; }
    }
    let mut unit = 0usize;
    for &stride in &batch_strides {
        let mut remainder = stride;
        while remainder != 0 { let next = unit % remainder; unit = remainder; remainder = next; }
    }
    let matrix_span = (rows - 1).checked_mul(row_stride)?.checked_add(columns)?;
    let matrix_pitch = rows.checked_mul(row_stride)?;
    if unit == 0 { unit = matrix_pitch; }
    if unit < matrix_pitch || unit % 16 != 0 || (unit as u64) >= (1u64 << 40) { return None; }
    let span = output_shape.iter().zip(&batch_strides).try_fold(0usize, |span, (&size, &stride)|
        span.checked_add(size.checked_sub(1)?.checked_mul(stride)?))?;
    if span.checked_add(matrix_span)? > u32::MAX as usize { return None; }
    let planes = span / unit + 1;
    if planes > i32::MAX as usize { return None; }
    for stride in &mut batch_strides { *stride /= unit; }
    Some((planes, unit, batch_strides))
}

/// Prepare an asynchronous SM90 (`wgmma`) or SM100/SM103 (`tcgen05`) FP8 GEMM (`E4M3` / `E5M2`)
/// with fused dequantization scale (`scale_ab = scale_a * scale_b`) and optional bias epilogue.
/// Returns `None` when the device, alignment, or shape does not qualify.
pub fn prepare_fp8_async_gemm<R: Runtime>(
    lhs: &RudaTensor<R>,
    rhs: &RudaTensor<R>,
    out: &RudaTensor<R>,
    scale_ab: f32,
    bias: Option<(&RudaTensor<R>, f32)>,
) -> Option<PreparedKernel<R>> {
    use ruda_core::ir::{ElemType, FloatKind};
    let lhs_elem = StorageType::from(lhs.dtype).elem_type();
    let rhs_elem = StorageType::from(rhs.dtype).elem_type();
    let e5m2_a = match lhs_elem {
        ElemType::Float(FloatKind::E4M3) => false,
        ElemType::Float(FloatKind::E5M2) => true,
        _ => return None,
    };
    let e5m2_b = match rhs_elem {
        ElemType::Float(FloatKind::E4M3) => false,
        ElemType::Float(FloatKind::E5M2) => true,
        _ => return None,
    };
    if !matches!(out.dtype, DType::F16 | DType::BF16 | DType::F32) {
        return None;
    }
    let client = &out.client;
    let features = &client.features().matmul;
    let core = if features.tcgen05 {
        TensorCore::Blackwell
    } else if features.wgmma {
        TensorCore::Hopper
    } else {
        return None;
    };
    let threads = if core == TensorCore::Blackwell { 192 } else { 384 };
    let h = &client.properties().hardware;
    let output_rank = out.meta.num_dims();
    if h.plane_size_min != 32 || h.plane_size_max != 32
        || h.max_units_per_ruda < threads || h.max_ruda_dim.0 < threads || output_rank < 2 {
        return None;
    }
    let batch_shape = &out.meta.shape()[..output_rank - 2];
    let (m, n) = (out.meta.shape()[output_rank - 2], out.meta.shape()[output_rank - 1]);
    let k = *lhs.meta.shape().last()?;
    let min_m = if core == TensorCore::Blackwell {
        super::gemm_policy::BLACKWELL_MIN_M
    } else {
        super::gemm_policy::HOPPER_MIN_M
    };
    if m < min_m || n < 64 || k == 0 || k % 16 != 0
        || (bias.is_some() && !batch_shape.is_empty())
        || !vector_output(out, n, async_output_width(core))
        || out.meta.num_elements() > u32::MAX as usize {
        return None;
    }
    fp8_batch_layout(lhs, batch_shape, false)?;
    fp8_batch_layout(rhs, batch_shape, true)?;
    let batches = batch_shape.iter().try_fold(1usize, |v, &s| v.checked_mul(s))?;
    if batches == 0 || batches > h.max_ruda_count.1 as usize { return None; }
    let sms = h.num_streaming_multiprocessors.unwrap_or(1) as usize;
    let plan = super::gemm_policy::plan_for(m, n, k.div_ceil(2), batches, sms, core, false);
    if !(plan.blackwell || plan.hopper) || plan.shared_bytes() > h.max_shared_memory_size as usize {
        return None;
    }
    let expand = |source: &RudaTensor<R>| {
        let mut tensor = source.clone();
        let rank = source.meta.num_dims();
        let mut shape = batch_shape.to_vec();
        let mut strides = vec![0usize; batch_shape.len()];
        let padding = batch_shape.len() - (rank - 2);
        for axis in 0..rank - 2 {
            if source.meta.shape()[axis] != 1 { strides[padding + axis] = source.meta.strides()[axis]; }
        }
        shape.extend_from_slice(&source.meta.shape()[rank - 2..]);
        strides.extend_from_slice(&source.meta.strides()[rank - 2..]);
        *tensor.meta = Metadata::new(shape, strides);
        tensor
    };
    let mut lhs_exp = expand(lhs);
    let mut rhs_exp = expand(rhs);
    let left_rank = lhs_exp.meta.num_dims();
    let right_rank = rhs_exp.meta.num_dims();
    let batch_rank = batch_shape.len();
    let (planes_a, stride_a, batch_a) = fp8_batch_layout(&lhs_exp, batch_shape, false)?;
    let (planes_b, stride_b, batch_b) = fp8_batch_layout(&rhs_exp, batch_shape, true)?;
    let left_stride = lhs_exp.meta.strides()[left_rank - 2];
    let right_stride = rhs_exp.meta.strides()[right_rank - 1];
    let mut tile_a = vec![128, 128];
    let mut tile_b = vec![plan.bn, 128];
    if batch_rank == 0 {
        *lhs_exp.meta = Metadata::new([m, k], [left_stride, 1]);
        *rhs_exp.meta = Metadata::new([n, k], [right_stride, 1]);
    } else {
        *lhs_exp.meta = Metadata::new([planes_a, m, k], [stride_a, left_stride, 1]);
        *rhs_exp.meta = Metadata::new([planes_b, n, k], [stride_b, right_stride, 1]);
        tile_a.insert(0, 1);
        tile_b.insert(0, 1);
    }
    let lhs_ty: StorageType = lhs.dtype.into();
    let rhs_ty: StorageType = rhs.dtype.into();
    let out_ty: StorageType = out.dtype.into();
    let left = TensorMapArg::<R, Tiled>::new(TiledArgs { tile_size: tile_a.into() }, lhs_exp.into_tensor_arg(), lhs_ty)
        .with_swizzle(TensorMapSwizzle::B128);
    let right = TensorMapArg::<R, Tiled>::new(TiledArgs { tile_size: tile_b.into() }, rhs_exp.into_tensor_arg(), rhs_ty)
        .with_swizzle(TensorMapSwizzle::B128);
    let workers = (m.div_ceil(128) * n.div_ceil(plan.bn)).min(sms.max(1));
    let use_bias = bias.is_some_and(|(_, b)| b != 0.0);
    let has_epilogue = scale_ab != 1.0 || use_bias;
    let (bias_tensor, beta) = match bias {
        Some((b, beta)) => (b.clone(), beta),
        None => (out.clone(), 0.0),
    };
    let (bias_row, bias_column) = (bias_tensor.meta.strides()[0], bias_tensor.meta.strides()[1]);
    let count = RudaCount::Static(workers as u32, batches as u32, 1);
    let partition_k = k.div_ceil(128) * 128;
    let batch_vec = batch_shape.to_vec();
    Some(if core == TensorCore::Hopper {
        super::hopper::hopper_fp8_gemm::prepare::<R>(
            client, count, RudaDim::new_1d(384), left, right,
            out.clone().into_array_arg(), bias_tensor.into_array_arg(),
            m as u32, n as u32, k as u32, partition_k as u32, workers as u32,
            scale_ab, beta, bias_row, bias_column, lhs_ty, rhs_ty, out_ty,
            plan.bn, plan.stages, e5m2_a, e5m2_b, 1, has_epilogue, use_bias,
            batch_vec, batch_a, batch_b,
        )
    } else {
        blackwell_fp8_gemm_ws::prepare::<R>(
            client, count, RudaDim::new_1d(192), left, right,
            out.clone().into_array_arg(), bias_tensor.into_array_arg(),
            m as u32, n as u32, k as u32, partition_k as u32, workers as u32,
            scale_ab, beta, bias_row, bias_column, lhs_ty, rhs_ty, out_ty,
            plan.bn, plan.stages, e5m2_a, e5m2_b, 1, has_epilogue, use_bias,
            batch_vec, batch_a, batch_b,
        )
    })
}

