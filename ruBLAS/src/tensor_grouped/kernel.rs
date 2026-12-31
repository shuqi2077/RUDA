use ruda_core::{ir::features::Plane, tensor::DType};
use ruda_kernel::dsl as kernel_dsl;
use ruda_kernel::{dsl::prelude::*, tensor::RudaTensor};

#[ruda(launch)]
pub(super) fn warp_grouped_nt_vector<F: Float, N: Size>(
    input: &Array<Vector<F, N>>,
    weights: &Array<Vector<F, N>>,
    row_experts: &Array<u32>,
    output: &mut Array<F>,
    experts: u32,
    columns: u32,
    k_vectors: u32,
    rows: u32,
    #[define(F)] _dtype: StorageType,
) {
    let column = RUDA_POS_X * 4 + UNIT_POS_Y;
    let row = RUDA_POS_Y;
    let lane = UNIT_POS_X;
    if row >= rows {
        terminate!();
    }
    let expert = row_experts[row as usize];
    let mut acc: Vector<f32, N> = Vector::new(0.0f32);
    if expert < experts && column < columns {
        let in_base = (row * k_vectors) as usize;
        let w_base = (expert as usize * columns as usize + column as usize) * k_vectors as usize;
        let mut pos = lane as usize;
        let kv = k_vectors as usize;
        while pos < kv {
            let a = Vector::<f32, N>::cast_from(input[in_base + pos]);
            let b = Vector::<f32, N>::cast_from(weights[w_base + pos]);
            acc = fma(a, b, acc);
            pos += 32;
        }
    }
    let mut sum = f32::cast_from(plane_sum(Vector::vector_sum(acc)));
    if lane == 0 && column < columns {
        if expert >= experts {
            sum = 0.0f32;
        }
        output[(row * columns + column) as usize] = F::cast_from(sum);
    }
}

#[ruda(launch)]
pub(super) fn warp_grouped_nt<F: Float>(
    input: &Array<F>,
    weights: &Array<F>,
    row_experts: &Array<u32>,
    output: &mut Array<F>,
    experts: u32,
    columns: u32,
    inner: u32,
    rows: u32,
    #[define(F)] _dtype: StorageType,
) {
    let column = RUDA_POS_X * 4 + UNIT_POS_Y;
    let row = RUDA_POS_Y;
    let lane = UNIT_POS_X;
    if row >= rows {
        terminate!();
    }
    let expert = row_experts[row as usize];
    let mut sum = 0.0f32;
    if expert < experts && column < columns {
        let in_base = row as usize * inner as usize;
        let w_base = (expert as usize * columns as usize + column as usize) * inner as usize;
        let mut pos = lane as usize;
        let k_usize = inner as usize;
        while pos < k_usize {
            let a = f32::cast_from(input[in_base + pos]);
            let b = f32::cast_from(weights[w_base + pos]);
            sum = fma(a, b, sum);
            pos += 32;
        }
    }
    let mut total = plane_sum(sum);
    if lane == 0 && column < columns {
        if expert >= experts {
            total = 0.0f32;
        }
        output[(row * columns + column) as usize] = F::cast_from(total);
    }
}

pub(super) fn warp_grouped_supported<R: Runtime>(
    input: &RudaTensor<R>, rows: usize, columns: usize,
) -> bool {
    let hw = &input.client.properties().hardware;
    matches!(input.dtype, DType::F16 | DType::BF16 | DType::F32)
        && rows > 0
        && columns > 0
        && hw.plane_size_min == 32
        && hw.plane_size_max == 32
        && input.client.features().plane.contains(Plane::Ops)
        && hw.max_units_per_ruda >= 128
        && hw.max_ruda_dim.0 >= 32
        && hw.max_ruda_dim.1 >= 4
        && columns.div_ceil(4) <= hw.max_ruda_count.0 as usize
        && rows <= hw.max_ruda_count.1 as usize
}

pub(super) fn prepare_warp_grouped_nt<R: Runtime>(
    input: &RudaTensor<R>,
    weights: &RudaTensor<R>,
    row_experts: &RudaTensor<R>,
    output: &RudaTensor<R>,
    experts: usize,
    columns: usize,
    inner: usize,
    rows: usize,
) -> PreparedKernel<R> {
    let vector_size = if input.dtype == DType::F32 { 4usize } else { 8usize };
    let aligned = inner % vector_size == 0
        && [input, weights].iter().all(|x| {
            x.handle.offset_start.unwrap_or(0) % (vector_size * x.dtype.size()) as u64 == 0
        });
    let grid = RudaCount::Static(columns.div_ceil(4) as u32, rows as u32, 1);
    let dim = RudaDim::new_2d(32, 4);
    if aligned {
        warp_grouped_nt_vector::prepare::<R>(
            &input.client,
            grid,
            dim,
            vector_size,
            input.clone().into_array_arg(),
            weights.clone().into_array_arg(),
            row_experts.clone().into_array_arg(),
            output.clone().into_array_arg(),
            experts as u32,
            columns as u32,
            (inner / vector_size) as u32,
            rows as u32,
            input.dtype.into(),
        )
    } else {
        warp_grouped_nt::prepare::<R>(
            &input.client,
            grid,
            dim,
            input.clone().into_array_arg(),
            weights.clone().into_array_arg(),
            row_experts.clone().into_array_arg(),
            output.clone().into_array_arg(),
            experts as u32,
            columns as u32,
            inner as u32,
            rows as u32,
            input.dtype.into(),
        )
    }
}

#[ruda(launch)]
pub(super) fn grouped_nt<F: Float>(
    input: &Array<F>,
    weights: &Array<F>,
    row_experts: &Array<u32>,
    output: &mut Array<F>,
    experts: u32,
    columns: u32,
    inner: u32,
    #[define(F)] _dtype: StorageType,
) {
    let position = ABSOLUTE_POS;
    if position >= output.len() {
        terminate!();
    }
    let row = position / columns as usize;
    let column = position % columns as usize;
    let expert = row_experts[row];
    let mut sum = 0.0f32;
    if expert < experts {
        let mut i = 0usize;
        while i < inner as usize {
            let a = f32::cast_from(input[row * inner as usize + i]);
            let b = f32::cast_from(
                weights[(expert as usize * columns as usize + column) * inner as usize + i],
            );
            sum += a * b;
            i += 1;
        }
    }
    output[position] = F::cast_from(sum);
}

/// dInput for Y[m,n] = sum_k X[m,k] * W[expert(m),n,k].
#[ruda(launch)]
pub(super) fn grouped_nt_dinput<F: Float>(
    grad: &Array<F>, weights: &Array<F>, row_experts: &Array<u32>, dinput: &mut Array<F>,
    experts: u32, columns: u32, inner: u32, #[define(F)] _dtype: StorageType,
) {
    let position = ABSOLUTE_POS;
    if position >= dinput.len() { terminate!(); }
    let row = position / inner as usize;
    let k = position % inner as usize;
    let expert = row_experts[row];
    let mut sum = 0.0f32;
    if expert < experts {
        let mut n = 0usize;
        while n < columns as usize {
            sum = fma(f32::cast_from(grad[row * columns as usize + n]),
                      f32::cast_from(weights[(expert as usize * columns as usize + n) * inner as usize + k]), sum);
            n += 1;
        }
    }
    dinput[position] = F::cast_from(sum);
}

/// Deterministic FP32 dWeight for segmented grouped GEMM. One output element
/// owns one (expert,n,k) and reduces only that expert's contiguous token range,
/// avoiding atomics and preserving FP32 accumulation for low-precision weights.
#[ruda(launch)]
pub(super) fn grouped_nt_dweight<F: Float>(
    input: &Array<F>, grad: &Array<F>, offsets: &Array<u32>, dweight: &mut Array<f32>,
    experts: u32, columns: u32, inner: u32, #[define(F)] _dtype: StorageType,
) {
    let position = ABSOLUTE_POS;
    if position >= dweight.len() { terminate!(); }
    let k = position % inner as usize;
    let q = position / inner as usize;
    let n = q % columns as usize;
    let expert = q / columns as usize;
    if expert >= experts as usize { terminate!(); }
    let begin = offsets[expert] as usize;
    let end = offsets[expert + 1] as usize;
    let mut sum = 0.0f32;
    let mut row = begin;
    while row < end {
        sum = fma(f32::cast_from(grad[row * columns as usize + n]),
                  f32::cast_from(input[row * inner as usize + k]), sum);
        row += 1;
    }
    dweight[position] = sum;
}
