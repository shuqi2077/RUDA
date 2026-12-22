//! Graph-capturable Paged KV Cache write (`op 223`) and Warp-Parallel Online-Softmax
//! Paged GQA Decode Attention (`op 224`) kernels for dynamic-length `StaticGraph` inference.
//!
//! Consumes a 16-word `int64` (`[u64; 16]`) Paged KV Pool GPU descriptor tensor (`kv_desc`):
//! - `[0]`: magic `0x5255_4441_504B_5631` (`"RUDAPKV1"`)
//! - `[1]`: `k_pool_ptr` (`[num_pages, page_size, local_kv_heads, head_dim]` of `F`)
//! - `[2]`: `v_pool_ptr` (`[num_pages, page_size, local_kv_heads, head_dim]` of `F`)
//! - `[3]`: `block_table_ptr` (`[max_batch, max_blocks_per_seq]` of `i32`)
//! - `[4]`: `seq_lens_ptr` (`[max_batch]` of `i32`, total KV length incl. current `S` tokens; `<= 0` = padded inactive row)
//! - `[5]`: `num_pages`
//! - `[6]`: `page_size`
//! - `[7]`: `max_blocks_per_seq`
//! - `[8]`: `local_kv_heads`
//! - `[9]`: `head_dim` (`1..=256`)
//! - `[10]`: `max_batch`
//! - `[11]`: `error_counter` (incremented on invalid descriptor/bounds)
//! - `[12]`: `dtype_code` (`0 = f32`, `1 = f16`, `2 = bf16`)

use super::*;
use super::graph_contract::NodeSpec;

#[ruda(launch)]
pub fn paged_kv_write_kernel<F: Float + RudaElement>(
    k_new: &Array<F>,
    v_new: &Array<F>,
    kv_desc: &mut Array<u64>,
    ack_out: &mut Array<F>,
    batch: u32,
    kv_heads: u32,
    seq_len: u32,
    head_dim: u32,
    expected_dtype: u32,
) {
    let bid = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;

    if bid == 0usize && tid == 0usize {
        ack_out[0] = F::cast_from(0.0f32);
    }

    let magic = kv_desc[0];
    let k_ptr = kv_desc[1];
    let v_ptr = kv_desc[2];
    let bt_ptr = kv_desc[3];
    let sl_ptr = kv_desc[4];
    let num_pages = kv_desc[5] as usize;
    let page_size = kv_desc[6] as usize;
    let max_blocks = kv_desc[7] as usize;
    let pool_kv_heads = kv_desc[8] as usize;
    let pool_hd = kv_desc[9] as usize;
    let max_batch = kv_desc[10] as usize;
    let pool_dtype = kv_desc[12] as u32;

    let b_cnt = batch as usize;
    let h_cnt = kv_heads as usize;
    let s_cnt = seq_len as usize;
    let hd = head_dim as usize;

    let valid = magic == 0x5255_4441_504B_5631u64
        && k_ptr != 0u64
        && v_ptr != 0u64
        && bt_ptr != 0u64
        && sl_ptr != 0u64
        && num_pages > 0usize
        && page_size > 0usize
        && max_blocks > 0usize
        && pool_kv_heads == h_cnt
        && pool_hd == hd
        && hd >= 1usize
        && hd <= 256usize
        && b_cnt <= max_batch
        && pool_dtype == expected_dtype;

    if !valid {
        if bid == 0usize && tid == 0usize {
            kv_desc[11] = kv_desc[11] + 1u64;
        }
    } else if bid < b_cnt * h_cnt * s_cnt {
        let s_idx = bid % s_cnt;
        let tmp = bid / s_cnt;
        let h_idx = tmp % h_cnt;
        let b_idx = tmp / h_cnt;

        let total_len_i32 = ValuePtr::<i32, GlobalSpace>::from_native(sl_ptr)
            .offset(b_idx)
            .load();
        if total_len_i32 > 0i32 {
            let total_len = total_len_i32 as usize;
            if total_len < s_cnt {
                if tid == 0usize {
                    kv_desc[11] = kv_desc[11] + 1u64;
                }
            } else {
                let token_pos = (total_len - s_cnt) + s_idx;
                let logical_blk = token_pos / page_size;
                let page_off = token_pos % page_size;
                if logical_blk >= max_blocks {
                    if tid == 0usize {
                        kv_desc[11] = kv_desc[11] + 1u64;
                    }
                } else {
                    let phys_page_i32 = ValuePtr::<i32, GlobalSpace>::from_native(bt_ptr)
                        .offset(b_idx * max_blocks + logical_blk)
                        .load();
                    if phys_page_i32 < 0i32 || (phys_page_i32 as usize) >= num_pages {
                        if tid == 0usize {
                            kv_desc[11] = kv_desc[11] + 1u64;
                        }
                    } else {
                        let phys_page = phys_page_i32 as usize;
                        let dst_base =
                            (((phys_page * page_size) + page_off) * h_cnt + h_idx) * hd;
                        let src_base = (((b_idx * h_cnt) + h_idx) * s_cnt + s_idx) * hd;
                        let k_pool = ValuePtr::<F, GlobalSpace, ReadWrite>::from_native(k_ptr);
                        let v_pool = ValuePtr::<F, GlobalSpace, ReadWrite>::from_native(v_ptr);
                        let mut d = tid;
                        while d < hd {
                            k_pool.offset(dst_base + d).store(k_new[src_base + d]);
                            v_pool.offset(dst_base + d).store(v_new[src_base + d]);
                            d += 128usize;
                        }
                    }
                }
            }
        }
    }
}

#[ruda(launch)]
pub fn paged_decode_attention_kernel<F: Float + RudaElement>(
    q: &Array<F>,
    kv_desc: &mut Array<u64>,
    out: &mut Array<F>,
    batch: u32,
    q_heads: u32,
    seq_len: u32,
    head_dim: u32,
    scale: f32,
    expected_dtype: u32,
) {
    let bid = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    let warp_id = tid / 32usize;
    let lane = tid % 32usize;

    let magic = kv_desc[0];
    let k_ptr = kv_desc[1];
    let v_ptr = kv_desc[2];
    let bt_ptr = kv_desc[3];
    let sl_ptr = kv_desc[4];
    let num_pages = kv_desc[5] as usize;
    let page_size = kv_desc[6] as usize;
    let max_blocks = kv_desc[7] as usize;
    let kv_heads = kv_desc[8] as usize;
    let pool_hd = kv_desc[9] as usize;
    let max_batch = kv_desc[10] as usize;
    let pool_dtype = kv_desc[12] as u32;

    let b_cnt = batch as usize;
    let qh_cnt = q_heads as usize;
    let s_cnt = seq_len as usize;
    let hd = head_dim as usize;

    let valid = magic == 0x5255_4441_504B_5631u64
        && k_ptr != 0u64
        && v_ptr != 0u64
        && bt_ptr != 0u64
        && sl_ptr != 0u64
        && num_pages > 0usize
        && page_size > 0usize
        && max_blocks > 0usize
        && kv_heads > 0usize
        && qh_cnt >= kv_heads
        && (qh_cnt % kv_heads) == 0usize
        && pool_hd == hd
        && hd >= 1usize
        && hd <= 256usize
        && b_cnt <= max_batch
        && pool_dtype == expected_dtype;

    if !valid {
        if bid == 0usize && tid == 0usize {
            kv_desc[11] = kv_desc[11] + 1u64;
        }
    } else if bid < b_cnt * qh_cnt * s_cnt {
        let s_idx = bid % s_cnt;
        let tmp = bid / s_cnt;
        let qh_idx = tmp % qh_cnt;
        let b_idx = tmp / qh_cnt;
        let gqa_group = qh_cnt / kv_heads;
        let kvh_idx = qh_idx / gqa_group;
        let q_base = (((b_idx * qh_cnt) + qh_idx) * s_cnt + s_idx) * hd;

        let total_len_i32 = ValuePtr::<i32, GlobalSpace>::from_native(sl_ptr)
            .offset(b_idx)
            .load();

        if total_len_i32 <= 0i32 {
            // Inactive padded batch row in a bucketed StaticGraph: output zeros in O(1).
            let mut d = tid;
            while d < hd {
                out[q_base + d] = F::cast_from(0.0f32);
                d += 128usize;
            }
        } else if (total_len_i32 as usize) < s_cnt {
            if tid == 0usize {
                kv_desc[11] = kv_desc[11] + 1u64;
            }
            let mut d = tid;
            while d < hd {
                out[q_base + d] = F::cast_from(0.0f32);
                d += 128usize;
            }
        } else {
            // Shared layout (1424 f32s = 5696 bytes):
            // [0..256): q_vec
            // [256..384): warp dot-product tree reduction [4 * 32]
            // [384..388): warp running max m_w [4]
            // [388..392): warp running sum l_w [4]
            // [392..1416): warp running value accumulators acc_w [4 * 256]
            let mut shared = SharedMemory::<f32>::new(1424usize);

            let mut d_init = tid;
            while d_init < hd {
                shared[d_init] = f32::cast_from(q[q_base + d_init]);
                d_init += 128usize;
            }
            let mut acc_init = lane;
            while acc_init < hd {
                shared[392usize + warp_id * 256usize + acc_init] = 0.0f32;
                acc_init += 32usize;
            }
            sync_ruda();

            let total_len = total_len_i32 as usize;
            let causal_len = (total_len - s_cnt) + s_idx + 1usize;
            let num_steps = (causal_len + 3usize) / 4usize;

            let mut m_w = f32::cast_from(f32::NEG_INFINITY);
            let mut l_w = 0.0f32;
            let mut bounds_ok = true;

            let bt_base = ValuePtr::<i32, GlobalSpace>::from_native(bt_ptr);
            let k_pool = ValuePtr::<F, GlobalSpace>::from_native(k_ptr);
            let v_pool = ValuePtr::<F, GlobalSpace>::from_native(v_ptr);

            let mut step = 0usize;
            while step < num_steps {
                let t = step * 4usize + warp_id;
                let mut part = 0.0f32;
                let mut kv_base = 0usize;
                let mut active_token = false;

                if t < causal_len {
                    let logical_blk = t / page_size;
                    let page_off = t % page_size;
                    if logical_blk >= max_blocks {
                        bounds_ok = false;
                    } else {
                        let phys_page_i32 =
                            bt_base.offset(b_idx * max_blocks + logical_blk).load();
                        if phys_page_i32 < 0i32 || (phys_page_i32 as usize) >= num_pages {
                            bounds_ok = false;
                        } else {
                            active_token = true;
                            kv_base = ((((phys_page_i32 as usize) * page_size) + page_off)
                                * kv_heads
                                + kvh_idx)
                                * hd;
                            let mut d = lane;
                            while d < hd {
                                part +=
                                    shared[d] * f32::cast_from(k_pool.offset(kv_base + d).load());
                                d += 32usize;
                            }
                        }
                    }
                }

                shared[256usize + warp_id * 32usize + lane] = part;
                sync_ruda();

                let mut red_stride = 16usize;
                while red_stride > 0usize {
                    if lane < red_stride {
                        let base_idx = 256usize + warp_id * 32usize + lane;
                        shared[base_idx] = shared[base_idx] + shared[base_idx + red_stride];
                    }
                    sync_ruda();
                    red_stride /= 2usize;
                }

                if active_token {
                    let score = shared[256usize + warp_id * 32usize] * scale;
                    let mut new_m = m_w;
                    if score > new_m {
                        new_m = score;
                    }
                    let mut alpha = 0.0f32;
                    if l_w > 0.0f32 {
                        alpha = (m_w - new_m).exp();
                    }
                    let beta = (score - new_m).exp();
                    l_w = l_w * alpha + beta;
                    m_w = new_m;

                    let mut d = lane;
                    while d < hd {
                        let acc_slot = 392usize + warp_id * 256usize + d;
                        let v_val = f32::cast_from(v_pool.offset(kv_base + d).load());
                        shared[acc_slot] = shared[acc_slot] * alpha + beta * v_val;
                        d += 32usize;
                    }
                }
                sync_ruda();
                step += 1usize;
            }

            if !bounds_ok && lane == 0usize {
                kv_desc[11] = kv_desc[11] + 1u64;
            }

            if lane == 0usize {
                shared[384usize + warp_id] = m_w;
                shared[388usize + warp_id] = l_w;
            }
            sync_ruda();

            let mut global_m = f32::cast_from(f32::NEG_INFINITY);
            let mut w = 0usize;
            while w < 4usize {
                if shared[388usize + w] > 0.0f32 && shared[384usize + w] > global_m {
                    global_m = shared[384usize + w];
                }
                w += 1usize;
            }

            let mut global_l = 0.0f32;
            w = 0usize;
            while w < 4usize {
                let lw = shared[388usize + w];
                if lw > 0.0f32 {
                    global_l += (shared[384usize + w] - global_m).exp() * lw;
                }
                w += 1usize;
            }

            let mut d_out = tid;
            while d_out < hd {
                if global_l <= 0.0f32 {
                    out[q_base + d_out] = F::cast_from(0.0f32);
                } else {
                    let mut merged = 0.0f32;
                    let mut ww = 0usize;
                    while ww < 4usize {
                        let lw = shared[388usize + ww];
                        if lw > 0.0f32 {
                            let ws = (shared[384usize + ww] - global_m).exp();
                            merged += ws * shared[392usize + ww * 256usize + d_out];
                        }
                        ww += 1usize;
                    }
                    out[q_base + d_out] = F::cast_from(merged / global_l);
                }
                d_out += 128usize;
            }
        }
    }
}

pub(super) fn prepare_graph_node(
    state_client: &ComputeClient<CudaRuntime>,
    ts: &[View],
    n: &NodeSpec,
    output: usize,
) -> PreparedKernel<CudaRuntime> {
    let a = &ts[n.a as usize];
    let out = &ts[output];
    assert_eq!(a.shape.len(), 4, "paged KV graph input must be 4D [B, H, S, D]");
    let batch = u32::try_from(a.shape[0]).expect("paged batch exceeds u32");
    let heads = u32::try_from(a.shape[1]).expect("paged heads exceeds u32");
    let seq_len = u32::try_from(a.shape[2]).expect("paged seq_len exceeds u32");
    let head_dim = u32::try_from(a.shape[3]).expect("paged head_dim exceeds u32");
    let ctas = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
        .expect("paged KV CTA grid overflow")
        .max(1);
    let grid = RudaCount::Static(ctas, 1, 1);
    let block = RudaDim::new_1d(128);

    if n.op == 223 {
        let v_new = &ts[n.b as usize];
        let kv_desc = &ts[n.scalar as usize];
        assert_eq!(kv_desc.dtype, 4, "paged KV descriptor must be int64");
        assert_eq!(kv_desc.len, 16, "paged KV descriptor must have 16 words");
        macro_rules! prep_write {
            ($ty:ty, $code:expr) => {
                unsafe {
                    paged_kv_write_kernel::prepare::<$ty, CudaRuntime>(
                        state_client,
                        grid,
                        block,
                        a.array_arg(),
                        v_new.array_arg(),
                        kv_desc.array_arg(),
                        out.array_arg(),
                        batch,
                        heads,
                        seq_len,
                        head_dim,
                        $code,
                    )
                }
            };
        }
        match a.dtype {
            0 => prep_write!(f32, 0u32),
            1 => prep_write!(f16, 1u32),
            2 => prep_write!(bf16, 2u32),
            _ => panic!("paged_kv_write supports FP32, FP16 and BF16"),
        }
    } else {
        let kv_desc = &ts[n.b as usize];
        assert_eq!(kv_desc.dtype, 4, "paged KV descriptor must be int64");
        assert_eq!(kv_desc.len, 16, "paged KV descriptor must have 16 words");
        macro_rules! prep_attn {
            ($ty:ty, $code:expr) => {
                unsafe {
                    paged_decode_attention_kernel::prepare::<$ty, CudaRuntime>(
                        state_client,
                        grid,
                        block,
                        a.array_arg(),
                        kv_desc.array_arg(),
                        out.array_arg(),
                        batch,
                        heads,
                        seq_len,
                        head_dim,
                        n.scalar,
                        $code,
                    )
                }
            };
        }
        match a.dtype {
            0 => prep_attn!(f32, 0u32),
            1 => prep_attn!(f16, 1u32),
            2 => prep_attn!(bf16, 2u32),
            _ => panic!("paged_decode_attention supports FP32, FP16 and BF16"),
        }
    }
}
