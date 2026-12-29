//! Graph-capturable Paged KV Cache write (`op 223`) and FlashDecoding Split-KV
//! Warp-Shuffle Paged GQA Decode Attention (`op 224`) kernels for dynamic-length
//! `StaticGraph` inference.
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
//! - `[13]`: `query_lens_ptr` (`0` = all `S` slots active; `!= 0` = `[max_batch]` of `i32` valid token count `0..=S` per row)

use super::*;
use super::graph_contract::NodeSpec;

#[ruda(fast_math = FastMath::ReducedPrecision.into())]
fn exp2_fast(value: f32) -> f32 {
    f32::powf(2.0f32, value)
}

#[ruda]
fn unpack_u32_pair<F: Float>(pair: u32, #[comptime] code: u32) -> (f32, f32) {
    let mut a = 0.0f32;
    let mut b = 0.0f32;
    if comptime!(code == 2u32) {
        a = f32::reinterpret(pair << 16u32);
        b = f32::reinterpret(pair & 0xFFFF_0000u32);
    } else {
        a = f32::cast_from(super::floating::from_bits::<F>(
            u64::cast_from(pair & 0xFFFFu32),
            code,
        ));
        b = f32::cast_from(super::floating::from_bits::<F>(
            u64::cast_from(pair >> 16u32),
            code,
        ));
    }
    (a, b)
}

#[ruda]
fn pack_u32_pair<F: Float>(a: F, b: F, #[comptime] code: u32) -> u32 {
    let lo = u32::cast_from(super::floating::bits::<F>(a, code)) & 0xFFFFu32;
    let hi = u32::cast_from(super::floating::bits::<F>(b, code)) & 0xFFFFu32;
    lo | (hi << 16u32)
}

#[ruda]
fn resolve_active_seq_len(ql_ptr: u64, b_idx: usize, s_cnt: usize) -> (usize, bool) {
    let mut active = s_cnt;
    let mut ok = true;
    if ql_ptr != 0u64 {
        let q_i32 = ValuePtr::<i32, GlobalSpace>::from_native(ql_ptr)
            .offset(b_idx)
            .load();
        if q_i32 == -1i32 {
            active = s_cnt;
        } else if q_i32 < -1i32 || (q_i32 as usize) > s_cnt {
            active = 0usize;
            ok = false;
        } else {
            active = q_i32 as usize;
        }
    }
    (active, ok)
}

#[ruda(launch)]
pub fn paged_kv_write_kernel<F: Float + RudaElement>(
    k_new: &Array<F>,
    v_new: &Array<F>,
    kv_desc: &mut Array<u64>,
    ack_out: &mut Array<F>,
    batch: u32,
    kv_heads: u32,
    seq_len: u32,
    #[comptime] hd: usize,
    #[comptime] groups64: usize,
    #[comptime] pack_mode: u32,
    #[comptime] expected_dtype: u32,
) {
    let bid = RUDA_POS_X as usize;
    let lane = UNIT_POS as usize;

    if bid == 0usize && lane == 0usize {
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
        if bid == 0usize && lane == 0usize {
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
        let (active_s, ql_ok) = resolve_active_seq_len(kv_desc[13], b_idx, s_cnt);
        if total_len_i32 > 0i32 {
            let total_len = total_len_i32 as usize;
            if !ql_ok || total_len < active_s {
                if lane == 0usize {
                    kv_desc[11] = kv_desc[11] + 1u64;
                }
            } else if s_idx < active_s {
                let token_pos = (total_len - active_s) + s_idx;
                let logical_blk = token_pos / page_size;
                let page_off = token_pos % page_size;
                if logical_blk >= max_blocks {
                    if lane == 0usize {
                        kv_desc[11] = kv_desc[11] + 1u64;
                    }
                } else {
                    let phys_page_i32 = ValuePtr::<i32, GlobalSpace>::from_native(bt_ptr)
                        .offset(b_idx * max_blocks + logical_blk)
                        .load();
                    if phys_page_i32 < 0i32 || (phys_page_i32 as usize) >= num_pages {
                        if lane == 0usize {
                            kv_desc[11] = kv_desc[11] + 1u64;
                        }
                    } else {
                        let phys_page = phys_page_i32 as usize;
                        let cache_row = ((phys_page * page_size) + page_off) * h_cnt + h_idx;
                        let dst_base = cache_row * hd;
                        let src_base = (((b_idx * h_cnt) + h_idx) * s_cnt + s_idx) * hd;

                        let mut wrote_packed = false;
                        if comptime!(pack_mode == 2u32) {
                            if (k_ptr & 7u64) == 0u64 && (v_ptr & 7u64) == 0u64 {
                                let k_u64 =
                                    ValuePtr::<u64, GlobalSpace, ReadWrite>::from_native(k_ptr);
                                let v_u64 =
                                    ValuePtr::<u64, GlobalSpace, ReadWrite>::from_native(v_ptr);
                                let dst_u64 = cache_row * (hd / 4usize);
                                #[unroll]
                                for g in 0usize..groups64 {
                                    let base_d = src_base + (g * 32usize + lane) * 4usize;
                                    let k_lo = pack_u32_pair::<F>(
                                        k_new[base_d],
                                        k_new[base_d + 1usize],
                                        expected_dtype,
                                    );
                                    let k_hi = pack_u32_pair::<F>(
                                        k_new[base_d + 2usize],
                                        k_new[base_d + 3usize],
                                        expected_dtype,
                                    );
                                    let k_word =
                                        u64::cast_from(k_lo) | (u64::cast_from(k_hi) << 32u64);
                                    k_u64.offset(dst_u64 + g * 32usize + lane).store(k_word);

                                    let v_lo = pack_u32_pair::<F>(
                                        v_new[base_d],
                                        v_new[base_d + 1usize],
                                        expected_dtype,
                                    );
                                    let v_hi = pack_u32_pair::<F>(
                                        v_new[base_d + 2usize],
                                        v_new[base_d + 3usize],
                                        expected_dtype,
                                    );
                                    let v_word =
                                        u64::cast_from(v_lo) | (u64::cast_from(v_hi) << 32u64);
                                    v_u64.offset(dst_u64 + g * 32usize + lane).store(v_word);
                                }
                                wrote_packed = true;
                            }
                        } else if comptime!(pack_mode == 1u32) {
                            if (k_ptr & 3u64) == 0u64 && (v_ptr & 3u64) == 0u64 {
                                let k_u32 =
                                    ValuePtr::<u32, GlobalSpace, ReadWrite>::from_native(k_ptr);
                                let v_u32 =
                                    ValuePtr::<u32, GlobalSpace, ReadWrite>::from_native(v_ptr);
                                let base_d = src_base + lane * 2usize;
                                let k_word = pack_u32_pair::<F>(
                                    k_new[base_d],
                                    k_new[base_d + 1usize],
                                    expected_dtype,
                                );
                                let v_word = pack_u32_pair::<F>(
                                    v_new[base_d],
                                    v_new[base_d + 1usize],
                                    expected_dtype,
                                );
                                k_u32.offset(cache_row * 32usize + lane).store(k_word);
                                v_u32.offset(cache_row * 32usize + lane).store(v_word);
                                wrote_packed = true;
                            }
                        }
                        if !wrote_packed {
                            let k_pool =
                                ValuePtr::<F, GlobalSpace, ReadWrite>::from_native(k_ptr);
                            let v_pool =
                                ValuePtr::<F, GlobalSpace, ReadWrite>::from_native(v_ptr);
                            let mut d = lane;
                            while d < hd {
                                k_pool.offset(dst_base + d).store(k_new[src_base + d]);
                                v_pool.offset(dst_base + d).store(v_new[src_base + d]);
                                d += 32usize;
                            }
                        }
                    }
                }
            }
        }
    }
}

/// 1-Warp FlashDecoding Split-KV kernel (`RudaDim::new_1d(32)`):
/// - Zero shared memory, zero `__syncthreads()` barriers, 5-instruction warp-shuffle `plane_sum`.
/// - Page-table lookup and integer division hoisted to once per physical page (`while token < stop`).
/// - Hardware `ex2.approx.f32` (`exp2_fast`) with pre-scaled `scale_log2 = scale * LOG2_E`.
/// - 256-byte coalesced `ld.global.u64` (for 16-bit `hd in {128, 256}`) and 128-byte `ld.global.u32` (for `hd = 64`).
/// - When `splits == 1`, `O = F` and normalized outputs are written directly to `out`.
/// - When `splits > 1`, `O = f32` and unnormalized `(acc[0..hd], maximum, denominator)` tuples are written to L2 `partials`.
#[ruda(launch)]
pub fn paged_decode_split_kv_kernel<F: Float + RudaElement, O: Float + RudaElement>(
    q: &Array<F>,
    kv_desc: &mut Array<u64>,
    out: &mut Array<O>,
    batch: u32,
    q_heads: u32,
    seq_len: u32,
    scale_log2: f32,
    #[comptime] hd: usize,
    #[comptime] elems_per_lane: usize,
    #[comptime] groups64: usize,
    #[comptime] pack_mode: u32,
    #[comptime] splits: usize,
    #[comptime] expected_dtype: u32,
) {
    let query_row = RUDA_POS_X as usize;
    let qh_idx = RUDA_POS_Y as usize;
    let split = RUDA_POS_Z as usize;
    let lane = UNIT_POS as usize;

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
    let total_queries = b_cnt * s_cnt;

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
        if query_row == 0usize && qh_idx == 0usize && split == 0usize && lane == 0usize {
            kv_desc[11] = kv_desc[11] + 1u64;
        }
        if comptime!(splits > 1usize) {
            if query_row < total_queries && qh_idx < qh_cnt && lane == 0usize {
                let flat_qh = query_row * qh_cnt + qh_idx;
                let part_base = (flat_qh * splits + split) * (hd + 2usize);
                out[part_base + hd] = O::cast_from(0.0f32);
                out[part_base + hd + 1usize] = O::cast_from(0.0f32);
            }
        }
    } else if query_row < total_queries && qh_idx < qh_cnt {
        let b_idx = query_row / s_cnt;
        let s_idx = query_row % s_cnt;
        let q_base = (((b_idx * qh_cnt) + qh_idx) * s_cnt + s_idx) * hd;
        let flat_qh = query_row * qh_cnt + qh_idx;
        let part_base = (flat_qh * splits + split) * (hd + 2usize);

        let total_len_i32 = ValuePtr::<i32, GlobalSpace>::from_native(sl_ptr)
            .offset(b_idx)
            .load();
        let (active_s, ql_ok) = resolve_active_seq_len(kv_desc[13], b_idx, s_cnt);

        if total_len_i32 <= 0i32 || !ql_ok || active_s == 0usize || s_idx >= active_s {
            if total_len_i32 > 0i32 && !ql_ok && split == 0usize && lane == 0usize {
                kv_desc[11] = kv_desc[11] + 1u64;
            }
            if comptime!(splits == 1usize) {
                #[unroll]
                for j in 0usize..elems_per_lane {
                    let d = lane + j * 32usize;
                    if d < hd {
                        out[q_base + d] = O::cast_from(0.0f32);
                    }
                }
            } else {
                if lane == 0usize {
                    out[part_base + hd] = O::cast_from(0.0f32);
                    out[part_base + hd + 1usize] = O::cast_from(0.0f32);
                }
            }
        } else if (total_len_i32 as usize) < active_s {
            if split == 0usize && lane == 0usize {
                kv_desc[11] = kv_desc[11] + 1u64;
            }
            if comptime!(splits == 1usize) {
                #[unroll]
                for j in 0usize..elems_per_lane {
                    let d = lane + j * 32usize;
                    if d < hd {
                        out[q_base + d] = O::cast_from(0.0f32);
                    }
                }
            } else {
                if lane == 0usize {
                    out[part_base + hd] = O::cast_from(0.0f32);
                    out[part_base + hd + 1usize] = O::cast_from(0.0f32);
                }
            }
        } else {
            let total_len = total_len_i32 as usize;
            let causal_len = (total_len - active_s) + s_idx + 1usize;
            let base = causal_len / splits;
            let extra = causal_len % splits;
            let begin = split * base + usize::min(split, extra);
            let mut span = base;
            if split < extra {
                span += 1usize;
            }
            let end = begin + span;

            if span == 0usize {
                if comptime!(splits > 1usize) {
                    if lane == 0usize {
                        out[part_base + hd] = O::cast_from(0.0f32);
                        out[part_base + hd + 1usize] = O::cast_from(0.0f32);
                    }
                }
            } else {
                let gqa_group = qh_cnt / kv_heads;
                let kvh_idx = qh_idx / gqa_group;

                let mut query = Array::<f32>::new(elems_per_lane);
                let mut acc = Array::<f32>::new(elems_per_lane);

                if comptime!(pack_mode == 2u32) {
                    #[unroll]
                    for g in 0usize..groups64 {
                        let base_d = (g * 32usize + lane) * 4usize;
                        query[g * 4usize] = f32::cast_from(q[q_base + base_d]);
                        query[g * 4usize + 1usize] = f32::cast_from(q[q_base + base_d + 1usize]);
                        query[g * 4usize + 2usize] = f32::cast_from(q[q_base + base_d + 2usize]);
                        query[g * 4usize + 3usize] = f32::cast_from(q[q_base + base_d + 3usize]);
                        acc[g * 4usize] = 0.0f32;
                        acc[g * 4usize + 1usize] = 0.0f32;
                        acc[g * 4usize + 2usize] = 0.0f32;
                        acc[g * 4usize + 3usize] = 0.0f32;
                    }
                } else if comptime!(pack_mode == 1u32) {
                    let base_d = lane * 2usize;
                    query[0usize] = f32::cast_from(q[q_base + base_d]);
                    query[1usize] = f32::cast_from(q[q_base + base_d + 1usize]);
                    acc[0usize] = 0.0f32;
                    acc[1usize] = 0.0f32;
                } else {
                    #[unroll]
                    for j in 0usize..elems_per_lane {
                        let d = lane + j * 32usize;
                        query[j] = 0.0f32;
                        if d < hd {
                            query[j] = f32::cast_from(q[q_base + d]);
                        }
                        acc[j] = 0.0f32;
                    }
                }

                let mut maximum = 0.0f32;
                let mut denominator = 0.0f32;
                let mut has_valid_token = false;
                let mut bounds_ok = true;

                let bt_base = ValuePtr::<i32, GlobalSpace>::from_native(bt_ptr);
                let k_pool = ValuePtr::<F, GlobalSpace>::from_native(k_ptr);
                let v_pool = ValuePtr::<F, GlobalSpace>::from_native(v_ptr);
                let aligned64 = (k_ptr & 7u64) == 0u64 && (v_ptr & 7u64) == 0u64;
                let aligned32 = (k_ptr & 3u64) == 0u64 && (v_ptr & 3u64) == 0u64;

                let mut token = begin;
                while token < end {
                    let logical_blk = token / page_size;
                    let page_off = token % page_size;
                    let stop = token + usize::min(page_size - page_off, end - token);
                    if logical_blk >= max_blocks {
                        bounds_ok = false;
                        token = stop;
                    } else {
                        let phys_page_i32 =
                            bt_base.offset(b_idx * max_blocks + logical_blk).load();
                        if phys_page_i32 < 0i32 || (phys_page_i32 as usize) >= num_pages {
                            bounds_ok = false;
                            token = stop;
                        } else {
                            let mut cache_row = (((phys_page_i32 as usize) * page_size) + page_off)
                                * kv_heads
                                + kvh_idx;
                            while token < stop {
                                let mut partial = 0.0f32;
                                if comptime!(pack_mode == 2u32) {
                                    if aligned64 {
                                        let k_u64 =
                                            ValuePtr::<u64, GlobalSpace>::from_native(k_ptr);
                                        #[unroll]
                                        for g in 0usize..groups64 {
                                            let word = k_u64
                                                .offset(
                                                    cache_row * (hd / 4usize) + g * 32usize + lane,
                                                )
                                                .load();
                                            let lo = unpack_u32_pair::<F>(
                                                u32::cast_from(word),
                                                expected_dtype,
                                            );
                                            let hi = unpack_u32_pair::<F>(
                                                u32::cast_from(word >> 32u64),
                                                expected_dtype,
                                            );
                                            partial = fma(query[g * 4usize], lo.0, partial);
                                            partial =
                                                fma(query[g * 4usize + 1usize], lo.1, partial);
                                            partial =
                                                fma(query[g * 4usize + 2usize], hi.0, partial);
                                            partial =
                                                fma(query[g * 4usize + 3usize], hi.1, partial);
                                        }
                                    } else {
                                        #[unroll]
                                        for g in 0usize..groups64 {
                                            let base_d =
                                                cache_row * hd + (g * 32usize + lane) * 4usize;
                                            partial = fma(
                                                query[g * 4usize],
                                                f32::cast_from(k_pool.offset(base_d).load()),
                                                partial,
                                            );
                                            partial = fma(
                                                query[g * 4usize + 1usize],
                                                f32::cast_from(
                                                    k_pool.offset(base_d + 1usize).load(),
                                                ),
                                                partial,
                                            );
                                            partial = fma(
                                                query[g * 4usize + 2usize],
                                                f32::cast_from(
                                                    k_pool.offset(base_d + 2usize).load(),
                                                ),
                                                partial,
                                            );
                                            partial = fma(
                                                query[g * 4usize + 3usize],
                                                f32::cast_from(
                                                    k_pool.offset(base_d + 3usize).load(),
                                                ),
                                                partial,
                                            );
                                        }
                                    }
                                } else if comptime!(pack_mode == 1u32) {
                                    if aligned32 {
                                        let k_u32 =
                                            ValuePtr::<u32, GlobalSpace>::from_native(k_ptr);
                                        let word = k_u32.offset(cache_row * 32usize + lane).load();
                                        let pair = unpack_u32_pair::<F>(word, expected_dtype);
                                        partial = fma(query[0usize], pair.0, partial);
                                        partial = fma(query[1usize], pair.1, partial);
                                    } else {
                                        let base_d = cache_row * hd + lane * 2usize;
                                        partial = fma(
                                            query[0usize],
                                            f32::cast_from(k_pool.offset(base_d).load()),
                                            partial,
                                        );
                                        partial = fma(
                                            query[1usize],
                                            f32::cast_from(k_pool.offset(base_d + 1usize).load()),
                                            partial,
                                        );
                                    }
                                } else {
                                    #[unroll]
                                    for j in 0usize..elems_per_lane {
                                        let d = lane + j * 32usize;
                                        if d < hd {
                                            partial = fma(
                                                query[j],
                                                f32::cast_from(
                                                    k_pool.offset(cache_row * hd + d).load(),
                                                ),
                                                partial,
                                            );
                                        }
                                    }
                                }

                                let score = plane_sum(partial) * scale_log2;
                                let mut next_max = score;
                                let mut old_scale = 0.0f32;
                                if has_valid_token {
                                    next_max = f32::max(maximum, score);
                                    old_scale = exp2_fast(maximum - next_max);
                                }
                                let weight = exp2_fast(score - next_max);
                                denominator = fma(denominator, old_scale, weight);
                                maximum = next_max;
                                has_valid_token = true;

                                if comptime!(pack_mode == 2u32) {
                                    if aligned64 {
                                        let v_u64 =
                                            ValuePtr::<u64, GlobalSpace>::from_native(v_ptr);
                                        #[unroll]
                                        for g in 0usize..groups64 {
                                            let word = v_u64
                                                .offset(
                                                    cache_row * (hd / 4usize) + g * 32usize + lane,
                                                )
                                                .load();
                                            let lo = unpack_u32_pair::<F>(
                                                u32::cast_from(word),
                                                expected_dtype,
                                            );
                                            let hi = unpack_u32_pair::<F>(
                                                u32::cast_from(word >> 32u64),
                                                expected_dtype,
                                            );
                                            acc[g * 4usize] =
                                                fma(weight, lo.0, acc[g * 4usize] * old_scale);
                                            acc[g * 4usize + 1usize] = fma(
                                                weight,
                                                lo.1,
                                                acc[g * 4usize + 1usize] * old_scale,
                                            );
                                            acc[g * 4usize + 2usize] = fma(
                                                weight,
                                                hi.0,
                                                acc[g * 4usize + 2usize] * old_scale,
                                            );
                                            acc[g * 4usize + 3usize] = fma(
                                                weight,
                                                hi.1,
                                                acc[g * 4usize + 3usize] * old_scale,
                                            );
                                        }
                                    } else {
                                        #[unroll]
                                        for g in 0usize..groups64 {
                                            let base_d =
                                                cache_row * hd + (g * 32usize + lane) * 4usize;
                                            acc[g * 4usize] = fma(
                                                weight,
                                                f32::cast_from(v_pool.offset(base_d).load()),
                                                acc[g * 4usize] * old_scale,
                                            );
                                            acc[g * 4usize + 1usize] = fma(
                                                weight,
                                                f32::cast_from(
                                                    v_pool.offset(base_d + 1usize).load(),
                                                ),
                                                acc[g * 4usize + 1usize] * old_scale,
                                            );
                                            acc[g * 4usize + 2usize] = fma(
                                                weight,
                                                f32::cast_from(
                                                    v_pool.offset(base_d + 2usize).load(),
                                                ),
                                                acc[g * 4usize + 2usize] * old_scale,
                                            );
                                            acc[g * 4usize + 3usize] = fma(
                                                weight,
                                                f32::cast_from(
                                                    v_pool.offset(base_d + 3usize).load(),
                                                ),
                                                acc[g * 4usize + 3usize] * old_scale,
                                            );
                                        }
                                    }
                                } else if comptime!(pack_mode == 1u32) {
                                    if aligned32 {
                                        let v_u32 =
                                            ValuePtr::<u32, GlobalSpace>::from_native(v_ptr);
                                        let word = v_u32.offset(cache_row * 32usize + lane).load();
                                        let pair = unpack_u32_pair::<F>(word, expected_dtype);
                                        acc[0usize] = fma(weight, pair.0, acc[0usize] * old_scale);
                                        acc[1usize] = fma(weight, pair.1, acc[1usize] * old_scale);
                                    } else {
                                        let base_d = cache_row * hd + lane * 2usize;
                                        acc[0usize] = fma(
                                            weight,
                                            f32::cast_from(v_pool.offset(base_d).load()),
                                            acc[0usize] * old_scale,
                                        );
                                        acc[1usize] = fma(
                                            weight,
                                            f32::cast_from(v_pool.offset(base_d + 1usize).load()),
                                            acc[1usize] * old_scale,
                                        );
                                    }
                                } else {
                                    #[unroll]
                                    for j in 0usize..elems_per_lane {
                                        let d = lane + j * 32usize;
                                        if d < hd {
                                            acc[j] = fma(
                                                weight,
                                                f32::cast_from(
                                                    v_pool.offset(cache_row * hd + d).load(),
                                                ),
                                                acc[j] * old_scale,
                                            );
                                        }
                                    }
                                }

                                token += 1usize;
                                if token < stop {
                                    cache_row += kv_heads;
                                }
                            }
                        }
                    }
                }

                if !bounds_ok && lane == 0usize {
                    kv_desc[11] = kv_desc[11] + 1u64;
                }

                if comptime!(pack_mode == 2u32) {
                    #[unroll]
                    for g in 0usize..groups64 {
                        let base_d = (g * 32usize + lane) * 4usize;
                        #[unroll]
                        for c in 0usize..4usize {
                            let val = acc[g * 4usize + c];
                            if comptime!(splits == 1usize) {
                                let mut res = 0.0f32;
                                if denominator != 0.0f32 {
                                    res = val / denominator;
                                }
                                out[q_base + base_d + c] = O::cast_from(res);
                            } else {
                                out[part_base + base_d + c] = O::cast_from(val);
                            }
                        }
                    }
                } else if comptime!(pack_mode == 1u32) {
                    let base_d = lane * 2usize;
                    #[unroll]
                    for c in 0usize..2usize {
                        let val = acc[c];
                        if comptime!(splits == 1usize) {
                            let mut res = 0.0f32;
                            if denominator != 0.0f32 {
                                res = val / denominator;
                            }
                            out[q_base + base_d + c] = O::cast_from(res);
                        } else {
                            out[part_base + base_d + c] = O::cast_from(val);
                        }
                    }
                } else {
                    #[unroll]
                    for j in 0usize..elems_per_lane {
                        let d = lane + j * 32usize;
                        if d < hd {
                            let val = acc[j];
                            if comptime!(splits == 1usize) {
                                let mut res = 0.0f32;
                                if denominator != 0.0f32 {
                                    res = val / denominator;
                                }
                                out[q_base + d] = O::cast_from(res);
                            } else {
                                out[part_base + d] = O::cast_from(val);
                            }
                        }
                    }
                }

                if comptime!(splits > 1usize) {
                    if lane == 0usize {
                        out[part_base + hd] = O::cast_from(maximum);
                        out[part_base + hd + 1usize] = O::cast_from(denominator);
                    }
                }
            }
        }
    }
}

/// 1-Warp Split-KV Online-Softmax Merge kernel (`RudaDim::new_1d(32)`):
/// Coalesced 128-byte FP32 L2 reads across `splits`, skipping empty partitions (`part_den == 0.0`).
#[ruda(launch)]
pub fn paged_decode_split_merge_kernel<F: Float + RudaElement>(
    partials: &Array<f32>,
    out: &mut Array<F>,
    batch: u32,
    q_heads: u32,
    seq_len: u32,
    #[comptime] hd: usize,
    #[comptime] elems_per_lane: usize,
    #[comptime] splits: usize,
) {
    let query_row = RUDA_POS_X as usize;
    let qh_idx = RUDA_POS_Y as usize;
    let lane = UNIT_POS as usize;

    let b_cnt = batch as usize;
    let qh_cnt = q_heads as usize;
    let s_cnt = seq_len as usize;

    if query_row < b_cnt * s_cnt && qh_idx < qh_cnt {
        let b_idx = query_row / s_cnt;
        let s_idx = query_row % s_cnt;
        let q_base = (((b_idx * qh_cnt) + qh_idx) * s_cnt + s_idx) * hd;
        let flat_qh = query_row * qh_cnt + qh_idx;

        let mut acc = Array::<f32>::new(elems_per_lane);
        #[unroll]
        for j in 0usize..elems_per_lane {
            acc[j] = 0.0f32;
        }
        let mut maximum = 0.0f32;
        let mut denominator = 0.0f32;

        let mut split = 0usize;
        while split < splits {
            let offset = (flat_qh * splits + split) * (hd + 2usize);
            let part_den = partials[offset + hd + 1usize];
            if part_den != 0.0f32 {
                let part_max = partials[offset + hd];
                let mut next_max = part_max;
                let mut old_scale = 0.0f32;
                if denominator != 0.0f32 {
                    next_max = f32::max(maximum, part_max);
                    old_scale = exp2_fast(maximum - next_max);
                }
                let part_scale = exp2_fast(part_max - next_max);
                #[unroll]
                for j in 0usize..elems_per_lane {
                    let d = lane + j * 32usize;
                    if d < hd {
                        acc[j] = fma(partials[offset + d], part_scale, acc[j] * old_scale);
                    }
                }
                denominator = fma(part_den, part_scale, denominator * old_scale);
                maximum = next_max;
            }
            split += 1usize;
        }

        #[unroll]
        for j in 0usize..elems_per_lane {
            let d = lane + j * 32usize;
            if d < hd {
                let mut result = 0.0f32;
                if denominator != 0.0f32 {
                    result = acc[j] / denominator;
                }
                out[q_base + d] = F::cast_from(result);
            }
        }
    }
}

fn pack_config(dtype: u32, hd: usize) -> (u32, usize, usize) {
    let elems_per_lane = hd.div_ceil(32).max(1);
    if matches!(dtype, 1 | 2) && hd >= 128 && hd % 128 == 0 {
        (2u32, elems_per_lane, hd / 128)
    } else if matches!(dtype, 1 | 2) && hd == 64 {
        (1u32, elems_per_lane, 1)
    } else {
        (0u32, elems_per_lane, 1)
    }
}

fn reuse_or_allocate_f32(
    c: &ComputeClient<CudaRuntime>,
    len: usize,
    reuse: &[View],
) -> View {
    let shape = vec![len];
    if let Some(existing) = reuse.first() {
        assert_eq!(existing.shape, shape, "paged split-KV scratch shape mismatch");
        assert_eq!(existing.dtype, 0, "paged split-KV scratch must be FP32");
        View::packed(existing.handle.clone(), shape, 0)
    } else {
        let bytes = len
            .max(1)
            .checked_mul(4)
            .expect("paged split-KV workspace bytes overflow");
        View::packed(c.empty(bytes), shape, 0)
    }
}

pub(super) fn prepare_write_node(
    state_client: &ComputeClient<CudaRuntime>,
    ts: &[View],
    n: &NodeSpec,
    output: usize,
) -> PreparedKernel<CudaRuntime> {
    let a = &ts[n.a as usize];
    let v_new = &ts[n.b as usize];
    let kv_desc = &ts[n.scalar as usize];
    let out = &ts[output];
    assert_eq!(a.shape.len(), 4, "paged KV write input must be 4D [B, H, S, D]");
    assert_eq!(kv_desc.dtype, 4, "paged KV descriptor must be int64");
    assert_eq!(kv_desc.len, 16, "paged KV descriptor must have 16 words");

    let batch = u32::try_from(a.shape[0]).expect("paged batch exceeds u32");
    let heads = u32::try_from(a.shape[1]).expect("paged heads exceeds u32");
    let seq_len = u32::try_from(a.shape[2]).expect("paged seq_len exceeds u32");
    let hd = a.shape[3];
    let (pack_mode, _, groups64) = pack_config(a.dtype, hd);

    let ctas = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
        .expect("paged KV write CTA grid overflow")
        .max(1);
    let grid = RudaCount::Static(ctas, 1, 1);
    let block = RudaDim::new_1d(32);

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
                    hd,
                    groups64,
                    pack_mode,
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
}

/// Position-aware in-graph Rotary Embedding (`op 225`) reading per-sequence
/// `seq_lens` (and optional `query_lens`) directly from `kv_desc` on GPU.
#[ruda(launch)]
pub fn paged_rotary_kernel<F: Float + RudaElement>(
    x: &Array<F>,
    cos_sin: &Array<F>,
    kv_desc: &mut Array<u64>,
    out: &mut Array<F>,
    batch: u32,
    heads: u32,
    seq_len: u32,
    max_pos: u32,
    #[comptime] hd: usize,
    #[comptime] expected_dtype: u32,
) {
    let bid = RUDA_POS_X as usize;
    let lane = UNIT_POS as usize;

    let magic = kv_desc[0];
    let sl_ptr = kv_desc[4];
    let pool_hd = kv_desc[9] as usize;
    let max_batch = kv_desc[10] as usize;
    let pool_dtype = kv_desc[12] as u32;

    let b_cnt = batch as usize;
    let h_cnt = heads as usize;
    let s_cnt = seq_len as usize;
    let max_p = max_pos as usize;

    let valid = magic == 0x5255_4441_504B_5631u64
        && sl_ptr != 0u64
        && pool_hd == hd
        && hd >= 2usize
        && hd <= 256usize
        && (hd % 2usize) == 0usize
        && b_cnt <= max_batch
        && max_p > 0usize
        && pool_dtype == expected_dtype;

    if !valid {
        if bid == 0usize && lane == 0usize {
            kv_desc[11] = kv_desc[11] + 1u64;
        }
        if bid < b_cnt * h_cnt * s_cnt {
            let base = bid * hd;
            let mut d = lane;
            while d < hd {
                out[base + d] = F::cast_from(0.0f32);
                d += 32usize;
            }
        }
    } else if bid < b_cnt * h_cnt * s_cnt {
        let s_idx = bid % s_cnt;
        let tmp = bid / s_cnt;
        let h_idx = tmp % h_cnt;
        let b_idx = tmp / h_cnt;
        let base = (((b_idx * h_cnt) + h_idx) * s_cnt + s_idx) * hd;

        let total_len_i32 = ValuePtr::<i32, GlobalSpace>::from_native(sl_ptr)
            .offset(b_idx)
            .load();
        let (active_s, ql_ok) = resolve_active_seq_len(kv_desc[13], b_idx, s_cnt);

        if total_len_i32 <= 0i32 || !ql_ok || active_s == 0usize || s_idx >= active_s {
            if total_len_i32 > 0i32 && !ql_ok && h_idx == 0usize && lane == 0usize {
                kv_desc[11] = kv_desc[11] + 1u64;
            }
            let mut d = lane;
            while d < hd {
                out[base + d] = F::cast_from(0.0f32);
                d += 32usize;
            }
        } else if (total_len_i32 as usize) < active_s {
            if h_idx == 0usize && lane == 0usize {
                kv_desc[11] = kv_desc[11] + 1u64;
            }
            let mut d = lane;
            while d < hd {
                out[base + d] = F::cast_from(0.0f32);
                d += 32usize;
            }
        } else {
            let token_pos = ((total_len_i32 as usize) - active_s) + s_idx;
            if token_pos >= max_p {
                if h_idx == 0usize && lane == 0usize {
                    kv_desc[11] = kv_desc[11] + 1u64;
                }
                let mut d = lane;
                while d < hd {
                    out[base + d] = F::cast_from(0.0f32);
                    d += 32usize;
                }
            } else {
                let half = hd / 2usize;
                let table_base = token_pos * (2usize * hd);
                let mut d = lane;
                while d < half {
                    let x_lo = f32::cast_from(x[base + d]);
                    let x_hi = f32::cast_from(x[base + half + d]);
                    let c_lo = f32::cast_from(cos_sin[table_base + d]);
                    let c_hi = f32::cast_from(cos_sin[table_base + half + d]);
                    let s_lo = f32::cast_from(cos_sin[table_base + hd + d]);
                    let s_hi = f32::cast_from(cos_sin[table_base + hd + half + d]);
                    let a = f32::cast_from(F::cast_from(x_lo * c_lo));
                    let b = f32::cast_from(F::cast_from((-x_hi) * s_lo));
                    let c = f32::cast_from(F::cast_from(x_hi * c_hi));
                    let e = f32::cast_from(F::cast_from(x_lo * s_hi));
                    out[base + d] = F::cast_from(a + b);
                    out[base + half + d] = F::cast_from(c + e);
                    d += 32usize;
                }
            }
        }
    }
}

pub(super) fn prepare_rotary_node(
    state_client: &ComputeClient<CudaRuntime>,
    ts: &[View],
    n: &NodeSpec,
    output: usize,
) -> PreparedKernel<CudaRuntime> {
    let x = &ts[n.a as usize];
    let cos_sin = &ts[n.b as usize];
    let kv_desc = &ts[n.scalar as usize];
    let out = &ts[output];
    assert_eq!(x.shape.len(), 4, "paged_rotary input must be 4D [B, H, S, D]");
    assert_eq!(cos_sin.shape.len(), 2, "paged_rotary cos_sin table must be 2D [max_pos, 2*D]");
    assert_eq!(kv_desc.dtype, 4, "paged KV descriptor must be int64");
    assert_eq!(kv_desc.len, 16, "paged KV descriptor must have 16 words");

    let batch = u32::try_from(x.shape[0]).expect("paged batch exceeds u32");
    let heads = u32::try_from(x.shape[1]).expect("paged heads exceeds u32");
    let seq_len = u32::try_from(x.shape[2]).expect("paged seq_len exceeds u32");
    let hd = x.shape[3];
    let max_pos = u32::try_from(cos_sin.shape[0]).expect("paged rotary max_pos exceeds u32");
    let ctas = batch
        .checked_mul(heads)
        .and_then(|v| v.checked_mul(seq_len))
        .expect("paged_rotary CTA grid overflow")
        .max(1);
    let grid = RudaCount::Static(ctas, 1, 1);
    let block = RudaDim::new_1d(32);

    macro_rules! prep_rot {
        ($ty:ty, $code:expr) => {
            unsafe {
                paged_rotary_kernel::prepare::<$ty, CudaRuntime>(
                    state_client,
                    grid,
                    block,
                    x.array_arg(),
                    cos_sin.array_arg(),
                    kv_desc.array_arg(),
                    out.array_arg(),
                    batch,
                    heads,
                    seq_len,
                    max_pos,
                    hd,
                    $code,
                )
            }
        };
    }
    match x.dtype {
        0 => prep_rot!(f32, 0u32),
        1 => prep_rot!(f16, 1u32),
        2 => prep_rot!(bf16, 2u32),
        _ => panic!("paged_rotary supports FP32, FP16 and BF16"),
    }
}

pub(super) fn prepare_attention_reusing(
    state_client: &ComputeClient<CudaRuntime>,
    ts: &[View],
    n: &NodeSpec,
    output: usize,
    reuse: &[View],
) -> (Vec<PreparedKernel<CudaRuntime>>, Vec<View>) {
    let a = &ts[n.a as usize];
    let kv_desc = &ts[n.b as usize];
    let out = &ts[output];
    assert_eq!(a.shape.len(), 4, "paged decode attention input must be 4D [B, H, S, D]");
    assert_eq!(kv_desc.dtype, 4, "paged KV descriptor must be int64");
    assert_eq!(kv_desc.len, 16, "paged KV descriptor must have 16 words");

    let batch = u32::try_from(a.shape[0]).expect("paged batch exceeds u32");
    let heads = u32::try_from(a.shape[1]).expect("paged heads exceeds u32");
    assert!(heads <= 65535, "paged decode query heads exceeds CUDA grid Y limit");
    let seq_len = u32::try_from(a.shape[2]).expect("paged seq_len exceeds u32");
    let hd = a.shape[3];
    let queries = batch
        .checked_mul(seq_len)
        .expect("paged queries grid overflow")
        .max(1);
    let qh_total = (a.shape[0])
        .checked_mul(a.shape[1])
        .and_then(|v| v.checked_mul(a.shape[2]))
        .expect("paged query-head product overflow");

    let sms = state_client
        .properties()
        .hardware
        .num_streaming_multiprocessors
        .unwrap_or(108)
        .max(1) as usize;
    let target_warps = sms * 8;
    let splits = if qh_total >= target_warps {
        1usize
    } else {
        target_warps
            .div_ceil(qh_total.max(1))
            .next_power_of_two()
            .clamp(2, 32)
    };

    let (pack_mode, elems_per_lane, groups64) = pack_config(a.dtype, hd);
    let scale_log2 = n.scalar * core::f32::consts::LOG2_E;
    let block = RudaDim::new_1d(32);

    if splits == 1 {
        let grid = RudaCount::Static(queries, heads.max(1), 1);
        macro_rules! prep_single {
            ($ty:ty, $code:expr) => {
                unsafe {
                    paged_decode_split_kv_kernel::prepare::<$ty, $ty, CudaRuntime>(
                        state_client,
                        grid,
                        block,
                        a.array_arg(),
                        kv_desc.array_arg(),
                        out.array_arg(),
                        batch,
                        heads,
                        seq_len,
                        scale_log2,
                        hd,
                        elems_per_lane,
                        groups64,
                        pack_mode,
                        1usize,
                        $code,
                    )
                }
            };
        }
        let kernel = match a.dtype {
            0 => prep_single!(f32, 0u32),
            1 => prep_single!(f16, 1u32),
            2 => prep_single!(bf16, 2u32),
            _ => panic!("paged_decode_attention supports FP32, FP16 and BF16"),
        };
        (vec![kernel], Vec::new())
    } else {
        let scratch_len = qh_total
            .checked_mul(splits)
            .and_then(|v| v.checked_mul(hd + 2))
            .expect("paged split-KV scratch length overflow");
        let partials = reuse_or_allocate_f32(state_client, scratch_len, reuse);
        let split_grid = RudaCount::Static(queries, heads.max(1), splits as u32);
        let merge_grid = RudaCount::Static(queries, heads.max(1), 1);

        macro_rules! prep_split {
            ($ty:ty, $code:expr) => {{
                let k1 = unsafe {
                    paged_decode_split_kv_kernel::prepare::<$ty, f32, CudaRuntime>(
                        state_client,
                        split_grid,
                        block,
                        a.array_arg(),
                        kv_desc.array_arg(),
                        partials.array_arg(),
                        batch,
                        heads,
                        seq_len,
                        scale_log2,
                        hd,
                        elems_per_lane,
                        groups64,
                        pack_mode,
                        splits,
                        $code,
                    )
                };
                let k2 = unsafe {
                    paged_decode_split_merge_kernel::prepare::<$ty, CudaRuntime>(
                        state_client,
                        merge_grid,
                        block,
                        partials.array_arg(),
                        out.array_arg(),
                        batch,
                        heads,
                        seq_len,
                        hd,
                        elems_per_lane,
                        splits,
                    )
                };
                vec![k1, k2]
            }};
        }
        let kernels = match a.dtype {
            0 => prep_split!(f32, 0u32),
            1 => prep_split!(f16, 1u32),
            2 => prep_split!(bf16, 2u32),
            _ => panic!("paged_decode_attention supports FP32, FP16 and BF16"),
        };
        (kernels, vec![partials])
    }
}
