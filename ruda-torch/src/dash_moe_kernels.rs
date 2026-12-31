//! Fused multi-batch DASH block-sparse attention + 64-expert MoE decode kernels for `CudaGraph`.
use super::*;

pub(super) const STATE_STRIDE: usize = 16;
pub(super) const ST_CUR_TOK: usize = 0;
pub(super) const ST_SEQ_LEN: usize = 1;
pub(super) const ST_ROPE_TOK: usize = 2;
pub(super) const ST_ROPE_PAGE: usize = 3;
pub(super) const ST_MCUM: usize = 4;
pub(super) const ST_PP: usize = 5;
pub(super) const ST_N_PG: usize = 6;
pub(super) const ST_PF_NBLK: usize = 7;
pub(super) const ST_FINISHED: usize = 8;
pub(super) const ST_FORCE_ID: usize = 9;
pub(super) const ST_BAN_COUNT: usize = 10;

#[ruda(launch)]
pub(super) fn fill_u32_words(dst: &mut Array<u32>, value: u32, offset: u32, count: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < count as usize {
        dst[offset as usize + idx] = value;
    }
}

#[ruda(launch)]
pub(super) fn copy_u32_words(src: &Array<u32>, dst: &mut Array<u32>, count: u32) {
    let idx = ABSOLUTE_POS as usize;
    if idx < count as usize {
        dst[idx] = src[idx];
    }
}

#[ruda(launch)]
pub(super) fn copy_prefill_kv<F: Float + RudaElement>(
    src_k: &Array<F>,
    src_v: &Array<F>,
    dst_k: &mut Array<F>,
    dst_v: &mut Array<F>,
    batch_slot: u32,
    kv_heads: u32,
    prefill_len: u32,
    src_k_seq_stride: u32,
    src_v_seq_stride: u32,
    capacity: u32,
    #[comptime] head_dim: usize,
) {
    let idx = ABSOLUTE_POS as usize;
    let total = kv_heads as usize * prefill_len as usize * head_dim;
    if idx < total {
        let col = idx % head_dim;
        let t = (idx / head_dim) % prefill_len as usize;
        let h = idx / (head_dim * prefill_len as usize);
        let dst = ((batch_slot as usize * kv_heads as usize + h) * capacity as usize + t) * head_dim + col;
        let sk = (h * src_k_seq_stride as usize + t) * head_dim + col;
        let sv = (h * src_v_seq_stride as usize + t) * head_dim + col;
        dst_k[dst] = src_k[sk];
        dst_v[dst] = src_v[sv];
    }
}

#[ruda(launch)]
pub(super) fn copy_prefill_idx_k(
    src_idx_k: &Array<f32>,
    dst_idx_k: &mut Array<f32>,
    batch_slot: u32,
    prefill_len: u32,
    capacity: u32,
    #[comptime] index_dim: usize,
) {
    let idx = ABSOLUTE_POS as usize;
    let total = prefill_len as usize * index_dim;
    if idx < total {
        let dst = batch_slot as usize * capacity as usize * index_dim + idx;
        let val = src_idx_k[idx];
        let mut clean = val;
        if val != val || val > 3.4028235e38f32 || val < -3.4028235e38f32 {
            clean = 0.0f32;
        }
        dst_idx_k[dst] = clean;
    }
}

#[ruda(launch)]
pub(super) fn summarize_prefill_kbar(
    idx_k_cache: &Array<f32>,
    head_cls: &Array<f32>,
    kbar_cache: &mut Array<f32>,
    batch_slot: u32,
    complete_blocks: u32,
    capacity: u32,
    max_nblk: u32,
    inv_sqrt_d: f32,
    #[comptime] block_size: usize,
    #[comptime] index_dim: usize,
) {
    let blk = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    if blk < complete_blocks as usize {
        let mut smem_w = SharedMemory::<f32>::new(block_size);
        if tid < block_size {
            let tok = blk * block_size + tid;
            let base = (batch_slot as usize * capacity as usize + tok) * index_dim;
            let mut dot = 0.0f32;
            let mut d = 0usize;
            while d < index_dim {
                dot = fma(idx_k_cache[base + d], head_cls[d], dot);
                d += 1usize;
            }
            let mut aw = dot * inv_sqrt_d;
            aw = f32::max(-1.0e4f32, f32::min(1.0e4f32, aw));
            let rmax = plane_max(aw);
            let e = (aw - rmax).exp();
            let denom = f32::max(plane_sum(e), 1.0e-6f32);
            smem_w[tid] = e / denom;
        }
        sync_ruda();
        if tid < index_dim {
            let mut acc = 0.0f32;
            let mut t = 0usize;
            while t < block_size {
                let tok = blk * block_size + t;
                let base = (batch_slot as usize * capacity as usize + tok) * index_dim;
                acc = fma(smem_w[t], idx_k_cache[base + tid], acc);
                t += 1usize;
            }
            if acc != acc || acc > 3.4028235e38f32 || acc < -3.4028235e38f32 {
                acc = 0.0f32;
            }
            kbar_cache[(batch_slot as usize * max_nblk as usize + blk) * index_dim + tid] = acc;
        }
    }
}

#[ruda(launch)]
pub(super) fn step_embed_trig_allow<F: Float + RudaElement>(
    embed_weight: &Array<F>,
    inv_tok: &Array<f32>,
    inv_page: &Array<f32>,
    state: &mut Array<i32>,
    pf_cnt: &Array<i32>,
    bmin_bmax: &Array<i32>,
    cos_sin: &mut Array<F>,
    allow_mask: &mut Array<u32>,
    hidden: &mut Array<F>,
    hidden_size: u32,
    page_token_id: i32,
    max_pages: u32,
    max_nblk: u32,
    page_mod: i32,
    #[comptime] block_size: usize,
    #[comptime] head_dim: usize,
    #[comptime] n_tok: usize,
) {
    let b = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    let sbase = b * STATE_STRIDE;
    let mut smem = SharedMemory::<i32>::new(5usize);
    if tid == 0usize {
        let tok_id = state[sbase + ST_CUR_TOK];
        let fin = state[sbase + ST_FINISHED];
        let mut r_tok = state[sbase + ST_ROPE_TOK];
        let mut r_pg = state[sbase + ST_ROPE_PAGE];
        let mut mc = state[sbase + ST_MCUM];
        if fin == 0i32 {
            if tok_id == page_token_id {
                let max_p = i32::max(state[sbase + ST_N_PG] - 1i32, 0i32);
                r_pg = i32::min(r_pg + 1i32, max_p);
                let pg_idx = i32::max(r_pg, 0i32) as usize;
                r_tok = pf_cnt[b * max_pages as usize + pg_idx];
                mc += 1i32;
            } else {
                r_tok += 1i32;
            }
            state[sbase + ST_ROPE_TOK] = r_tok;
            state[sbase + ST_ROPE_PAGE] = r_pg;
            state[sbase + ST_MCUM] = mc;
        }
        let mut qp = mc - 1i32 - state[sbase + ST_PP];
        if qp < 0i32 {
            qp = -1i32;
        }
        smem[0] = i32::max(tok_id, 0i32);
        smem[1] = r_tok;
        smem[2] = r_pg;
        smem[3] = qp;
        smem[4] = 0i32;
    }
    sync_ruda();

    let tok_id = smem[0] as usize;
    let r_tok = smem[1];
    let r_pg = smem[2];
    let qp = smem[3];
    let total = (state[sbase + ST_SEQ_LEN] + 1i32) as usize;
    let nblk = (total + block_size - 1usize) / block_size;
    let pf_nblk = state[sbase + ST_PF_NBLK] as usize;
    let scan_lim = usize::min(nblk, pf_nblk);

    let mut c = tid;
    while c < scan_lim {
        let pair_base = (b * max_nblk as usize + c) * 2usize;
        let lo = bmin_bmax[pair_base];
        let hi = bmin_bmax[pair_base + 1usize];
        if qp >= 0i32 && lo >= 0i32 && lo <= qp && hi >= qp {
            smem[4] = 1i32;
        }
        c += 128usize;
    }
    sync_ruda();

    let open_row = qp < 0i32 || smem[4] == 0i32;
    let mut c2 = tid;
    while c2 < nblk {
        let mut same = false;
        if c2 < pf_nblk {
            let pair_base = (b * max_nblk as usize + c2) * 2usize;
            let lo = bmin_bmax[pair_base];
            let hi = bmin_bmax[pair_base + 1usize];
            same = qp >= 0i32 && lo >= 0i32 && lo <= qp && hi >= qp;
        }
        allow_mask[b * max_nblk as usize + c2] = u32::cast_from(same || open_row);
        c2 += 128usize;
    }

    let half = comptime!(head_dim / 2usize);
    if tid < half {
        let tk_f = r_tok as f32;
        let mut pg_i = r_pg;
        if page_mod > 0i32 {
            pg_i = ((pg_i % page_mod) + page_mod) % page_mod;
        }
        let pg_f = pg_i as f32;
        let mut ang = 0.0f32;
        if tid < n_tok {
            ang = tk_f * inv_tok[tid];
        } else {
            ang = pg_f * inv_page[tid - n_tok];
        }
        let cv = F::cast_from(ang.cos());
        let sv = F::cast_from(ang.sin());
        let cs_base = b * 2usize * head_dim;
        cos_sin[cs_base + tid] = cv;
        cos_sin[cs_base + half + tid] = cv;
        cos_sin[cs_base + head_dim + tid] = sv;
        cos_sin[cs_base + head_dim + half + tid] = sv;
    }

    let h_usize = hidden_size as usize;
    let mut col = tid;
    while col < h_usize {
        hidden[b * h_usize + col] = embed_weight[tok_id * h_usize + col];
        col += 128usize;
    }
}

#[ruda(launch)]
pub(super) fn rms_decode_batched<F: Float + RudaElement, N: Size>(
    input: &Array<Vector<F, N>>,
    weight: &Array<Vector<F, N>>,
    output: &mut Array<Vector<F, N>>,
    vectors: u32,
    width: u32,
    epsilon: f32,
) {
    let b = RUDA_POS_X as usize;
    let lane = UNIT_POS_X;
    let warp = UNIT_POS_Y;
    let row_base = b * vectors as usize;
    let mut square = Vector::<f32, N>::new(0.0f32);
    let mut column = warp * 32u32 + lane;
    while column < vectors {
        let value = Vector::<f32, N>::cast_from(input[row_base + column as usize]);
        square += value * value;
        column += 128u32;
    }
    let sum = f32::cast_from(plane_sum(Vector::vector_sum(square)));
    let mut partial = SharedMemory::<f32>::new(4usize);
    if lane == 0u32 {
        partial[warp as usize] = sum;
    }
    sync_ruda();
    let mut total = 0.0f32;
    #[unroll]
    for i in 0usize..4usize {
        total += partial[i];
    }
    let inverse = Vector::<f32, N>::new((total / width as f32 + epsilon).inverse_sqrt());
    let mut col2 = warp * 32u32 + lane;
    while col2 < vectors {
        let idx = col2 as usize;
        let normalized = Vector::<F, N>::cast_from(
            Vector::<f32, N>::cast_from(input[row_base + idx]) * inverse,
        );
        output[row_base + idx] = Vector::<F, N>::cast_from(
            Vector::<f32, N>::cast_from(normalized) * Vector::<f32, N>::cast_from(weight[idx]),
        );
        col2 += 128u32;
    }
}

#[ruda(launch)]
pub(super) fn multi_row_linear<F: Float + RudaElement, O: Float + RudaElement, N: Size>(
    input: &Array<Vector<F, N>>,
    weight: &Array<Vector<F, N>>,
    residual: &Array<O>,
    output: &mut Array<O>,
    k_vecs: u32,
    n_cols: u32,
    #[comptime] batch: usize,
    #[comptime] tile_vecs: usize,
    #[comptime] add_residual: bool,
) {
    let col = (RUDA_POS_X * 4u32 + UNIT_POS_Y) as usize;
    let lane = UNIT_POS_X as usize;
    let unit = (UNIT_POS_Y * 32u32 + UNIT_POS_X) as usize;
    let kv = k_vecs as usize;
    let nc = n_cols as usize;

    let mut smem_in = SharedMemory::<Vector<F, N>>::new(batch * tile_vecs);
    let mut acc = Array::<Vector<f32, N>>::new(batch);
    #[unroll]
    for b in 0usize..batch {
        acc[b] = Vector::<f32, N>::new(0.0f32);
    }

    let mut k_base = 0usize;
    while k_base < kv {
        let chunk = usize::min(tile_vecs, kv - k_base);
        let total_load = batch * chunk;
        let mut idx = unit;
        while idx < total_load {
            let b = idx / chunk;
            let c = idx % chunk;
            smem_in[b * tile_vecs + c] = input[b * kv + k_base + c];
            idx += 128usize;
        }
        sync_ruda();

        if col < nc {
            let w_row = col * kv + k_base;
            let mut pos = lane;
            while pos < chunk {
                let w_val = Vector::<f32, N>::cast_from(weight[w_row + pos]);
                #[unroll]
                for b in 0usize..batch {
                    let x_val = Vector::<f32, N>::cast_from(smem_in[b * tile_vecs + pos]);
                    acc[b] = fma(x_val, w_val, acc[b]);
                }
                pos += 32usize;
            }
        }
        sync_ruda();
        k_base += tile_vecs;
    }

    if col < nc {
        #[unroll]
        for b in 0usize..batch {
            let sum = f32::cast_from(plane_sum(Vector::vector_sum(acc[b])));
            if lane == 0usize {
                let mut res = sum;
                if comptime!(add_residual) {
                    res += f32::cast_from(residual[b * nc + col]);
                }
                output[b * nc + col] = O::cast_from(res);
            }
        }
    }
}

#[ruda(launch)]
pub(super) fn dash_rope_norm_cache<F: Float + RudaElement>(
    qkv_rqk: &Array<F>,
    cos_sin: &Array<F>,
    rq_norm_w: &Array<F>,
    rk_norm_w: &Array<F>,
    state: &Array<i32>,
    q_rot: &mut Array<F>,
    k_cache: &mut Array<F>,
    v_cache: &mut Array<F>,
    idx_q_out: &mut Array<f32>,
    idx_k_cache: &mut Array<f32>,
    heads: u32,
    kv_heads: u32,
    capacity: u32,
    eps: f32,
    #[comptime] head_dim: usize,
    #[comptime] index_dim: usize,
) {
    let b = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    let sbase = b * STATE_STRIDE;
    let mut smem_rqk = SharedMemory::<F>::new(2usize * index_dim);
    if state[sbase + ST_FINISHED] == 0i32 {
        let pos = state[sbase + ST_SEQ_LEN] as usize;
        let q_width = heads as usize * head_dim;
        let kv_width = kv_heads as usize * head_dim;
        let total_proj = q_width + 2usize * kv_width + 2usize * index_dim;
        let in_base = b * total_proj;
        let cs_base = b * 2usize * head_dim;
        let half = comptime!(head_dim / 2usize);

        // 1. Main Q & K half-RoPE + KV cache write
        let qkv_span = q_width + 2usize * kv_width;
        let mut idx = tid;
        while idx < qkv_span {
            if idx >= q_width + kv_width {
                let v_local = idx - q_width - kv_width;
                let h = v_local / head_dim;
                let col = v_local % head_dim;
                let dst = ((b * kv_heads as usize + h) * capacity as usize + pos) * head_dim + col;
                v_cache[dst] = qkv_rqk[in_base + idx];
            } else {
                let mut local = idx;
                let mut origin = in_base;
                if idx >= q_width {
                    local = idx - q_width;
                    origin = in_base + q_width;
                }
                let h = local / head_dim;
                let col = local % head_dim;
                let mut partner = col + half;
                if col >= half {
                    partner = col - half;
                }
                let mut rot = f32::cast_from(qkv_rqk[origin + h * head_dim + partner]);
                if col < half {
                    rot = -rot;
                }
                let c_val = f32::cast_from(cos_sin[cs_base + col]);
                let s_val = f32::cast_from(cos_sin[cs_base + head_dim + col]);
                let p1 = F::cast_from(f32::cast_from(qkv_rqk[in_base + idx]) * c_val);
                let p2 = F::cast_from(rot * s_val);
                let out_v = F::cast_from(f32::cast_from(p1) + f32::cast_from(p2));
                if idx < q_width {
                    q_rot[b * q_width + idx] = out_v;
                } else {
                    let dst = ((b * kv_heads as usize + h) * capacity as usize + pos) * head_dim + col;
                    k_cache[dst] = out_v;
                }
            }
            idx += 256usize;
        }

        // 2. Router Q/K Gemma RMSNorm (1 + weight) + 2D RoPE + cache write
        let warp = tid / 32usize;
        let lane = tid % 32usize;
        if warp < 2usize {
            let r_off = in_base + q_width + 2usize * kv_width + warp * index_dim;
            let mut sq = 0.0f32;
            let mut c = lane;
            while c < index_dim {
                let mut v = f32::cast_from(qkv_rqk[r_off + c]);
                if v != v || v > 3.4028235e38f32 || v < -3.4028235e38f32 {
                    v = 0.0f32;
                }
                sq = fma(v, v, sq);
                c += 32usize;
            }
            let inv = (plane_sum(sq) / index_dim as f32 + eps).inverse_sqrt();
            let mut c2 = lane;
            while c2 < index_dim {
                let mut v = f32::cast_from(qkv_rqk[r_off + c2]);
                if v != v || v > 3.4028235e38f32 || v < -3.4028235e38f32 {
                    v = 0.0f32;
                }
                let normed = f32::max(-1.0e4f32, f32::min(1.0e4f32, v * inv));
                let mut w_val = f32::cast_from(rk_norm_w[c2]);
                if warp == 0usize {
                    w_val = f32::cast_from(rq_norm_w[c2]);
                }
                let scaled = f32::max(-1.0e4f32, f32::min(1.0e4f32, normed * (1.0f32 + w_val)));
                smem_rqk[warp * index_dim + c2] = F::cast_from(scaled);
                c2 += 32usize;
            }
        }
        sync_ruda();

        let id_half = comptime!(index_dim / 2usize);
        if tid < 2usize * index_dim {
            let is_k = tid >= index_dim;
            let col = tid % index_dim;
            let mut base_s = 0usize;
            if is_k {
                base_s = index_dim;
            }
            let mut partner = col + id_half;
            if col >= id_half {
                partner = col - id_half;
            }
            let mut rot = f32::cast_from(smem_rqk[base_s + partner]);
            if col < id_half {
                rot = -rot;
            }
            let c_val = f32::cast_from(cos_sin[cs_base + col]);
            let s_val = f32::cast_from(cos_sin[cs_base + head_dim + col]);
            let p1 = F::cast_from(f32::cast_from(smem_rqk[tid]) * c_val);
            let p2 = F::cast_from(rot * s_val);
            let mut res_f = f32::cast_from(F::cast_from(f32::cast_from(p1) + f32::cast_from(p2)));
            if res_f != res_f || res_f > 3.4028235e38f32 || res_f < -3.4028235e38f32 {
                res_f = 0.0f32;
            }
            if !is_k {
                idx_q_out[b * index_dim + col] = res_f;
            } else {
                idx_k_cache[(b * capacity as usize + pos) * index_dim + col] = res_f;
            }
        }
    }
}

#[ruda(launch)]
pub(super) fn dash_summarize_completed_kbar(
    idx_k_cache: &Array<f32>,
    head_cls: &Array<f32>,
    state: &Array<i32>,
    kbar_cache: &mut Array<f32>,
    capacity: u32,
    max_nblk: u32,
    inv_sqrt_d: f32,
    #[comptime] block_size: usize,
    #[comptime] index_dim: usize,
) {
    let b = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    let sbase = b * STATE_STRIDE;
    let mut smem_w = SharedMemory::<f32>::new(block_size);
    if state[sbase + ST_FINISHED] == 0i32 {
        let pos = state[sbase + ST_SEQ_LEN] as usize;
        if (pos + 1usize) % block_size == 0usize {
            let blk = pos / block_size;
            if blk < max_nblk as usize {
                if tid < block_size {
                    let tok = blk * block_size + tid;
                    let base = (b * capacity as usize + tok) * index_dim;
                    let mut dot = 0.0f32;
                    let mut d = 0usize;
                    while d < index_dim {
                        dot = fma(idx_k_cache[base + d], head_cls[d], dot);
                        d += 1usize;
                    }
                    let mut aw = dot * inv_sqrt_d;
                    aw = f32::max(-1.0e4f32, f32::min(1.0e4f32, aw));
                    let rmax = plane_max(aw);
                    let e = (aw - rmax).exp();
                    let denom = f32::max(plane_sum(e), 1.0e-6f32);
                    smem_w[tid] = e / denom;
                }
                sync_ruda();
                if tid < index_dim {
                    let mut acc = 0.0f32;
                    let mut t = 0usize;
                    while t < block_size {
                        let tok = blk * block_size + t;
                        let base = (b * capacity as usize + tok) * index_dim;
                        acc = fma(smem_w[t], idx_k_cache[base + tid], acc);
                        t += 1usize;
                    }
                    if acc != acc || acc > 3.4028235e38f32 || acc < -3.4028235e38f32 {
                        acc = 0.0f32;
                    }
                    kbar_cache[(b * max_nblk as usize + blk) * index_dim + tid] = acc;
                }
            }
        }
    }
}

#[ruda(launch)]
pub(super) fn dash_route_entmax_select(
    idx_q: &Array<f32>,
    kbar_cache: &Array<f32>,
    allow_mask: &Array<u32>,
    state: &Array<i32>,
    sel_topi: &mut Array<u32>,
    sel_bias: &mut Array<f32>,
    sel_valid: &mut Array<u32>,
    local_blocks: i32,
    idx_scale: f32,
    floor: f32,
    inv_sigma: f32,
    inv_sqrt_id: f32,
    topm: u32,
    k_budget: u32,
    #[comptime] block_size: usize,
    #[comptime] index_dim: usize,
    #[comptime] max_nblk: usize,
    #[comptime] k_max: usize,
) {
    let b = RUDA_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let unit = warp * 32usize + lane;
    let sbase = b * STATE_STRIDE;

    if state[sbase + ST_FINISHED] == 0i32 {
        let pos = state[sbase + ST_SEQ_LEN];
        let s_len = pos + 1i32;
        let nblk = usize::min(((s_len as usize) + block_size - 1usize) / block_size, max_nblk);
        let n_complete = (s_len as usize) / block_size;
        let max_rem_blk = (pos / (block_size as i32)) - local_blocks;

        let mut smem_sc = SharedMemory::<f32>::new(max_nblk);
        let mut smem_rem = SharedMemory::<u32>::new(max_nblk);
        let mut smem_cand = SharedMemory::<u32>::new(max_nblk);
        let mut smem_any = SharedMemory::<u32>::new(1usize);
        let mut smem_topv = SharedMemory::<f32>::new(32usize);
        let mut smem_topi = SharedMemory::<u32>::new(32usize);
        let mut smem_tau = SharedMemory::<f32>::new(32usize);

        if unit == 0usize {
            smem_any[0] = 0u32;
        }
        sync_ruda();

        let q_base = b * index_dim;
        let mut c = warp;
        while c < nblk {
            let is_rem = (c as i32) <= max_rem_blk && c < n_complete;
            let mut dot = 0.0f32;
            if is_rem {
                let kb_base = (b * max_nblk + c) * index_dim;
                let mut d = lane;
                while d < index_dim {
                    dot = fma(idx_q[q_base + d], kbar_cache[kb_base + d], dot);
                    d += 32usize;
                }
            }
            let sum = plane_sum(dot);
            if lane == 0usize {
                if is_rem {
                    let z = f32::max(-1.0e4f32, f32::min(1.0e4f32, sum * inv_sqrt_id));
                    smem_sc[c] = z;
                    smem_rem[c] = 1u32;
                    let cd = allow_mask[b * max_nblk + c] != 0u32;
                    smem_cand[c] = u32::cast_from(cd);
                    if cd {
                        smem_any[0] = 1u32;
                    }
                } else {
                    smem_sc[c] = -1.0e9f32;
                    smem_rem[c] = 0u32;
                    smem_cand[c] = 0u32;
                }
            }
            c += 4usize;
        }
        sync_ruda();

        let has_cand = smem_any[0] != 0u32;
        let mut c2 = unit;
        while c2 < nblk {
            let eff = if has_cand {
                smem_cand[c2] != 0u32
            } else {
                smem_rem[c2] != 0u32
            };
            smem_cand[c2] = u32::cast_from(eff);
            let mut x = -1.0e4f32;
            if eff {
                x = smem_sc[c2] * idx_scale;
                if x != x || x > 3.4028235e38f32 || x < -3.4028235e38f32 {
                    x = -1.0e4f32;
                }
            }
            smem_sc[c2] = x;
            c2 += 128usize;
        }
        sync_ruda();

        if warp == 0usize {
            let m_win = usize::max(1usize, usize::min(topm as usize, usize::min(nblk, 32usize)));
            let k_sel = usize::max(1usize, usize::min(k_budget as usize, usize::min(m_win, k_max)));

            let mut m_idx = 0usize;
            while m_idx < m_win {
                let mut best_v = f32::cast_from(f32::NEG_INFINITY);
                let mut best_i = u32::MAX;
                let mut ci = lane;
                while ci < nblk {
                    let v = smem_sc[ci];
                    let idx_u = ci as u32;
                    if v > best_v || (v == best_v && idx_u < best_i) {
                        best_v = v;
                        best_i = idx_u;
                    }
                    ci += 32usize;
                }
                #[unroll]
                for step in 0usize..5usize {
                    let mask = comptime!(1u32 << (4usize - step));
                    let ov = plane_shuffle_xor(best_v, mask);
                    let oi = plane_shuffle_xor(best_i, mask);
                    if ov > best_v || (ov == best_v && oi < best_i) {
                        best_v = ov;
                        best_i = oi;
                    }
                }
                if lane == 0usize {
                    smem_topv[m_idx] = best_v;
                    smem_topi[m_idx] = best_i;
                }
                if (best_i as usize) < nblk && lane == (best_i as usize) % 32usize {
                    smem_sc[best_i as usize] = f32::cast_from(f32::NEG_INFINITY);
                }
                m_idx += 1usize;
            }

            if lane == 0usize {
                let vmax = smem_topv[0];
                let mut sum_x = 0.0f32;
                let mut sum_x2 = 0.0f32;
                let mut sup_cnt = 0usize;
                let mut j = 0usize;
                while j < m_win {
                    let xh = (smem_topv[j] - vmax) * 0.5f32;
                    sum_x += xh;
                    sum_x2 = fma(xh, xh, sum_x2);
                    let rho = (j + 1usize) as f32;
                    let mean = sum_x / rho;
                    let mean_sq = sum_x2 / rho;
                    let ss = rho * (mean_sq - mean * mean);
                    let delta = f32::max((1.0f32 - ss) / rho, 0.0f32);
                    let tau = mean - delta.sqrt();
                    smem_tau[j] = tau;
                    if tau <= xh {
                        sup_cnt += 1usize;
                    }
                    j += 1usize;
                }
                let sup_idx = usize::max(sup_cnt, 1usize) - 1usize;
                let tau_star = smem_tau[sup_idx];

                let mut mu_sum = 0.0f32;
                let mut v_cnt = 0.0f32;
                let mut j2 = 0usize;
                while j2 < k_sel {
                    let xh = (smem_topv[j2] - vmax) * 0.5f32;
                    let p_half = f32::max(xh - tau_star, 0.0f32);
                    let prior = p_half * p_half;
                    let lp = f32::max(prior, floor).ln();
                    smem_tau[j2] = lp;
                    let blk_i = smem_topi[j2] as usize;
                    if blk_i < nblk && smem_cand[blk_i] != 0u32 {
                        mu_sum += lp;
                        v_cnt += 1.0f32;
                    }
                    j2 += 1usize;
                }
                let mu = mu_sum / f32::max(v_cnt, 1.0f32);
                let out_base = b * k_max;
                let mut j3 = 0usize;
                while j3 < k_max {
                    if j3 < k_sel {
                        let blk_u = smem_topi[j3];
                        let is_v = (blk_u as usize) < nblk && smem_cand[blk_u as usize] != 0u32;
                        sel_topi[out_base + j3] = blk_u;
                        sel_valid[out_base + j3] = u32::cast_from(is_v);
                        let mut b_val = 0.0f32;
                        if is_v {
                            b_val = (smem_tau[j3] - mu) * inv_sigma;
                        }
                        sel_bias[out_base + j3] = b_val;
                    } else {
                        sel_topi[out_base + j3] = 0u32;
                        sel_valid[out_base + j3] = 0u32;
                        sel_bias[out_base + j3] = 0.0f32;
                    }
                    j3 += 1usize;
                }
            }
        }
    }
}

#[ruda(launch)]
pub(super) fn dash_sparse_flash_decode<F: Float + RudaElement>(
    q_rot: &Array<F>,
    k_cache: &Array<F>,
    v_cache: &Array<F>,
    sel_topi: &Array<u32>,
    sel_bias: &Array<f32>,
    sel_valid: &Array<u32>,
    state: &Array<i32>,
    attn_out: &mut Array<F>,
    heads: u32,
    kv_heads: u32,
    capacity: u32,
    local_window: i32,
    attn_scale: f32,
    #[comptime] block_size: usize,
    #[comptime] head_dim: usize,
    #[comptime] k_max: usize,
) {
    let head = RUDA_POS_X as usize;
    let b = RUDA_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let unit = warp * 32usize + lane;
    let sbase = b * STATE_STRIDE;

    if state[sbase + ST_FINISHED] == 0i32 {
        let pos = state[sbase + ST_SEQ_LEN];
        let s_len = pos + 1i32;
        let local_cutoff = pos - local_window;
        let kv_head = head / (heads as usize / kv_heads as usize);
        let q_base = (b * heads as usize + head) * head_dim;
        let kv_head_base = (b * kv_heads as usize + kv_head) * capacity as usize;

        let chunks_d = comptime!(head_dim / 32usize);
        let mut q_reg = Array::<f32>::new(chunks_d);
        let mut acc = Array::<f32>::new(chunks_d);
        #[unroll]
        for j in 0usize..chunks_d {
            q_reg[j] = f32::cast_from(q_rot[q_base + lane + j * 32usize]);
            acc[j] = 0.0f32;
        }
        let mut m_val = f32::cast_from(f32::NEG_INFINITY);
        let mut l_val = 0.0f32;

        // 1. Remote blocks (4 warps split the k_max blocks)
        let sel_base = b * k_max;
        let mut r = warp;
        while r < k_max {
            if sel_valid[sel_base + r] != 0u32 {
                let blk = sel_topi[sel_base + r] as i32;
                let bias = sel_bias[sel_base + r];
                let blk_start = blk * (block_size as i32);
                let mut off = 0i32;
                while off < block_size as i32 {
                    let t = blk_start + off;
                    if t >= 0i32 && t < s_len && t <= local_cutoff {
                        let kv_off = (kv_head_base + t as usize) * head_dim;
                        let mut dot = 0.0f32;
                        #[unroll]
                        for j in 0usize..chunks_d {
                            dot = fma(q_reg[j], f32::cast_from(k_cache[kv_off + lane + j * 32usize]), dot);
                        }
                        let score = plane_sum(dot) * attn_scale + bias;
                        let mut next_m = score;
                        let mut old_scale = 0.0f32;
                        if l_val != 0.0f32 {
                            next_m = f32::max(m_val, score);
                            old_scale = (m_val - next_m).exp();
                        }
                        let p = (score - next_m).exp();
                        l_val = fma(l_val, old_scale, p);
                        m_val = next_m;
                        #[unroll]
                        for j in 0usize..chunks_d {
                            acc[j] = fma(p, f32::cast_from(v_cache[kv_off + lane + j * 32usize]), acc[j] * old_scale);
                        }
                    }
                    off += 1i32;
                }
            }
            r += 4usize;
        }

        // 2. Local window (pos - local_window, pos], 0.0 bias
        let loc_start = i32::max(0i32, pos - local_window + 1i32);
        let loc_len = (pos - loc_start + 1i32) as usize;
        let mut li = warp;
        while li < loc_len {
            let t = (loc_start as usize) + li;
            let kv_off = (kv_head_base + t) * head_dim;
            let mut dot = 0.0f32;
            #[unroll]
            for j in 0usize..chunks_d {
                dot = fma(q_reg[j], f32::cast_from(k_cache[kv_off + lane + j * 32usize]), dot);
            }
            let score = plane_sum(dot) * attn_scale;
            let mut next_m = score;
            let mut old_scale = 0.0f32;
            if l_val != 0.0f32 {
                next_m = f32::max(m_val, score);
                old_scale = (m_val - next_m).exp();
            }
            let p = (score - next_m).exp();
            l_val = fma(l_val, old_scale, p);
            m_val = next_m;
            #[unroll]
            for j in 0usize..chunks_d {
                acc[j] = fma(p, f32::cast_from(v_cache[kv_off + lane + j * 32usize]), acc[j] * old_scale);
            }
            li += 4usize;
        }

        // 3. Merge 4 warps in shared memory
        let mut smem_m = SharedMemory::<f32>::new(4usize);
        let mut smem_l = SharedMemory::<f32>::new(4usize);
        let mut smem_acc = SharedMemory::<f32>::new(4usize * head_dim);
        if lane == 0usize {
            smem_m[warp] = m_val;
            smem_l[warp] = l_val;
        }
        #[unroll]
        for j in 0usize..chunks_d {
            smem_acc[warp * head_dim + lane + j * 32usize] = acc[j];
        }
        sync_ruda();

        let mut g_max = f32::cast_from(f32::NEG_INFINITY);
        #[unroll]
        for w in 0usize..4usize {
            if smem_l[w] != 0.0f32 {
                g_max = f32::max(g_max, smem_m[w]);
            }
        }
        let mut factors = Array::<f32>::new(4usize);
        let mut denom = 0.0f32;
        #[unroll]
        for w in 0usize..4usize {
            let mut f_w = 0.0f32;
            if smem_l[w] != 0.0f32 {
                f_w = (smem_m[w] - g_max).exp();
                denom = fma(smem_l[w], f_w, denom);
            }
            factors[w] = f_w;
        }
        if unit < head_dim {
            let mut out_v = 0.0f32;
            #[unroll]
            for w in 0usize..4usize {
                out_v = fma(smem_acc[w * head_dim + unit], factors[w], out_v);
            }
            if denom != 0.0f32 {
                out_v /= denom;
            }
            attn_out[q_base + unit] = F::cast_from(out_v);
        }
    }
}

#[ruda(launch)]
pub(super) fn swiglu_batched<F: Float + RudaElement>(
    input: &Array<F>,
    output: &mut Array<F>,
    width: u32,
) {
    let p = ABSOLUTE_POS as usize;
    if p < output.len() {
        let w = width as usize;
        let row = p / w;
        let col = p % w;
        let base = row * w * 2usize + col;
        let gate = f32::cast_from(input[base]);
        let act = F::cast_from(gate / (1.0f32 + (-gate).exp()));
        output[p] = F::cast_from(f32::cast_from(act) * f32::cast_from(input[base + w]));
    }
}

#[ruda(launch)]
pub(super) fn moe_gate_softmax_topk<F: Float + RudaElement, N: Size>(
    normed: &Array<Vector<F, N>>,
    gate_weight_f32: &Array<Vector<f32, N>>,
    moe_ids: &mut Array<u32>,
    moe_weights: &mut Array<f32>,
    k_vecs: u32,
    routed_scaling: f32,
    #[comptime] num_experts: usize,
    #[comptime] top_k: usize,
    #[comptime] norm_topk_prob: bool,
    #[comptime] use_sigmoid: bool,
) {
    let b = RUDA_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let kv = k_vecs as usize;
    let in_base = b * kv;

    let mut smem_scores = SharedMemory::<f32>::new(num_experts);
    let mut e = warp;
    while e < num_experts {
        let w_base = e * kv;
        let mut acc = Vector::<f32, N>::new(0.0f32);
        let mut pos = lane;
        while pos < kv {
            let x = Vector::<f32, N>::cast_from(normed[in_base + pos]);
            acc = fma(x, gate_weight_f32[w_base + pos], acc);
            pos += 32usize;
        }
        let sum = f32::cast_from(plane_sum(Vector::vector_sum(acc)));
        if lane == 0usize {
            smem_scores[e] = sum;
        }
        e += 4usize;
    }
    sync_ruda();

    if warp == 0usize {
        if comptime!(use_sigmoid) {
            let mut idx = lane;
            while idx < num_experts {
                let s = smem_scores[idx];
                smem_scores[idx] = 1.0f32 / (1.0f32 + (-s).exp());
                idx += 32usize;
            }
        } else {
            let mut lmax = f32::cast_from(f32::NEG_INFINITY);
            let mut idx = lane;
            while idx < num_experts {
                lmax = f32::max(lmax, smem_scores[idx]);
                idx += 32usize;
            }
            let rmax = plane_max(lmax);
            let mut lsum = 0.0f32;
            let mut idx2 = lane;
            while idx2 < num_experts {
                let ev = (smem_scores[idx2] - rmax).exp();
                smem_scores[idx2] = ev;
                lsum += ev;
                idx2 += 32usize;
            }
            let rsum = plane_sum(lsum);
            let mut idx3 = lane;
            while idx3 < num_experts {
                smem_scores[idx3] /= rsum;
                idx3 += 32usize;
            }
        }

        let out_base = b * top_k;
        let mut w_sum = 0.0f32;
        let mut k_idx = 0usize;
        while k_idx < top_k {
            let mut best_v = f32::cast_from(f32::NEG_INFINITY);
            let mut best_i = u32::MAX;
            let mut ei = lane;
            while ei < num_experts {
                let v = smem_scores[ei];
                let iu = ei as u32;
                if v > best_v || (v == best_v && iu < best_i) {
                    best_v = v;
                    best_i = iu;
                }
                ei += 32usize;
            }
            #[unroll]
            for step in 0usize..5usize {
                let mask = comptime!(1u32 << (4usize - step));
                let ov = plane_shuffle_xor(best_v, mask);
                let oi = plane_shuffle_xor(best_i, mask);
                if ov > best_v || (ov == best_v && oi < best_i) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if lane == 0usize {
                moe_ids[out_base + k_idx] = best_i;
                moe_weights[out_base + k_idx] = best_v;
                w_sum += best_v;
            }
            if (best_i as usize) < num_experts && lane == (best_i as usize) % 32usize {
                smem_scores[best_i as usize] = f32::cast_from(f32::NEG_INFINITY);
            }
            k_idx += 1usize;
        }
        if lane == 0usize {
            let mut scale = routed_scaling;
            if comptime!(norm_topk_prob) {
                scale = routed_scaling / (w_sum + 1.0e-20f32);
            }
            let mut s = 0usize;
            while s < top_k {
                moe_weights[out_base + s] *= scale;
                s += 1usize;
            }
        }
    }
}

#[ruda(launch)]
pub(super) fn moe_grouped_gemv_slot<F: Float + RudaElement, N: Size>(
    input: &Array<Vector<F, N>>,
    weights: &Array<Vector<F, N>>,
    moe_ids: &Array<u32>,
    output: &mut Array<F>,
    k_vecs: u32,
    out_cols: u32,
    #[comptime] top_k: usize,
    #[comptime] expand_input: bool,
) {
    let col = (RUDA_POS_X * 4u32 + UNIT_POS_Y) as usize;
    let slot = RUDA_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let kv = k_vecs as usize;
    let nc = out_cols as usize;

    if col < nc {
        let expert = moe_ids[slot] as usize;
        let in_row = if comptime!(expand_input) { slot / top_k } else { slot };
        let in_base = in_row * kv;
        let w_base = (expert * nc + col) * kv;

        let mut acc = Vector::<f32, N>::new(0.0f32);
        let mut pos = lane;
        while pos < kv {
            let x = Vector::<f32, N>::cast_from(input[in_base + pos]);
            let w = Vector::<f32, N>::cast_from(weights[w_base + pos]);
            acc = fma(x, w, acc);
            pos += 32usize;
        }
        let sum = f32::cast_from(plane_sum(Vector::vector_sum(acc)));
        if lane == 0usize {
            output[slot * nc + col] = F::cast_from(sum);
        }
    }
}

#[ruda(launch)]
pub(super) fn moe_build_expert_dispatch(
    moe_ids: &Array<u32>,
    state: &Array<i32>,
    expert_counts: &mut Array<u32>,
    expert_slots: &mut Array<u32>,
    #[comptime] num_experts: usize,
    #[comptime] batch: usize,
    #[comptime] top_k: usize,
) {
    let e = ABSOLUTE_POS as usize;
    if e < num_experts {
        let mut cnt = 0usize;
        let total_slots = comptime!(batch * top_k);
        let base_out = e * batch;
        let mut s = 0usize;
        while s < total_slots {
            let b = s / top_k;
            if state[b * STATE_STRIDE + ST_FINISHED] == 0i32 && moe_ids[s] == e as u32 {
                if cnt < batch {
                    expert_slots[base_out + cnt] = s as u32;
                    cnt += 1usize;
                }
            }
            s += 1usize;
        }
        expert_counts[e] = cnt as u32;
    }
}

#[ruda(launch)]
pub(super) fn moe_expert_centric_gemv<F: Float + RudaElement, N: Size>(
    input: &Array<Vector<F, N>>,
    weights: &Array<Vector<F, N>>,
    expert_counts: &Array<u32>,
    expert_slots: &Array<u32>,
    output: &mut Array<F>,
    k_vecs: u32,
    out_cols: u32,
    #[comptime] batch: usize,
    #[comptime] top_k: usize,
    #[comptime] tile_vecs: usize,
    #[comptime] expand_input: bool,
) {
    let expert = RUDA_POS_Y as usize;
    let cnt = expert_counts[expert] as usize;
    if cnt == 0usize {
        terminate!();
    }

    let col = (RUDA_POS_X * 4u32 + UNIT_POS_Y) as usize;
    let lane = UNIT_POS_X as usize;
    let unit = (UNIT_POS_Y * 32u32 + UNIT_POS_X) as usize;
    let kv = k_vecs as usize;
    let nc = out_cols as usize;
    let slot_base = expert * batch;

    let mut smem_in = SharedMemory::<Vector<F, N>>::new(4usize * tile_vecs);
    let mut m_base = 0usize;
    while m_base < cnt {
        let m_cnt = usize::min(4usize, cnt - m_base);
        let mut acc0 = Vector::<f32, N>::new(0.0f32);
        let mut acc1 = Vector::<f32, N>::new(0.0f32);
        let mut acc2 = Vector::<f32, N>::new(0.0f32);
        let mut acc3 = Vector::<f32, N>::new(0.0f32);

        let mut k_base = 0usize;
        while k_base < kv {
            let chunk = usize::min(tile_vecs, kv - k_base);
            let total_load = m_cnt * chunk;
            let mut idx = unit;
            while idx < total_load {
                let m = idx / chunk;
                let c = idx % chunk;
                let slot = expert_slots[slot_base + m_base + m] as usize;
                let in_row = if comptime!(expand_input) { slot / top_k } else { slot };
                smem_in[m * tile_vecs + c] = input[in_row * kv + k_base + c];
                idx += 128usize;
            }
            sync_ruda();

            if col < nc {
                let w_base = (expert * nc + col) * kv + k_base;
                let mut pos = lane;
                while pos < chunk {
                    let w_val = Vector::<f32, N>::cast_from(weights[w_base + pos]);
                    let x0 = Vector::<f32, N>::cast_from(smem_in[pos]);
                    acc0 = fma(x0, w_val, acc0);
                    if m_cnt > 1usize {
                        let x1 = Vector::<f32, N>::cast_from(smem_in[tile_vecs + pos]);
                        acc1 = fma(x1, w_val, acc1);
                    }
                    if m_cnt > 2usize {
                        let x2 = Vector::<f32, N>::cast_from(smem_in[2usize * tile_vecs + pos]);
                        acc2 = fma(x2, w_val, acc2);
                    }
                    if m_cnt > 3usize {
                        let x3 = Vector::<f32, N>::cast_from(smem_in[3usize * tile_vecs + pos]);
                        acc3 = fma(x3, w_val, acc3);
                    }
                    pos += 32usize;
                }
            }
            sync_ruda();
            k_base += tile_vecs;
        }

        if col < nc {
            let s0 = f32::cast_from(plane_sum(Vector::vector_sum(acc0)));
            if lane == 0usize {
                let slot0 = expert_slots[slot_base + m_base] as usize;
                output[slot0 * nc + col] = F::cast_from(s0);
            }
            if m_cnt > 1usize {
                let s1 = f32::cast_from(plane_sum(Vector::vector_sum(acc1)));
                if lane == 0usize {
                    let slot1 = expert_slots[slot_base + m_base + 1usize] as usize;
                    output[slot1 * nc + col] = F::cast_from(s1);
                }
            }
            if m_cnt > 2usize {
                let s2 = f32::cast_from(plane_sum(Vector::vector_sum(acc2)));
                if lane == 0usize {
                    let slot2 = expert_slots[slot_base + m_base + 2usize] as usize;
                    output[slot2 * nc + col] = F::cast_from(s2);
                }
            }
            if m_cnt > 3usize {
                let s3 = f32::cast_from(plane_sum(Vector::vector_sum(acc3)));
                if lane == 0usize {
                    let slot3 = expert_slots[slot_base + m_base + 3usize] as usize;
                    output[slot3 * nc + col] = F::cast_from(s3);
                }
            }
        }
        m_base += 4usize;
    }
}

#[ruda(launch)]
pub(super) fn moe_combine_residual<F: Float + RudaElement>(
    residual: &Array<F>,
    shared_out: &Array<F>,
    routed_out: &Array<F>,
    moe_weights: &Array<f32>,
    output: &mut Array<F>,
    hidden: u32,
    #[comptime] top_k: usize,
) {
    let p = ABSOLUTE_POS as usize;
    if p < output.len() {
        let h = hidden as usize;
        let b = p / h;
        let col = p % h;
        let mut weighted = 0.0f32;
        #[unroll]
        for s in 0usize..top_k {
            let slot = b * top_k + s;
            weighted = fma(
                moe_weights[slot],
                f32::cast_from(routed_out[slot * h + col]),
                weighted,
            );
        }
        let routed_f = F::cast_from(weighted);
        let mlp_f = F::cast_from(f32::cast_from(routed_f) + f32::cast_from(shared_out[p]));
        output[p] = F::cast_from(f32::cast_from(residual[p]) + f32::cast_from(mlp_f));
    }
}

#[ruda(launch)]
pub(super) fn apply_logit_bans(
    logits: &mut Array<f32>,
    state: &Array<i32>,
    ban_ids: &Array<u32>,
    vocab: u32,
    max_bans: u32,
) {
    let b = RUDA_POS_X as usize;
    let tid = UNIT_POS as usize;
    let sbase = b * STATE_STRIDE;
    if state[sbase + ST_FINISHED] == 0i32 {
        let cnt = state[sbase + ST_BAN_COUNT] as usize;
        let mut i = tid;
        while i < cnt {
            let tok = ban_ids[b * max_bans as usize + i] as usize;
            if tok < vocab as usize {
                logits[b * vocab as usize + tok] = f32::cast_from(f32::NEG_INFINITY);
            }
            i += 64usize;
        }
    }
}

#[ruda(launch)]
pub(super) fn argmax_stage1(
    logits: &Array<f32>,
    partial_val: &mut Array<f32>,
    partial_idx: &mut Array<u32>,
    vocab: u32,
    #[comptime] chunks: usize,
) {
    let chunk = RUDA_POS_X as usize;
    let b = RUDA_POS_Y as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let unit = warp * 32usize + lane;
    let v_len = vocab as usize;
    let span = (v_len + chunks - 1usize) / chunks;
    let start = chunk * span;
    let end = usize::min(start + span, v_len);
    let lbase = b * v_len;

    let mut best_v = f32::cast_from(f32::NEG_INFINITY);
    let mut best_i = u32::MAX;
    let mut idx = start + unit;
    while idx < end {
        let val = logits[lbase + idx];
        let iu = idx as u32;
        if val > best_v || (val == best_v && iu < best_i) {
            best_v = val;
            best_i = iu;
        }
        idx += 256usize;
    }

    #[unroll]
    for step in 0usize..5usize {
        let mask = comptime!(1u32 << (4usize - step));
        let ov = plane_shuffle_xor(best_v, mask);
        let oi = plane_shuffle_xor(best_i, mask);
        if ov > best_v || (ov == best_v && oi < best_i) {
            best_v = ov;
            best_i = oi;
        }
    }

    let mut smem_v = SharedMemory::<f32>::new(8usize);
    let mut smem_i = SharedMemory::<u32>::new(8usize);
    if lane == 0usize {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    sync_ruda();

    if warp == 0usize {
        let mut wv = f32::cast_from(f32::NEG_INFINITY);
        let mut wi = u32::MAX;
        if lane < 8usize {
            wv = smem_v[lane];
            wi = smem_i[lane];
        }
        #[unroll]
        for step in 0usize..3usize {
            let mask = comptime!(1u32 << (2usize - step));
            let ov = plane_shuffle_xor(wv, mask);
            let oi = plane_shuffle_xor(wi, mask);
            if ov > wv || (ov == wv && oi < wi) {
                wv = ov;
                wi = oi;
            }
        }
        if lane == 0usize {
            partial_val[b * chunks + chunk] = wv;
            partial_idx[b * chunks + chunk] = wi;
        }
    }
}

#[ruda(launch)]
pub(super) fn argmax_commit(
    partial_val: &Array<f32>,
    partial_idx: &Array<u32>,
    state: &mut Array<i32>,
    out_tok: &mut Array<u32>,
    #[comptime] chunks: usize,
) {
    let b = RUDA_POS_X as usize;
    let lane = UNIT_POS_X as usize;
    let warp = UNIT_POS_Y as usize;
    let unit = warp * 32usize + lane;
    let sbase = b * STATE_STRIDE;

    let mut best_v = f32::cast_from(f32::NEG_INFINITY);
    let mut best_i = u32::MAX;
    if unit < chunks {
        best_v = partial_val[b * chunks + unit];
        best_i = partial_idx[b * chunks + unit];
    }

    #[unroll]
    for step in 0usize..5usize {
        let mask = comptime!(1u32 << (4usize - step));
        let ov = plane_shuffle_xor(best_v, mask);
        let oi = plane_shuffle_xor(best_i, mask);
        if ov > best_v || (ov == best_v && oi < best_i) {
            best_v = ov;
            best_i = oi;
        }
    }

    let mut smem_v = SharedMemory::<f32>::new(8usize);
    let mut smem_i = SharedMemory::<u32>::new(8usize);
    if lane == 0usize {
        smem_v[warp] = best_v;
        smem_i[warp] = best_i;
    }
    sync_ruda();

    if warp == 0usize {
        let mut wv = f32::cast_from(f32::NEG_INFINITY);
        let mut wi = u32::MAX;
        if lane < 8usize {
            wv = smem_v[lane];
            wi = smem_i[lane];
        }
        #[unroll]
        for step in 0usize..3usize {
            let mask = comptime!(1u32 << (2usize - step));
            let ov = plane_shuffle_xor(wv, mask);
            let oi = plane_shuffle_xor(wi, mask);
            if ov > wv || (ov == wv && oi < wi) {
                wv = ov;
                wi = oi;
            }
        }
        if lane == 0usize {
            let fin = state[sbase + ST_FINISHED];
            if fin == 0i32 {
                let forced = state[sbase + ST_FORCE_ID];
                let chosen = if forced >= 0i32 { forced as u32 } else { wi };
                out_tok[b] = chosen;
                state[sbase + ST_CUR_TOK] = chosen as i32;
                state[sbase + ST_SEQ_LEN] += 1i32;
            } else {
                out_tok[b] = state[sbase + ST_CUR_TOK] as u32;
            }
        }
    }
}
