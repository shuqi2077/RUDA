//! Full-model fixed-address `CudaGraph` decode engine for DASH sparse attention + MoE VLM/OCR decoders.
//!
//! Collapses all 12+ layers of single-page (`B = 1`) or multi-page batched (`B = 2..16`)
//! autoregressive decoding — Embedding + 2D PageRoPE + DASH `head_cls` routing + `1.5-entmax`
//! + sparse FlashDecoding + Dense/MoE SwiGLU + `lm_head` + N-gram / PageCountGuard logit bans
//! + deterministic 2-stage `argmax` — into ONE single `cuGraphLaunch` per decode step inside
//! a pure-Rust generation loop.

use super::*;
use super::dash_moe_kernels as dk;
use crate::backend_runtime::graph::CudaGraph;
use std::sync::Mutex;

const MAX_PAGES: usize = 64;
const MAX_BANS: usize = 256;
const K_MAX: usize = 16;
const ARGMAX_CHUNKS: usize = 256;

struct LayerWeights {
    input_norm_w: View,
    post_norm_w: View,
    packed_qkv_rqk_w: View,
    o_proj_w: View,
    rq_norm_w: View,
    rk_norm_w: View,
    head_cls_f32: View,
    mlp: LayerMlpWeights,
}

enum LayerMlpWeights {
    Dense {
        gate_up_w: View,
        down_w: View,
    },
    Moe {
        gate_w_f32: View,
        gate_up_bank: View,
        down_bank: View,
        shared: Option<(View, View)>,
    },
}

struct LayerCaches {
    k_cache: View,
    v_cache: View,
    idx_k_cache: View,
    kbar_cache: View,
}

struct StepWorkspace {
    state_i32: View,
    pf_cnt_i32: View,
    bmin_bmax_i32: View,
    ban_ids_u32: View,
    out_tok_u32: View,
    cos_sin: View,
    allow_mask: View,
    hidden_a: View,
    hidden_b: View,
    normed: View,
    qkv_rqk: View,
    q_rot: View,
    idx_q: View,
    sel_topi: View,
    sel_bias: View,
    sel_valid: View,
    attn_out: View,
    dense_gu: View,
    dense_act: View,
    moe_ids: View,
    moe_weights: View,
    moe_expert_counts: View,
    moe_expert_slots: View,
    moe_gu: View,
    moe_act: View,
    moe_down: View,
    shared_out: View,
    logits_f32: View,
    argmax_pv: View,
    argmax_pi: View,
}

struct GraphConfig {
    batch: usize,
    num_layers: usize,
    hidden_size: usize,
    dense_inter: usize,
    moe_inter: usize,
    shared_inter: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    index_dim: usize,
    vocab_size: usize,
    capacity: usize,
    max_nblk: usize,
    block_size: usize,
    local_blocks: usize,
    topm: usize,
    k_budget: usize,
    n_tok: usize,
    page_mod: i32,
    page_token_id: i32,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    use_sigmoid: bool,
    dtype: u32,
    rms_eps: f32,
    routed_scaling: f32,
    inv_sigma: f32,
    idx_scales: Vec<f32>,
    floors: Vec<f32>,
}

struct State {
    client: ComputeClient<CudaRuntime>,
    graph: Option<CudaGraph>,
    cfg: GraphConfig,
    embed_w: View,
    final_norm_w: View,
    lm_head_w: View,
    inv_tok_f32: View,
    inv_page_f32: View,
    layers: Vec<LayerWeights>,
    caches: Vec<LayerCaches>,
    ws: StepWorkspace,
    kernels: usize,
}

pub struct NativeDashMoeGraph {
    stream: u64,
    state: Mutex<State>,
}

fn choose_vector_capped(width: usize, views: &[&View], min_align: usize, max_vec: usize) -> usize {
    for cand in [8usize, 4usize] {
        if cand > max_vec {
            continue;
        }
        let req = min_align.max(cand * 2);
        if width % cand == 0
            && views
                .iter()
                .all(|v| v.handle.offset_start.unwrap_or(0) as usize % req == 0)
        {
            return cand;
        }
    }
    1
}

fn choose_vector(width: usize, views: &[&View], min_align: usize) -> usize {
    choose_vector_capped(width, views, min_align, 8)
}

fn choose_tile_vecs(batch: usize, vector: usize, elem_bytes: usize) -> usize {
    // Keep shared-memory activation staging <= 10 KB per CTA so SM75 (64 KB/SM)
    // runs 6 concurrent CTAs/SM (75% warp occupancy).
    let per_step = batch.saturating_mul(vector).saturating_mul(elem_bytes).max(1);
    (10240 / per_step).clamp(16, 160)
}

fn prepare_rms_batched<F: Float + RudaElement>(
    c: &ComputeClient<CudaRuntime>,
    batch: usize,
    width: usize,
    input: &View,
    weight: &View,
    output: &View,
    eps: f32,
) -> PreparedKernel<CudaRuntime> {
    let vector = choose_vector(width, &[input, weight, output], 16);
    unsafe {
        dk::rms_decode_batched::prepare::<F, CudaRuntime>(
            c,
            RudaCount::Static(batch as u32, 1, 1),
            RudaDim::new_2d(32, 4),
            vector,
            input.array_arg(),
            weight.array_arg(),
            output.array_arg(),
            (width / vector) as u32,
            width as u32,
            eps,
        )
    }
}

fn prepare_multi_linear<F: Float + RudaElement, O: Float + RudaElement>(
    c: &ComputeClient<CudaRuntime>,
    batch: usize,
    k_width: usize,
    n_cols: usize,
    input: &View,
    weight: &View,
    residual: Option<&View>,
    output: &View,
) -> PreparedKernel<CudaRuntime> {
    // Cap vector width to 4 when batch >= 8 so batch * vector <= 64 FP32 accumulator
    // registers per thread (zero `.local` spilling and >=5 CTAs/SM on SM75).
    let max_vec = if batch >= 8 { 4 } else { 8 };
    let vector = choose_vector_capped(k_width, &[input, weight], 16, max_vec);
    let tile_vecs = choose_tile_vecs(batch, vector, std::mem::size_of::<F>());
    let res_view = residual.unwrap_or(output);
    unsafe {
        dk::multi_row_linear::prepare::<F, O, CudaRuntime>(
            c,
            RudaCount::Static(n_cols.div_ceil(4) as u32, 1, 1),
            RudaDim::new_2d(32, 4),
            vector,
            input.array_arg(),
            weight.array_arg(),
            res_view.array_arg(),
            output.array_arg(),
            (k_width / vector) as u32,
            n_cols as u32,
            batch,
            tile_vecs,
            residual.is_some(),
        )
    }
}

fn prepare_moe_gemv<F: Float + RudaElement>(
    c: &ComputeClient<CudaRuntime>,
    batch: usize,
    num_experts: usize,
    top_k: usize,
    k_width: usize,
    out_cols: usize,
    expand_input: bool,
    input: &View,
    bank: &View,
    moe_ids: &View,
    expert_counts: &View,
    expert_slots: &View,
    output: &View,
) -> PreparedKernel<CudaRuntime> {
    let vector = choose_vector(k_width, &[input, bank], 16);
    if batch >= 4 {
        let tile_vecs = choose_tile_vecs(4, vector, std::mem::size_of::<F>());
        unsafe {
            dk::moe_expert_centric_gemv::prepare::<F, CudaRuntime>(
                c,
                RudaCount::Static(out_cols.div_ceil(4) as u32, num_experts as u32, 1),
                RudaDim::new_2d(32, 4),
                vector,
                input.array_arg(),
                bank.array_arg(),
                expert_counts.array_arg(),
                expert_slots.array_arg(),
                output.array_arg(),
                (k_width / vector) as u32,
                out_cols as u32,
                batch,
                top_k,
                tile_vecs,
                expand_input,
            )
        }
    } else {
        let total_slots = batch * top_k;
        unsafe {
            dk::moe_grouped_gemv_slot::prepare::<F, CudaRuntime>(
                c,
                RudaCount::Static(out_cols.div_ceil(4) as u32, total_slots as u32, 1),
                RudaDim::new_2d(32, 4),
                vector,
                input.array_arg(),
                bank.array_arg(),
                moe_ids.array_arg(),
                output.array_arg(),
                (k_width / vector) as u32,
                out_cols as u32,
                top_k,
                expand_input,
            )
        }
    }
}

fn build_prepared_nodes(s: &State) -> Vec<PreparedKernel<CudaRuntime>> {
    let c = &s.client;
    let cfg = &s.cfg;
    let ws = &s.ws;
    let batch = cfg.batch;
    let h = cfg.hidden_size;
    let q_width = cfg.num_heads * cfg.head_dim;
    let kv_width = cfg.num_kv_heads * cfg.head_dim;
    let proj_width = q_width + 2 * kv_width + 2 * cfg.index_dim;
    let inv_sqrt_id = ((cfg.index_dim as f64).sqrt().recip()) as f32;
    let attn_scale = ((cfg.head_dim as f64).sqrt().recip()) as f32;
    let local_window = (cfg.local_blocks * cfg.block_size) as i32;

    let mut nodes = Vec::with_capacity(cfg.num_layers * 16 + 8);

    macro_rules! build_typed {
        ($ty:ty) => {{
            // 0. Advance 2D PageRoPE + allow_mask + cos/sin + token embedding into hidden_a
            nodes.push(unsafe {
                dk::step_embed_trig_allow::prepare::<$ty, CudaRuntime>(
                    c,
                    RudaCount::Static(batch as u32, 1, 1),
                    RudaDim::new_1d(128),
                    s.embed_w.array_arg(),
                    s.inv_tok_f32.array_arg(),
                    s.inv_page_f32.array_arg(),
                    ws.state_i32.array_arg(),
                    ws.pf_cnt_i32.array_arg(),
                    ws.bmin_bmax_i32.array_arg(),
                    ws.cos_sin.array_arg(),
                    ws.allow_mask.array_arg(),
                    ws.hidden_a.array_arg(),
                    h as u32,
                    cfg.page_token_id,
                    MAX_PAGES as u32,
                    cfg.max_nblk as u32,
                    cfg.page_mod,
                    cfg.block_size,
                    cfg.head_dim,
                    cfg.n_tok,
                )
            });

            for (layer_idx, (lw, lc)) in s.layers.iter().zip(s.caches.iter()).enumerate() {
                // 1. Input RMSNorm: hidden_a -> normed
                nodes.push(prepare_rms_batched::<$ty>(
                    c,
                    batch,
                    h,
                    &ws.hidden_a,
                    &lw.input_norm_w,
                    &ws.normed,
                    cfg.rms_eps,
                ));

                // 2. Fused [Q, K, V, router_Q, router_K] projection: normed -> qkv_rqk
                nodes.push(prepare_multi_linear::<$ty, $ty>(
                    c,
                    batch,
                    h,
                    proj_width,
                    &ws.normed,
                    &lw.packed_qkv_rqk_w,
                    None,
                    &ws.qkv_rqk,
                ));

                // 3a. Fused Main RoPE + KV Cache write + Router Gemma RMSNorm + Router RoPE
                //     + idx_k_cache global commit
                nodes.push(unsafe {
                    dk::dash_rope_norm_cache::prepare::<$ty, CudaRuntime>(
                        c,
                        RudaCount::Static(batch as u32, 1, 1),
                        RudaDim::new_1d(256),
                        ws.qkv_rqk.array_arg(),
                        ws.cos_sin.array_arg(),
                        lw.rq_norm_w.array_arg(),
                        lw.rk_norm_w.array_arg(),
                        ws.state_i32.array_arg(),
                        ws.q_rot.array_arg(),
                        lc.k_cache.array_arg(),
                        lc.v_cache.array_arg(),
                        ws.idx_q.array_arg(),
                        lc.idx_k_cache.array_arg(),
                        cfg.num_heads as u32,
                        cfg.num_kv_heads as u32,
                        cfg.capacity as u32,
                        cfg.rms_eps,
                        cfg.head_dim,
                        cfg.index_dim,
                    )
                });

                // 3b. Dedicated post-flush incremental head_cls kbar summary whenever a 32-token
                //     block completes (reads globally-committed idx_k_cache across kernel boundary)
                nodes.push(unsafe {
                    dk::dash_summarize_completed_kbar::prepare::<CudaRuntime>(
                        c,
                        RudaCount::Static(batch as u32, 1, 1),
                        RudaDim::new_1d(cfg.index_dim.max(cfg.block_size) as u32),
                        lc.idx_k_cache.array_arg(),
                        lw.head_cls_f32.array_arg(),
                        ws.state_i32.array_arg(),
                        lc.kbar_cache.array_arg(),
                        cfg.capacity as u32,
                        cfg.max_nblk as u32,
                        inv_sqrt_id,
                        cfg.block_size,
                        cfg.index_dim,
                    )
                });

                // 4. Fused DASH block scoring + candidacy + Top-M + 1.5-entmax + Top-K bias
                nodes.push(unsafe {
                    dk::dash_route_entmax_select::prepare::<CudaRuntime>(
                        c,
                        RudaCount::Static(batch as u32, 1, 1),
                        RudaDim::new_2d(32, 4),
                        ws.idx_q.array_arg(),
                        lc.kbar_cache.array_arg(),
                        ws.allow_mask.array_arg(),
                        ws.state_i32.array_arg(),
                        ws.sel_topi.array_arg(),
                        ws.sel_bias.array_arg(),
                        ws.sel_valid.array_arg(),
                        cfg.local_blocks as i32,
                        cfg.idx_scales[layer_idx],
                        cfg.floors[layer_idx],
                        cfg.inv_sigma,
                        inv_sqrt_id,
                        cfg.topm as u32,
                        cfg.k_budget as u32,
                        cfg.block_size,
                        cfg.index_dim,
                        cfg.max_nblk,
                        K_MAX,
                    )
                });

                // 5. Fused zero-copy Sparse FlashDecoding over remote Top-K UNION local window
                nodes.push(unsafe {
                    dk::dash_sparse_flash_decode::prepare::<$ty, CudaRuntime>(
                        c,
                        RudaCount::Static(cfg.num_heads as u32, batch as u32, 1),
                        RudaDim::new_2d(32, 4),
                        ws.q_rot.array_arg(),
                        lc.k_cache.array_arg(),
                        lc.v_cache.array_arg(),
                        ws.sel_topi.array_arg(),
                        ws.sel_bias.array_arg(),
                        ws.sel_valid.array_arg(),
                        ws.state_i32.array_arg(),
                        ws.attn_out.array_arg(),
                        cfg.num_heads as u32,
                        cfg.num_kv_heads as u32,
                        cfg.capacity as u32,
                        local_window,
                        attn_scale,
                        cfg.block_size,
                        cfg.head_dim,
                        K_MAX,
                    )
                });

                // 6. Output projection + fused residual add: o_proj(attn_out) + hidden_a -> hidden_b
                nodes.push(prepare_multi_linear::<$ty, $ty>(
                    c,
                    batch,
                    q_width,
                    h,
                    &ws.attn_out,
                    &lw.o_proj_w,
                    Some(&ws.hidden_a),
                    &ws.hidden_b,
                ));

                // 7. Post-attention RMSNorm: hidden_b -> normed
                nodes.push(prepare_rms_batched::<$ty>(
                    c,
                    batch,
                    h,
                    &ws.hidden_b,
                    &lw.post_norm_w,
                    &ws.normed,
                    cfg.rms_eps,
                ));

                // 8. Dense SwiGLU or 64-Expert MoE + Shared Experts -> hidden_a
                match &lw.mlp {
                    LayerMlpWeights::Dense { gate_up_w, down_w } => {
                        let di = cfg.dense_inter;
                        let gu_slice = View::packed(
                            ws.dense_gu.handle.clone(),
                            vec![batch, 2 * di],
                            cfg.dtype,
                        );
                        let act_slice = View::packed(
                            ws.dense_act.handle.clone(),
                            vec![batch, di],
                            cfg.dtype,
                        );
                        nodes.push(prepare_multi_linear::<$ty, $ty>(
                            c,
                            batch,
                            h,
                            2 * di,
                            &ws.normed,
                            gate_up_w,
                            None,
                            &gu_slice,
                        ));
                        nodes.push(unsafe {
                            dk::swiglu_batched::prepare::<$ty, CudaRuntime>(
                                c,
                                RudaCount::Static((batch * di).div_ceil(128) as u32, 1, 1),
                                RudaDim::new_1d(128),
                                gu_slice.array_arg(),
                                act_slice.array_arg(),
                                di as u32,
                            )
                        });
                        nodes.push(prepare_multi_linear::<$ty, $ty>(
                            c,
                            batch,
                            di,
                            h,
                            &act_slice,
                            down_w,
                            Some(&ws.hidden_b),
                            &ws.hidden_a,
                        ));
                    }
                    LayerMlpWeights::Moe {
                        gate_w_f32,
                        gate_up_bank,
                        down_bank,
                        shared,
                    } => {
                        let mi = cfg.moe_inter;
                        let gate_vec = choose_vector(h, &[&ws.normed, gate_w_f32], 32);
                        nodes.push(unsafe {
                            dk::moe_gate_softmax_topk::prepare::<$ty, CudaRuntime>(
                                c,
                                RudaCount::Static(batch as u32, 1, 1),
                                RudaDim::new_2d(32, 4),
                                gate_vec,
                                ws.normed.array_arg(),
                                gate_w_f32.array_arg(),
                                ws.moe_ids.array_arg(),
                                ws.moe_weights.array_arg(),
                                (h / gate_vec) as u32,
                                cfg.routed_scaling,
                                cfg.num_experts,
                                cfg.top_k,
                                cfg.norm_topk_prob,
                                cfg.use_sigmoid,
                            )
                        });

                        if batch >= 4 {
                            nodes.push(unsafe {
                                dk::moe_build_expert_dispatch::prepare::<CudaRuntime>(
                                    c,
                                    RudaCount::Static(cfg.num_experts.div_ceil(64) as u32, 1, 1),
                                    RudaDim::new_1d(64),
                                    ws.moe_ids.array_arg(),
                                    ws.state_i32.array_arg(),
                                    ws.moe_expert_counts.array_arg(),
                                    ws.moe_expert_slots.array_arg(),
                                    cfg.num_experts,
                                    batch,
                                    cfg.top_k,
                                )
                            });
                        }

                        nodes.push(prepare_moe_gemv::<$ty>(
                            c,
                            batch,
                            cfg.num_experts,
                            cfg.top_k,
                            h,
                            2 * mi,
                            true,
                            &ws.normed,
                            gate_up_bank,
                            &ws.moe_ids,
                            &ws.moe_expert_counts,
                            &ws.moe_expert_slots,
                            &ws.moe_gu,
                        ));

                        nodes.push(unsafe {
                            dk::swiglu_batched::prepare::<$ty, CudaRuntime>(
                                c,
                                RudaCount::Static(
                                    (batch * cfg.top_k * mi).div_ceil(128) as u32,
                                    1,
                                    1,
                                ),
                                RudaDim::new_1d(128),
                                ws.moe_gu.array_arg(),
                                ws.moe_act.array_arg(),
                                mi as u32,
                            )
                        });

                        nodes.push(prepare_moe_gemv::<$ty>(
                            c,
                            batch,
                            cfg.num_experts,
                            cfg.top_k,
                            mi,
                            h,
                            false,
                            &ws.moe_act,
                            down_bank,
                            &ws.moe_ids,
                            &ws.moe_expert_counts,
                            &ws.moe_expert_slots,
                            &ws.moe_down,
                        ));

                        if let Some((sh_gu_w, sh_dn_w)) = shared {
                            let si = cfg.shared_inter;
                            let gu_slice = View::packed(
                                ws.dense_gu.handle.clone(),
                                vec![batch, 2 * si],
                                cfg.dtype,
                            );
                            let act_slice = View::packed(
                                ws.dense_act.handle.clone(),
                                vec![batch, si],
                                cfg.dtype,
                            );
                            nodes.push(prepare_multi_linear::<$ty, $ty>(
                                c,
                                batch,
                                h,
                                2 * si,
                                &ws.normed,
                                sh_gu_w,
                                None,
                                &gu_slice,
                            ));
                            nodes.push(unsafe {
                                dk::swiglu_batched::prepare::<$ty, CudaRuntime>(
                                    c,
                                    RudaCount::Static((batch * si).div_ceil(128) as u32, 1, 1),
                                    RudaDim::new_1d(128),
                                    gu_slice.array_arg(),
                                    act_slice.array_arg(),
                                    si as u32,
                                )
                            });
                            nodes.push(prepare_multi_linear::<$ty, $ty>(
                                c,
                                batch,
                                si,
                                h,
                                &act_slice,
                                sh_dn_w,
                                None,
                                &ws.shared_out,
                            ));
                        }

                        nodes.push(unsafe {
                            dk::moe_combine_residual::prepare::<$ty, CudaRuntime>(
                                c,
                                RudaCount::Static((batch * h).div_ceil(128) as u32, 1, 1),
                                RudaDim::new_1d(128),
                                ws.hidden_b.array_arg(),
                                ws.shared_out.array_arg(),
                                ws.moe_down.array_arg(),
                                ws.moe_weights.array_arg(),
                                ws.hidden_a.array_arg(),
                                h as u32,
                                cfg.top_k,
                            )
                        });
                    }
                }
            }

            // Final RMSNorm: hidden_a -> normed
            nodes.push(prepare_rms_batched::<$ty>(
                c,
                batch,
                h,
                &ws.hidden_a,
                &s.final_norm_w,
                &ws.normed,
                cfg.rms_eps,
            ));

            // LM Head directly to FP32 logits: normed -> logits_f32
            nodes.push(prepare_multi_linear::<$ty, f32>(
                c,
                batch,
                h,
                cfg.vocab_size,
                &ws.normed,
                &s.lm_head_w,
                None,
                &ws.logits_f32,
            ));
        }};
    }

    match cfg.dtype {
        1 => build_typed!(f16),
        2 => build_typed!(bf16),
        _ => panic!("DASH MoE CudaGraph requires F16 or BF16 model weights"),
    }

    // Apply N-gram + PageCountGuard bans in place on logits_f32
    nodes.push(unsafe {
        dk::apply_logit_bans::prepare::<CudaRuntime>(
            c,
            RudaCount::Static(batch as u32, 1, 1),
            RudaDim::new_1d(64),
            ws.logits_f32.array_arg(),
            ws.state_i32.array_arg(),
            ws.ban_ids_u32.array_arg(),
            cfg.vocab_size as u32,
            MAX_BANS as u32,
        )
    });

    // Deterministic 2-stage Argmax + force_id override + cur_tok / seq_len commit
    nodes.push(unsafe {
        dk::argmax_stage1::prepare::<CudaRuntime>(
            c,
            RudaCount::Static(ARGMAX_CHUNKS as u32, batch as u32, 1),
            RudaDim::new_2d(32, 8),
            ws.logits_f32.array_arg(),
            ws.argmax_pv.array_arg(),
            ws.argmax_pi.array_arg(),
            cfg.vocab_size as u32,
            ARGMAX_CHUNKS,
        )
    });

    nodes.push(unsafe {
        dk::argmax_commit::prepare::<CudaRuntime>(
            c,
            RudaCount::Static(batch as u32, 1, 1),
            RudaDim::new_2d(32, 8),
            ws.argmax_pv.array_arg(),
            ws.argmax_pi.array_arg(),
            ws.state_i32.array_arg(),
            ws.out_tok_u32.array_arg(),
            ARGMAX_CHUNKS,
        )
    });

    nodes
}

fn fill_u32_on_client(
    c: &ComputeClient<CudaRuntime>,
    dst: &View,
    value: u32,
    offset_words: usize,
    count_words: usize,
) {
    if count_words == 0 {
        return;
    }
    let word_view = View::packed(dst.handle.clone(), vec![dst.len], 5);
    unsafe {
        dk::fill_u32_words::launch::<CudaRuntime>(
            c,
            RudaCount::Static(count_words.div_ceil(256) as u32, 1, 1),
            RudaDim::new_1d(256),
            word_view.array_arg(),
            value,
            offset_words as u32,
            count_words as u32,
        );
    }
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

fn upload_u32_words(c: &ComputeClient<CudaRuntime>, dst: &View, words: &[u32]) {
    if words.is_empty() {
        return;
    }
    assert!(words.len() <= dst.len, "upload_u32_words exceeds destination view");
    let byte_len = words.len() * 4;
    let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, byte_len) };
    let staging = View::packed(c.create_from_slice(bytes), vec![words.len()], 5);
    let dst_u32 = View::packed(dst.handle.clone(), vec![dst.len], 5);
    unsafe {
        dk::copy_u32_words::launch::<CudaRuntime>(
            c,
            RudaCount::Static(words.len().div_ceil(256) as u32, 1, 1),
            RudaDim::new_1d(256),
            staging.array_arg(),
            dst_u32.array_arg(),
            words.len() as u32,
        );
    }
    UPLOAD.fetch_add(byte_len as u64, Ordering::Relaxed);
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
}

fn upload_i32_words(c: &ComputeClient<CudaRuntime>, dst: &View, words: &[i32]) {
    let as_u32 = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u32, words.len()) };
    upload_u32_words(c, dst, as_u32);
}

fn compute_step_constraints(
    gen_ids: &[i32],
    expected_pages: i32,
    guard_mcum: usize,
    guard_page_len: usize,
    page_id: i32,
    eos_id: i32,
    max_page_tokens: usize,
    ngram_size: usize,
    ngram_window: usize,
    whitelist: &[i32],
) -> (i32, Vec<u32>) {
    let mut bans: Vec<u32> = Vec::new();

    // 1. _uocr_no_repeat_ngram (runs first in _uocr_generate)
    if ngram_size > 0 && gen_ids.len() >= ngram_size {
        let prefix_len = ngram_size - 1;
        let prefix = &gen_ids[gen_ids.len() - prefix_len..];
        let start = gen_ids.len().saturating_sub(ngram_window);
        let end = gen_ids.len() - ngram_size + 1;
        for i in start..end {
            if &gen_ids[i..i + prefix_len] == prefix {
                let cand = gen_ids[i + prefix_len];
                if cand >= 0 && !whitelist.contains(&cand) {
                    let cu = cand as u32;
                    if !bans.contains(&cu) && bans.len() < MAX_BANS - 1 {
                        bans.push(cu);
                    }
                }
            }
        }
    }

    // 2. _uocr_page_count_guard (runs second in _uocr_generate)
    let mut force_id = -1i32;
    if expected_pages > 0 {
        let exp = expected_pages as usize;
        if guard_mcum > exp {
            let eu = eos_id as u32;
            force_id = if bans.contains(&eu) { 0 } else { eos_id };
            bans.clear();
        } else if max_page_tokens > 0 && guard_page_len >= max_page_tokens {
            let tid = if guard_mcum < exp { page_id } else { eos_id };
            let tu = tid as u32;
            force_id = if bans.contains(&tu) { 0 } else { tid };
            bans.clear();
        } else if guard_mcum < exp && eos_id >= 0 {
            let eu = eos_id as u32;
            if !bans.contains(&eu) && bans.len() < MAX_BANS {
                bans.push(eu);
            }
        }
    }

    (force_id, bans)
}

#[unsafe(no_mangle)]
pub extern "C" fn ruda_torch_dash_moe_api_version() -> u32 {
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn ruda_torch_dash_moe_graph(
    op: u32,
    plan: *mut *mut NativeDashMoeGraph,
    descriptors: *const Descriptor,
    desc_count: usize,
    u64_args: *const u64,
    u64_count: usize,
    f32_args: *const f32,
    f32_count: usize,
    i32_args: *const i32,
    i32_count: usize,
    out_i32: *mut i32,
    out_i32_cap: usize,
    result: *mut u64,
) -> i32 {
    checked(|| {
        assert!(!plan.is_null() && !result.is_null());
        unsafe {
            *result = 0;
        }

        if op == 0 {
            assert!(unsafe { (*plan).is_null() }, "NativeDashMoeGraph plan must be null on build");
            assert_eq!(u64_count, 24, "NativeDashMoeGraph expects 24 u64 config words");
            let u = unsafe { abi::slice(u64_args, 24) };
            let batch = u[0] as usize;
            let num_layers = u[1] as usize;
            let hidden_size = u[2] as usize;
            let dense_inter = u[3] as usize;
            let moe_inter = u[4] as usize;
            let shared_inter = u[5] as usize;
            let num_heads = u[6] as usize;
            let num_kv_heads = u[7] as usize;
            let head_dim = u[8] as usize;
            let index_dim = u[9] as usize;
            let vocab_size = u[10] as usize;
            let capacity = u[11] as usize;
            let block_size = u[12] as usize;
            let local_blocks = u[13] as usize;
            let topm = u[14] as usize;
            let k_budget = u[15] as usize;
            let n_tok = u[16] as usize;
            let page_mod = u[17] as i32;
            let page_token_id = u[18] as i32;
            let num_experts = u[19] as usize;
            let top_k = u[20] as usize;
            let norm_topk_prob = u[21] != 0;
            let use_sigmoid = u[22] != 0;
            let layer_moe_mask = u[23];

            assert!((1..=16).contains(&batch), "batch must be in 1..=16");
            assert!((1..=64).contains(&num_layers), "num_layers must be in 1..=64");
            assert!(hidden_size > 0 && num_heads > 0 && num_kv_heads > 0 && num_heads % num_kv_heads == 0);
            assert!(head_dim >= 32 && head_dim % 32 == 0 && head_dim <= 256);
            assert!(index_dim >= 2 && index_dim % 2 == 0 && index_dim <= 128 && index_dim <= head_dim);
            assert!(block_size == 32, "DASH CudaGraph requires block_size == 32");
            assert!(local_blocks >= 1);
            assert!((1..=32).contains(&topm) && (1..=K_MAX).contains(&k_budget));
            assert!(n_tok < head_dim / 2);
            assert!(vocab_size > 0 && capacity >= block_size && capacity <= 16384);

            let max_nblk = if capacity <= 8192 { 256 } else { 512 };
            assert_eq!(f32_count, 3 + 2 * num_layers);
            let f = unsafe { abi::slice(f32_args, f32_count) };
            let rms_eps = f[0];
            let routed_scaling = f[1];
            let inv_sigma = f[2];
            let idx_scales = f[3..3 + num_layers].to_vec();
            let floors = f[3 + num_layers..3 + 2 * num_layers].to_vec();

            let views: Vec<View> = unsafe { abi::slice(descriptors, desc_count) }
                .iter()
                .map(|d| unsafe { abi::view(d) })
                .collect();
            for v in &views {
                operation_graph::packed(v);
            }
            assert!(views.len() >= 5);
            let dtype = views[0].dtype;
            assert!(matches!(dtype, 1 | 2), "NativeDashMoeGraph requires F16 or BF16 weights");

            let embed_w = views[0].clone();
            let final_norm_w = views[1].clone();
            let lm_head_w = views[2].clone();
            let inv_tok_f32 = views[3].clone();
            let inv_page_f32 = views[4].clone();

            assert_eq!(embed_w.shape, vec![vocab_size, hidden_size]);
            assert_eq!(final_norm_w.shape, vec![hidden_size]);
            assert_eq!(lm_head_w.shape, vec![vocab_size, hidden_size]);
            assert_eq!(inv_tok_f32.dtype, 0);
            assert_eq!(inv_page_f32.dtype, 0);
            assert_eq!(inv_tok_f32.len, n_tok);
            assert_eq!(inv_page_f32.len, head_dim / 2 - n_tok);

            let proj_width = num_heads * head_dim + 2 * num_kv_heads * head_dim + 2 * index_dim;
            let mut cursor = 5usize;
            let mut layers = Vec::with_capacity(num_layers);
            for l in 0..num_layers {
                let is_moe = ((layer_moe_mask >> l) & 1) != 0;
                let need = 7 + if is_moe {
                    3 + if shared_inter > 0 { 2 } else { 0 }
                } else {
                    2
                };
                assert!(cursor + need <= views.len(), "insufficient layer tensor descriptors");
                let input_norm_w = views[cursor].clone();
                let post_norm_w = views[cursor + 1].clone();
                let packed_qkv_rqk_w = views[cursor + 2].clone();
                let o_proj_w = views[cursor + 3].clone();
                let rq_norm_w = views[cursor + 4].clone();
                let rk_norm_w = views[cursor + 5].clone();
                let head_cls_f32 = views[cursor + 6].clone();
                cursor += 7;

                assert_eq!(input_norm_w.shape, vec![hidden_size]);
                assert_eq!(post_norm_w.shape, vec![hidden_size]);
                assert_eq!(packed_qkv_rqk_w.shape, vec![proj_width, hidden_size]);
                assert_eq!(o_proj_w.shape, vec![hidden_size, num_heads * head_dim]);
                assert_eq!(rq_norm_w.shape, vec![index_dim]);
                assert_eq!(rk_norm_w.shape, vec![index_dim]);
                assert_eq!(head_cls_f32.shape, vec![index_dim]);
                assert_eq!(head_cls_f32.dtype, 0);
                for wv in [
                    &input_norm_w,
                    &post_norm_w,
                    &packed_qkv_rqk_w,
                    &o_proj_w,
                    &rq_norm_w,
                    &rk_norm_w,
                ] {
                    assert_eq!(wv.dtype, dtype);
                }

                let mlp = if is_moe {
                    assert!((1..=256).contains(&num_experts));
                    assert!((1..=16).contains(&top_k) && top_k <= num_experts && moe_inter > 0);
                    let gate_w_f32 = views[cursor].clone();
                    let gate_up_bank = views[cursor + 1].clone();
                    let down_bank = views[cursor + 2].clone();
                    cursor += 3;
                    assert_eq!(gate_w_f32.dtype, 0);
                    assert_eq!(gate_w_f32.shape, vec![num_experts, hidden_size]);
                    assert_eq!(gate_up_bank.dtype, dtype);
                    assert_eq!(gate_up_bank.shape, vec![num_experts, 2 * moe_inter, hidden_size]);
                    assert_eq!(down_bank.dtype, dtype);
                    assert_eq!(down_bank.shape, vec![num_experts, hidden_size, moe_inter]);
                    let shared = if shared_inter > 0 {
                        let s_gu = views[cursor].clone();
                        let s_dn = views[cursor + 1].clone();
                        cursor += 2;
                        assert_eq!(s_gu.dtype, dtype);
                        assert_eq!(s_dn.dtype, dtype);
                        assert_eq!(s_gu.shape, vec![2 * shared_inter, hidden_size]);
                        assert_eq!(s_dn.shape, vec![hidden_size, shared_inter]);
                        Some((s_gu, s_dn))
                    } else {
                        None
                    };
                    LayerMlpWeights::Moe {
                        gate_w_f32,
                        gate_up_bank,
                        down_bank,
                        shared,
                    }
                } else {
                    assert!(dense_inter > 0);
                    let gate_up_w = views[cursor].clone();
                    let down_w = views[cursor + 1].clone();
                    cursor += 2;
                    assert_eq!(gate_up_w.dtype, dtype);
                    assert_eq!(down_w.dtype, dtype);
                    assert_eq!(gate_up_w.shape, vec![2 * dense_inter, hidden_size]);
                    assert_eq!(down_w.shape, vec![hidden_size, dense_inter]);
                    LayerMlpWeights::Dense { gate_up_w, down_w }
                };

                layers.push(LayerWeights {
                    input_norm_w,
                    post_norm_w,
                    packed_qkv_rqk_w,
                    o_proj_w,
                    rq_norm_w,
                    rk_norm_w,
                    head_cls_f32,
                    mlp,
                });
            }
            assert_eq!(cursor, views.len(), "unexpected trailing descriptors in NativeDashMoeGraph");

            // Return any idle default-stream pages to CUDA before allocating graph buffers.
            let _ = super::allocation::empty_cache(None);

            let c = client().fixed_execution_queue();
            let alloc = |shape: Vec<usize>, kind: u32| -> View {
                let len = shape
                    .iter()
                    .try_fold(1usize, |a, &b| a.checked_mul(b))
                    .expect("workspace shape overflow");
                let bytes = len.max(1) * element_bytes(kind);
                View::packed(c.empty(bytes), shape, kind)
            };

            let mut caches = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let k_cache = alloc(vec![batch, num_kv_heads, capacity, head_dim], dtype);
                let v_cache = alloc(vec![batch, num_kv_heads, capacity, head_dim], dtype);
                let idx_k_cache = alloc(vec![batch, capacity, index_dim], 0);
                let kbar_cache = alloc(vec![batch, max_nblk, index_dim], 0);
                fill_u32_on_client(&c, &idx_k_cache, 0, 0, idx_k_cache.len);
                fill_u32_on_client(&c, &kbar_cache, 0, 0, kbar_cache.len);
                caches.push(LayerCaches {
                    k_cache,
                    v_cache,
                    idx_k_cache,
                    kbar_cache,
                });
            }

            let max_dense_inter = dense_inter.max(shared_inter).max(1);
            let eff_tk = top_k.max(1);
            let eff_mi = moe_inter.max(1);
            let eff_ne = num_experts.max(1);
            let ws = StepWorkspace {
                state_i32: alloc(vec![batch * dk::STATE_STRIDE], 5),
                pf_cnt_i32: alloc(vec![batch * MAX_PAGES], 5),
                bmin_bmax_i32: alloc(vec![batch * max_nblk * 2], 5),
                ban_ids_u32: alloc(vec![batch * MAX_BANS], 5),
                out_tok_u32: alloc(vec![batch], 5),
                cos_sin: alloc(vec![batch, 2 * head_dim], dtype),
                allow_mask: alloc(vec![batch, max_nblk], 5),
                hidden_a: alloc(vec![batch, hidden_size], dtype),
                hidden_b: alloc(vec![batch, hidden_size], dtype),
                normed: alloc(vec![batch, hidden_size], dtype),
                qkv_rqk: alloc(vec![batch, proj_width], dtype),
                q_rot: alloc(vec![batch, num_heads * head_dim], dtype),
                idx_q: alloc(vec![batch, index_dim], 0),
                sel_topi: alloc(vec![batch, K_MAX], 5),
                sel_bias: alloc(vec![batch, K_MAX], 0),
                sel_valid: alloc(vec![batch, K_MAX], 5),
                attn_out: alloc(vec![batch, num_heads * head_dim], dtype),
                dense_gu: alloc(vec![batch, 2 * max_dense_inter], dtype),
                dense_act: alloc(vec![batch, max_dense_inter], dtype),
                moe_ids: alloc(vec![batch * eff_tk], 5),
                moe_weights: alloc(vec![batch * eff_tk], 0),
                moe_expert_counts: alloc(vec![eff_ne], 5),
                moe_expert_slots: alloc(vec![eff_ne * batch], 5),
                moe_gu: alloc(vec![batch * eff_tk, 2 * eff_mi], dtype),
                moe_act: alloc(vec![batch * eff_tk, eff_mi], dtype),
                moe_down: alloc(vec![batch * eff_tk, hidden_size], dtype),
                shared_out: alloc(vec![batch, hidden_size], dtype),
                logits_f32: alloc(vec![batch, vocab_size], 0),
                argmax_pv: alloc(vec![batch, ARGMAX_CHUNKS], 0),
                argmax_pi: alloc(vec![batch, ARGMAX_CHUNKS], 5),
            };
            // Zero shared_out once so layers with shared_inter == 0 contribute 0.0 cleanly.
            fill_u32_on_client(&c, &ws.shared_out, 0, 0, ws.shared_out.len.div_ceil(2));

            let cfg = GraphConfig {
                batch,
                num_layers,
                hidden_size,
                dense_inter,
                moe_inter,
                shared_inter,
                num_heads,
                num_kv_heads,
                head_dim,
                index_dim,
                vocab_size,
                capacity,
                max_nblk,
                block_size,
                local_blocks,
                topm,
                k_budget,
                n_tok,
                page_mod,
                page_token_id,
                num_experts,
                top_k,
                norm_topk_prob,
                use_sigmoid,
                dtype,
                rms_eps,
                routed_scaling,
                inv_sigma,
                idx_scales,
                floors,
            };

            let mut state = State {
                client: c,
                graph: None,
                cfg,
                embed_w,
                final_norm_w,
                lm_head_w,
                inv_tok_f32,
                inv_page_f32,
                layers,
                caches,
                ws,
                kernels: 0,
            };

            let nodes = build_prepared_nodes(&state);
            state.kernels = nodes.len();
            state.graph = Some(
                unsafe { CudaGraph::build(&state.client, nodes) }
                    .expect("NativeDashMoeGraph build failed"),
            );
            sync(&state.client);

            unsafe {
                *result = state.kernels as u64;
                *plan = Box::into_raw(Box::new(NativeDashMoeGraph {
                    stream: streams::current(),
                    state: Mutex::new(state),
                }));
            }
            static_graph::BUILDS.fetch_add(1, Ordering::Relaxed);
            return;
        }

        if op == 3 && unsafe { (*plan).is_null() } {
            return;
        }
        let native = unsafe { abi::reference(*plan) };
        {
            let mut s = native.state.lock().expect("NativeDashMoeGraph lock poisoned");
            match op {
                // op 1: load_prefill_slot(batch_slot, prefill_len, [k_0, v_0, idx_k_0, ...])
                1 => {
                    assert_eq!(native.stream, streams::current(), "NativeDashMoeGraph stream changed");
                    assert_eq!(u64_count, 2);
                    let u = unsafe { abi::slice(u64_args, 2) };
                    let batch_slot = u[0] as usize;
                    let prefill_len = u[1] as usize;
                    let l_cnt = s.cfg.num_layers;
                    assert!(batch_slot < s.cfg.batch, "batch_slot out of range");
                    assert!(
                        prefill_len > 0 && prefill_len < s.cfg.capacity,
                        "prefill_len {prefill_len} exceeds graph capacity {}",
                        s.cfg.capacity
                    );
                    assert_eq!(desc_count, 3 * l_cnt);

                    // Ensure eager PyTorch prefill writes on current stream have completed.
                    streams::device_sync();

                    let src_views: Vec<View> = unsafe { abi::slice(descriptors, desc_count) }
                        .iter()
                        .map(|d| unsafe { abi::view(d) })
                        .collect();

                    let kv_heads = s.cfg.num_kv_heads;
                    let hd = s.cfg.head_dim;
                    let id = s.cfg.index_dim;
                    let cap = s.cfg.capacity;
                    let bs = s.cfg.block_size;
                    let max_nblk = s.cfg.max_nblk;
                    let complete_blocks = prefill_len / bs;
                    let inv_sqrt_id = ((id as f64).sqrt().recip()) as f32;
                    let kv_total = kv_heads * prefill_len * hd;
                    let idx_total = prefill_len * id;

                    for l in 0..l_cnt {
                        let sk = &src_views[3 * l];
                        let sv = &src_views[3 * l + 1];
                        let sidx = &src_views[3 * l + 2];

                        assert_eq!(sk.dtype, s.cfg.dtype);
                        assert_eq!(sv.dtype, s.cfg.dtype);
                        assert_eq!(sidx.dtype, 0);
                        assert_eq!(sk.shape, vec![1, kv_heads, prefill_len, hd]);
                        assert_eq!(sv.shape, vec![1, kv_heads, prefill_len, hd]);
                        assert_eq!(sidx.shape, vec![1, prefill_len, id]);
                        assert!(sk.strides[3] == 1 && sk.strides[2] == hd && sk.strides[1] % hd == 0);
                        assert!(sv.strides[3] == 1 && sv.strides[2] == hd && sv.strides[1] % hd == 0);
                        operation_graph::packed(sidx);

                        let k_seq_stride = if kv_heads > 1 {
                            sk.strides[1] / hd
                        } else {
                            prefill_len
                        };
                        let v_seq_stride = if kv_heads > 1 {
                            sv.strides[1] / hd
                        } else {
                            prefill_len
                        };
                        let sk_span = ((kv_heads - 1) * k_seq_stride + prefill_len) * hd;
                        let sv_span = ((kv_heads - 1) * v_seq_stride + prefill_len) * hd;
                        let sk_arg = unsafe { ArrayArg::from_raw_parts(sk.handle.clone(), sk_span) };
                        let sv_arg = unsafe { ArrayArg::from_raw_parts(sv.handle.clone(), sv_span) };

                        let kbar_slot_words = max_nblk * id;
                        fill_u32_on_client(
                            &s.client,
                            &s.caches[l].kbar_cache,
                            0,
                            batch_slot * kbar_slot_words,
                            kbar_slot_words,
                        );

                        macro_rules! launch_kv_copy {
                            ($ty:ty) => {
                                unsafe {
                                    dk::copy_prefill_kv::launch::<$ty, CudaRuntime>(
                                        &s.client,
                                        RudaCount::Static(kv_total.div_ceil(256) as u32, 1, 1),
                                        RudaDim::new_1d(256),
                                        sk_arg,
                                        sv_arg,
                                        s.caches[l].k_cache.array_arg(),
                                        s.caches[l].v_cache.array_arg(),
                                        batch_slot as u32,
                                        kv_heads as u32,
                                        prefill_len as u32,
                                        k_seq_stride as u32,
                                        v_seq_stride as u32,
                                        cap as u32,
                                        hd,
                                    );
                                }
                            };
                        }
                        match s.cfg.dtype {
                            1 => launch_kv_copy!(f16),
                            2 => launch_kv_copy!(bf16),
                            _ => unreachable!(),
                        }
                        LAUNCHES.fetch_add(1, Ordering::Relaxed);

                        unsafe {
                            dk::copy_prefill_idx_k::launch::<CudaRuntime>(
                                &s.client,
                                RudaCount::Static(idx_total.div_ceil(256) as u32, 1, 1),
                                RudaDim::new_1d(256),
                                sidx.array_arg(),
                                s.caches[l].idx_k_cache.array_arg(),
                                batch_slot as u32,
                                prefill_len as u32,
                                cap as u32,
                                id,
                            );
                        }
                        LAUNCHES.fetch_add(1, Ordering::Relaxed);

                        if complete_blocks > 0 {
                            unsafe {
                                dk::summarize_prefill_kbar::launch::<CudaRuntime>(
                                    &s.client,
                                    RudaCount::Static(complete_blocks as u32, 1, 1),
                                    RudaDim::new_1d(id.max(bs) as u32),
                                    s.caches[l].idx_k_cache.array_arg(),
                                    s.layers[l].head_cls_f32.array_arg(),
                                    s.caches[l].kbar_cache.array_arg(),
                                    batch_slot as u32,
                                    complete_blocks as u32,
                                    cap as u32,
                                    max_nblk as u32,
                                    inv_sqrt_id,
                                    bs,
                                    id,
                                );
                            }
                            LAUNCHES.fetch_add(1, Ordering::Relaxed);
                        }
                    }

                    // Wait for prefill copies so caller's PyTorch DynamicCache can be freed safely.
                    sync(&s.client);
                    s.client.memory_cleanup();
                }

                // op 2: generate full multi-token decode loop across active batch slots
                2 => {
                    assert_eq!(native.stream, streams::current(), "NativeDashMoeGraph stream changed");
                    assert_eq!(u64_count, 10);
                    let u = unsafe { abi::slice(u64_args, 10) };
                    let max_new_tokens = u[0] as usize;
                    let max_length = u[1] as usize;
                    let page_id = u[2] as i32;
                    let eos_id = u[3] as i32;
                    let max_page_tokens = u[4] as usize;
                    let ngram_size = u[5] as usize;
                    let ngram_window = u[6] as usize;
                    let max_pages_in = u[7] as usize;
                    let max_nblk_in = u[8] as usize;
                    let whitelist_len = u[9] as usize;

                    let batch = s.cfg.batch;
                    let max_nblk = s.cfg.max_nblk;
                    let cap = s.cfg.capacity;

                    let expected_i32 = batch * 10
                        + batch * max_pages_in
                        + batch * max_nblk_in * 2
                        + whitelist_len;
                    assert_eq!(i32_count, expected_i32, "generate i32 buffer length mismatch");
                    assert!(!out_i32.is_null());
                    assert!(
                        out_i32_cap >= 2 * batch + batch * max_new_tokens.max(1),
                        "out_i32 capacity too small"
                    );

                    let ia = unsafe { abi::slice(i32_args, i32_count) };
                    let slot_meta = &ia[0..batch * 10];
                    let pf_off = batch * 10;
                    let pf_in = &ia[pf_off..pf_off + batch * max_pages_in];
                    let bm_off = pf_off + batch * max_pages_in;
                    let bm_in = &ia[bm_off..bm_off + batch * max_nblk_in * 2];
                    let wl_off = bm_off + batch * max_nblk_in * 2;
                    let whitelist = &ia[wl_off..wl_off + whitelist_len];

                    let mut host_pf_cnt = vec![0i32; batch * MAX_PAGES];
                    let copy_pg = max_pages_in.min(MAX_PAGES);
                    for b in 0..batch {
                        host_pf_cnt[b * MAX_PAGES..b * MAX_PAGES + copy_pg]
                            .copy_from_slice(&pf_in[b * max_pages_in..b * max_pages_in + copy_pg]);
                    }

                    let mut host_bmin_bmax = vec![-1i32; batch * max_nblk * 2];
                    let copy_blk = max_nblk_in.min(max_nblk);
                    for b in 0..batch {
                        host_bmin_bmax[b * max_nblk * 2..b * max_nblk * 2 + copy_blk * 2]
                            .copy_from_slice(
                                &bm_in[b * max_nblk_in * 2..b * max_nblk_in * 2 + copy_blk * 2],
                            );
                    }

                    let mut host_state = vec![0i32; batch * dk::STATE_STRIDE];
                    let mut host_bans = vec![0u32; batch * MAX_BANS];
                    let mut prev_bans: Vec<Vec<u32>> = vec![Vec::new(); batch];
                    let mut gen_tokens: Vec<Vec<i32>> = vec![Vec::new(); batch];
                    let mut finish_codes = vec![0i32; batch]; // 1 = stop, 0 = length
                    let mut expected_pages = vec![0i32; batch];
                    let mut guard_mcum = vec![0usize; batch];
                    let mut guard_page_len = vec![0usize; batch];

                    let mut any_active = false;
                    for b in 0..batch {
                        let m = &slot_meta[b * 10..(b + 1) * 10];
                        let first_tok = m[0];
                        let prefill_len = m[1];
                        let rope_tok = m[2];
                        let rope_page = m[3];
                        let mcum = m[4];
                        let pp = m[5];
                        let n_pg = m[6];
                        let pf_nblk = m[7];
                        let active = m[8] != 0;
                        let exp_pg = m[9];
                        expected_pages[b] = exp_pg;

                        let sbase = b * dk::STATE_STRIDE;
                        host_state[sbase + dk::ST_CUR_TOK] = first_tok.max(0);
                        host_state[sbase + dk::ST_SEQ_LEN] = prefill_len;
                        host_state[sbase + dk::ST_ROPE_TOK] = rope_tok;
                        host_state[sbase + dk::ST_ROPE_PAGE] = rope_page;
                        host_state[sbase + dk::ST_MCUM] = mcum;
                        host_state[sbase + dk::ST_PP] = pp;
                        host_state[sbase + dk::ST_N_PG] = n_pg;
                        host_state[sbase + dk::ST_PF_NBLK] = pf_nblk.min(max_nblk as i32);

                        if !active {
                            // If first_tok >= 0, slot already generated 1 token and hit length=1;
                            // if first_tok == -1, slot already hit EOS at step 0 or is a padding slot.
                            if first_tok >= 0 {
                                gen_tokens[b].push(first_tok);
                                finish_codes[b] = 0;
                            } else {
                                finish_codes[b] = 1;
                            }
                            host_state[sbase + dk::ST_FINISHED] = 1;
                            host_state[sbase + dk::ST_FORCE_ID] = -1;
                            host_state[sbase + dk::ST_BAN_COUNT] = 0;
                            continue;
                        }

                        gen_tokens[b].push(first_tok);
                        if first_tok == page_id {
                            guard_mcum[b] = 1;
                            guard_page_len[b] = 0;
                        } else {
                            guard_mcum[b] = 0;
                            guard_page_len[b] = 1;
                        }

                        if max_new_tokens <= 1
                            || (prefill_len as usize) + 1 >= max_length
                            || (prefill_len as usize) >= cap
                        {
                            finish_codes[b] = 0;
                            host_state[sbase + dk::ST_FINISHED] = 1;
                            host_state[sbase + dk::ST_FORCE_ID] = -1;
                            host_state[sbase + dk::ST_BAN_COUNT] = 0;
                            continue;
                        }

                        let (force_id, bans) = compute_step_constraints(
                            &gen_tokens[b],
                            exp_pg,
                            guard_mcum[b],
                            guard_page_len[b],
                            page_id,
                            eos_id,
                            max_page_tokens,
                            ngram_size,
                            ngram_window,
                            whitelist,
                        );
                        host_state[sbase + dk::ST_FINISHED] = 0;
                        host_state[sbase + dk::ST_FORCE_ID] = force_id;
                        host_state[sbase + dk::ST_BAN_COUNT] = bans.len() as i32;
                        if !bans.is_empty() {
                            host_bans[b * MAX_BANS..b * MAX_BANS + bans.len()]
                                .copy_from_slice(&bans);
                        }
                        prev_bans[b] = bans;
                        any_active = true;
                    }

                    let mut replays = 0u64;
                    if any_active {
                        upload_i32_words(&s.client, &s.ws.pf_cnt_i32, &host_pf_cnt);
                        upload_i32_words(&s.client, &s.ws.bmin_bmax_i32, &host_bmin_bmax);
                        upload_u32_words(&s.client, &s.ws.ban_ids_u32, &host_bans);
                        upload_i32_words(&s.client, &s.ws.state_i32, &host_state);
                    }

                    while any_active {
                        s.graph
                            .as_mut()
                            .unwrap()
                            .replay()
                            .expect("NativeDashMoeGraph replay failed");
                        replays += 1;
                        static_graph::REPLAYS.fetch_add(1, Ordering::Relaxed);
                        LAUNCHES.fetch_add(1, Ordering::Relaxed);

                        let raw = s
                            .client
                            .read_one(s.ws.out_tok_u32.handle.clone())
                            .expect("NativeDashMoeGraph token readback failed");
                        DOWNLOAD.fetch_add((batch * 4) as u64, Ordering::Relaxed);

                        let mut state_dirty = false;
                        let mut bans_dirty = false;
                        let mut still_active = false;

                        for b in 0..batch {
                            let sbase = b * dk::STATE_STRIDE;
                            if host_state[sbase + dk::ST_FINISHED] != 0 {
                                continue;
                            }

                            // 1. Mirror GPU state updates from step_embed_trig_allow & argmax_commit
                            let prev_tok = host_state[sbase + dk::ST_CUR_TOK];
                            if prev_tok == s.cfg.page_token_id {
                                let max_p = (host_state[sbase + dk::ST_N_PG] - 1).max(0);
                                let r_pg = (host_state[sbase + dk::ST_ROPE_PAGE] + 1).min(max_p);
                                let pg_idx = r_pg.max(0) as usize;
                                host_state[sbase + dk::ST_ROPE_PAGE] = r_pg;
                                host_state[sbase + dk::ST_ROPE_TOK] =
                                    host_pf_cnt[b * MAX_PAGES + pg_idx];
                                host_state[sbase + dk::ST_MCUM] += 1;
                            } else {
                                host_state[sbase + dk::ST_ROPE_TOK] += 1;
                            }

                            let mut word_bytes = [0u8; 4];
                            word_bytes.copy_from_slice(&raw[b * 4..(b + 1) * 4]);
                            let chosen = u32::from_ne_bytes(word_bytes) as i32;
                            host_state[sbase + dk::ST_CUR_TOK] = chosen;
                            host_state[sbase + dk::ST_SEQ_LEN] += 1;

                            // 2. Check EOS / append token / check max_new_tokens & max_length
                            if chosen == eos_id {
                                finish_codes[b] = 1;
                                host_state[sbase + dk::ST_FINISHED] = 1;
                                state_dirty = true;
                                continue;
                            }

                            gen_tokens[b].push(chosen);
                            if chosen == page_id {
                                guard_mcum[b] += 1;
                                guard_page_len[b] = 0;
                            } else {
                                guard_page_len[b] += 1;
                            }

                            let new_seq_len = host_state[sbase + dk::ST_SEQ_LEN] as usize;
                            if gen_tokens[b].len() >= max_new_tokens
                                || new_seq_len + 1 >= max_length
                                || new_seq_len >= cap
                            {
                                finish_codes[b] = 0;
                                host_state[sbase + dk::ST_FINISHED] = 1;
                                state_dirty = true;
                                continue;
                            }

                            still_active = true;
                            let (new_force, new_bans) = compute_step_constraints(
                                &gen_tokens[b],
                                expected_pages[b],
                                guard_mcum[b],
                                guard_page_len[b],
                                page_id,
                                eos_id,
                                max_page_tokens,
                                ngram_size,
                                ngram_window,
                                whitelist,
                            );

                            if new_force != host_state[sbase + dk::ST_FORCE_ID]
                                || new_bans.len() as i32 != host_state[sbase + dk::ST_BAN_COUNT]
                            {
                                host_state[sbase + dk::ST_FORCE_ID] = new_force;
                                host_state[sbase + dk::ST_BAN_COUNT] = new_bans.len() as i32;
                                state_dirty = true;
                            }
                            if new_bans.as_slice() != prev_bans[b].as_slice() {
                                if !new_bans.is_empty() {
                                    host_bans[b * MAX_BANS..b * MAX_BANS + new_bans.len()]
                                        .copy_from_slice(&new_bans);
                                }
                                prev_bans[b] = new_bans;
                                bans_dirty = true;
                            }
                        }

                        any_active = still_active;
                        if any_active {
                            if bans_dirty {
                                upload_u32_words(&s.client, &s.ws.ban_ids_u32, &host_bans);
                            }
                            if state_dirty {
                                upload_i32_words(&s.client, &s.ws.state_i32, &host_state);
                            }
                        }
                    }

                    // Write flattened results into caller's out_i32 buffer
                    let total_tokens: usize = gen_tokens.iter().map(Vec::len).sum();
                    assert!(2 * batch + total_tokens <= out_i32_cap);
                    let out_slice = unsafe { std::slice::from_raw_parts_mut(out_i32, out_i32_cap) };
                    let mut write_pos = 2 * batch;
                    for b in 0..batch {
                        out_slice[b] = gen_tokens[b].len() as i32;
                        out_slice[batch + b] = finish_codes[b];
                        let len_b = gen_tokens[b].len();
                        if len_b > 0 {
                            out_slice[write_pos..write_pos + len_b].copy_from_slice(&gen_tokens[b]);
                            write_pos += len_b;
                        }
                    }
                    unsafe {
                        *result = replays;
                    }
                    s.client.memory_cleanup();
                }

                // op 3: close
                3 => {
                    if let Some(g) = s.graph.as_mut() {
                        g.close().expect("NativeDashMoeGraph close failed");
                    }
                }

                // op 4: synchronize
                4 => {
                    if let Some(g) = s.graph.as_mut() {
                        g.synchronize().expect("NativeDashMoeGraph sync failed");
                    }
                }

                _ => panic!("unknown NativeDashMoeGraph command {op}"),
            }
        }
        if op == 3 {
            let graph_client = {
                let boxed = unsafe { Box::from_raw(*plan) };
                unsafe {
                    *plan = std::ptr::null_mut();
                }
                let c = boxed
                    .state
                    .lock()
                    .expect("NativeDashMoeGraph lock poisoned")
                    .client
                    .clone();
                drop(boxed);
                c
            };
            sync(&graph_client);
            graph_client.memory_cleanup();
            sync(&graph_client);
        }
    })
}
