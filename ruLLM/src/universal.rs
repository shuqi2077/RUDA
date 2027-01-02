//! Config-driven universal HuggingFace CausalLM loader and structured Tool-Calling chat API.
//!
//! Supports dense decoder families from local Safetensors checkpoints:
//! - `llama` (Llama 2 / 3 / 3.1 / 3.2 / 3.3, Yi, SmolLM2)
//! - `mistral` & `ministral` (sliding-window GQA)
//! - `qwen2` & `qwen3` (QKV bias, QK-Norm, Yarn/default RoPE)
//! - `gemma`, `gemma2`, `gemma3_text` (`sqrt(d_model)` embedding scale, `(1 + w)` RMSNorm,
//!   4 per-layer norms, GeGLU-tanh, attention & final logit softcapping, alternating local/global window)
//! - `phi3` (Phi-3 / Phi-3.5 / Phi-4 fused `qkv_proj` & `gate_up_proj`, LongRoPE)
//! - `phi` (Phi-2 LayerNorm, partial RoPE, parallel residual, 2-layer GELU MLP)
//! - `glm4` / `chatglm` (fused/split QKV & fused `gate_up_proj`, partial RoPE)
//! - `internlm2` (grouped `wqkv` layout, `wo`, `w1`/`w3`/`w2`)
//! - `starcoder2` (LayerNorm with bias, GQA, sliding window, 2-layer GELU MLP)

use crate::gpu_inference::{TensorOps, gqa_scores, gqa_value_product};
use crate::huggingface::checkpoint::Checkpoint;
use crate::{
    CausalModel, CausalModelLimits, GeneratedText, GenerationError, GreedyGenerationConfig,
    HuggingFaceLoadError, HuggingFaceLoadReport, LlamaKvCache, SpeculativeModel,
    generate_causal_greedy,
};
use ruda_tensor::api::{
    DType, Int, Tensor, TensorData,
    activation::{gelu, gelu_approximate, sigmoid, silu, softmax},
    backend::Backend,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::path::Path;
use tokenizers::Tokenizer;

/// Supported HuggingFace `model_type` families for [`UniversalCausalLm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniversalArchitectureKind {
    Llama,
    Mistral,
    Qwen2,
    Qwen3,
    Gemma,
    Gemma2,
    Gemma3Text,
    Phi,
    Phi3,
    Glm4,
    InternLm2,
    StarCoder2,
}

impl UniversalArchitectureKind {
    pub fn from_model_type(model_type: &str) -> Result<Self, HuggingFaceLoadError> {
        match model_type {
            "llama" => Ok(Self::Llama),
            "mistral" | "ministral" => Ok(Self::Mistral),
            "qwen2" => Ok(Self::Qwen2),
            "qwen3" => Ok(Self::Qwen3),
            "gemma" => Ok(Self::Gemma),
            "gemma2" => Ok(Self::Gemma2),
            "gemma3_text" => Ok(Self::Gemma3Text),
            "phi" => Ok(Self::Phi),
            "phi3" => Ok(Self::Phi3),
            "glm4" | "chatglm" => Ok(Self::Glm4),
            "internlm2" => Ok(Self::InternLm2),
            "starcoder2" => Ok(Self::StarCoder2),
            other => Err(HuggingFaceLoadError(format!(
                "unsupported HuggingFace model_type {other:?} for UniversalCausalLm"
            ))),
        }
    }

    pub const fn is_gemma_family(self) -> bool {
        matches!(self, Self::Gemma | Self::Gemma2 | Self::Gemma3Text)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniversalNormKind {
    RmsNorm { gemma_unit_offset: bool },
    LayerNorm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniversalActivationKind {
    Silu,
    GeluExact,
    GeluApproximate,
}

impl UniversalActivationKind {
    fn parse(name: Option<&str>, arch: UniversalArchitectureKind) -> Result<Self, HuggingFaceLoadError> {
        let default_act = match arch {
            UniversalArchitectureKind::Gemma
            | UniversalArchitectureKind::Gemma2
            | UniversalArchitectureKind::Gemma3Text
            | UniversalArchitectureKind::Phi
            | UniversalArchitectureKind::StarCoder2 => "gelu_pytorch_tanh",
            _ => "silu",
        };
        match name.unwrap_or(default_act) {
            "silu" | "swish" => Ok(Self::Silu),
            "gelu" => Ok(Self::GeluExact),
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Ok(Self::GeluApproximate),
            other => Err(HuggingFaceLoadError(format!(
                "unsupported hidden_act {other:?}"
            ))),
        }
    }

    fn apply<B: Backend, const D: usize>(self, x: Tensor<B, D>) -> Tensor<B, D> {
        match self {
            Self::Silu => silu(x),
            Self::GeluExact => gelu(x),
            Self::GeluApproximate => gelu_approximate(x),
        }
    }
}

/// Normalized decoder configuration across supported HuggingFace CausalLM architectures.
#[derive(Clone, Debug)]
pub struct UniversalCausalConfig {
    pub architecture: UniversalArchitectureKind,
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub norm_eps: f64,
    pub norm_kind: UniversalNormKind,
    pub activation: UniversalActivationKind,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub rope_scaling: Option<Value>,
    pub layer_types: Option<Vec<String>>,
    pub tie_word_embeddings: bool,
    pub scale_embeddings: bool,
    pub parallel_residual: bool,
    pub attention_scale: f64,
    pub attn_logit_softcapping: Option<f64>,
    pub final_logit_softcapping: Option<f64>,
    pub sliding_window: Option<usize>,
    pub sliding_window_pattern: Option<usize>,
    pub max_window_layers: Option<usize>,
    pub eos_token_id: Option<Value>,
}

impl UniversalCausalConfig {
    pub fn limits(&self) -> CausalModelLimits {
        CausalModelLimits {
            vocab_size: self.vocab_size,
            max_sequence_length: self.max_position_embeddings,
        }
    }

    /// Effective sliding-window width for `layer_index` (`None` = full causal prefix).
    pub fn layer_sliding_window(&self, layer_index: usize) -> Option<usize> {
        let window = self.sliding_window.filter(|&w| w > 0)?;
        if let Some(types) = &self.layer_types
            && let Some(kind) = types.get(layer_index)
        {
            return if kind.contains("sliding") {
                Some(window)
            } else {
                None
            };
        }
        match self.architecture {
            UniversalArchitectureKind::Gemma2 => {
                // Gemma 2 alternates sliding (even layers 0, 2, ...) and global (odd layers 1, 3, ...).
                if layer_index % 2 == 0 {
                    Some(window)
                } else {
                    None
                }
            }
            UniversalArchitectureKind::Gemma3Text => {
                let period = self.sliding_window_pattern.unwrap_or(6).max(1);
                if (layer_index + 1) % period == 0 {
                    None
                } else {
                    Some(window)
                }
            }
            UniversalArchitectureKind::Qwen2 => {
                let first = self.max_window_layers.unwrap_or(0);
                if layer_index >= first {
                    Some(window)
                } else {
                    None
                }
            }
            UniversalArchitectureKind::Mistral
            | UniversalArchitectureKind::Phi3
            | UniversalArchitectureKind::StarCoder2 => Some(window),
            _ => None,
        }
    }

    pub fn from_json_value(raw: Value) -> Result<Self, HuggingFaceLoadError> {
        let model_type = raw
            .get("model_type")
            .and_then(Value::as_str)
            .ok_or_else(|| HuggingFaceLoadError("config.json missing string model_type".into()))?
            .to_string();
        let architecture = UniversalArchitectureKind::from_model_type(&model_type)?;

        let usize_field = |src: &Value, keys: &[&str]| -> Result<usize, HuggingFaceLoadError> {
            for key in keys {
                if let Some(val) = src.get(*key).and_then(Value::as_u64) {
                    let out = usize::try_from(val)
                        .map_err(|_| HuggingFaceLoadError(format!("{key} overflows usize")))?;
                    if out > 0 {
                        return Ok(out);
                    }
                }
            }
            Err(HuggingFaceLoadError(format!(
                "missing or zero required integer field among {keys:?}"
            )))
        };

        let vocab_size = usize_field(&raw, &["vocab_size", "padded_vocab_size"])?;
        let hidden_size = usize_field(&raw, &["hidden_size", "n_embd"])?;
        let intermediate_size =
            usize_field(&raw, &["intermediate_size", "ffn_hidden_size", "n_inner"]).unwrap_or(hidden_size * 4);
        let num_hidden_layers = usize_field(&raw, &["num_hidden_layers", "num_layers", "n_layer"])?;
        let num_attention_heads = usize_field(&raw, &["num_attention_heads", "n_head"])?;
        let num_key_value_heads = raw
            .get("num_key_value_heads")
            .or_else(|| raw.get("multi_query_group_num"))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(num_attention_heads);

        if num_key_value_heads == 0 || !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(HuggingFaceLoadError(
                "num_attention_heads must be divisible by positive num_key_value_heads".into(),
            ));
        }

        let head_dim = raw
            .get("head_dim")
            .or_else(|| raw.get("kv_channels"))
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .unwrap_or(hidden_size / num_attention_heads);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(HuggingFaceLoadError(
                "head_dim must be positive and even".into(),
            ));
        }
        let max_position_embeddings =
            usize_field(&raw, &["max_position_embeddings", "seq_length", "max_seq_len"]).unwrap_or(4096);

        let norm_kind = match architecture {
            UniversalArchitectureKind::Phi | UniversalArchitectureKind::StarCoder2 => {
                UniversalNormKind::LayerNorm
            }
            _ => UniversalNormKind::RmsNorm {
                gemma_unit_offset: architecture.is_gemma_family(),
            },
        };
        let norm_eps = raw
            .get("rms_norm_eps")
            .or_else(|| raw.get("layer_norm_eps"))
            .or_else(|| raw.get("layer_norm_epsilon"))
            .or_else(|| raw.get("norm_epsilon"))
            .and_then(Value::as_f64)
            .unwrap_or(1e-5);
        if !norm_eps.is_finite() || norm_eps <= 0.0 {
            return Err(HuggingFaceLoadError("norm epsilon must be positive".into()));
        }

        let act_str = raw
            .get("hidden_act")
            .or_else(|| raw.get("hidden_activation"))
            .or_else(|| raw.get("activation_function"))
            .and_then(Value::as_str);
        let activation = UniversalActivationKind::parse(act_str, architecture)?;

        let default_theta = match architecture {
            UniversalArchitectureKind::Qwen2
            | UniversalArchitectureKind::Qwen3
            | UniversalArchitectureKind::Gemma3Text
            | UniversalArchitectureKind::InternLm2 => 1_000_000.0,
            _ => 10_000.0,
        };
        let mut rotary = raw
            .get("rope_parameters")
            .filter(|v| !v.is_null())
            .cloned()
            .or_else(|| raw.get("rope_scaling").filter(|v| !v.is_null()).cloned());
        if let Some(Value::Object(obj)) = &mut rotary {
            for key in ["original_max_position_embeddings", "partial_rotary_factor"] {
                if let Some(val) = raw.get(key).filter(|v| !v.is_null()) {
                    obj.entry(key).or_insert_with(|| val.clone());
                }
            }
        }
        let rope_theta = raw
            .get("rope_theta")
            .and_then(Value::as_f64)
            .or_else(|| {
                rotary
                    .as_ref()
                    .and_then(|r| r.get("rope_theta"))
                    .and_then(Value::as_f64)
            })
            .unwrap_or(default_theta);
        let default_partial = match architecture {
            UniversalArchitectureKind::Glm4 => 0.5,
            _ => 1.0,
        };
        let partial_rotary_factor = raw
            .get("partial_rotary_factor")
            .and_then(Value::as_f64)
            .or_else(|| {
                raw.get("rotary_dim")
                    .and_then(Value::as_f64)
                    .map(|d| d / head_dim as f64)
            })
            .unwrap_or(default_partial);

        let layer_types = raw
            .get("layer_types")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .filter(|v| !v.is_empty());

        let tie_default = architecture.is_gemma_family();
        let tie_word_embeddings = raw
            .get("tie_word_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(tie_default);
        let scale_embeddings = raw
            .get("scale_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| architecture.is_gemma_family());
        let parallel_residual = matches!(architecture, UniversalArchitectureKind::Phi);

        let attention_scale = raw
            .get("query_pre_attn_scalar")
            .and_then(Value::as_f64)
            .filter(|&s| s > 0.0)
            .map(|s| 1.0 / s.sqrt())
            .unwrap_or_else(|| 1.0 / (head_dim as f64).sqrt());

        let attn_logit_softcapping = raw
            .get("attn_logit_softcapping")
            .and_then(Value::as_f64)
            .filter(|&c| c > 0.0);
        let final_logit_softcapping = raw
            .get("final_logit_softcapping")
            .and_then(Value::as_f64)
            .filter(|&c| c > 0.0);

        let use_sw = raw
            .get("use_sliding_window")
            .and_then(Value::as_bool)
            .unwrap_or(!matches!(architecture, UniversalArchitectureKind::Qwen2));
        let sliding_window = if use_sw {
            raw.get("sliding_window")
                .and_then(Value::as_u64)
                .map(|v| v as usize)
                .filter(|&w| w > 0)
        } else {
            None
        };
        let sliding_window_pattern = raw
            .get("sliding_window_pattern")
            .or_else(|| raw.get("_sliding_window_pattern"))
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let max_window_layers = raw
            .get("max_window_layers")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let eos_token_id = raw.get("eos_token_id").cloned();

        let cfg = Self {
            architecture,
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            max_position_embeddings,
            norm_eps,
            norm_kind,
            activation,
            rope_theta,
            partial_rotary_factor,
            rope_scaling: rotary,
            layer_types,
            tie_word_embeddings,
            scale_embeddings,
            parallel_residual,
            attention_scale,
            attn_logit_softcapping,
            final_logit_softcapping,
            sliding_window,
            sliding_window_pattern,
            max_window_layers,
            eos_token_id,
        };
        cfg.rotary_parameters()?;
        Ok(cfg)
    }

    pub(crate) fn rotary_parameters(
        &self,
    ) -> Result<crate::llama::rope::RopeParameters, HuggingFaceLoadError> {
        crate::huggingface::rope::layer_parameters(
            self.head_dim,
            self.max_position_embeddings,
            self.rope_theta,
            None,
            self.partial_rotary_factor,
            self.rope_scaling.as_ref(),
            self.layer_types.as_deref(),
            self.num_hidden_layers,
        )
    }
}

struct LinearProj<B: Backend> {
    weight: Tensor<B, 2>,
    bias: Option<Tensor<B, 1>>,
}

impl<B: Backend> LinearProj<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let out = x.matmul(self.weight.clone().transpose().unsqueeze::<3>());
        match &self.bias {
            Some(bias) => out + bias.clone().unsqueeze::<3>(),
            None => out,
        }
    }
}

struct NormParams<B: Backend> {
    weight: Tensor<B, 1>,
    bias: Option<Tensor<B, 1>>,
    kind: UniversalNormKind,
    eps: f64,
}

impl<B: Backend> NormParams<B> {
    fn forward<const D: usize>(&self, x: Tensor<B, D>) -> Tensor<B, D> {
        let dtype = x.dtype();
        let full = x.cast(DType::F32);
        match self.kind {
            UniversalNormKind::RmsNorm { gemma_unit_offset } => {
                let variance = (full.clone() * full.clone()).mean_dim(D - 1);
                let scale = if gemma_unit_offset {
                    (self.weight.clone().cast(DType::F32) + 1.0).unsqueeze::<D>()
                } else {
                    self.weight.clone().cast(DType::F32).unsqueeze::<D>()
                };
                ((full / (variance + self.eps).sqrt()) * scale).cast(dtype)
            }
            UniversalNormKind::LayerNorm => {
                let mean = full.clone().mean_dim(D - 1);
                let centered = full - mean;
                let variance = (centered.clone() * centered.clone()).mean_dim(D - 1);
                let scaled = (centered / (variance + self.eps).sqrt()).cast(dtype)
                    * self.weight.clone().unsqueeze::<D>();
                match &self.bias {
                    Some(b) => scaled + b.clone().unsqueeze::<D>(),
                    None => scaled,
                }
            }
        }
    }
}

enum FeedForwardKind<B: Backend> {
    Gated {
        gate: LinearProj<B>,
        up: LinearProj<B>,
        down: LinearProj<B>,
        activation: UniversalActivationKind,
    },
    Standard {
        fc1: LinearProj<B>,
        fc2: LinearProj<B>,
        activation: UniversalActivationKind,
    },
}

impl<B: Backend> FeedForwardKind<B> {
    fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        match self {
            Self::Gated {
                gate,
                up,
                down,
                activation,
            } => down.forward(activation.apply(gate.forward(x.clone())) * up.forward(x)),
            Self::Standard {
                fc1,
                fc2,
                activation,
            } => fc2.forward(activation.apply(fc1.forward(x))),
        }
    }
}

struct UniversalLayer<B: Backend> {
    q: LinearProj<B>,
    k: LinearProj<B>,
    v: LinearProj<B>,
    o: LinearProj<B>,
    q_norm: Option<NormParams<B>>,
    k_norm: Option<NormParams<B>>,
    input_norm: NormParams<B>,
    post_attention_norm: Option<NormParams<B>>,
    pre_feedforward_norm: Option<NormParams<B>>,
    post_feedforward_norm: Option<NormParams<B>>,
    mlp: FeedForwardKind<B>,
    sliding_window: Option<usize>,
}

/// Config-driven universal HuggingFace CausalLM executing natively on any RUDA backend.
pub struct UniversalCausalLm<B: Backend> {
    pub config: UniversalCausalConfig,
    embedding: Tensor<B, 2>,
    layers: Vec<UniversalLayer<B>>,
    final_norm: NormParams<B>,
    lm_head: LinearProj<B>,
    rotary: Vec<crate::llama::rope::RotaryState>,
}

/// Loaded universal HuggingFace CausalLM with EOS metadata and load report.
pub struct LoadedUniversalCausalLm<B: Backend> {
    pub model: UniversalCausalLm<B>,
    pub default_eos_token_ids: Vec<i32>,
    pub report: HuggingFaceLoadReport,
}

impl<B: Backend> LoadedUniversalCausalLm<B> {
    pub fn generate_tokens(
        &self,
        prompt_token_ids: &[i32],
        mut generation: GreedyGenerationConfig,
        device: &B::Device,
    ) -> Result< crate::TokenGenerationOutput, GenerationError> {
        if generation.eos_token_ids.is_empty() {
            generation.eos_token_ids = self.default_eos_token_ids.clone();
        }
        let limits = self.model.config.limits();
        generate_causal_greedy(
            &self.model,
            &limits,
            prompt_token_ids,
            &generation,
            device,
        )
    }
}

fn tensor_ops<B: Backend>() -> TensorOps<Tensor<B, 4>> {
    TensorOps {
        shape: |x| x.dims(),
        reshape: |x, s| x.reshape(s),
        swap_dims: |x, a, b| x.swap_dims(a, b),
        matmul: |a, b| a.matmul(b),
        add: |a, b| a + b,
    }
}

fn apply_softcap<B: Backend, const D: usize>(x: Tensor<B, D>, cap: f64) -> Tensor<B, D> {
    let dtype = x.dtype();
    let scaled = x.cast(DType::F32) * (1.0 / cap);
    let tanh_val = sigmoid(scaled * 2.0) * 2.0 - 1.0;
    (tanh_val * cap).cast(dtype)
}

impl<B: Backend> UniversalCausalLm<B> {
    fn forward_block(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut LlamaKvCache<B>,
        last_only: bool,
    ) -> Result<Tensor<B, 3>, GenerationError> {
        let [batch, sequence] = tokens.dims();
        let c = &self.config;
        let start = cache.position();
        if batch != 1
            || sequence == 0
            || cache.layers.len() != c.num_hidden_layers
            || cache.capacity() != c.max_position_embeddings
            || start
                .checked_add(sequence)
                .is_none_or(|n| n > c.max_position_embeddings)
        {
            return Err(GenerationError(
                "UniversalCausalLm requires batch-one cache within max_position_embeddings".into(),
            ));
        }

        let device = tokens.device();
        let mut hidden = self
            .embedding
            .clone()
            .select(0, tokens.reshape([sequence]))
            .reshape([1, sequence, c.hidden_size]);
        let dtype = hidden.dtype();
        if c.scale_embeddings {
            let emb_scale = (c.hidden_size as f64).sqrt();
            hidden = (hidden.cast(DType::F32) * emb_scale).cast(dtype);
        }

        for (index, (layer, state)) in self.layers.iter().zip(&mut cache.layers).enumerate() {
            if state.sequence_length() != start {
                return Err(GenerationError(
                    "UniversalCausalLm layer cache positions out of sync".into(),
                ));
            }
            let rotary = self.rotary[index].for_cache(&state.rotary, start)?;
            let (cos, sin) = rotary.cos_sin(
                (start..start + sequence).map(|p| p as f32).collect(),
                1,
                sequence,
                start + sequence,
                dtype,
                &device,
            );

            let normed_in = layer.input_norm.forward(hidden.clone());
            let mut query = layer.q.forward(normed_in.clone()).reshape([
                1,
                sequence,
                c.num_attention_heads,
                c.head_dim,
            ]);
            let mut key = layer.k.forward(normed_in.clone()).reshape([
                1,
                sequence,
                c.num_key_value_heads,
                c.head_dim,
            ]);
            if let Some(qn) = &layer.q_norm {
                query = qn.forward(query);
            }
            if let Some(kn) = &layer.k_norm {
                key = kn.forward(key);
            }
            let query = crate::llama::rope::apply_partial(query.swap_dims(1, 2), cos.clone(), sin.clone());
            let key = crate::llama::rope::apply_partial(key.swap_dims(1, 2), cos, sin);
            let value = layer
                .v
                .forward(normed_in.clone())
                .reshape([1, sequence, c.num_key_value_heads, c.head_dim])
                .swap_dims(1, 2);

            let (key_buf, val_buf, end) = state.append_growable(key, value);
            state.rotary.commit(&rotary, end)?;
            let kv_ranges = [0..1, 0..c.num_key_value_heads, 0..end, 0..c.head_dim];
            let key_full = key_buf.slice(kv_ranges.clone());
            let val_full = val_buf.slice(kv_ranges);

            let mut scores = gqa_scores(&tensor_ops::<B>(), query, key_full) * c.attention_scale;
            if let Some(cap) = c.attn_logit_softcapping {
                scores = apply_softcap(scores, cap);
            }
            if sequence > 1 || layer.sliding_window.is_some() {
                let win = layer.sliding_window;
                let mask_vals = (0..sequence)
                    .flat_map(|i| {
                        let q_pos = start + i;
                        (0..end).map(move |j| {
                            let future = j > q_pos;
                            let outside_win = win.is_some_and(|w| q_pos >= w && j + w <= q_pos);
                            if future || outside_win {
                                f32::NEG_INFINITY
                            } else {
                                0.0f32
                            }
                        })
                    })
                    .collect::<Vec<_>>();
                scores = scores
                    + Tensor::<B, 4>::from_data(
                        TensorData::new(mask_vals, [1, 1, sequence, end]),
                        (&device, dtype),
                    );
            }

            let probs = softmax(scores.cast(DType::F32), 3).cast(dtype);
            let context = gqa_value_product(&tensor_ops::<B>(), probs, val_full)
                .swap_dims(1, 2)
                .reshape([1, sequence, c.num_attention_heads * c.head_dim]);
            let mut attn_out = layer.o.forward(context);

            if c.parallel_residual {
                // Phi-2 style parallel residual: hidden = hidden + attn(ln(x)) + mlp(ln(x))
                let mlp_out = layer.mlp.forward(normed_in);
                hidden = hidden + attn_out + mlp_out;
            } else if let Some(pre_ff_norm) = &layer.pre_feedforward_norm {
                // Gemma-2 / Gemma-3 4-norm block:
                // hidden = hidden + post_attention_norm(attn_out)
                // hidden = hidden + post_feedforward_norm(mlp(pre_feedforward_norm(hidden)))
                if let Some(post_attn) = &layer.post_attention_norm {
                    attn_out = post_attn.forward(attn_out);
                }
                hidden = hidden + attn_out;
                let ff_in = pre_ff_norm.forward(hidden.clone());
                let mut mlp_out = layer.mlp.forward(ff_in);
                if let Some(post_ff) = &layer.post_feedforward_norm {
                    mlp_out = post_ff.forward(mlp_out);
                }
                hidden = hidden + mlp_out;
            } else {
                // Standard Pre-LN block (Llama, Mistral, Qwen2/3, Phi-3, GLM-4, InternLM2, StarCoder2)
                hidden = hidden + attn_out;
                let ff_in = match &layer.post_attention_norm {
                    Some(norm) => norm.forward(hidden.clone()),
                    None => hidden.clone(),
                };
                hidden = hidden + layer.mlp.forward(ff_in);
            }
        }

        cache.position = start + sequence;
        if last_only {
            hidden = hidden.slice([0..1, sequence - 1..sequence, 0..c.hidden_size]);
        }
        let mut logits = self.lm_head.forward(self.final_norm.forward(hidden));
        if let Some(cap) = c.final_logit_softcapping {
            logits = apply_softcap(logits, cap);
        }
        Ok(logits)
    }
}

impl<B: Backend> CausalModel<B> for UniversalCausalLm<B> {
    type Cache = LlamaKvCache<B>;

    fn new_cache(&self) -> Self::Cache {
        LlamaKvCache::new(
            self.config.num_hidden_layers,
            self.config.max_position_embeddings,
        )
    }

    fn forward_cached_last(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Self::Cache,
    ) -> Tensor<B, 3> {
        self.forward_block(tokens, cache, true)
            .expect("validated UniversalCausalLm forward")
    }

    fn try_forward_cached_last(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor<B, 3>, GenerationError> {
        self.forward_block(tokens, cache, true)
    }
}

impl<B: Backend> SpeculativeModel<B> for UniversalCausalLm<B> {
    fn fork_cache(&self, cache: &Self::Cache) -> Self::Cache {
        cache.clone()
    }

    fn try_forward_cached_block(
        &self,
        tokens: Tensor<B, 2, Int>,
        cache: &mut Self::Cache,
    ) -> Result<Tensor<B, 3>, GenerationError> {
        self.forward_block(tokens, cache, false)
    }
}

fn load_linear_if_present<B: Backend>(
    ckpt: &mut Checkpoint,
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    device: &B::Device,
) -> Result<Option<LinearProj<B>>, HuggingFaceLoadError> {
    let w_name = format!("{prefix}.weight");
    if !ckpt.tensors.contains_key(&w_name) {
        return Ok(None);
    }
    let weight = ckpt.tensor(&w_name, [out_dim, in_dim], device)?;
    let b_name = format!("{prefix}.bias");
    let bias = if ckpt.tensors.contains_key(&b_name) {
        Some(ckpt.tensor(&b_name, [out_dim], device)?)
    } else {
        None
    };
    Ok(Some(LinearProj { weight, bias }))
}

fn load_norm_if_present<B: Backend>(
    ckpt: &mut Checkpoint,
    prefixes: &[String],
    width: usize,
    kind: UniversalNormKind,
    eps: f64,
    device: &B::Device,
) -> Result<Option<NormParams<B>>, HuggingFaceLoadError> {
    for prefix in prefixes {
        let w_name = format!("{prefix}.weight");
        if ckpt.tensors.contains_key(&w_name) {
            let weight = ckpt.tensor(&w_name, [width], device)?;
            let b_name = format!("{prefix}.bias");
            let bias = if ckpt.tensors.contains_key(&b_name) {
                Some(ckpt.tensor(&b_name, [width], device)?)
            } else {
                None
            };
            return Ok(Some(NormParams {
                weight,
                bias,
                kind,
                eps,
            }));
        }
    }
    Ok(None)
}

fn load_qkv_projections<B: Backend>(
    ckpt: &mut Checkpoint,
    layer_prefix: &str,
    cfg: &UniversalCausalConfig,
    device: &B::Device,
) -> Result<(LinearProj<B>, LinearProj<B>, LinearProj<B>, LinearProj<B>), HuggingFaceLoadError> {
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let h = cfg.hidden_size;

    // 1. Standard separate q_proj / k_proj / v_proj / o_proj (or dense)
    for attn_sub in ["self_attn", "attention"] {
        let base = format!("{layer_prefix}.{attn_sub}");
        if let Some(q) = load_linear_if_present(ckpt, &format!("{base}.q_proj"), h, q_dim, device)? {
            let k = load_linear_if_present(ckpt, &format!("{base}.k_proj"), h, kv_dim, device)?
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.k_proj.weight")))?;
            let v = load_linear_if_present(ckpt, &format!("{base}.v_proj"), h, kv_dim, device)?
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.v_proj.weight")))?;
            let o = load_linear_if_present(ckpt, &format!("{base}.o_proj"), q_dim, h, device)?
                .or(load_linear_if_present(
                    ckpt,
                    &format!("{base}.dense"),
                    q_dim,
                    h,
                    device,
                )?)
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.o_proj/dense.weight")))?;
            return Ok((q, k, v, o));
        }

        // 2. Phi-3 / Phi-4 / GLM-4 fused qkv_proj or query_key_value: [q_dim + 2*kv_dim, h]
        for fused_name in ["qkv_proj", "query_key_value"] {
            let w_key = format!("{base}.{fused_name}.weight");
            if ckpt.tensors.contains_key(&w_key) {
                let total = q_dim + 2 * kv_dim;
                let qw = ckpt.tensor_slice(&w_key, [total, h], 0, 0..q_dim, device)?;
                let kw = ckpt.tensor_slice(&w_key, [total, h], 0, q_dim..q_dim + kv_dim, device)?;
                let vw = ckpt.tensor_slice(&w_key, [total, h], 0, q_dim + kv_dim..total, device)?;
                let b_key = format!("{base}.{fused_name}.bias");
                let (qb, kb, vb) = if ckpt.tensors.contains_key(&b_key) {
                    (
                        Some(ckpt.tensor_slice(&b_key, [total], 0, 0..q_dim, device)?),
                        Some(ckpt.tensor_slice(&b_key, [total], 0, q_dim..q_dim + kv_dim, device)?),
                        Some(ckpt.tensor_slice(&b_key, [total], 0, q_dim + kv_dim..total, device)?),
                    )
                } else {
                    (None, None, None)
                };
                let o = load_linear_if_present(ckpt, &format!("{base}.o_proj"), q_dim, h, device)?
                    .or(load_linear_if_present(
                        ckpt,
                        &format!("{base}.dense"),
                        q_dim,
                        h,
                        device,
                    )?)
                    .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.o_proj/dense")))?;
                return Ok((
                    LinearProj { weight: qw, bias: qb },
                    LinearProj { weight: kw, bias: kb },
                    LinearProj { weight: vw, bias: vb },
                    o,
                ));
            }
        }

        // 3. InternLM2 grouped wqkv: [num_kv_heads * (groups + 2) * head_dim, h]
        let wqkv_key = format!("{base}.wqkv.weight");
        if ckpt.tensors.contains_key(&wqkv_key) {
            let groups = cfg.num_attention_heads / cfg.num_key_value_heads;
            let total = cfg.num_key_value_heads * (groups + 2) * cfg.head_dim;
            let packed = ckpt
                .tensor::<B, 2>(&wqkv_key, [total, h], device)?
                .reshape([cfg.num_key_value_heads, groups + 2, cfg.head_dim, h]);
            let qw = packed
                .clone()
                .slice([0..cfg.num_key_value_heads, 0..groups, 0..cfg.head_dim, 0..h])
                .reshape([q_dim, h]);
            let kw = packed
                .clone()
                .slice([
                    0..cfg.num_key_value_heads,
                    groups..groups + 1,
                    0..cfg.head_dim,
                    0..h,
                ])
                .reshape([kv_dim, h]);
            let vw = packed
                .slice([
                    0..cfg.num_key_value_heads,
                    groups + 1..groups + 2,
                    0..cfg.head_dim,
                    0..h,
                ])
                .reshape([kv_dim, h]);
            let b_key = format!("{base}.wqkv.bias");
            let (qb, kb, vb) = if ckpt.tensors.contains_key(&b_key) {
                let pb = ckpt
                    .tensor::<B, 1>(&b_key, [total], device)?
                    .reshape([cfg.num_key_value_heads, groups + 2, cfg.head_dim]);
                (
                    Some(
                        pb.clone()
                            .slice([0..cfg.num_key_value_heads, 0..groups, 0..cfg.head_dim])
                            .reshape([q_dim]),
                    ),
                    Some(
                        pb.clone()
                            .slice([
                                0..cfg.num_key_value_heads,
                                groups..groups + 1,
                                0..cfg.head_dim,
                            ])
                            .reshape([kv_dim]),
                    ),
                    Some(
                        pb.slice([
                            0..cfg.num_key_value_heads,
                            groups + 1..groups + 2,
                            0..cfg.head_dim,
                        ])
                        .reshape([kv_dim]),
                    ),
                )
            } else {
                (None, None, None)
            };
            let o = load_linear_if_present(ckpt, &format!("{base}.wo"), q_dim, h, device)?
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.wo.weight")))?;
            return Ok((
                LinearProj { weight: qw, bias: qb },
                LinearProj { weight: kw, bias: kb },
                LinearProj { weight: vw, bias: vb },
                o,
            ));
        }
    }

    Err(HuggingFaceLoadError(format!(
        "could not locate QKV attention weights under {layer_prefix}"
    )))
}

fn load_mlp<B: Backend>(
    ckpt: &mut Checkpoint,
    layer_prefix: &str,
    cfg: &UniversalCausalConfig,
    device: &B::Device,
) -> Result<FeedForwardKind<B>, HuggingFaceLoadError> {
    let h = cfg.hidden_size;
    let ff = cfg.intermediate_size;

    for mlp_sub in ["mlp", "feed_forward"] {
        let base = format!("{layer_prefix}.{mlp_sub}");

        // 1. Separate gate_proj + up_proj + down_proj
        if let Some(gate) = load_linear_if_present(ckpt, &format!("{base}.gate_proj"), h, ff, device)?
        {
            let up = load_linear_if_present(ckpt, &format!("{base}.up_proj"), h, ff, device)?
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.up_proj.weight")))?;
            let down = load_linear_if_present(ckpt, &format!("{base}.down_proj"), ff, h, device)?
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.down_proj.weight")))?;
            return Ok(FeedForwardKind::Gated {
                gate,
                up,
                down,
                activation: cfg.activation,
            });
        }

        // 2. Fused gate_up_proj + down_proj (Phi-3 / Phi-4 / GLM-4)
        for fused_name in ["gate_up_proj", "dense_h_to_4h"] {
            let w_key = format!("{base}.{fused_name}.weight");
            if ckpt.tensors.contains_key(&w_key) {
                let gw = ckpt.tensor_slice(&w_key, [2 * ff, h], 0, 0..ff, device)?;
                let uw = ckpt.tensor_slice(&w_key, [2 * ff, h], 0, ff..2 * ff, device)?;
                let b_key = format!("{base}.{fused_name}.bias");
                let (gb, ub) = if ckpt.tensors.contains_key(&b_key) {
                    (
                        Some(ckpt.tensor_slice(&b_key, [2 * ff], 0, 0..ff, device)?),
                        Some(ckpt.tensor_slice(&b_key, [2 * ff], 0, ff..2 * ff, device)?),
                    )
                } else {
                    (None, None)
                };
                let down = load_linear_if_present(ckpt, &format!("{base}.down_proj"), ff, h, device)?
                    .or(load_linear_if_present(
                        ckpt,
                        &format!("{base}.dense_4h_to_h"),
                        ff,
                        h,
                        device,
                    )?)
                    .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.down_proj")))?;
                return Ok(FeedForwardKind::Gated {
                    gate: LinearProj { weight: gw, bias: gb },
                    up: LinearProj { weight: uw, bias: ub },
                    down,
                    activation: cfg.activation,
                });
            }
        }

        // 3. InternLM2 w1 (gate), w3 (up), w2 (down)
        if let Some(w1) = load_linear_if_present(ckpt, &format!("{base}.w1"), h, ff, device)? {
            let w3 = load_linear_if_present(ckpt, &format!("{base}.w3"), h, ff, device)?
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.w3.weight")))?;
            let w2 = load_linear_if_present(ckpt, &format!("{base}.w2"), ff, h, device)?
                .ok_or_else(|| HuggingFaceLoadError(format!("missing {base}.w2.weight")))?;
            return Ok(FeedForwardKind::Gated {
                gate: w1,
                up: w3,
                down: w2,
                activation: cfg.activation,
            });
        }

        // 4. Non-gated 2-layer MLP: fc1/fc2 (Phi-2) or c_fc/c_proj (StarCoder2)
        for (up_name, down_name) in [("fc1", "fc2"), ("c_fc", "c_proj")] {
            if let Some(fc1) = load_linear_if_present(ckpt, &format!("{base}.{up_name}"), h, ff, device)?
            {
                let fc2 = load_linear_if_present(ckpt, &format!("{base}.{down_name}"), ff, h, device)?
                    .ok_or_else(|| {
                        HuggingFaceLoadError(format!("missing {base}.{down_name}.weight"))
                    })?;
                return Ok(FeedForwardKind::Standard {
                    fc1,
                    fc2,
                    activation: cfg.activation,
                });
            }
        }
    }

    Err(HuggingFaceLoadError(format!(
        "could not locate MLP weights under {layer_prefix}"
    )))
}

fn parse_eos_ids(
    directory: &Path,
    config_eos: Option<&Value>,
    vocab_size: usize,
) -> Result<Vec<i32>, HuggingFaceLoadError> {
    let gen_path = directory.join("generation_config.json");
    let gen_val: Option<Value> = if gen_path.is_file() {
        let bytes = std::fs::read(&gen_path).map_err(|e| HuggingFaceLoadError(e.to_string()))?;
        Some(serde_json::from_slice(&bytes).map_err(|e| HuggingFaceLoadError(e.to_string()))?)
    } else {
        None
    };
    let chosen = gen_val
        .as_ref()
        .and_then(|v| v.get("eos_token_id"))
        .filter(|v| !v.is_null())
        .or(config_eos);
    let list = match chosen {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(arr)) => arr.clone(),
        Some(single) => vec![single.clone()],
    };
    let mut ids = Vec::with_capacity(list.len());
    for item in list {
        let id = item
            .as_i64()
            .and_then(|v| i32::try_from(v).ok())
            .filter(|&v| v >= 0 && (v as usize) < vocab_size)
            .ok_or_else(|| HuggingFaceLoadError(format!("invalid eos_token_id {item}")))?;
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    Ok(ids)
}

/// Load any supported dense HuggingFace CausalLM directory onto `device`.
pub fn load_huggingface_universal_causal_lm<B: Backend>(
    directory: impl AsRef<Path>,
    device: &B::Device,
) -> Result<LoadedUniversalCausalLm<B>, HuggingFaceLoadError> {
    let directory = directory
        .as_ref()
        .canonicalize()
        .map_err(|e| HuggingFaceLoadError(e.to_string()))?;
    let cfg_bytes = std::fs::read(directory.join("config.json"))
        .map_err(|e| HuggingFaceLoadError(e.to_string()))?;
    let cfg_json: Value =
        serde_json::from_slice(&cfg_bytes).map_err(|e| HuggingFaceLoadError(e.to_string()))?;
    let config = UniversalCausalConfig::from_json_value(cfg_json)?;
    let rope_params = config.rotary_parameters()?;
    let rotary = (0..config.num_hidden_layers)
        .map(|i| rope_params.for_layer(i).state())
        .collect::<Vec<_>>();

    let mut ckpt = Checkpoint::open(&directory)?;

    let mut embedding_opt = None;
    for emb_name in [
        "model.embed_tokens.weight",
        "model.tok_embeddings.weight",
        "transformer.embedding.word_embeddings.weight",
    ] {
        if ckpt.tensors.contains_key(emb_name) {
            embedding_opt = Some(ckpt.tensor(
                emb_name,
                [config.vocab_size, config.hidden_size],
                device,
            )?);
            break;
        }
    }
    let embedding = embedding_opt.ok_or_else(|| {
        HuggingFaceLoadError("missing token embedding tensor in checkpoint".into())
    })?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for i in 0..config.num_hidden_layers {
        let layer_prefix = if ckpt
            .tensors
            .keys()
            .any(|k| k.starts_with(&format!("model.layers.{i}.")))
        {
            format!("model.layers.{i}")
        } else {
            format!("transformer.encoder.layers.{i}")
        };

        let (q, k, v, o) = load_qkv_projections(&mut ckpt, &layer_prefix, &config, device)?;
        let q_norm = load_norm_if_present(
            &mut ckpt,
            &[
                format!("{layer_prefix}.self_attn.q_norm"),
                format!("{layer_prefix}.self_attn.q_layernorm"),
            ],
            config.head_dim,
            config.norm_kind,
            config.norm_eps,
            device,
        )?;
        let k_norm = load_norm_if_present(
            &mut ckpt,
            &[
                format!("{layer_prefix}.self_attn.k_norm"),
                format!("{layer_prefix}.self_attn.k_layernorm"),
            ],
            config.head_dim,
            config.norm_kind,
            config.norm_eps,
            device,
        )?;
        let input_norm = load_norm_if_present(
            &mut ckpt,
            &[
                format!("{layer_prefix}.input_layernorm"),
                format!("{layer_prefix}.attention_norm"),
            ],
            config.hidden_size,
            config.norm_kind,
            config.norm_eps,
            device,
        )?
        .ok_or_else(|| {
            HuggingFaceLoadError(format!("missing input_layernorm for {layer_prefix}"))
        })?;
        let post_attention_norm = load_norm_if_present(
            &mut ckpt,
            &[
                format!("{layer_prefix}.post_attention_layernorm"),
                format!("{layer_prefix}.ffn_norm"),
            ],
            config.hidden_size,
            config.norm_kind,
            config.norm_eps,
            device,
        )?;
        let pre_feedforward_norm = load_norm_if_present(
            &mut ckpt,
            &[format!("{layer_prefix}.pre_feedforward_layernorm")],
            config.hidden_size,
            config.norm_kind,
            config.norm_eps,
            device,
        )?;
        let post_feedforward_norm = load_norm_if_present(
            &mut ckpt,
            &[format!("{layer_prefix}.post_feedforward_layernorm")],
            config.hidden_size,
            config.norm_kind,
            config.norm_eps,
            device,
        )?;
        let mlp = load_mlp(&mut ckpt, &layer_prefix, &config, device)?;
        let sliding_window = config.layer_sliding_window(i);

        layers.push(UniversalLayer {
            q,
            k,
            v,
            o,
            q_norm,
            k_norm,
            input_norm,
            post_attention_norm,
            pre_feedforward_norm,
            post_feedforward_norm,
            mlp,
            sliding_window,
        });
    }

    let final_norm = load_norm_if_present(
        &mut ckpt,
        &[
            "model.norm".to_string(),
            "model.final_layernorm".to_string(),
            "transformer.encoder.final_layernorm".to_string(),
        ],
        config.hidden_size,
        config.norm_kind,
        config.norm_eps,
        device,
    )?
    .ok_or_else(|| HuggingFaceLoadError("missing final normalization tensor".into()))?;

    let lm_head = if let Some(head) =
        load_linear_if_present(&mut ckpt, "lm_head", config.hidden_size, config.vocab_size, device)?
            .or(load_linear_if_present(
                &mut ckpt,
                "output",
                config.hidden_size,
                config.vocab_size,
                device,
            )?)
            .or(load_linear_if_present(
                &mut ckpt,
                "transformer.output_layer",
                config.hidden_size,
                config.vocab_size,
                device,
            )?)
    {
        head
    } else if config.tie_word_embeddings {
        LinearProj {
            weight: embedding.clone(),
            bias: None,
        }
    } else {
        return Err(HuggingFaceLoadError(
            "missing lm_head.weight and tie_word_embeddings is false".into(),
        ));
    };

    let default_eos_token_ids =
        parse_eos_ids(&directory, config.eos_token_id.as_ref(), config.vocab_size)?;
    B::sync(device).map_err(|e| HuggingFaceLoadError(e.to_string()))?;

    let report = HuggingFaceLoadReport {
        config_path: directory.join("config.json"),
        weight_files: ckpt.files,
        applied_tensors: ckpt.consumed.len(),
        tied_word_embeddings: config.tie_word_embeddings,
    };

    Ok(LoadedUniversalCausalLm {
        model: UniversalCausalLm {
            config,
            embedding,
            layers,
            final_norm,
            lm_head,
            rotary,
        },
        default_eos_token_ids,
        report,
    })
}

// ============================================================================
// Structured Chat Templates & Tool Calling (Pipeline + Multi-Architecture)
// ============================================================================

/// JSON-schema function signature passed to [`render_chat_with_tools`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatToolFunction {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: Value,
}

/// OpenAI-compatible function tool definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ChatToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ChatToolFunction,
}

impl ChatToolDefinition {
    pub fn function(
        name: impl Into<String>,
        description: Option<String>,
        parameters: Value,
    ) -> Self {
        Self {
            kind: "function".to_string(),
            function: ChatToolFunction {
                name: name.into(),
                description,
                parameters,
            },
        }
    }
}

/// Tool invocation constraint policy.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum ChatToolChoice {
    #[default]
    Auto,
    None,
    Required,
    Function(String),
}

/// Structured tool invocation parsed from assistant output.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedChatToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Multi-turn role supporting system, user, assistant, and tool-result messages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatTurnRole {
    System,
    User,
    Assistant,
    Tool { tool_call_id: String },
}

/// Multi-turn chat message with optional assistant tool calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChatTurnMessage {
    pub role: ChatTurnRole,
    pub content: String,
    pub tool_calls: Vec<ParsedChatToolCall>,
}

impl ChatTurnMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: ChatTurnRole::System,
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: ChatTurnRole::User,
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Self {
            role: ChatTurnRole::Assistant,
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    pub fn assistant_tool_calls(
        content: impl Into<String>,
        tool_calls: Vec<ParsedChatToolCall>,
    ) -> Self {
        Self {
            role: ChatTurnRole::Assistant,
            content: content.into(),
            tool_calls,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: ChatTurnRole::Tool {
                tool_call_id: tool_call_id.into(),
            },
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }
}

/// Chat template framing family for open-weights instruct models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatTemplateFamily {
    /// `<|im_start|>role\n...<|im_end|>\n` (Qwen2/2.5/3, InternLM2, Yi, SmolLM2)
    ChatMl,
    /// `<|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\n...<|eot_id|>` (Llama 3.x)
    Llama3,
    /// `<bos><start_of_turn>user/model\n...<end_of_turn>\n` (Gemma 2 / Gemma 3)
    Gemma,
    /// `<s>[INST] ... [/INST]` (Mistral / Ministral)
    Mistral,
    /// `<|system|>\n...<|end|>\n<|user|>\n...<|end|>\n<|assistant|>\n` (Phi-3 / Phi-4)
    Phi3,
}

impl ChatTemplateFamily {
    pub const fn for_architecture(arch: UniversalArchitectureKind) -> Self {
        match arch {
            UniversalArchitectureKind::Llama => Self::Llama3,
            UniversalArchitectureKind::Gemma
            | UniversalArchitectureKind::Gemma2
            | UniversalArchitectureKind::Gemma3Text => Self::Gemma,
            UniversalArchitectureKind::Mistral => Self::Mistral,
            UniversalArchitectureKind::Phi | UniversalArchitectureKind::Phi3 => Self::Phi3,
            UniversalArchitectureKind::Qwen2
            | UniversalArchitectureKind::Qwen3
            | UniversalArchitectureKind::Glm4
            | UniversalArchitectureKind::InternLm2
            | UniversalArchitectureKind::StarCoder2 => Self::ChatMl,
        }
    }
}

fn build_tools_instruction(
    tools: &[ChatToolDefinition],
    choice: &ChatToolChoice,
) -> Result<Option<String>, HuggingFaceLoadError> {
    if tools.is_empty() || matches!(choice, ChatToolChoice::None) {
        return Ok(None);
    }
    let forced = match choice {
        ChatToolChoice::Function(target) => Some(target.as_str()),
        _ => None,
    };
    let mut lines = Vec::with_capacity(tools.len());
    for tool in tools {
        if tool.function.name.trim().is_empty() {
            return Err(HuggingFaceLoadError(
                "tool function name must be non-empty".into(),
            ));
        }
        if let Some(target) = forced
            && target != tool.function.name
        {
            continue;
        }
        let encoded =
            serde_json::to_string(tool).map_err(|e| HuggingFaceLoadError(e.to_string()))?;
        lines.push(encoded);
    }
    if lines.is_empty() {
        return Err(HuggingFaceLoadError(
            "ChatToolChoice::Function references a tool not present in tools".into(),
        ));
    }
    let mut block = String::from(
        "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    );
    for line in &lines {
        block.push_str(line);
        block.push('\n');
    }
    block.push_str(
        "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>",
    );
    match choice {
        ChatToolChoice::Function(target) => {
            block.push_str(&format!(
                "\nYou MUST call function `{target}` using <tool_call></tool_call>."
            ));
        }
        ChatToolChoice::Required => {
            block.push_str(
                "\nYou MUST call at least one provided tool using <tool_call></tool_call>.",
            );
        }
        ChatToolChoice::Auto | ChatToolChoice::None => {}
    }
    Ok(Some(block))
}

fn format_tool_calls_xml(calls: &[ParsedChatToolCall]) -> String {
    let mut out = String::new();
    for call in calls {
        let args_val: Value = serde_json::from_str(&call.arguments)
            .unwrap_or_else(|_| Value::String(call.arguments.clone()));
        let payload = json!({
            "name": call.name,
            "arguments": args_val,
        });
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("<tool_call>\n");
        out.push_str(&payload.to_string());
        out.push_str("\n</tool_call>");
    }
    out
}

/// Render multi-turn chat messages with optional `<tools>` schema injection across template families.
pub fn render_chat_with_tools(
    family: ChatTemplateFamily,
    messages: &[ChatTurnMessage],
    tools: &[ChatToolDefinition],
    tool_choice: ChatToolChoice,
    add_generation_prompt: bool,
) -> Result<String, HuggingFaceLoadError> {
    if messages.is_empty() {
        return Err(HuggingFaceLoadError(
            "chat rendering requires at least one message".into(),
        ));
    }
    let tools_block = build_tools_instruction(tools, &tool_choice)?;

    // Normalize turns into `(role_str, body)` pairs, merging consecutive tool responses.
    let mut normalized: Vec<(&'static str, String)> = Vec::with_capacity(messages.len() + 1);
    let mut pending_tools: Vec<String> = Vec::new();
    let flush_tools = |norm: &mut Vec<(&'static str, String)>, pending: &mut Vec<String>| {
        if !pending.is_empty() {
            norm.push(("user", pending.join("\n")));
            pending.clear();
        }
    };

    for msg in messages {
        match &msg.role {
            ChatTurnRole::Tool { .. } => {
                pending_tools.push(format!("<tool_response>\n{}\n</tool_response>", msg.content));
            }
            ChatTurnRole::Assistant => {
                flush_tools(&mut normalized, &mut pending_tools);
                let mut body = msg.content.clone();
                if !msg.tool_calls.is_empty() {
                    if !body.is_empty() {
                        body.push('\n');
                    }
                    body.push_str(&format_tool_calls_xml(&msg.tool_calls));
                }
                normalized.push(("assistant", body));
            }
            ChatTurnRole::System => {
                flush_tools(&mut normalized, &mut pending_tools);
                normalized.push(("system", msg.content.clone()));
            }
            ChatTurnRole::User => {
                flush_tools(&mut normalized, &mut pending_tools);
                normalized.push(("user", msg.content.clone()));
            }
        }
    }
    flush_tools(&mut normalized, &mut pending_tools);

    if let Some(block) = tools_block {
        if let Some((_, sys_body)) = normalized.iter_mut().find(|(r, _)| *r == "system") {
            if !sys_body.is_empty() {
                sys_body.push_str("\n\n");
            }
            sys_body.push_str(&block);
        } else {
            normalized.insert(
                0,
                ("system", format!("You are a helpful assistant.\n\n{block}")),
            );
        }
    } else if matches!(family, ChatTemplateFamily::ChatMl)
        && normalized.first().is_none_or(|(r, _)| *r != "system")
    {
        normalized.insert(0, ("system", "You are a helpful assistant.".to_string()));
    }

    let mut prompt = String::new();
    match family {
        ChatTemplateFamily::ChatMl => {
            for (role, body) in &normalized {
                prompt.push_str("<|im_start|>");
                prompt.push_str(role);
                prompt.push('\n');
                prompt.push_str(body);
                prompt.push_str("<|im_end|>\n");
            }
            if add_generation_prompt {
                prompt.push_str("<|im_start|>assistant\n");
            }
        }
        ChatTemplateFamily::Llama3 => {
            prompt.push_str("<|begin_of_text|>");
            for (role, body) in &normalized {
                prompt.push_str("<|start_header_id|>");
                prompt.push_str(role);
                prompt.push_str("<|end_header_id|>\n\n");
                prompt.push_str(body);
                prompt.push_str("<|eot_id|>");
            }
            if add_generation_prompt {
                prompt.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        }
        ChatTemplateFamily::Gemma => {
            // Gemma folds any system prompt into the first user turn.
            let mut pending_sys = String::new();
            for (role, body) in &normalized {
                if *role == "system" {
                    if !pending_sys.is_empty() {
                        pending_sys.push_str("\n\n");
                    }
                    pending_sys.push_str(body);
                    continue;
                }
                let gemma_role = if *role == "assistant" { "model" } else { "user" };
                prompt.push_str("<start_of_turn>");
                prompt.push_str(gemma_role);
                prompt.push('\n');
                if !pending_sys.is_empty() && gemma_role == "user" {
                    prompt.push_str(&pending_sys);
                    prompt.push_str("\n\n");
                    pending_sys.clear();
                }
                prompt.push_str(body);
                prompt.push_str("<end_of_turn>\n");
            }
            if !pending_sys.is_empty() {
                prompt.push_str("<start_of_turn>user\n");
                prompt.push_str(&pending_sys);
                prompt.push_str("<end_of_turn>\n");
            }
            if add_generation_prompt {
                prompt.push_str("<start_of_turn>model\n");
            }
        }
        ChatTemplateFamily::Mistral => {
            prompt.push_str("<s>");
            let mut pending_sys = String::new();
            for (role, body) in &normalized {
                match *role {
                    "system" => {
                        if !pending_sys.is_empty() {
                            pending_sys.push_str("\n\n");
                        }
                        pending_sys.push_str(body);
                    }
                    "user" => {
                        prompt.push_str("[INST] ");
                        if !pending_sys.is_empty() {
                            prompt.push_str(&pending_sys);
                            prompt.push_str("\n\n");
                            pending_sys.clear();
                        }
                        prompt.push_str(body);
                        prompt.push_str(" [/INST]");
                    }
                    "assistant" => {
                        prompt.push(' ');
                        prompt.push_str(body);
                        prompt.push_str("</s>");
                    }
                    _ => {}
                }
            }
            let _ = add_generation_prompt;
        }
        ChatTemplateFamily::Phi3 => {
            for (role, body) in &normalized {
                prompt.push_str("<|");
                prompt.push_str(role);
                prompt.push_str("|>\n");
                prompt.push_str(body);
                prompt.push_str("<|end|>\n");
            }
            if add_generation_prompt {
                prompt.push_str("<|assistant|>\n");
            }
        }
    }
    Ok(prompt)
}

/// Extract structured `<tool_call>` JSON invocations from generated assistant text.
pub fn parse_chat_tool_calls(text: &str, id_prefix: &str) -> (String, Vec<ParsedChatToolCall>) {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";

    let mut remaining = text;
    let mut visible = String::new();
    let mut calls = Vec::new();

    while let Some(start) = remaining.find(OPEN) {
        visible.push_str(&remaining[..start]);
        let after_open = &remaining[start + OPEN.len()..];
        let Some(end) = after_open.find(CLOSE) else {
            visible.push_str(&remaining[start..]);
            remaining = "";
            break;
        };
        let inner = after_open[..end].trim();
        if let Ok(parsed) = serde_json::from_str::<Value>(inner)
            && let Some(name) = parsed
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
        {
            let arguments = match parsed.get("arguments") {
                Some(Value::String(s)) => s.clone(),
                Some(other) => other.to_string(),
                None => "{}".to_string(),
            };
            let idx = calls.len();
            calls.push(ParsedChatToolCall {
                id: format!("call_{id_prefix}_{idx}"),
                name: name.to_string(),
                arguments,
            });
        } else {
            visible.push_str(&remaining[start..start + OPEN.len() + end + CLOSE.len()]);
        }
        remaining = &after_open[end + CLOSE.len()..];
    }
    visible.push_str(remaining);
    if !calls.is_empty() {
        visible = visible.trim().to_string();
    }
    (visible, calls)
}

/// Output of a chat or tool-calling pipeline generation turn.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratedChatTurn {
    pub content: String,
    pub tool_calls: Vec<ParsedChatToolCall>,
    pub raw_generated_text: String,
    pub token_ids: Vec<i32>,
    pub generated_token_ids: Vec<i32>,
    pub stopped_on_eos: bool,
}

/// End-to-end tokenizer + universal HuggingFace CausalLM pipeline with Tool Calling.
pub struct UniversalCausalPipeline<B: Backend> {
    pub loaded: LoadedUniversalCausalLm<B>,
    pub tokenizer: Tokenizer,
    pub chat_family: ChatTemplateFamily,
}

/// Load any supported HuggingFace CausalLM directory together with its local `tokenizer.json`.
pub fn load_huggingface_universal_pipeline<B: Backend>(
    directory: impl AsRef<Path>,
    device: &B::Device,
) -> Result<UniversalCausalPipeline<B>, HuggingFaceLoadError> {
    let dir = directory
        .as_ref()
        .canonicalize()
        .map_err(|e| HuggingFaceLoadError(e.to_string()))?;
    let tok_path = dir.join("tokenizer.json");
    if !tok_path.is_file() {
        return Err(HuggingFaceLoadError(format!(
            "HuggingFace tokenizer.json does not exist: {}",
            tok_path.display()
        )));
    }
    let tokenizer =
        Tokenizer::from_file(&tok_path).map_err(|e| HuggingFaceLoadError(e.to_string()))?;
    let loaded = load_huggingface_universal_causal_lm::<B>(&dir, device)?;
    let chat_family = ChatTemplateFamily::for_architecture(loaded.model.config.architecture);
    Ok(UniversalCausalPipeline {
        loaded,
        tokenizer,
        chat_family,
    })
}

impl<B: Backend> UniversalCausalPipeline<B> {
    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, HuggingFaceLoadError> {
        let enc = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|e| HuggingFaceLoadError(format!("tokenizer encode failed: {e}")))?;
        enc.get_ids()
            .iter()
            .map(|&id| {
                i32::try_from(id)
                    .map_err(|_| HuggingFaceLoadError(format!("token id {id} overflows i32")))
            })
            .collect()
    }

    pub fn decode(
        &self,
        token_ids: &[i32],
        skip_special_tokens: bool,
    ) -> Result<String, HuggingFaceLoadError> {
        let raw = token_ids
            .iter()
            .map(|&id| {
                u32::try_from(id)
                    .map_err(|_| HuggingFaceLoadError(format!("negative token id {id}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        self.tokenizer
            .decode(&raw, skip_special_tokens)
            .map_err(|e| HuggingFaceLoadError(format!("tokenizer decode failed: {e}")))
    }

    pub fn generate_text(
        &self,
        prompt: &str,
        generation: GreedyGenerationConfig,
        add_special_tokens: bool,
        skip_special_tokens: bool,
        device: &B::Device,
    ) -> Result<GeneratedText, HuggingFaceLoadError> {
        let prompt_ids = self.encode(prompt, add_special_tokens)?;
        let out = self
            .loaded
            .generate_tokens(&prompt_ids, generation, device)
            .map_err(|e| HuggingFaceLoadError(e.to_string()))?;
        let text = self.decode(&out.token_ids, skip_special_tokens)?;
        let generated_text = self.decode(&out.generated_token_ids, skip_special_tokens)?;
        Ok(GeneratedText {
            text,
            generated_text,
            token_ids: out.token_ids,
            generated_token_ids: out.generated_token_ids,
            stopped_on_eos: out.stopped_on_eos,
        })
    }

    pub fn generate_chat(
        &self,
        messages: &[ChatTurnMessage],
        tools: &[ChatToolDefinition],
        tool_choice: ChatToolChoice,
        generation: GreedyGenerationConfig,
        device: &B::Device,
    ) -> Result<GeneratedChatTurn, HuggingFaceLoadError> {
        let prompt = render_chat_with_tools(
            self.chat_family,
            messages,
            tools,
            tool_choice.clone(),
            true,
        )?;
        let generated = self.generate_text(&prompt, generation, false, true, device)?;
        let (content, tool_calls) = if tools.is_empty() || matches!(tool_choice, ChatToolChoice::None)
        {
            (generated.generated_text.clone(), Vec::new())
        } else {
            parse_chat_tool_calls(&generated.generated_text, "rullm")
        };
        Ok(GeneratedChatTurn {
            content,
            tool_calls,
            raw_generated_text: generated.generated_text,
            token_ids: generated.token_ids,
            generated_token_ids: generated.generated_token_ids,
            stopped_on_eos: generated.stopped_on_eos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ruda_tensor_host::NdArray;

    type HostBackend = NdArray<f32>;

    fn write_safetensors(path: &Path, tensors: &[(&str, &[usize], &[f32])]) {
        let mut header_map = serde_json::Map::new();
        let mut offset = 0usize;
        let mut payload = Vec::new();
        for (name, shape, data) in tensors {
            let byte_len = data.len() * 4;
            for &v in *data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            header_map.insert(
                (*name).to_string(),
                json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, offset + byte_len],
                }),
            );
            offset += byte_len;
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header_map)).unwrap();
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(path, file_bytes).unwrap();
    }

    #[test]
    fn gemma2_checkpoint_loads_and_decodes_with_softcap_and_four_norms() {
        let dir = std::env::temp_dir().join(format!("rullm-univ-gemma2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = json!({
            "model_type": "gemma2",
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 4,
            "max_position_embeddings": 64,
            "rms_norm_eps": 1e-6,
            "query_pre_attn_scalar": 4.0,
            "attn_logit_softcapping": 50.0,
            "final_logit_softcapping": 30.0,
            "sliding_window": 4,
            "tie_word_embeddings": true,
            "eos_token_id": [1, 15]
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        let emb = vec![0.05f32; 16 * 8];
        let w_q = vec![0.02f32; 8 * 8];
        let w_kv = vec![0.02f32; 4 * 8];
        let w_o = vec![0.02f32; 8 * 8];
        let w_ff_up = vec![0.03f32; 16 * 8];
        let w_ff_dn = vec![0.03f32; 8 * 16];
        let norm_w = vec![0.1f32; 8];

        let mut entries: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("model.embed_tokens.weight".into(), vec![16, 8], emb),
            ("model.norm.weight".into(), vec![8], norm_w.clone()),
        ];
        for l in 0..2 {
            let p = format!("model.layers.{l}");
            entries.push((format!("{p}.self_attn.q_proj.weight"), vec![8, 8], w_q.clone()));
            entries.push((format!("{p}.self_attn.k_proj.weight"), vec![4, 8], w_kv.clone()));
            entries.push((format!("{p}.self_attn.v_proj.weight"), vec![4, 8], w_kv.clone()));
            entries.push((format!("{p}.self_attn.o_proj.weight"), vec![8, 8], w_o.clone()));
            entries.push((format!("{p}.mlp.gate_proj.weight"), vec![16, 8], w_ff_up.clone()));
            entries.push((format!("{p}.mlp.up_proj.weight"), vec![16, 8], w_ff_up.clone()));
            entries.push((format!("{p}.mlp.down_proj.weight"), vec![8, 16], w_ff_dn.clone()));
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                entries.push((format!("{p}.{n}.weight"), vec![8], norm_w.clone()));
            }
        }
        let refs: Vec<(&str, &[usize], &[f32])> = entries
            .iter()
            .map(|(k, s, d)| (k.as_str(), s.as_slice(), d.as_slice()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &refs);

        let device = Default::default();
        let loaded = load_huggingface_universal_causal_lm::<HostBackend>(&dir, &device).unwrap();
        assert_eq!(loaded.model.config.architecture, UniversalArchitectureKind::Gemma2);
        assert_eq!(loaded.model.config.layer_sliding_window(0), Some(4));
        assert_eq!(loaded.model.config.layer_sliding_window(1), None);
        assert_eq!(loaded.default_eos_token_ids, vec![1, 15]);

        let generated = loaded
            .generate_tokens(
                &[2, 3, 4],
                GreedyGenerationConfig {
                    max_new_tokens: 3,
                    eos_token_ids: vec![99],
                },
                &device,
            )
            .unwrap();
        assert_eq!(generated.generated_token_ids.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn phi3_fused_qkv_and_gate_up_checkpoint_loads_and_runs() {
        let dir = std::env::temp_dir().join(format!("rullm-univ-phi3-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let cfg = json!({
            "model_type": "phi3",
            "vocab_size": 12,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false,
            "eos_token_id": 2
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg).unwrap()).unwrap();

        // q_dim = 8, kv_dim = 4 => qkv_proj = [16, 8]; gate_up_proj = [32, 8]
        let entries: Vec<(&str, &[usize], Vec<f32>)> = vec![
            ("model.embed_tokens.weight", &[12, 8], vec![0.04; 12 * 8]),
            ("lm_head.weight", &[12, 8], vec![0.05; 12 * 8]),
            ("model.norm.weight", &[8], vec![1.0; 8]),
            ("model.layers.0.input_layernorm.weight", &[8], vec![1.0; 8]),
            ("model.layers.0.post_attention_layernorm.weight", &[8], vec![1.0; 8]),
            ("model.layers.0.self_attn.qkv_proj.weight", &[16, 8], vec![0.02; 16 * 8]),
            ("model.layers.0.self_attn.o_proj.weight", &[8, 8], vec![0.02; 8 * 8]),
            ("model.layers.0.mlp.gate_up_proj.weight", &[32, 8], vec![0.03; 32 * 8]),
            ("model.layers.0.mlp.down_proj.weight", &[8, 16], vec![0.03; 8 * 16]),
        ];
        let refs: Vec<(&str, &[usize], &[f32])> = entries
            .iter()
            .map(|(k, s, d)| (*k, *s, d.as_slice()))
            .collect();
        write_safetensors(&dir.join("model.safetensors"), &refs);

        let device = Default::default();
        let loaded = load_huggingface_universal_causal_lm::<HostBackend>(&dir, &device).unwrap();
        let out = loaded
            .generate_tokens(
                &[1, 3],
                GreedyGenerationConfig {
                    max_new_tokens: 2,
                    eos_token_ids: vec![99],
                },
                &device,
            )
            .unwrap();
        assert_eq!(out.generated_token_ids.len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn internlm2_grouped_wqkv_and_phi2_parallel_layernorm_load_and_run() {
        let device = Default::default();

        // 1. InternLM2
        let dir1 = std::env::temp_dir().join(format!("rullm-univ-internlm2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir1);
        std::fs::create_dir_all(&dir1).unwrap();
        let cfg1 = json!({
            "model_type": "internlm2",
            "vocab_size": 10,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "max_position_embeddings": 32,
            "rms_norm_eps": 1e-5
        });
        std::fs::write(dir1.join("config.json"), serde_json::to_vec(&cfg1).unwrap()).unwrap();
        // num_kv_heads=1, groups=2, head_dim=4 => wqkv = [1 * 4 * 4, 8] = [16, 8]
        let e1: Vec<(&str, &[usize], Vec<f32>)> = vec![
            ("model.tok_embeddings.weight", &[10, 8], vec![0.05; 80]),
            ("output.weight", &[10, 8], vec![0.05; 80]),
            ("model.norm.weight", &[8], vec![1.0; 8]),
            ("model.layers.0.attention_norm.weight", &[8], vec![1.0; 8]),
            ("model.layers.0.ffn_norm.weight", &[8], vec![1.0; 8]),
            ("model.layers.0.attention.wqkv.weight", &[16, 8], vec![0.02; 128]),
            ("model.layers.0.attention.wo.weight", &[8, 8], vec![0.02; 64]),
            ("model.layers.0.feed_forward.w1.weight", &[16, 8], vec![0.02; 128]),
            ("model.layers.0.feed_forward.w3.weight", &[16, 8], vec![0.02; 128]),
            ("model.layers.0.feed_forward.w2.weight", &[8, 16], vec![0.02; 128]),
        ];
        let r1: Vec<(&str, &[usize], &[f32])> =
            e1.iter().map(|(k, s, d)| (*k, *s, d.as_slice())).collect();
        write_safetensors(&dir1.join("model.safetensors"), &r1);
        let m1 = load_huggingface_universal_causal_lm::<HostBackend>(&dir1, &device).unwrap();
        let g1 = m1
            .generate_tokens(
                &[1, 2],
                GreedyGenerationConfig {
                    max_new_tokens: 2,
                    eos_token_ids: vec![99],
                },
                &device,
            )
            .unwrap();
        assert_eq!(g1.generated_token_ids.len(), 2);
        let _ = std::fs::remove_dir_all(&dir1);

        // 2. Phi-2 (LayerNorm + parallel residual + partial RoPE + fc1/fc2)
        let dir2 = std::env::temp_dir().join(format!("rullm-univ-phi2-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir2);
        std::fs::create_dir_all(&dir2).unwrap();
        let cfg2 = json!({
            "model_type": "phi",
            "vocab_size": 10,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_position_embeddings": 32,
            "layer_norm_eps": 1e-5,
            "partial_rotary_factor": 0.5
        });
        std::fs::write(dir2.join("config.json"), serde_json::to_vec(&cfg2).unwrap()).unwrap();
        let e2: Vec<(&str, &[usize], Vec<f32>)> = vec![
            ("model.embed_tokens.weight", &[10, 8], vec![0.05; 80]),
            ("lm_head.weight", &[10, 8], vec![0.05; 80]),
            ("lm_head.bias", &[10], vec![0.0; 10]),
            ("model.final_layernorm.weight", &[8], vec![1.0; 8]),
            ("model.final_layernorm.bias", &[8], vec![0.0; 8]),
            ("model.layers.0.input_layernorm.weight", &[8], vec![1.0; 8]),
            ("model.layers.0.input_layernorm.bias", &[8], vec![0.0; 8]),
            ("model.layers.0.self_attn.q_proj.weight", &[8, 8], vec![0.02; 64]),
            ("model.layers.0.self_attn.k_proj.weight", &[8, 8], vec![0.02; 64]),
            ("model.layers.0.self_attn.v_proj.weight", &[8, 8], vec![0.02; 64]),
            ("model.layers.0.self_attn.dense.weight", &[8, 8], vec![0.02; 64]),
            ("model.layers.0.mlp.fc1.weight", &[16, 8], vec![0.02; 128]),
            ("model.layers.0.mlp.fc2.weight", &[8, 16], vec![0.02; 128]),
        ];
        let r2: Vec<(&str, &[usize], &[f32])> =
            e2.iter().map(|(k, s, d)| (*k, *s, d.as_slice())).collect();
        write_safetensors(&dir2.join("model.safetensors"), &r2);
        let m2 = load_huggingface_universal_causal_lm::<HostBackend>(&dir2, &device).unwrap();
        let g2 = m2
            .generate_tokens(
                &[1, 2],
                GreedyGenerationConfig {
                    max_new_tokens: 2,
                    eos_token_ids: vec![99],
                },
                &device,
            )
            .unwrap();
        assert_eq!(g2.generated_token_ids.len(), 2);
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn chat_tool_rendering_and_parsing_roundtrip_across_families() {
        let tools = vec![ChatToolDefinition::function(
            "get_weather",
            Some("Lookup current weather".into()),
            json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }),
        )];
        let messages = vec![
            ChatTurnMessage::user("What is the weather in Zurich?"),
            ChatTurnMessage::assistant_tool_calls(
                "",
                vec![ParsedChatToolCall {
                    id: "call_0".into(),
                    name: "get_weather".into(),
                    arguments: "{\"city\":\"Zurich\"}".into(),
                }],
            ),
            ChatTurnMessage::tool_result("call_0", "{\"temp_c\":18}"),
        ];

        for family in [
            ChatTemplateFamily::ChatMl,
            ChatTemplateFamily::Llama3,
            ChatTemplateFamily::Gemma,
            ChatTemplateFamily::Mistral,
            ChatTemplateFamily::Phi3,
        ] {
            let rendered = render_chat_with_tools(
                family,
                &messages,
                &tools,
                ChatToolChoice::Required,
                true,
            )
            .unwrap();
            assert!(rendered.contains("<tools>"));
            assert!(rendered.contains("get_weather"));
            assert!(rendered.contains("<tool_call>"));
            assert!(rendered.contains("<tool_response>"));
        }

        let raw = "Let me check that.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Zurich\"}}\n</tool_call>";
        let (visible, parsed) = parse_chat_tool_calls(raw, "t0");
        assert_eq!(visible, "Let me check that.");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].id, "call_t0_0");
        assert_eq!(parsed[0].name, "get_weather");
        assert_eq!(parsed[0].arguments, "{\"city\":\"Zurich\"}");
    }
}
