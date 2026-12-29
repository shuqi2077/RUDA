//! Qwen4-35B-A3B UD-Q4_K_M incremental GGUF text inference, PLE n-gram hashing,
//! GGUF byte-level BPE vocabulary decoding, and greedy/sampled generation.
//!
//! Host metadata, PLE 3-gram hashing, IQ4_NL decoding, and vocabulary helpers are
//! always available; GPU execution (`Qwen4Gguf`) is enabled with feature `nvidia`.

#[cfg(feature = "nvidia")]
use crate::generation::TokenSampler;
use half::f16;
use ruda_store::gguf::{GgufModel, GgufValue};
use std::collections::BTreeMap;

#[cfg(feature = "nvidia")]
mod cuda;
#[cfg(feature = "nvidia")]
mod weights;

#[cfg(feature = "nvidia")]
use cuda::{Gpu, Handle};
#[cfg(feature = "nvidia")]
use ruda_driver_cuda::CudaDevice;
#[cfg(feature = "nvidia")]
use ruda_store::gguf::GgufEndian;
#[cfg(feature = "nvidia")]
use std::path::Path;
#[cfg(feature = "nvidia")]
use weights::{Joined, Matrix, Ple, Reader, Result};

#[cfg(feature = "nvidia")]
const H: usize = 2048;
#[cfg(feature = "nvidia")]
const WIDE: usize = H * 4;

/// Non-linear 4-bit GGML `IQ4_NL` codebook shared by PLE host lookup and GPU kernels.
pub const IQ4_NL_CODEBOOK: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Compute the 16 per-head PLE n-gram row indices (8 bigram heads + 8 trigram heads),
/// cutting n-gram history cleanly across any prior `eos` boundary token.
pub fn ple_ngram_rows(
    history: &[u32],
    token: u32,
    offsets: &[u64; 16],
    sizes: &[u64; 16],
    multipliers: &[u64; 3],
    eos: u64,
) -> [usize; 16] {
    let mut rows = [0usize; 16];
    let mut hash = multipliers[0].wrapping_mul(token as u64);
    let mut prev = history.iter().rev();
    let mut cut = false;
    for n in 1..=2 {
        let id = prev.next().map(|&x| x as u64).unwrap_or(eos);
        cut |= id == eos;
        let effective = if cut { eos } else { id };
        hash ^= multipliers[n].wrapping_mul(effective);
        for head in (n - 1) * 8..n * 8 {
            rows[head] = (offsets[head] + hash % sizes[head]) as usize;
        }
    }
    rows
}

/// Unpack one 18-byte `IQ4_NL` block into 32 `f32` values.
pub fn decode_iq4_nl_block(block: &[u8; 18]) -> [f32; 32] {
    let d = f16::from_le_bytes([block[0], block[1]]).to_f32();
    let mut out = [0.0f32; 32];
    for (j, slot) in out.iter_mut().enumerate() {
        let q = (block[2 + j % 16] >> (4 * (j / 16))) & 15;
        *slot = d * (IQ4_NL_CODEBOOK[q as usize] as f32);
    }
    out
}

/// Unpack a packed `IQ4_NL` row (multiple of 18 bytes) into little-endian `f32` bytes.
pub fn decode_iq4_nl_row_into(packed_row: &[u8], out_le_bytes: &mut Vec<u8>) {
    for chunk in packed_row.chunks_exact(18) {
        let block: &[u8; 18] = chunk.try_into().unwrap();
        for val in decode_iq4_nl_block(block) {
            out_le_bytes.extend_from_slice(&val.to_le_bytes());
        }
    }
}

/// Select the deterministic greedy argmax token ID, breaking ties toward the lowest token ID
/// identically to the `qwen4_gguf` harness (`if a.1 >= b.1 { a } else { b }`).
pub fn greedy_argmax_token(logits: &[f32]) -> Option<u32> {
    logits
        .iter()
        .enumerate()
        .reduce(|a, b| if a.1 >= b.1 { a } else { b })
        .map(|(idx, _)| idx as u32)
}

fn gpt2_unicode_to_byte(ch: char) -> Option<u8> {
    let u = ch as u32;
    if (33..=126).contains(&u) || (161..=172).contains(&u) || (174..=255).contains(&u) {
        return Some(u as u8);
    }
    if !(256..=323).contains(&u) {
        return None;
    }
    let target = u - 256;
    let mut idx = 0u32;
    for b in 0u16..=255 {
        let direct = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        if !direct {
            if idx == target {
                return Some(b as u8);
            }
            idx += 1;
        }
    }
    None
}

/// Embedded GGUF tokenizer vocabulary for decoding generated token IDs into UTF-8 text.
#[derive(Clone, Debug)]
pub struct Qwen4Vocabulary {
    tokens: Vec<String>,
    token_types: Vec<i32>,
    is_gpt2_byte_bpe: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
}

impl Qwen4Vocabulary {
    pub fn from_metadata(meta: &BTreeMap<String, GgufValue>) -> Option<Self> {
        let raw_tokens = meta.get("tokenizer.ggml.tokens")?.as_array()?;
        let mut tokens = Vec::with_capacity(raw_tokens.len());
        for val in raw_tokens {
            tokens.push(val.as_str()?.to_owned());
        }
        let token_types = meta
            .get("tokenizer.ggml.token_type")
            .and_then(GgufValue::as_array)
            .map(|arr| {
                arr.iter()
                    .map(|v| match v {
                        GgufValue::I32(x) => *x,
                        GgufValue::U32(x) => *x as i32,
                        GgufValue::I64(x) => *x as i32,
                        GgufValue::U64(x) => *x as i32,
                        _ => 1,
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let model_kind = meta
            .get("tokenizer.ggml.model")
            .and_then(GgufValue::as_str)
            .unwrap_or("gpt2");
        let bos_token_id = meta
            .get("tokenizer.ggml.bos_token_id")
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok());
        let eos_token_id = meta
            .get("tokenizer.ggml.eos_token_id")
            .and_then(GgufValue::as_u64)
            .and_then(|v| u32::try_from(v).ok());
        Some(Self {
            tokens,
            token_types,
            is_gpt2_byte_bpe: model_kind == "gpt2",
            bos_token_id,
            eos_token_id,
        })
    }

    pub fn from_gguf(model: &GgufModel) -> Option<Self> {
        Self::from_metadata(model.metadata())
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn token_piece(&self, id: u32) -> Option<&str> {
        self.tokens.get(id as usize).map(String::as_str)
    }

    pub fn is_special(&self, id: u32) -> bool {
        // GGML token_type: 1 = normal, 3 = control/special, 4 = user-defined
        matches!(self.token_types.get(id as usize).copied(), Some(3))
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> std::result::Result<String, String> {
        let mut raw_bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            let piece = self
                .token_piece(id)
                .ok_or_else(|| format!("token id {id} out of vocabulary range {}", self.tokens.len()))?;
            if self.is_special(id) {
                if !skip_special_tokens {
                    raw_bytes.extend_from_slice(piece.as_bytes());
                }
                continue;
            }
            if self.is_gpt2_byte_bpe {
                for ch in piece.chars() {
                    if let Some(b) = gpt2_unicode_to_byte(ch) {
                        raw_bytes.push(b);
                    } else {
                        let mut buf = [0u8; 4];
                        raw_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                    }
                }
            } else {
                raw_bytes.extend_from_slice(piece.replace('\u{2581}', " ").as_bytes());
            }
        }
        Ok(String::from_utf8_lossy(&raw_bytes).into_owned())
    }
}

/// Output of a greedy or sampled `Qwen4Gguf` generation run.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Qwen4Generation {
    pub token_ids: Vec<u32>,
    pub generated_token_ids: Vec<u32>,
    pub generated_text: Option<String>,
    pub stopped_on_eos: bool,
}

#[cfg(feature = "nvidia")]
struct Mixer {
    norm: Handle,
    down: Joined,
    up: Matrix,
}

#[cfg(feature = "nvidia")]
struct Experts {
    router: Matrix,
    gate: Option<Matrix>,
    up: Matrix,
    down: Matrix,
    shared_gate: Matrix,
    shared: [Matrix; 3],
}

#[cfg(feature = "nvidia")]
enum Attention {
    Gdn {
        qkvz: Joined,
        ba: Joined,
        conv: Handle,
        a: Handle,
        dt: Handle,
        norm: Handle,
        state: Handle,
        history: Handle,
    },
    Qsa {
        qkv: Joined,
        qn: Handle,
        kn: Handle,
        kv: Handle,
        iq: Matrix,
        ik: Matrix,
        iqn: Handle,
        ikn: Handle,
        tail: Handle,
        pools: Handle,
    },
}

#[cfg(feature = "nvidia")]
struct Layer {
    pre: Mixer,
    post: Mixer,
    attn: Attention,
    out: Matrix,
    ff: Experts,
}

#[cfg(feature = "nvidia")]
struct Scratch {
    streams: Handle,
    normal: Handle,
    low: Handle,
    gate: Handle,
    x: Handle,
    y: Handle,
    qkv: Handle,
    ba: Handle,
    v: Handle,
    router: Handle,
    ids: Handle,
    probs: Handle,
    expert_gate: Handle,
    up: Handle,
    act: Handle,
    values: Handle,
    shared_gate: Handle,
    iq: Handle,
    ik: Handle,
    scores: Handle,
    groups: Handle,
    logits: Handle,
}

#[cfg(feature = "nvidia")]
impl Scratch {
    fn new(g: &Gpu, ctx: usize, vocab: usize) -> Self {
        let a = |n| g.alloc(n);
        Self {
            streams: a(WIDE),
            normal: a(WIDE),
            low: a(260),
            gate: a(WIDE),
            x: a(H),
            y: a(H),
            qkv: a(12288),
            ba: a(64),
            v: a(4096),
            router: a(256),
            ids: a(8),
            probs: a(8),
            expert_gate: a(4096),
            up: a(8192),
            act: a(4096),
            values: a(16384),
            shared_gate: a(1),
            iq: a(512),
            ik: a(128),
            scores: a(ctx.div_ceil(4)),
            groups: a(512),
            logits: a(vocab),
        }
    }
}

#[cfg(feature = "nvidia")]
impl Mixer {
    fn load(r: &Reader<'_>, prefix: &str, head: bool) -> Result<Self> {
        let down = format!("{prefix}_down");
        let inject = format!("{prefix}_inject");
        let mut parts = vec![(down.as_str(), 256)];
        if !head {
            parts.push((inject.as_str(), 4));
        }
        Ok(Self {
            norm: r.small(&format!("{prefix}_norm"), WIDE)?,
            down: r.join(&format!("{prefix}_down_inject"), WIDE, &parts)?,
            up: r.mat(&format!("{prefix}_up"), 256, WIDE)?,
        })
    }
    fn mix(&self, g: &Gpu, s: &Scratch) {
        g.run("hc_norm", 4, 1, 256, &[&s.streams, &self.norm, &s.normal]);
        self.down.apply(g, &s.normal, &s.low, &s.ids);
        g.run("hc_low", 1, 1, 256, &[&s.low]);
        self.up.apply(g, &s.low, &s.gate, &s.ids);
        g.run("mix", 8, 1, 256, &[&s.normal, &s.gate, &s.x]);
    }
}

#[cfg(feature = "nvidia")]
impl Experts {
    fn load(r: &Reader<'_>) -> Result<Self> {
        let (gate, up) = if r.has("ffn_gate_up_exps") {
            (None, r.experts("ffn_gate_up_exps", H, 1024, false)?)
        } else {
            (
                Some(r.experts("ffn_gate_exps", H, 512, false)?),
                r.experts("ffn_up_exps", H, 512, false)?,
            )
        };
        Ok(Self {
            router: r.mat("ffn_gate_inp", H, 256)?,
            gate,
            up,
            down: r.experts("ffn_down_exps", 512, H, true)?,
            shared_gate: r.mat("ffn_gate_inp_shexp", H, 1)?,
            shared: [
                r.mat("ffn_gate_shexp", H, 512)?,
                r.mat("ffn_up_shexp", H, 512)?,
                r.mat("ffn_down_shexp", 512, H)?,
            ],
        })
    }
    fn forward(&self, g: &Gpu, s: &Scratch) {
        self.router.apply(g, &s.x, &s.router, &s.ids);
        g.run("route", 1, 1, 256, &[&s.router, &s.ids, &s.probs]);
        self.up.apply(g, &s.x, &s.up, &s.ids);
        let gate = if let Some(m) = &self.gate {
            m.apply(g, &s.x, &s.expert_gate, &s.ids);
            &s.expert_gate
        } else {
            &s.up
        };
        g.run("swiglu", 16, 1, 256, &[gate, &s.up, &s.act]);
        self.down.apply(g, &s.act, &s.values, &s.ids);
        self.shared_gate.apply(g, &s.x, &s.shared_gate, &s.ids);
        self.shared[0].apply(g, &s.x, &s.expert_gate, &s.ids);
        self.shared[1].apply(g, &s.x, &s.up, &s.ids);
        g.run("swiglu", 2, 1, 256, &[&s.expert_gate, &s.up, &s.act]);
        self.shared[2].apply(g, &s.act, &s.y, &s.ids);
        g.run(
            "reduce_experts",
            8,
            1,
            256,
            &[&s.values, &s.probs, &s.shared_gate, &s.y],
        );
    }
}

#[cfg(feature = "nvidia")]
impl Layer {
    fn load(r: &Reader<'_>, full: bool, ctx: usize) -> Result<Self> {
        let attn = if full {
            Attention::Qsa {
                qkv: r.join(
                    "attn_qkv",
                    H,
                    &[("attn_q", 8192), ("attn_k", 512), ("attn_v", 512)],
                )?,
                qn: r.small("attn_q_norm", 256)?,
                kn: r.small("attn_k_norm", 256)?,
                kv: r.gpu.alloc(1024 * ctx),
                iq: r.mat("indexer.q_proj", H, 512)?,
                ik: r.mat("indexer.k_proj", H, 128)?,
                iqn: r.small("indexer.q_norm", 128)?,
                ikn: r.small("indexer.k_norm", 128)?,
                tail: r.gpu.alloc(384),
                pools: r.gpu.alloc(ctx.div_ceil(4) * 128),
            }
        } else {
            Attention::Gdn {
                qkvz: r.join(
                    "attn_qkv_gate",
                    H,
                    &[("attn_qkv", 8192), ("attn_gate", 4096)],
                )?,
                ba: r.join(
                    "ssm_beta_alpha",
                    H,
                    &[("ssm_beta", 32), ("ssm_alpha", 32)],
                )?,
                conv: r.small("ssm_conv1d", 4 * 8192)?,
                a: r.small("ssm_a", 32)?,
                dt: r.small("ssm_dt.bias", 32)?,
                norm: r.small("ssm_norm", 128)?,
                state: r.gpu.alloc(32 * 128 * 128),
                history: r.gpu.alloc(8192 * 3),
            }
        };
        Ok(Self {
            pre: Mixer::load(r, "hc_attn", false)?,
            post: Mixer::load(r, "hc_ffn", false)?,
            attn,
            out: r.mat(if full { "attn_output" } else { "ssm_out" }, 4096, H)?,
            ff: Experts::load(r)?,
        })
    }
    fn forward(&self, g: &Gpu, s: &Scratch, step: &Handle, pos: usize, ctx: usize) {
        self.pre.mix(g, s);
        match &self.attn {
            Attention::Gdn {
                qkvz,
                ba,
                conv,
                a,
                dt,
                norm,
                state,
                history,
            } => {
                qkvz.apply(g, &s.x, &s.qkv, &s.ids);
                ba.apply(g, &s.x, &s.ba, &s.ids);
                g.run("conv", 32, 1, 256, &[&s.qkv, conv, history, step]);
                g.run(
                    "delta",
                    1024,
                    1,
                    128,
                    &[&s.qkv, &s.ba, a, dt, state, &s.v, step],
                );
                g.run("gdn_gate", 32, 1, 128, &[&s.v, &s.qkv, norm]);
            }
            Attention::Qsa {
                qkv,
                qn,
                kn,
                kv,
                iq,
                ik,
                iqn,
                ikn,
                tail,
                pools,
            } => {
                qkv.apply(g, &s.x, &s.qkv, &s.ids);
                g.run("rope_kv", 18, 1, 256, &[&s.qkv, qn, kn, kv, step]);
                let full = (pos + 1) / 4;
                // All complete blocks are selected until the budget is full.
                if ctx >= 2052 {
                    ik.apply(g, &s.x, &s.ik, &s.ids);
                    g.run("pool", 1, 1, 128, &[&s.ik, ikn, tail, pools, step]);
                    if full > 512 {
                        iq.apply(g, &s.x, &s.iq, &s.ids);
                        g.run("qsa_score", full, 1, 128, &[&s.iq, iqn, pools, &s.scores, step]);
                        g.run("select_groups", 1, 1, 256, &[&s.scores, &s.groups, step]);
                    }
                }
                g.run("attend", 16, 1, 256, &[&s.qkv, kv, &s.groups, &s.v, step]);
            }
        }
        self.out.apply(g, &s.v, &s.y, &s.ids);
        g.run("inject", 32, 1, 256, &[&s.streams, &s.y, &s.low]);
        self.post.mix(g, s);
        self.ff.forward(g, s);
        g.run("inject", 32, 1, 256, &[&s.streams, &s.y, &s.low]);
    }
}

/// A single reusable Qwen4-35B-A3B GGUF decoder. Returned logit vectors follow GGUF vocabulary order.
#[cfg(feature = "nvidia")]
pub struct Qwen4Gguf {
    gpu: Gpu,
    layers: Vec<Layer>,
    embedding: Matrix,
    ple: Ple,
    head: Mixer,
    output: Matrix,
    scratch: Scratch,
    ctx: usize,
    tokens: Vec<u32>,
    vocab: usize,
    vocabulary: Option<Qwen4Vocabulary>,
}

#[cfg(feature = "nvidia")]
impl Qwen4Gguf {
    pub fn load(path: impl AsRef<Path>, device: &CudaDevice, ctx: usize) -> Result<Self> {
        let file = GgufModel::open(path).map_err(|e| e.to_string())?;
        let arch = file.files[0].architecture().map_err(|e| e.to_string())?;
        if !matches!(arch, "qwen4exp" | "qwen4moe" | "qwen4")
            || file.files.iter().any(|f| f.endian != GgufEndian::Little)
        {
            return Err(format!(
                "expected little-endian Qwen4 GGUF, got {arch}"
            ));
        }
        let number = |key: &str| {
            file.metadata()
                .get(&format!("{arch}.{key}"))
                .and_then(GgufValue::as_f64)
        };
        if ctx == 0
            || ctx > 1_048_576
            || !matches!(number("block_count"), Some(40.0 | 41.0))
            || number("embedding_length") != Some(2048.0)
            || number("expert_used_count") != Some(8.0)
            || number("expert_count") != Some(256.0)
            || number("rope.freq_base").unwrap_or(1e7) != 1e7
            || (number("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) - 1e-6).abs() > 1e-10
            || !matches!(number("expert_weights_scale"), None | Some(0.0 | 1.0))
        {
            return Err("unsupported Qwen4 geometry, scaling or context".into());
        }
        let vocab = file
            .tensor("token_embd.weight")
            .ok_or("missing token embedding")?
            .rows();
        if vocab != 248_320 {
            return Err(format!("unexpected vocabulary size {vocab}"));
        }
        let vocabulary = Qwen4Vocabulary::from_gguf(&file);
        let gpu = Gpu::new(device);
        let mut r = Reader {
            file: &file,
            gpu: &gpu,
            prefix: String::new(),
        };
        let embedding = r.mat("token_embd", H, vocab)?;
        let output = r.mat("output", H, vocab)?;
        let head = Mixer::load(&r, "output_hc", true)?;
        let ple = Ple::load(&r, arch)?;
        let mut layers = Vec::with_capacity(40);
        for i in 0..40 {
            r.prefix = format!("blk.{i}.");
            layers.push(Layer::load(&r, i % 4 == 3, ctx)?);
            if i % 4 == 3 {
                gpu.sync()?;
                eprintln!("loaded {}/40 trunk layers", i + 1);
            }
        }
        let scratch = Scratch::new(&gpu, ctx, vocab);
        Ok(Self {
            gpu,
            layers,
            embedding,
            ple,
            head,
            output,
            scratch,
            ctx,
            vocab,
            tokens: Vec::new(),
            vocabulary,
        })
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
    }

    pub fn position(&self) -> usize {
        self.tokens.len()
    }

    pub fn context_limit(&self) -> usize {
        self.ctx
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    pub fn vocabulary(&self) -> Option<&Qwen4Vocabulary> {
        self.vocabulary.as_ref()
    }

    pub fn decode_tokens(&self, ids: &[u32], skip_special_tokens: bool) -> Option<Result<String>> {
        self.vocabulary
            .as_ref()
            .map(|v| v.decode(ids, skip_special_tokens))
    }

    pub fn forward(&mut self, input: &[u32]) -> Result<Vec<f32>> {
        if input.is_empty()
            || input.len() > self.ctx - self.position()
            || input.iter().any(|&t| t as usize >= self.vocab)
        {
            return Err("invalid token or context exhausted".into());
        }
        let (g, s) = (&self.gpu, &self.scratch);
        for &token in input {
            let pos = self.tokens.len();
            let step = g.ints(&[pos, token as usize]);
            let ng = self.ple.lookup(g, &self.tokens, token)?;
            g.run(
                "embed",
                8,
                1,
                256,
                &[&self.embedding.data, &step, &s.streams, &self.embedding.desc],
            );
            for (i, layer) in self.layers.iter().enumerate() {
                if i == self.ple.layer {
                    let p = &self.ple;
                    p.key.apply(g, &ng, &s.gate, &s.ids);
                    p.value.apply(g, &ng, &s.y, &s.ids);
                    g.run("hc_norm", 4, 1, 256, &[&s.gate, &p.norm[0], &s.qkv]);
                    g.run("hc_norm", 4, 1, 256, &[&s.streams, &p.norm[1], &s.normal]);
                    g.run(
                        "ple",
                        4,
                        1,
                        256,
                        &[
                            &s.streams,
                            &s.qkv,
                            &s.normal,
                            &s.y,
                            &p.norm[2],
                            &p.conv,
                            &p.history,
                            &step,
                        ],
                    );
                }
                layer.forward(g, s, &step, pos, self.ctx);
            }
            self.tokens.push(token);
        }
        self.head.mix(g, s);
        self.output.apply(g, &s.x, &s.logits, &s.ids);
        g.logits(&s.logits)
    }

    /// Run fresh greedy autoregressive generation from `prompt`.
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_token_ids: &[u32],
    ) -> Result<Qwen4Generation> {
        if prompt.is_empty() {
            return Err("prompt must contain at least one token".into());
        }
        if prompt.len().saturating_add(max_new_tokens) > self.ctx {
            return Err("prompt + max_new_tokens exceeds configured Qwen4 context".into());
        }
        self.reset();
        let mut all_ids = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut stopped_on_eos = false;
        if max_new_tokens > 0 {
            let mut logits = self.forward(prompt)?;
            for step in 0..max_new_tokens {
                let next = greedy_argmax_token(&logits).ok_or("empty output logits")?;
                all_ids.push(next);
                generated.push(next);
                if eos_token_ids.contains(&next) {
                    stopped_on_eos = true;
                    break;
                }
                if step + 1 < max_new_tokens {
                    logits = self.forward(&[next])?;
                }
            }
        }
        let generated_text = match self.decode_tokens(&generated, true) {
            Some(Ok(text)) => Some(text),
            Some(Err(err)) => return Err(err),
            None => None,
        };
        Ok(Qwen4Generation {
            token_ids: all_ids,
            generated_token_ids: generated,
            generated_text,
            stopped_on_eos,
        })
    }

    /// Run fresh sampled autoregressive generation using a `TokenSampler` (temperature, top-k/p, min-p, penalties).
    pub fn generate_sampled(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        eos_token_ids: &[u32],
        sampler: &mut TokenSampler,
    ) -> Result<Qwen4Generation> {
        if prompt.is_empty() {
            return Err("prompt must contain at least one token".into());
        }
        if prompt.len().saturating_add(max_new_tokens) > self.ctx {
            return Err("prompt + max_new_tokens exceeds configured Qwen4 context".into());
        }
        self.reset();
        let prompt_i32: Vec<i32> = prompt
            .iter()
            .map(|&t| i32::try_from(t).map_err(|_| "prompt token id overflows i32".to_string()))
            .collect::<Result<Vec<_>>>()?;
        let mut all_ids = prompt.to_vec();
        let mut generated = Vec::with_capacity(max_new_tokens);
        let mut generated_i32 = Vec::with_capacity(max_new_tokens);
        let mut stopped_on_eos = false;
        if max_new_tokens > 0 {
            let mut logits = self.forward(prompt)?;
            for step in 0..max_new_tokens {
                let sampled = sampler
                    .sample_with_history(&logits, &prompt_i32, &generated_i32)
                    .map_err(|e| e.to_string())?;
                let next = u32::try_from(sampled).map_err(|_| "negative sampled token".to_string())?;
                all_ids.push(next);
                generated.push(next);
                generated_i32.push(sampled);
                if eos_token_ids.contains(&next) {
                    stopped_on_eos = true;
                    break;
                }
                if step + 1 < max_new_tokens {
                    logits = self.forward(&[next])?;
                }
            }
        }
        let generated_text = match self.decode_tokens(&generated, true) {
            Some(Ok(text)) => Some(text),
            Some(Err(err)) => return Err(err),
            None => None,
        };
        Ok(Qwen4Generation {
            token_ids: all_ids,
            generated_token_ids: generated,
            generated_text,
            stopped_on_eos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_ngram_rows_cuts_history_at_eos_boundary() {
        let offsets = [100u64; 16];
        let sizes = [97u64; 16];
        let mults = [3u64, 5u64, 7u64];
        let eos = 151643u64;

        // Fresh position 0 (`history = []`) pads both n-1 and n-2 with `eos`.
        let fresh = ple_ngram_rows(&[], 42, &offsets, &sizes, &mults, eos);
        // History ending with `eos` (`[..., 999, eos]`) must cut `999` and match fresh!
        let after_eos = ple_ngram_rows(&[888, 999, eos as u32], 42, &offsets, &sizes, &mults, eos);
        assert_eq!(fresh, after_eos);

        // History `[eos, 17]` uses `17` for bigram (`n=1`) and cuts `n=2` to `eos`,
        // matching `[999, eos, 17]` while differing from `[999, 12, 17]`.
        let one_after_eos = ple_ngram_rows(&[eos as u32, 17], 42, &offsets, &sizes, &mults, eos);
        let deep_after_eos = ple_ngram_rows(&[999, eos as u32, 17], 42, &offsets, &sizes, &mults, eos);
        let unbroken = ple_ngram_rows(&[999, 12, 17], 42, &offsets, &sizes, &mults, eos);
        assert_eq!(one_after_eos, deep_after_eos);
        assert_eq!(one_after_eos[..8], unbroken[..8]); // Bigram heads match (`17`, `42`)
        assert_ne!(one_after_eos[8..], unbroken[8..]); // Trigram heads differ (`eos` vs `12`)
    }

    #[test]
    fn iq4_nl_block_unpacks_low_and_high_nibbles_accurately() {
        let mut block = [0u8; 18];
        let scale = f16::from_f32(0.5);
        block[0..2].copy_from_slice(&scale.to_le_bytes());
        for i in 0..16 {
            // low nibble = i (elements 0..16), high nibble = 15 - i (elements 16..32)
            block[2 + i] = (i as u8) | (((15 - i) as u8) << 4);
        }
        let values = decode_iq4_nl_block(&block);
        for i in 0..16 {
            assert_eq!(values[i], 0.5 * (IQ4_NL_CODEBOOK[i] as f32));
            assert_eq!(values[16 + i], 0.5 * (IQ4_NL_CODEBOOK[15 - i] as f32));
        }
    }

    #[test]
    fn gguf_gpt2_byte_bpe_vocabulary_decodes_utf8_and_skips_special_tokens() {
        let mut meta = BTreeMap::new();
        meta.insert("tokenizer.ggml.model".into(), GgufValue::String("gpt2".into()));
        // "ĠParis" = " Paris", "Ċ" = "\n", "ä¸Ń" = UTF-8 bytes [0xE4, 0xB8, 0xAD] ("中")
        // Byte 0xE4 (228) -> 'ä', 0xB8 (184) -> '¸', 0xAD (173, non-direct!) -> unicode 256+67 = 323 ('Ń')
        meta.insert(
            "tokenizer.ggml.tokens".into(),
            GgufValue::Array {
                element_type: 8,
                values: vec![
                    GgufValue::String("<|im_start|>".into()),
                    GgufValue::String("ĠParis".into()),
                    GgufValue::String("Ċ".into()),
                    GgufValue::String("ä¸\u{0143}".into()),
                    GgufValue::String("<|im_end|>".into()),
                ],
            },
        );
        meta.insert(
            "tokenizer.ggml.token_type".into(),
            GgufValue::Array {
                element_type: 5,
                values: vec![
                    GgufValue::I32(3),
                    GgufValue::I32(1),
                    GgufValue::I32(1),
                    GgufValue::I32(1),
                    GgufValue::I32(3),
                ],
            },
        );
        meta.insert("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(4));

        let vocab = Qwen4Vocabulary::from_metadata(&meta).expect("valid vocabulary");
        assert_eq!(vocab.len(), 5);
        assert_eq!(vocab.eos_token_id, Some(4));
        assert_eq!(
            vocab.decode(&[0, 1, 2, 3, 4], true).unwrap(),
            " Paris\n中"
        );
        assert_eq!(
            vocab.decode(&[0, 1, 4], false).unwrap(),
            "<|im_start|> Paris<|im_end|>"
        );
    }

    #[test]
    fn greedy_argmax_matches_harness_tie_rule() {
        assert_eq!(greedy_argmax_token(&[-1.0, 2.5, 2.5, 0.0]), Some(1));
        assert_eq!(greedy_argmax_token(&[-1.0, 2.0, 3.5, 0.0]), Some(2));
        assert_eq!(greedy_argmax_token(&[]), None);
    }
}
