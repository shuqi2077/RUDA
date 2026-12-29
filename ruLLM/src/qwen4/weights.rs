use super::{
    H, WIDE,
    cuda::{Gpu, Handle},
    decode_iq4_nl_row_into, ple_ngram_rows,
};
use half::{bf16, f16};
use ruda_store::gguf::{GgmlType as T, GgufFile, GgufModel, GgufValue};
use std::collections::HashMap;
use std::sync::Mutex;

pub(super) struct Reader<'a> {
    pub file: &'a GgufModel,
    pub gpu: &'a Gpu,
    pub prefix: String,
}
pub(super) struct Matrix {
    pub data: Handle,
    pub desc: Handle,
    rows: usize,
    mode: usize,
}
impl Matrix {
    pub fn apply(&self, gpu: &Gpu, x: &Handle, y: &Handle, ids: &Handle) {
        gpu.run(
            "mv",
            self.rows.div_ceil(4),
            if self.mode == 0 { 1 } else { 8 },
            128,
            &[&self.data, x, y, ids, &self.desc],
        );
    }
}
pub(super) struct Joined(Vec<Matrix>);
impl Joined {
    pub fn apply(&self, gpu: &Gpu, x: &Handle, y: &Handle, ids: &Handle) {
        for mat in &self.0 {
            mat.apply(gpu, x, y, ids);
        }
    }
}
pub(super) type Result<T> = std::result::Result<T, String>;

impl Reader<'_> {
    fn key(&self, name: &str) -> String {
        let tag = format!("{}{name}", self.prefix);
        if self.file.tensor(&tag).is_some() {
            tag
        } else {
            format!("{tag}.weight")
        }
    }
    pub fn has(&self, name: &str) -> bool {
        self.file.tensor(&self.key(name)).is_some()
    }
    fn matrix(&self, name: &str, k: usize, n: usize, mode: usize, offset: usize) -> Result<Matrix> {
        let key = self.key(name);
        let info = self
            .file
            .tensor(&key)
            .ok_or_else(|| format!("missing {key}"))?;
        let vector = info.dimensions.len() == 1 && n == 1;
        if info.dimensions[0] != k
            || info.rows() != n * if mode > 0 { 256 } else { 1 }
            || (!vector && mode > 0 && info.dimensions != [k, n, 256])
        {
            return Err(format!(
                "{key}: {:?}, expected K={k} N={n} mode={mode}",
                info.dimensions
            ));
        }
        match info.dtype {
            T::F32
            | T::F16
            | T::BF16
            | T::Q4_0
            | T::Q4_1
            | T::Q5_0
            | T::Q5_1
            | T::Q8_0
            | T::Q3_K
            | T::Q4_K
            | T::Q5_K
            | T::Q6_K
            | T::IQ4_NL
            | T::IQ4_XS => {}
            t => return Err(format!("unsupported GEMV dtype {t:?} for {key}")),
        }
        let packed = self
            .file
            .read_packed(&key)
            .map_err(|e| format!("{key}: {e}"))?;
        Ok(Matrix {
            data: self.gpu.upload(packed.bytes),
            rows: n,
            mode,
            desc: self
                .gpu
                .ints(&[info.dtype as usize, k, info.row_bytes(), n, mode, offset]),
        })
    }
    pub fn mat(&self, name: &str, k: usize, n: usize) -> Result<Matrix> {
        self.matrix(name, k, n, 0, 0)
    }
    pub fn experts(&self, name: &str, k: usize, n: usize, down: bool) -> Result<Matrix> {
        self.matrix(name, k, n, if down { 2 } else { 1 }, 0)
    }
    pub fn join(&self, merged: &str, k: usize, parts: &[(&str, usize)]) -> Result<Joined> {
        if self.has(merged) {
            return Ok(Joined(vec![
                self.mat(merged, k, parts.iter().map(|p| p.1).sum())?,
            ]));
        }
        let mut offset = 0;
        let mut weights = Vec::new();
        for &(name, n) in parts {
            weights.push(self.matrix(name, k, n, 0, offset)?);
            offset += n;
        }
        Ok(Joined(weights))
    }
    pub fn small(&self, name: &str, count: usize) -> Result<Handle> {
        let key = self.key(name);
        let info = self
            .file
            .tensor(&key)
            .ok_or_else(|| format!("missing {key}"))?;
        if info.dimensions.iter().product::<usize>() != count {
            return Err(format!("shape of {key}: {:?}", info.dimensions));
        }
        let bytes = self
            .file
            .read_packed(&key)
            .map_err(|e| e.to_string())?
            .bytes;
        let data = match info.dtype {
            T::F32 => bytes,
            T::F16 | T::BF16 => bytes
                .chunks_exact(2)
                .flat_map(|p| {
                    let bits = u16::from_le_bytes([p[0], p[1]]);
                    (if info.dtype == T::F16 {
                        f16::from_bits(bits).to_f32()
                    } else {
                        bf16::from_bits(bits).to_f32()
                    })
                    .to_le_bytes()
                })
                .collect(),
            other => return Err(format!("expected float {key}, got {other:?}")),
        };
        Ok(self.gpu.upload(data))
    }
}

const MAX_CACHED_PLE_ROWS: usize = 65_536;
const PLE_ROW_BYTES: usize = 72;

// The second shard is larger than a u32 byte offset. Keep its file open, read
// only the 16 rows addressed at a step (1.15 KiB), and cache hot n-gram rows in RAM.
pub(super) struct Ple {
    pub layer: usize,
    table: GgufFile,
    offsets: [u64; 16],
    sizes: [u64; 16],
    multipliers: [u64; 3],
    eos: u64,
    row_cache: Mutex<HashMap<usize, [u8; PLE_ROW_BYTES]>>,
    pub key: Matrix,
    pub value: Matrix,
    pub norm: [Handle; 3],
    pub conv: Handle,
    pub history: Handle,
}
const TABLE: &str = "per_layer_token_embd.weight";
impl Ple {
    pub fn load(r: &Reader<'_>, arch: &str) -> Result<Self> {
        let array = |field: &str, n: usize| -> Result<Vec<u64>> {
            let key = format!("{arch}.ple.{field}");
            let vals = r
                .file
                .metadata()
                .get(&key)
                .and_then(GgufValue::as_array)
                .ok_or_else(|| format!("missing {key}"))?;
            if vals.len() != n {
                return Err(format!("{key}: expected {n} values"));
            }
            vals.iter()
                .map(|v| match v {
                    GgufValue::I64(x) => Ok(*x as u64),
                    _ => v.as_u64().ok_or_else(|| format!("invalid {key}")),
                })
                .collect()
        };
        let table = r
            .file
            .files
            .iter()
            .find(|f| f.tensors.contains_key(TABLE))
            .ok_or("missing PLE table shard")?;
        let t = &table.tensors[TABLE];
        if t.dimensions[0] != 128 || t.dtype != T::IQ4_NL {
            return Err(format!(
                "expected UD-Q4_K_M IQ4_NL PLE; found {:?} {:?}",
                t.dtype, t.dimensions
            ));
        }
        let offsets_vec = array("head_offsets", 16)?;
        let sizes_vec = array("head_vocab_sizes", 16)?;
        let multipliers_vec = array("layer_multipliers", 3)?;
        // The HF config uses 1-based indices, GGUF stores zero-based block numbers.
        let layer = array("layers", 1)?[0] as usize;
        if offsets_vec
            .iter()
            .zip(&sizes_vec)
            .any(|(&o, &s)| s == 0 || o.saturating_add(s) > t.rows() as u64)
            || layer >= 40
            || layer % 4 == 3
        {
            return Err("invalid Qwen4 PLE metadata".into());
        }
        let offsets: [u64; 16] = offsets_vec.try_into().unwrap();
        let sizes: [u64; 16] = sizes_vec.try_into().unwrap();
        let multipliers: [u64; 3] = multipliers_vec.try_into().unwrap();
        let r = Reader {
            file: r.file,
            gpu: r.gpu,
            prefix: format!("blk.{layer}."),
        };
        Ok(Self {
            layer,
            table: table.clone(),
            offsets,
            sizes,
            multipliers,
            eos: r
                .file
                .metadata()
                .get(&format!("{arch}.ple.eos_token_id"))
                .and_then(GgufValue::as_u64)
                .ok_or("missing PLE EOS")?,
            row_cache: Mutex::new(HashMap::with_capacity(1024)),
            key: r.mat("ple_key", H, WIDE)?,
            value: r.mat("ple_value", H, H)?,
            norm: [
                r.small("ple_norm_key", WIDE)?,
                r.small("ple_norm_query", WIDE)?,
                r.small("ple_norm_conv", WIDE)?,
            ],
            conv: r.small("ple_conv1d", 4 * WIDE)?,
            history: r.gpu.alloc(9 * WIDE),
        })
    }

    pub fn lookup(&self, gpu: &Gpu, tokens: &[u32], token: u32) -> Result<Handle> {
        let rows = ple_ngram_rows(tokens, token, &self.offsets, &self.sizes, &self.multipliers, self.eos);
        let mut bytes = Vec::with_capacity(H * 4);
        let mut cache = self
            .row_cache
            .lock()
            .map_err(|_| "PLE row cache lock poisoned".to_string())?;
        for row in rows {
            if let Some(packed) = cache.get(&row) {
                decode_iq4_nl_row_into(packed, &mut bytes);
            } else {
                let raw = self
                    .table
                    .read_packed_rows(TABLE, row..row + 1)
                    .map_err(|e| e.to_string())?;
                let arr: [u8; PLE_ROW_BYTES] = raw
                    .as_slice()
                    .try_into()
                    .map_err(|_| format!("unexpected PLE row byte length {}", raw.len()))?;
                decode_iq4_nl_row_into(&arr, &mut bytes);
                if cache.len() >= MAX_CACHED_PLE_ROWS {
                    cache.clear();
                }
                cache.insert(row, arr);
            }
        }
        Ok(gpu.upload(bytes))
    }
}
