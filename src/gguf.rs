//! Minimal, zero-dependency GGUF v3 parser for Q8_0 and F32 tensors.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32, // 0 = F32, 8 = Q8_0
    pub offset: usize,
}

#[derive(Debug, Clone)]
pub struct GgufMeta {
    pub n_layers: usize,
    pub n_loops: usize,
    pub d_model: usize,
    pub d_emb_pad: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
}

impl GgufMeta {
    #[inline(always)]
    pub fn n_eff_layers(&self) -> usize {
        self.n_layers * self.n_loops.max(1)
    }
}

pub struct GgufFile {
    pub bytes: Vec<u8>,
    pub data_offset: usize,
    pub tensors: HashMap<String, TensorInfo>,
    pub meta: GgufMeta,
    pub vocab_tokens: Vec<String>,
    pub merges: Vec<String>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let v = u64::from_le_bytes(self.buf[self.pos..self.pos + 8].try_into().unwrap());
        self.pos += 8;
        v
    }
    fn f32(&mut self) -> f32 {
        let v = f32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    fn str(&mut self) -> String {
        let len = self.u64() as usize;
        let s = String::from_utf8_lossy(&self.buf[self.pos..self.pos + len]).into_owned();
        self.pos += len;
        s
    }
    fn skip_value(&mut self, vtype: u32) {
        match vtype {
            0 | 1 | 7 => self.pos += 1,
            2 | 3 => self.pos += 2,
            4 | 5 | 6 => self.pos += 4,
            8 => {
                let len = self.u64() as usize;
                self.pos += len;
            }
            9 => {
                let elem_type = self.u32();
                let count = self.u64();
                for _ in 0..count {
                    self.skip_value(elem_type);
                }
            }
            10 | 11 | 12 => self.pos += 8,
            other => panic!("unsupported GGUF value type: {other}"),
        }
    }
}

impl GgufFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let bytes = fs::read(path.as_ref()).map_err(|e| format!("read error: {e}"))?;
        if bytes.len() < 24 || &bytes[0..4] != b"GGUF" {
            return Err("not a valid GGUF file".into());
        }
        let mut cur = Cursor::new(&bytes);
        cur.pos = 4;
        let _version = cur.u32();
        let tensor_count = cur.u64() as usize;
        let kv_count = cur.u64() as usize;

        let mut meta = GgufMeta {
            n_layers: 8,
            n_loops: 1,
            d_model: 512,
            d_emb_pad: 0,
            d_ff: 1408,
            n_heads: 8,
            n_kv_heads: 8,
            vocab_size: 6000,
            max_seq_len: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
        };
        let mut alignment: usize = 32;
        let mut vocab_tokens: Vec<String> = Vec::new();
        let mut merges: Vec<String> = Vec::new();

        for _ in 0..kv_count {
            let key = cur.str();
            let vtype = cur.u32();
            match (key.as_str(), vtype) {
                ("general.alignment", 4) => alignment = cur.u32() as usize,
                ("llama.block_count", 4) => meta.n_layers = cur.u32() as usize,
                ("combu.n_loops", 4) => meta.n_loops = (cur.u32() as usize).max(1),
                ("combu.d_emb_pad", 4) => meta.d_emb_pad = cur.u32() as usize,
                ("llama.embedding_length", 4) => meta.d_model = cur.u32() as usize,
                ("llama.feed_forward_length", 4) => meta.d_ff = cur.u32() as usize,
                ("llama.attention.head_count", 4) => meta.n_heads = cur.u32() as usize,
                ("llama.attention.head_count_kv", 4) => meta.n_kv_heads = cur.u32() as usize,
                ("llama.context_length", 4) => meta.max_seq_len = cur.u32() as usize,
                ("llama.attention.layer_norm_rms_epsilon", 6) => meta.rms_norm_eps = cur.f32(),
                ("llama.rope.freq_base", 6) => meta.rope_theta = cur.f32(),
                ("tokenizer.ggml.tokens", 9) => {
                    let elem_type = cur.u32();
                    let count = cur.u64() as usize;
                    if elem_type == 8 {
                        vocab_tokens.reserve(count);
                        for _ in 0..count {
                            vocab_tokens.push(cur.str());
                        }
                    } else {
                        for _ in 0..count {
                            cur.skip_value(elem_type);
                        }
                    }
                }
                ("tokenizer.ggml.merges", 9) => {
                    let elem_type = cur.u32();
                    let count = cur.u64() as usize;
                    if elem_type == 8 {
                        merges.reserve(count);
                        for _ in 0..count {
                            merges.push(cur.str());
                        }
                    } else {
                        for _ in 0..count {
                            cur.skip_value(elem_type);
                        }
                    }
                }
                _ => cur.skip_value(vtype),
            }
        }

        let mut tensors = HashMap::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = cur.str();
            let n_dims = cur.u32() as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(cur.u64());
            }
            let ggml_type = cur.u32();
            let offset = cur.u64() as usize;
            if name == "token_embd.weight" && dims.len() == 2 {
                meta.vocab_size = dims[1] as usize;
            }
            tensors.insert(name.clone(), TensorInfo { name, dims, ggml_type, offset });
        }

        let data_offset = (cur.pos + alignment - 1) & !(alignment - 1);
        Ok(Self { bytes, data_offset, tensors, meta, vocab_tokens, merges })
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_bytes(&self, name: &str) -> &[u8] {
        let info = self.tensors.get(name).unwrap_or_else(|| panic!("missing tensor {name}"));
        let start = self.data_offset + info.offset;
        &self.bytes[start..]
    }

    pub fn tensor_f32(&self, name: &str, len: usize) -> Vec<f32> {
        let raw = self.tensor_bytes(name);
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let b: [u8; 4] = raw[i * 4..i * 4 + 4].try_into().unwrap();
            out.push(f32::from_le_bytes(b));
        }
        out
    }
}
