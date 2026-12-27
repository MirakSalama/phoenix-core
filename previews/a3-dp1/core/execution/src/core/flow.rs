use super::*;
use gguf::File;
pub struct Flow {
    pub plan: scheduler::Schedule,
    pub width: usize,
    pub ff: usize,
    pub heads: usize,
    pub kv: usize,
    pub layers: usize,
    pub vocab: usize,
    pub tied: bool,
    pub split: bool,
    pub eps: f32,
    pub base: f64,
    pub starts: Vec<usize>,
    pub limit: usize,
}
impl Flow {
    pub fn inspect(f: &File) -> Result<Self> {
        let m = &f.meta;
        let arch = m
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or("Missing architecture")?;
        let split = match arch {
            "llama" => false,
            "qwen2" => true,
            _ => return Err(format!("Unsupported dense graph {arch}").into()),
        };
        let fields = "block_count context_length embedding_length feed_forward_length attention.head_count attention.head_count_kv attention.key_length attention.value_length rope.freq_base attention.layer_norm_rms_epsilon vocab_size rope.dimension_count";
        for k in m.keys() {
            if let Some(key) = k.strip_prefix(&format!("{arch}.")) {
                ensure(
                    fields.split_whitespace().any(|s| s == key),
                    &format!("Unreviewed graph setting {key}"),
                )?;
            }
        }
        let get = |k: &str| m.get(&format!("{arch}.{k}"));
        let num = |k: &str| get(k).and_then(Value::as_u64).unwrap_or(0) as usize;
        let real = |k: &str| get(k).and_then(Value::as_f64).unwrap_or(0.);
        let (width, ff, heads, kv, layers, vocab) = (
            num("embedding_length"),
            num("feed_forward_length"),
            num("attention.head_count"),
            num("attention.head_count_kv"),
            num("block_count"),
            f.tokens.len(),
        );
        let base = real("rope.freq_base");
        let eps = real("attention.layer_norm_rms_epsilon") as f32;
        let limit = scheduler::DENSE_LIMIT.min(num("context_length"));
        ensure(
            width > 0
                && width <= 1024
                && heads <= 16
                && width == heads * 64
                && kv > 0
                && heads % kv == 0
                && width + 128 * kv <= 3072
                && ff > 0
                && ff <= 5120
                && ff % 16 == 0
                && (8192..=196608).contains(&vocab)
                && vocab % 4 == 0
                && (1..=32).contains(&layers)
                && limit >= 2
                && eps > 0.
                && eps.is_finite()
                && base.is_finite()
                && base > 0.,
            &format!(
                "Outside XDNA dense layout: width {width}, heads {heads} x 64, KV {kv}, FF {ff}, layers {layers}, vocabulary {vocab}, context {limit}"
            ),
        )?;
        for (field, n) in [
            ("attention.key_length", 64),
            ("attention.value_length", 64),
            ("rope.dimension_count", 64),
            ("vocab_size", vocab),
        ] {
            ensure(
                get(field).is_none() || num(field) == n,
                "Invalid attention or vocabulary size",
            )?;
        }
        let tied = !f.has("output.weight");
        let mut count = 0;
        let mut check = |s: &str, dims: &[usize]| {
            count += 1;
            f.check(s, dims)
        };
        check("token_embd.weight", &[width, vocab])?;
        if !tied {
            check("output.weight", &[width, vocab])?;
        }
        check("output_norm.weight", &[width])?;
        for i in 0..layers {
            for name in ["attn_norm", "ffn_norm"] {
                check(&format!("blk.{i}.{name}.weight"), &[width])?;
            }
            for (name, n) in [
                ("attn_q", width),
                ("attn_k", kv * 64),
                ("attn_v", kv * 64),
                ("attn_output", width),
                ("ffn_up", ff),
                ("ffn_gate", ff),
            ] {
                check(&format!("blk.{i}.{name}.weight"), &[width, n])?;
                if split && matches!(name, "attn_q" | "attn_k" | "attn_v") {
                    check(&format!("blk.{i}.{name}.bias"), &[n])?;
                }
            }
            check(&format!("blk.{i}.ffn_down.weight"), &[ff, width])?;
        }
        ensure(count == f.count(), "Unexpected tensor")?;
        let starts = (0..vocab)
            .step_by(scheduler::HEAD)
            .map(|i| i.min(vocab - scheduler::HEAD))
            .collect();
        Ok(Self {
            plan: scheduler::Schedule::build(width, kv, layers, ff, vocab, limit)?,
            width,
            ff,
            heads,
            kv,
            layers,
            vocab,
            tied,
            split,
            eps,
            base,
            starts,
            limit,
        })
    }
    pub fn trig(&self, pos: usize) -> [f32; 64] {
        let mut v = [0.; 64];
        for j in 0..32 {
            let a = pos as f64 * self.base.powf(-(j as f64) / 32.);
            v[j] = a.cos() as f32;
            v[j + 32] = a.sin() as f32;
        }
        v
    }
}
// Interleave split RoPE pairs before transfer. V keeps its original row order.
pub fn projections<T: Copy>(qkv: [Vec<T>; 3], width: usize, split: bool) -> Vec<T> {
    let mut out = vec![];
    for (i, part) in qkv.into_iter().enumerate() {
        if split && i < 2 {
            for head in part.chunks_exact(64 * width) {
                for j in 0..32 {
                    for k in [j, j + 32] {
                        out.extend_from_slice(&head[k * width..][..width]);
                    }
                }
            }
        } else {
            out.extend(part)
        }
    }
    out
}
pub fn pack(dst: &mut [u16], src: &[u16], cols: usize, rows: usize) {
    let stride = cols.max(1024);
    let group = rows / 16;
    for (i, row) in src.chunks_exact(cols).enumerate() {
        let lane = i / group;
        let r = i % group;
        for (j, s) in row.chunks(256).enumerate() {
            let start = ((lane / 2 * group + r) * stride + j * 256) * 2 + lane % 2 * 256;
            dst[start..][..s.len()].copy_from_slice(s);
        }
    }
}
#[test]
fn paired_rows() {
    let mut v = vec![0; 1024 * 1024];
    let mut src = vec![0; 576 * 576];
    src[64 * 576 + 575] = 17;
    pack(&mut v, &src, 576, 1024);
    assert_eq!(v[1280 + 63], 17);
}
