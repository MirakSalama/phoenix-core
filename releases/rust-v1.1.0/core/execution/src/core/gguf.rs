use super::*;
use half::{bf16, f16};
use std::collections::HashMap;
use std::io::Read;
use std::os::windows::fs::OpenOptionsExt;

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (x, y) = self.0.split_at_checked(n).ok_or("Short GGUF")?;
        self.0 = y;
        Ok(x)
    }
    fn int(&mut self) -> Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?) as usize)
    }
    fn size(&mut self, max: usize) -> Result<usize> {
        let n = u64::from_le_bytes(self.take(8)?.try_into()?) as usize;
        ensure(n <= max, "Invalid GGUF size")?;
        Ok(n)
    }
    fn string(&mut self) -> Result<String> {
        let size = self.size(65536)?;
        Ok(std::str::from_utf8(self.take(size)?)?.into())
    }
    fn field(&mut self, t: usize) -> Result<Value> {
        Ok(match t {
            8 => Value::String(self.string()?),
            4 => Value::from(self.int()?),
            6 => Value::from(f32::from_le_bytes(self.take(4)?.try_into()?)),
            7 => {
                let v = self.take(1)?[0];
                ensure(v <= 1, "Invalid GGUF boolean")?;
                Value::Bool(v == 1)
            }
            0..=3 | 5 | 10..=12 => {
                self.take([1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8][t])?;
                Value::Null
            }
            _ => return Err("Bad scalar type".into()),
        })
    }
}
struct Tensor {
    dims: Vec<usize>,
    ty: usize,
    start: usize,
    end: usize,
}
pub struct File {
    data: Vec<u8>,
    tensors: HashMap<String, Tensor>,
    pub meta: HashMap<String, Value>,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
    pub hash: String,
}
fn layout(t: usize) -> Result<(usize, usize)> {
    Ok(match t {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 => (32, 18),
        3 => (32, 20),
        7 => (32, 24),
        13 => (256, 176),
        6 => (32, 22),
        8 => (32, 34),
        10 => (256, 84),
        12 => (256, 144),
        14 => (256, 210),
        _ => return Err(format!("Unsupported GGUF type {t}").into()),
    })
}
impl File {
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
    pub fn read(path: &str, expected: &str) -> Result<Self> {
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1)
            .open(path)?;
        let size = file.metadata()?.len() as usize;
        ensure(
            size > 0 && size <= 2_000_000_000,
            "Outside dense file budget",
        )?;
        ensure(
            target::available() > size.div_ceil(1 << 20) + 512,
            "Insufficient RAM to inspect GGUF",
        )?;
        let mut data = vec![0; size];
        file.read_exact(&mut data)?;
        let hash = sha(&data)?;
        ensure(hash == expected, "Checkpoint digest changed")?;
        let Header {
            mut f,
            count,
            meta,
            tokens,
            merges,
        } = header(&data)?;
        ensure(count <= 512, "Invalid dense tensor count")?;
        if let Some(arch) = meta.get("general.architecture").and_then(Value::as_str) {
            ensure(
                matches!(arch, "llama" | "qwen2" | "lfm2"),
                &format!("No NPU graph for architecture {arch}"),
            )?;
        }
        let mut tensors = HashMap::new();
        for _ in 0..count {
            let key = f.string()?;
            let d = f.int()?;
            ensure((1..=2).contains(&d), "Unsupported rank")?;
            let dims = (0..d).map(|_| f.size(196608)).collect::<Result<Vec<_>>>()?;
            let ty = f.int()?;
            let (block, bytes) = layout(ty).map_err(|e| format!("{key}: {e}"))?;
            let start = f.size(size)?;
            ensure(
                ((d == 1) == (ty == 0)
                    || (ty == 0 && key.ends_with(".shortconv.conv.weight") && dims == [3, 1024]))
                    && dims[0] % block == 0
                    && start % 32 == 0
                    && !dims.contains(&0),
                "Bad tensor block",
            )?;
            let end = start + dims.iter().product::<usize>() / block * bytes;
            ensure(
                tensors
                    .insert(
                        key,
                        Tensor {
                            dims,
                            ty,
                            start,
                            end,
                        },
                    )
                    .is_none(),
                "Duplicate tensor",
            )?;
        }
        ensure(
            meta.get("general.alignment").is_none_or(|v| v == 32),
            "Unsupported GGUF alignment",
        )?;
        let base = (size - f.0.len()).next_multiple_of(32);
        let mut ranges = vec![];
        for t in tensors.values_mut() {
            t.start += base;
            t.end += base;
            ensure(t.end <= size, "Short tensor")?;
            ranges.push((t.start, t.end));
        }
        ranges.sort_unstable();
        ensure(
            ranges.windows(2).all(|r| r[0].1 <= r[1].0),
            "Overlapping weights",
        )?;
        Ok(Self {
            data,
            meta,
            tokens,
            merges,
            tensors,
            hash,
        })
    }
    pub fn check(&self, name: &str, dims: &[usize]) -> Result<()> {
        if !self.tensors.get(name).is_some_and(|t| t.dims == dims) {
            return Err(format!("Wrong or missing {name}").into());
        }
        Ok(())
    }
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }
    pub fn count(&self) -> usize {
        self.tensors.len()
    }
    pub fn vector(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensors.get(name).ok_or("Missing vector")?;
        ensure(t.ty == 0, "Expected F32 vector")?;
        let v: Vec<_> = self.data[t.start..t.end]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ensure(v.iter().all(|x| x.is_finite()), "Nonfinite vector")?;
        Ok(v)
    }
    pub fn matrix(&self, name: &str) -> Result<Vec<u16>> {
        let t = self.tensors.get(name).ok_or("Missing matrix")?;
        let (n, b) = layout(t.ty)?;
        let mut out = Vec::with_capacity(t.dims.iter().product());
        for x in self.data[t.start..t.end].chunks_exact(b) {
            let scale = |i| f16::from_le_bytes([x[i], x[i + 1]]).to_f32();
            let mut put = |v: f32| out.push(bf16::from_f32(v).to_bits());
            match t.ty {
                0 => put(f32::from_le_bytes(x.try_into()?)),
                1 => put(scale(0)),
                30 => put(bf16::from_le_bytes(x.try_into()?).to_f32()),
                3 | 7 => {
                    let high = if t.ty == 7 {
                        u32::from_le_bytes(x[4..8].try_into()?)
                    } else {
                        0
                    };
                    for j in 0..32 {
                        let q = (x[b - 16 + j % 16] >> (4 * (j / 16))) & 15;
                        put(scale(0) * ((q | (((high >> j) & 1) as u8) << 4) as f32) + scale(2));
                    }
                }
                10 => {
                    let d = scale(80);
                    let min = scale(82);
                    for j in 0..256 {
                        let sc = x[j / 16];
                        let q = (x[16 + j / 128 * 32 + j % 32] >> ((j / 32 % 4) * 2)) & 3;
                        put(d * ((sc & 15) as f32) * q as f32 - min * (sc >> 4) as f32);
                    }
                }
                8 => {
                    for &v in &x[2..] {
                        put(scale(0) * (v as i8 as f32))
                    }
                }
                2 => {
                    for i in 0..32 {
                        let code = (x[2 + i % 16] >> (4 * (i / 16))) & 15;
                        put(scale(0) * (code as f32 - 8.));
                    }
                }
                6 => {
                    let high = u32::from_le_bytes(x[2..6].try_into()?);
                    for i in 0..32 {
                        let q =
                            ((x[6 + i % 16] >> (i / 16 * 4)) & 15) | (((high >> i) & 1) as u8) << 4;
                        put(scale(0) * (q as f32 - 16.));
                    }
                }
                12 | 13 => {
                    for group in 0..8 {
                        let s = &x[4..16];
                        let (a, b) = if group < 4 {
                            (s[group] & 63, s[group + 4] & 63)
                        } else {
                            (
                                (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4),
                                (s[group + 4] >> 4) | ((s[group] >> 6) << 4),
                            )
                        };
                        for j in 0..32 {
                            let lo =
                                (x[x.len() - 128 + 32 * (group / 2) + j] >> (4 * (group % 2))) & 15;
                            let q = if t.ty == 13 {
                                lo | (((x[16 + j] >> group) & 1) << 4)
                            } else {
                                lo
                            };
                            put(scale(0) * a as f32 * q as f32 - scale(2) * b as f32);
                        }
                    }
                }
                14 => {
                    for i in 0..n {
                        let sub = i / 128;
                        let lane = i % 128 / 32;
                        let lo = (x[sub * 64 + lane % 2 * 32 + i % 32] >> (lane / 2 * 4)) & 15;
                        let hi = (x[128 + sub * 32 + i % 32] >> (lane * 2)) & 3;
                        put(scale(208)
                            * (x[192 + i / 16] as i8 as f32)
                            * ((lo | hi << 4) as f32 - 32.))
                    }
                }
                _ => return Err("Invalid matrix".into()),
            }
        }
        ensure(
            out.iter().all(|v| v & 0x7f80 != 0x7f80),
            "Nonfinite weights",
        )?;
        Ok(out)
    }
}
pub(super) struct Header<'a> {
    f: Reader<'a>,
    count: usize,
    meta: HashMap<String, Value>,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
}
pub(super) fn header(data: &[u8]) -> Result<Header<'_>> {
    let mut f = Reader(data);
    ensure(f.take(4)? == b"GGUF" && f.int()? == 3, "Expected GGUF v3")?;
    let count = f.size(4096)?;
    let fields = f.size(512)?;
    let mut meta = HashMap::new();
    let mut tokens = vec![];
    let mut merges = vec![];
    for _ in 0..fields {
        let k = f.string()?;
        let t = f.int()?;
        let before = f.0;
        let mut v = if t == 9 {
            let kind = f.int()?;
            let n = f.size(2_000_000)?;
            let dest = match k.as_str() {
                "tokenizer.ggml.tokens" => Some(&mut tokens),
                "tokenizer.ggml.merges" => Some(&mut merges),
                _ => None,
            };
            if let Some(d) = dest {
                ensure(
                    kind == 8 && n <= 524288 && n <= f.0.len() / 8,
                    "Invalid vocabulary or merges",
                )?;
                for _ in 0..n {
                    d.push(f.string()?);
                }
            } else {
                for _ in 0..n {
                    f.field(kind)?;
                }
            }
            Value::from(n)
        } else {
            f.field(t)?
        };
        if k.starts_with("tokenizer.")
            && t == 9
            && !matches!(
                k.as_str(),
                "tokenizer.ggml.tokens" | "tokenizer.ggml.merges"
            )
        {
            v = json!(sha(&before[..before.len() - f.0.len()])?);
        }
        ensure(meta.insert(k, v).is_none(), "Duplicate GGUF metadata")?;
    }
    Ok(Header {
        f,
        count,
        meta,
        tokens,
        merges,
    })
}
#[test]
fn q4_zero_order() {
    let mut data = vec![0, 60]; // FP16 scale = 1.
    data.extend([0xf0; 16]);
    let f = File {
        data,
        tensors: HashMap::from([(
            "w".into(),
            Tensor {
                dims: vec![32, 1],
                ty: 2,
                start: 0,
                end: 18,
            },
        )]),
        meta: HashMap::new(),
        tokens: vec![],
        merges: vec![],
        hash: String::new(),
    };
    let out = f.matrix("w").unwrap();
    assert_eq!(out[..16], [bf16::from_f32(-8.).to_bits(); 16]);
    assert_eq!(out[16..], [bf16::from_f32(7.).to_bits(); 16]);
}
#[test]
fn mixed_weight_blocks() {
    let unpack = |ty, data: Vec<u8>| {
        let f = File {
            tensors: HashMap::from([(
                "w".into(),
                Tensor {
                    ty,
                    dims: vec![layout(ty).unwrap().0, 1],
                    start: 0,
                    end: data.len(),
                },
            )]),
            data,
            meta: HashMap::new(),
            tokens: vec![],
            merges: vec![],
            hash: String::new(),
        };
        f.matrix("w").map(|v| {
            v.into_iter()
                .map(|x| bf16::from_bits(x).to_f32())
                .collect::<Vec<_>>()
        })
    };
    assert_eq!(unpack(1, vec![0, 60]).unwrap(), [1.]);
    assert_eq!(unpack(30, vec![128, 63]).unwrap(), [1.]);
    assert!(unpack(1, vec![0, 124]).is_err());
    let mut x = vec![0, 60, 0, 188];
    x.extend([0x21; 16]);
    assert_eq!(unpack(3, x).unwrap()[16], 1.);
    let mut x = vec![0, 60, 0, 188, 1, 0, 0, 128];
    x.extend([0x21; 16]);
    let q = unpack(7, x).unwrap();
    assert_eq!([q[0], q[1], q[31]], [16., 0., 17.]);
    let mut k = vec![0, 60, 0, 60];
    k.extend([1, 1, 1, 1, 1, 1, 1, 1, 17, 17, 17, 17]);
    k.extend([0u8; 32]);
    k[16] = 1;
    k[47] = 128;
    k.extend([0x32; 128]);
    let q = unpack(13, k).unwrap();
    assert_eq!([q[0], q[1], q[32], q[255]], [17., 1., 2., 18.]);
}
