use super::*;
use flow::{Flow, pack, projections};
use phoenix_xrt::{Plan, Span};
use scheduler::{FF, HEAD};
use std::collections::HashMap;
use std::ffi::CString;
const HEADER: usize = 6272 * 4;
const TIMEOUT: u32 = 15000;
#[path = "pipeline.rs"]
mod pipeline;
#[cfg(feature = "dense-prefill")]
#[path = "prefill.rs"]
mod prefill;
fn programs() -> Result<(CString, HashMap<String, Vec<u8>>)> {
    let meta: Value =
        serde_json::from_str(scheduler::MANIFEST)?;
    let root = phoenix_xrt::runtime::paths().core.join(scheduler::PROGRAM);
    let image = root.join("layer.xclbin");
    ensure(
        sha(&std::fs::read(&image)?)? == meta["binary"],
        "XCLBIN changed",
    )?;
    let mut map = HashMap::new();
    for (key, hash) in meta["streams"].as_object().ok_or("Bad program manifest")? {
        let bytes = std::fs::read(root.join(format!("{key}.bin")))?;
        ensure(sha(&bytes)? == *hash, "Instruction digest changed")?;
        map.insert(key.clone(), bytes);
    }
    Ok((CString::new(image.to_str().ok_or("Invalid path")?)?, map))
}
fn header(p: &mut Plan, parts: &[&[f32]], cmd: [f32; 8]) -> Result<()> {
    let a: &mut [f32] = bytemuck::cast_slice_mut(p.buffer(1)?);
    a.fill(0.);
    let mut off = 0;
    for part in parts {
        ensure(off + part.len() <= 6144, "Header overflow")?;
        a[off..][..part.len()].copy_from_slice(part);
        off += part.len();
    }
    a[6144..6152].copy_from_slice(&cmd);
    Ok(())
}
fn read(p: &mut Plan, r: usize, top: bool) -> Result<Vec<f32>> {
    let a: &[f32] = bytemuck::cast_slice(p.buffer(2)?);
    let mut out = Vec::with_capacity(if top { 32 } else { r });
    for pair in a[..r].chunks_exact(r / 8) {
        for lane in [0, 16] {
            if top {
                out.extend_from_slice(&pair[pair.len() - 32 + lane..][..2]);
            } else {
                for block in pair.chunks_exact(32) {
                    out.extend_from_slice(&block[lane..lane + 16]);
                }
            }
        }
    }
    if let Some(i) = out.iter().position(|x| !x.is_finite()) {
        return Err(format!("Nonfinite NPU result at lane {i} of {r}").into());
    }
    Ok(out)
}
struct Matrix {
    plan: Plan,
    rows: usize,
    cols: usize,
}
impl Matrix {
    fn command(&self, start: Option<usize>) -> [f32; 8] {
        let r = self.rows.max(1024);
        let c = self.cols.max(1024);
        [
            0.,
            (r / 256) as f32,
            (c / 16) as f32,
            c as f32,
            0.,
            0.,
            start.unwrap_or(0) as f32,
            start.is_some() as u8 as f32,
        ]
    }
    fn prepare(&mut self, x: &[f32], start: Option<usize>) -> Result<()> {
        ensure(x.len() == self.cols, "Projection width")?;
        let cmd = self.command(start);
        header(&mut self.plan, &[x], cmd)
    }
    fn collect(&mut self, top: bool) -> Result<Vec<f32>> {
        let mut y = read(&mut self.plan, self.rows.max(1024), top)?;
        y.truncate(self.rows);
        Ok(y)
    }
    fn project(&mut self, x: &[f32], start: Option<usize>) -> Result<Vec<f32>> {
        self.prepare(x, start)?;
        self.plan.execute(
            &[Span::full(1, HEADER)],
            &[Span::full(2, self.rows.max(1024) * 4)],
            TIMEOUT,
        )?;
        self.collect(start.is_some())
    }
}
struct Device {
    streams: HashMap<String, Vec<u8>>,
    vecs: HashMap<usize, Plan>,
    attn: HashMap<usize, Plan>,

}
impl Device {
    fn open() -> Result<Self> {
        let (path, streams) = programs()?;
        let root = unsafe { Plan::open(&path, &streams["v256"], &[1024, HEADER, 1024])? };
        let mut vecs = HashMap::new();
        let mut attn = HashMap::new();
        for r in [1024, 2048, 2560] {
            vecs.insert(r, unsafe {
                root.variant(&streams[&format!("v{r}")], &[1024, HEADER, r * 4])?
            });
        }
        for t in scheduler::TIERS {
            attn.insert(t, unsafe {
                root.variant(&streams[&format!("a{t}")], &[1024, HEADER, 4096])?
            });
        }
        vecs.insert(256, root);
        Ok(Self {
            streams,
            vecs,
            attn,

        })
    }
    fn matrix(&self, src: &[u16], cols: usize) -> Result<Matrix> {
        let rows = src.len() / cols;
        let r = rows.max(1024);
        let c = cols.max(1024);
        let bytes = r * c * 2;
        let code = self
            .streams
            .get(&format!("m{r}_{c}"))
            .ok_or("Unreviewed matrix size")?;
        ensure(
            src.len() == rows * cols && r % 256 == 0 && c % 256 == 0,
            "Unsafe projection layout",
        )?;
        let mut plan = unsafe { self.vecs[&256].variant(code, &[bytes, HEADER, r * 4])? };
        pack(bytemuck::cast_slice_mut(plan.buffer(0)?), src, cols, r);
        plan.transfer(Span::full(0, bytes), false)?;
        Ok(Matrix { plan, rows, cols })
    }
    fn vec(
        &mut self,
        op: usize,
        n: usize,
        parts: &[&[f32]],
        k: usize,
        param: f32,
        offset: f32,
    ) -> Result<Vec<f32>> {
        let r = match op {
            7 => 256,
            2 if n > 1024 => 2048,
            6 => 2560,
            _ => 1024,
        };
        let p = self.vecs.get_mut(&r).unwrap();
        header(
            p,
            parts,
            [
                op as f32,
                (r / 256) as f32,
                0.,
                n as f32,
                k as f32,
                param,
                offset,
                0.,
            ],
        )?;
        p.execute(&[Span::full(1, HEADER)], &[Span::full(2, r * 4)], TIMEOUT)?;
        let mut y = read(p, r, false).map_err(|e| format!("Vector op {op}: {e}"))?;
        y.truncate(n);
        Ok(y)
    }
    fn norm(&mut self, h: &[f32], gamma: &[f32], eps: f32) -> Result<Vec<f32>> {
        self.vec(1, h.len(), &[h, gamma], 0, eps, 1. / h.len() as f32)
    }
    fn add(&mut self, h: &[f32], x: &[f32]) -> Result<Vec<f32>> {
        self.vec(2, h.len(), &[h, x], 0, 0., 0.)
    }
    fn attention(
        &mut self,
        g: &Flow,
        cache: &mut Plan,
        pos: usize,
        v: &[f32],
        trig: &[f32],
    ) -> Result<Vec<f32>> {
        let q = self.rotate_store(g, cache, pos, v, trig)?;
        self.attend(cache, g.plan.cache, &q, pos + 1, g.heads)
    }
    fn rotate_store(&mut self, g: &Flow, cache: &mut Plan, pos: usize, v: &[f32], trig: &[f32]) -> Result<Vec<f32>> {
        let q = self.vec(3, g.width, &[&v[..g.width], trig], 0, 0., 0.)?;
        let p = self.vecs.get_mut(&2048).unwrap();
        header(
            p,
            &[&v[g.width..], trig],
            [
                4.,
                8.,
                0.,
                g.heads as f32,
                (g.heads / g.kv) as f32,
                0.,
                0.,
                0.,
            ],
        )?;
        // Each position is an aligned 8 KiB row. The host never reads or computes KV.
        unsafe {
            p.execute_view(
                2,
                cache,
                Span {
                    index: 0,
                    offset: pos * 8192,
                    bytes: 8192,
                },
                &[Span::full(1, HEADER)],
                &[],
                TIMEOUT,
            )?;
        }
        Ok(q)
    }
    fn attend(
        &mut self,
        cache: &mut Plan,
        allocated: usize,
        q: &[f32],
        count: usize,
        heads: usize,
    ) -> Result<Vec<f32>> {
        let t = scheduler::tier(count)?;
        // The long-context profile keeps one immutable XRT binding. DMA reads
        // the allocated window, while the kernel masks rows at and after count.
        #[cfg(feature = "dense-2048")]
        let t = {
            ensure(t <= allocated && cache.buffer(0)?.len() == allocated * 8192,
                "Attention exceeds owned KV allocation")?;
            allocated
        };
        ensure(t <= allocated, "Attention exceeds allocated KV rows")?;
        let (a, view) = if t == allocated {
            (cache, None)
        } else {
            (
                self.attn.get_mut(&t).ok_or("Missing attention kernel")?,
                Some(cache),
            )
        };
        header(
            a,
            &[q],
            [
                5.,
                4.,
                (2 * t) as f32,
                count as f32,
                t as f32,
                0.,
                heads as f32,
                0.,
            ],
        )?;
        if let Some(cache) = view {
            unsafe {
                a.execute_view(
                    0,
                    cache,
                    Span::full(0, t * 8192),
                    &[Span::full(1, HEADER)],
                    &[Span::full(2, 4096)],
                    TIMEOUT,
                )?;
            }
        } else {
            a.execute(&[Span::full(1, HEADER)], &[Span::full(2, 4096)], TIMEOUT)?;
        }
        let mut y = match read(a, 1024, false) {
            Ok(y) => y,
            Err(e) if t == allocated => {
                a.transfer(Span::full(0, count * 8192), true)?;
                let kv: &[f32] = bytemuck::cast_slice(&a.buffer(0)?[..count * 8192]);
                let bad = kv.iter().position(|x| !x.is_finite() || x.abs() > 1e6);
                let max = kv.iter().copied().map(f32::abs).fold(0., f32::max);
                return Err(format!(
                    "Attention tier {t}: {e}, invalid KV offset {bad:?}, magnitude {max}"
                )
                .into());
            }
            Err(e) => return Err(e),
        };
        y.truncate(heads * 64);
        Ok(y)
    }
}
struct Layer {
    pre: Vec<f32>,
    post: Vec<f32>,
    qkv: Vec<Matrix>,
    bias: Option<Vec<f32>>,
    out: Matrix,
    ff: Vec<(Matrix, Matrix)>,
    cache: Plan,
}
pub struct Session {
    d: Device,
    g: Flow,
    table: Vec<u16>,
    layers: Vec<Layer>,
    gamma: Vec<f32>,
    output: Vec<Matrix>,
    history: Vec<usize>,
}
impl Session {
    pub fn reset(&mut self) {
        self.history.clear();
    }
    pub fn open(f: gguf::File, g: Flow) -> Result<Self> {
        let d = Device::open()?;
        let w = g.width;
        let table = f.matrix("token_embd.weight")?;
        let mut output = vec![];
        {
            let other = if g.tied {
                None
            } else {
                Some(f.matrix("output.weight")?)
            };
            let head = other.as_ref().unwrap_or(&table);
            for &j in &g.starts {
                output.push(d.matrix(&head[j * w..][..HEAD * w], w)?);
            }
        }
        let gamma = f.vector("output_norm.weight")?;
        let mut layers = vec![];
        for i in 0..g.layers {
            let mat = |k: &str| f.matrix(&format!("blk.{i}.{k}.weight"));
            let vec = |k: &str| f.vector(&format!("blk.{i}.{k}"));
            let mut data =
                projections([mat("attn_q")?, mat("attn_k")?, mat("attn_v")?], w, g.split);
            data.resize(g.plan.qkv.iter().sum::<usize>() * w, 0);
            let mut qkv = vec![];
            let mut from = 0;
            for &rows in &g.plan.qkv {
                qkv.push(d.matrix(&data[from..from + rows * w], w)?);
                from += rows * w;
            }
            let bias = if g.split {
                Some(projections(
                    [
                        vec("attn_q.bias")?,
                        vec("attn_k.bias")?,
                        vec("attn_v.bias")?,
                    ],
                    1,
                    true,
                ))
            } else {
                None
            };
            let out = d.matrix(&mat("attn_output")?, w)?;
            let gate = mat("ffn_gate")?;
            let up = mat("ffn_up")?;
            let down = mat("ffn_down")?;
            let mut ff = vec![];
            for j in (0..g.plan.ff_parts).map(|i| i * FF) {
                let count = 2560.min(g.ff - j);
                let mut pair = vec![0; 5120 * w];
                let mut part = vec![0; 2560 * w];
                pair[..count * w].copy_from_slice(&gate[j * w..][..count * w]);
                pair[2560 * w..][..count * w].copy_from_slice(&up[j * w..][..count * w]);
                for r in 0..w {
                    part[r * 2560..][..count].copy_from_slice(&down[r * g.ff + j..][..count]);
                }
                ff.push((d.matrix(&pair, w)?, d.matrix(&part, 2560)?));
            }
            let mut cache = unsafe {
                d.vecs[&256].variant(
                    &d.streams[&format!("a{}", g.plan.cache)],
                    &[8192 * g.plan.cache, HEADER, 4096],
                )?
            };
            cache.buffer(0)?.fill(0);
            cache.transfer(Span::full(0, 8192 * g.plan.cache), false)?;
            layers.push(Layer {
                pre: vec("attn_norm.weight")?,
                post: vec("ffn_norm.weight")?,
                qkv,
                bias,
                out,
                ff,
                cache,
            });
        }
        Ok(Self {
            d,
            g,
            table,
            layers,
            gamma,
            output,
            history: vec![],
        })
    }
    fn embedding(&mut self, id: usize) -> Result<Vec<f32>> {
        let w = self.g.width;
        ensure(id < self.g.vocab, "Invalid token")?;
        let page: Vec<_> = self.table[id / 4 * 4 * w..][..4 * w]
            .iter()
            .map(|&x| f32::from_bits((x as u32) << 16))
            .collect();
        self.d.vec(8, w, &[&page], id % 4, 0., 0.)
    }
    fn step(
        &mut self,
        id: usize,
        score: bool,
        verify: bool,
        mut trace: Option<&mut Value>,
    ) -> Result<Option<(usize, String)>> {
        phoenix_xrt::runtime::checkpoint()?;
        let pos = self.history.len();
        ensure(pos < self.g.limit, "Invalid position")?;
        let mut h = self.embedding(id)?;
        let g = &self.g;
        let d = &mut self.d;
        let w = g.width;
        let trig = g.trig(pos);
        for (layer, l) in self.layers.iter_mut().enumerate() {
            let apply = || -> Result<(Vec<f32>, Vec<f32>)> {
                let norm = d.norm(&h, &l.pre, g.eps)?;
                let mut v = Vec::with_capacity(g.plan.qkv.iter().sum());
                for m in &mut l.qkv {
                    v.extend(m.project(&norm, None)?);
                }
                v.truncate(w + 128 * g.kv);
                if let Some(b) = &l.bias {
                    for (part, bias) in v.chunks_mut(2048).zip(b.chunks(2048)) {
                        part.copy_from_slice(&d.add(part, bias)?);
                    }
                }
                let a = d.attention(g, &mut l.cache, pos, &v, &trig).map_err(|e| format!("Attention: {e}"))?;
                h = d.add(&h, &l.out.project(&a, None)?)?;
                let x = d.norm(&h, &l.post, g.eps)?;
                if g.plan.paired_dense() {
                    let total = pipeline::ff(d, &mut l.ff, &x)?;
                    h = d.add(&h, &total)?;
                    return Ok((h, a));
                }
                let mut total: Option<Vec<f32>> = None;
                for (pair, down) in &mut l.ff {
                    let y = pair.project(&x, None)?;
                    let part = down.project(&d.vec(6, 2560, &[&y], 0, 0., 0.)?, None)?;
                    total = Some(if let Some(prev) = total {
                        d.add(&prev, &part)?
                    } else {
                        part
                    });
                }
                h = d.add(&h, &total.ok_or("Empty FFN")?)?;
                Ok((h, a))
            };
            let (residual, a) = apply().map_err(|e| format!("Token {pos}, layer {layer}: {e}"))?;
            h = residual;
            if let Some(log) = trace.as_deref_mut() {
                let len = (pos + 1) * 8192;
                l.cache.transfer(Span::full(0, len), true)?;
                let layers = log["layers"].as_array_mut().ok_or("Missing trace")?;
                layers.push(json!({"layer":layers.len(),"attention":sha(bytemuck::cast_slice(&a))?,"cache":sha(&l.cache.buffer(0)?[..len])?,"residual":sha(bytemuck::cast_slice(&h))?}));
            }
        }
        self.history.push(id);
        if !score {
            return Ok(None);
        }
        let x = d.norm(&h, &self.gamma, g.eps)?;
        let mut tops = vec![];
        let mut blocks = vec![];
        if verify {
            for (&start, m) in g.starts.iter().zip(&mut self.output) {
                blocks.push((start, m.project(&x, None)?));
            }
        }
        if g.plan.paired_dense() {
            tops = pipeline::head(&mut self.output, &g.starts, &x)?;
        } else {
            for (&start, m) in g.starts.iter().zip(&mut self.output) {
                tops.extend(m.project(&x, Some(start))?);
            }
        }
        if let Some(log) = trace {
            let mut logits = vec![0f32; g.vocab];
            let mut end = 0;
            for (i, (&start, m)) in g.starts.iter().zip(&mut self.output).enumerate() {
                let window = m.project(&x, None)?;
                ensure(
                    logits[start..end] == window[..end - start],
                    "Vocabulary overlap mismatch",
                )?;
                end = start + window.len();
                logits[start..end].copy_from_slice(&window);
                for lane in 0..16 {
                    let pair = &tops[(i * 16 + lane) * 2..];
                    let id = pair[1] as usize;
                    ensure(
                        id >= start && (id - start) / 512 == lane && logits[id] == pair[0],
                        "Bad fused projection",
                    )?;
                }
            }
            log["logits_sha256"] = json!(sha(bytemuck::cast_slice(&logits))?);
        }
        let scores: Vec<_> = tops.iter().step_by(2).copied().collect();
        let ids: Vec<_> = tops.iter().skip(1).step_by(2).copied().collect();
        let selected = d.vec(7, ids.len(), &[&scores, &ids], 0, 0., 0.)?[0];
        if verify {
            // Independent unfused NPU selection over the complete vocabulary.
            let (mut indices, mut values) = (vec![], vec![]);
            for (start, block) in blocks {
                for (chunk, window) in block.chunks_exact(2048).enumerate() {
                    let first = start + chunk * 2048;
                    let labels: Vec<_> = (first..first + 2048).map(|i| i as f32).collect();
                    let winner = d.vec(7, 2048, &[window, &labels], 0, 0., 0.)?;
                    indices.push(winner[0]);
                    values.push(winner[1]);
                }
            }
            ensure(
                d.vec(7, indices.len(), &[&values, &indices], 0, 0., 0.)?[0] == selected,
                "NPU selections disagree",
            )?;
        }
        ensure(
            ids.contains(&selected)
                && selected >= 0.
                && selected.fract() == 0.
                && (selected as usize) < g.vocab,
            "Bad selection",
        )?;
        Ok(Some((selected as usize, sha(bytemuck::cast_slice(&tops))?)))
    }
    pub(super) fn shared(&self,prompt:&[usize])->usize{
        self.history.iter().zip(prompt.iter().take(prompt.len().saturating_sub(1)))
            .take_while(|(a,b)|a==b).count()
    }
    pub fn generate(
        &mut self,
        codec: &chat::Codec,
        prompt: &[usize],
        limit: usize,
        slot: Option<&str>,
        verify: bool,
    ) -> Result<Value> {
        self.generate_to(codec, prompt, limit, slot, verify, None)
    }
    pub fn generate_to(
        &mut self,
        codec: &chat::Codec,
        prompt: &[usize],
        limit: usize,
        slot: Option<&str>,
        verify: bool,
        mut sink: Option<&mut chat::Delivery>,
    ) -> Result<Value> {
        ensure(
            !prompt.is_empty()
                && limit > 0
                && limit <= self.g.limit
                && prompt.len() + limit <= self.g.limit,
            "Context exceeded",
        )?;
        let start = Instant::now();
        let shared = self.shared(prompt);
        self.history.truncate(shared);
        let pending = &prompt[shared..prompt.len() - 1];
        #[cfg(feature = "dense-prefill")]
        let pending = if self.g.plan.paired_dense() && self.g.plan.cache == 2048 {
            let mut pairs = pending.chunks_exact(2);
            for pair in &mut pairs {
                self.prefill_two([pair[0], pair[1]], None)?;
            }
            pairs.remainder()
        } else { pending };
        for &id in pending {
            phoenix_xrt::runtime::checkpoint()?;
            self.step(id, false, false, None)?;
        }
        let prefill_s=start.elapsed().as_secs_f64();
        let mut id = *prompt.last().unwrap();
        let mut ids = vec![];
        let mut hashes = vec![];
        let mut first = 0.;
        let mut stop = false;
        let mut boundary = false;
        let mut trace = if verify {
            json!({"layers":[]})
        } else {
            Value::Null
        };
        for i in 0..limit {
            let (next, hash) = self
                .step(id, true, verify, (verify && i == 0).then_some(&mut trace))?
                .ok_or("No NPU result")?;
            id = next;
            if i == 0 {
                first = start.elapsed().as_secs_f64();
            }
            ids.push(id);
            hashes.push(hash);
            stop = codec.stop.contains(&id);
            if stop {
                break;
            }
            if let Some(out) = sink.as_deref_mut() {
                phoenix_xrt::runtime::checkpoint()?;
                codec.deliver(id, out)?;
            }
            if let Some(field) = slot {
                let text = codec.decode(&ids)?;
                if chat::boundary(field, &text) {
                    boundary = true;
                    break;
                }
            }
        }
        let s = start.elapsed().as_secs_f64();
        if slot.is_some() {
            self.history.truncate(prompt.len());
        }
        Ok(
            json!({"trace":trace,"prefill_s":prefill_s,"prompt_ids":prompt,"reused":shared,"ids":ids,"answer":codec.decode(&ids)?,"eos":stop,"word_stop":boundary,"top_score_hashes":hashes,"ttft_s":first,"total_s":s,"decode_tps":if ids.len()>1{Some((ids.len()-1)as f64/(s-first))}else{None}}),
        )
    }
}
#[cfg(all(test, feature = "dense-2048"))]
#[test]
#[ignore = "requires an idle Phoenix NPU"]
fn attention_long() -> Result<()> {
    let _power = phoenix_xrt::power::Power::enter()?;
    let mut d = Device::open()?;
    let mut cache = unsafe {
        d.vecs[&256].variant(&d.streams["a2048"], &[8192 * 2048, HEADER, 4096])?
    };
    for run in 0..2 {
        let q = if run == 0 { 1.0 } else { -1.0 };
        let query = vec![q; 1024];
        let rows: &mut [f32] = bytemuck::cast_slice_mut(cache.buffer(0)?);
        for (i, row) in rows.chunks_exact_mut(2048).enumerate() {
            for (h, kv) in row.chunks_exact_mut(128).enumerate() {
                kv[..64].fill(0.);
                kv[0] = if i == 1024 + run * 852 { 80. * q } else { (i % 5) as f32 };
                for j in 0..64 {
                    kv[64 + j] = ((i * 13 + h * 11 + j + run * 3) % 61) as f32 / 64.;
                }
            }
        }
        cache.transfer(Span::full(0, 8192 * 2048), false)?;
        for n in [1, 64, 65, 256, 257, 1024, 1025, 1877, 2048, 1025, 257, 65, 1] {
            let v = d.attend(&mut cache, 2048, &query, n, 16)?;
            // Independent closed-form weights for the single nonzero key component.
            let weights: Vec<f64> = (0..n).map(|i| {
                if i == 1024 + run * 852 { 10f64.exp() }
                else { (q as f64 * (i % 5) as f64 / 8.).exp() }
            }).collect();
            let sum = weights.iter().sum::<f64>();
            let mut max = 0f64;
            for (lane, &value) in v.iter().enumerate() {
                let base = (lane / 64) * 11 + lane % 64 + run * 3;
                let expect = weights.iter().enumerate()
                    .map(|(i, w)| w * ((i * 13 + base) % 61) as f64 / 64.)
                    .sum::<f64>() / sum;
                max = max.max((value as f64 - expect).abs());
            }
            eprintln!("run={run} rows={n} max_abs={max}");
            ensure(max < 0.0005, "Long attention differs from reference")?;
        }
    }
    ensure(d.attend(&mut cache, 2048, &[1.; 1024], 2049, 16).is_err(), "Overflow accepted")?;
    Ok(())
}
#[test]
#[ignore = "requires an idle Phoenix NPU"]
fn attention_rows() -> Result<()> {
    let _power = phoenix_xrt::power::Power::enter()?;
    let mut d = Device::open()?;
    let mut cache =
        unsafe { d.vecs[&256].variant(&d.streams["a1024"], &[8192 * 1024, HEADER, 4096])? };
    let buf: &mut [f32] = bytemuck::cast_slice_mut(cache.buffer(0)?);
    for (i, row) in buf.chunks_exact_mut(2048).enumerate() {
        for (h, p) in row.chunks_exact_mut(128).enumerate() {
            p[..64].fill(0.);
            p[64..].fill((i + h) as f32);
        }
    }
    cache.transfer(Span::full(0, 8192 * 1024), false)?;
    for count in [
        1, 64, 65, 256, 257, 512, 513, 619, 768, 834, 865, 1023, 1024,
    ] {
        let v = d.attend(&mut cache, 1024, &[1.; 1024], count, 16)?;
        let err = v
            .iter()
            .enumerate()
            .map(|(i, x)| (x - ((count - 1) as f32 * 0.5 + (i / 64) as f32)).abs())
            .fold(0f32, f32::max);
        eprintln!("count {count} first {} max error {err}", v[0]);
        ensure(err < 0.005, "NPU attention lost rows")?;
    }
    Ok(())
}

