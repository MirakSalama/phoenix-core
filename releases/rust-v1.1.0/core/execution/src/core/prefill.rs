//! Pair two unscored prompt positions. One weight sweep and one causal KV sweep.
//! The scored position, output head and decode retain their serial schedule.
use super::*;
type Pair = [Vec<f32>; 2];
#[cfg(test)]
#[path = "prefill_tests.rs"]
mod tests;

impl Device {
    fn project_two(&mut self, m: &mut Matrix, x: &Pair) -> Result<Pair> {
        let r = m.rows.max(1024);
        let c = m.cols.max(1024);
        ensure(
            x.iter().all(|v| v.len() == m.cols)
                && matches!(c, 1024 | 2560)
                && r <= 5120
                && r % 256 == 0,
            "Unsafe paired projection",
        )?;
        let code = self
            .streams
            .get(&format!("b{r}_{c}"))
            .ok_or("Missing paired projection")?;
        let cols = m.cols;
        paired_read(None, code, &mut m.plan, r * c * 2, r, m.rows, |buf| {
            buf.fill(0.);
            for i in 0..2 {
                let start = 1024 + i * c;
                buf[start..start + cols].copy_from_slice(&x[i]);
            }
            buf[6144..6148].copy_from_slice(&[9., (r / 128) as f32, (c / 16) as f32, c as f32]);
        })
    }

    // One fixed stream on an existing immutable matrix. Decoder and scalar paths stay serial.
    fn activate_two(&mut self, m: &mut Matrix, x: &Pair) -> Result<Pair> {
        if m.rows != 5120 || m.cols != 896 || !self.streams.contains_key("f5120_1024") {
            let y = self.project_two(m, x)?;
            return Ok([
                self.vec(6, FF, &[&y[0]], 0, 0., 0.)?,
                self.vec(6, FF, &[&y[1]], 0, 0., 0.)?,
            ]);
        }
        ensure(x.iter().all(|v| v.len()==896) && m.plan.buffer(0)?.len()==10485760, "Fusion shape")?;
        let code = &self.streams["f5120_1024"];
        let a: &[f32] = bytemuck::cast_slice(unsafe {
            m.plan.execute_prefill(None, code, HEADER, 20480, TIMEOUT, |buf| {
                let buf: &mut [f32] = bytemuck::cast_slice_mut(buf);
                buf.fill(0.);
                for i in 0..2 {
                    let start = 1024 + i * 1024;
                    buf[start..start+896].copy_from_slice(&x[i]);
                }
                buf[6144..6149].copy_from_slice(&[9.,20.,1280.,1024.,1.]);
            })?
        });
        ensure(a.len()==5120 && a.iter().all(|z|z.is_finite()),"Invalid fused FF output")?;
        let mut out = [vec![0.;FF], vec![0.;FF]];
        for (k,fifo) in a.chunks_exact(640).enumerate() {
            for (v,stripe) in out.iter_mut().zip(fifo.chunks_exact(320)) {
                for j in 0..2 {
                    let base=(4*(k/2)+2*j+k%2)*160;
                    for (q,block) in stripe.chunks_exact(32).enumerate() {
                        v[base+q*16..base+q*16+16].copy_from_slice(&block[j*16..j*16+16]);
                    }
                }
            }
        }
        Ok(out)
    }


    fn attend_two(&mut self, cache: &mut Plan, q: &Pair, pos: usize, heads: usize) -> Result<Pair> {
        let w = heads * 64;
        ensure(
            pos < 2047 && w <= 1024 && q.iter().all(|v| v.len() == w),
            "Invalid paired attention",
        )?;
        ensure(heads == 14, "Extended paired attention requires 14 query heads")?;
        let tier = scheduler::tier(pos + 2)?;
        let code = self
            .streams
            .get(&format!("p{tier}"))
            .ok_or("Missing paired attention")?;
        paired_read(Some(tier), code, cache, 8192 * 2048, 1024, w, |buf| {
            buf.fill(0.);
            for i in 0..2 {
                buf[i * 1024..i * 1024 + w].copy_from_slice(&q[i]);
            }
            buf[6144..6152].copy_from_slice(&[
                5.,
                8.,
                (2 * tier) as f32,
                (pos + 1) as f32,
                tier as f32,
                0.,
                heads as f32,
                1.,
            ]);
        })
    }

    fn add_two(&mut self, x: &Pair, y: &Pair) -> Result<Pair> {
        let w = x[0].len();
        ensure(
            w <= 1024 && x[1].len() == w && y.iter().all(|a| a.len() == w),
            "Residual width",
        )?;
        let mut values = self.vec(2, w * 2, &[&x[0], &x[1], &y[0], &y[1]], 0, 0., 0.)?;
        let other = values.split_off(w);
        Ok([values, other])
    }
}

fn paired_read(
    window: Option<usize>,
    code: &[u8],
    source: &mut Plan,
    bytes: usize,
    r: usize,
    rows: usize,
    fill: impl FnOnce(&mut [f32]),
) -> Result<Pair> {
    ensure(
        source.buffer(0)?.len() == bytes && rows <= r,
        "Pair binding size mismatch",
    )?;
    // The pinned stream consumes its own layer's existing array and drains two stripes per FIFO.
    let a: &[f32] = bytemuck::cast_slice(unsafe {
        source.execute_prefill(window, code, HEADER, r * 8, TIMEOUT, |buf| {
            fill(bytemuck::cast_slice_mut(buf))
        })?
    });
    let mut out = [Vec::with_capacity(r), Vec::with_capacity(r)];
    for fifo in a.chunks_exact(r / 4) {
        for (v, stripe) in out.iter_mut().zip(fifo.chunks_exact(r / 8)) {
            for lane in [0, 16] {
                for block in stripe.chunks_exact(32) {
                    v.extend_from_slice(&block[lane..lane + 16]);
                }
            }
        }
    }
    for v in &mut out {
        ensure(
            v.len() == r && v.iter().all(|z| z.is_finite()),
            "Invalid paired result",
        )?;
        v.truncate(rows);
    }
    Ok(out)
}

impl Session {
    pub(super) fn prefill_two(
        &mut self,
        ids: [usize; 2],
        mut trace: Option<&mut [Value; 2]>,
    ) -> Result<()> {
        phoenix_xrt::runtime::checkpoint()?;
        let pos = self.history.len();
        ensure(
            pos + 2 <= self.g.limit && self.g.plan.cache == 2048,
            "Pair beyond context",
        )?;
        let mut h = [self.embedding(ids[0])?, self.embedding(ids[1])?];
        let g = &self.g;
        let d = &mut self.d;
        let trig = [g.trig(pos), g.trig(pos + 1)];
        for (layer, l) in self.layers.iter_mut().enumerate() {
            phoenix_xrt::runtime::checkpoint()?;
            let x = [d.norm(&h[0], &l.pre, g.eps)?, d.norm(&h[1], &l.pre, g.eps)?];
            let mut v = Pair::default();
            for m in &mut l.qkv {
                for (dst, part) in v.iter_mut().zip(d.project_two(m, &x)?) {
                    dst.extend(part);
                }
            }
            let mut q = Pair::default();
            for i in 0..2 {
                v[i].truncate(g.width + 128 * g.kv);
                if let Some(b) = &l.bias {
                    for (part, bias) in v[i].chunks_mut(2048).zip(b.chunks(2048)) {
                        part.copy_from_slice(&d.add(part, bias)?);
                    }
                }
                q[i] = d.rotate_store(g, &mut l.cache, pos + i, &v[i], &trig[i])?;
            }
            let a = d.attend_two(&mut l.cache, &q, pos, g.heads)?;
            let projected = d.project_two(&mut l.out, &a)?;
            h = d.add_two(&h, &projected)?;
            let x = [
                d.norm(&h[0], &l.post, g.eps)?,
                d.norm(&h[1], &l.post, g.eps)?,
            ];
            let mut total: Option<Pair> = None;
            for (gate, down) in &mut l.ff {
                let act = d.activate_two(gate, &x)?;
                let part = d.project_two(down, &act)?;
                total = Some(if let Some(prev) = total {
                    d.add_two(&prev, &part)?
                } else {
                    part
                });
            }
            h = d.add_two(&h, &total.ok_or("Empty paired FFN")?)?;
            if let Some(log) = trace.as_deref_mut() {
                l.cache.transfer(Span::full(0, (pos + 2) * 8192), true)?;
                for i in 0..2 {
                    log[i]["layers"]
                        .as_array_mut()
                        .ok_or("Invalid pair trace")?
                        .push(json!({
                            "layer":layer,"attention":sha(bytemuck::cast_slice(&a[i]))?,
                            "cache":sha(&l.cache.buffer(0)?[..(pos+i+1)*8192])?,
                            "residual":sha(bytemuck::cast_slice(&h[i]))?
                        }));
                }
            }
        }
        // No partial KV rows can become reusable on an error or cancellation.
        self.history.extend(ids);
        Ok(())
    }
}
