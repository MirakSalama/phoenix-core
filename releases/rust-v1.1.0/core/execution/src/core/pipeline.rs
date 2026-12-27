// Rust dense provider only. All reductions and nonlinear arithmetic stay on the NPU.
use super::*;
use phoenix_xrt::Pending;

fn submit(p: &mut Plan) -> Result<Pending<'_>> {
    Ok(p.submit(&[Span::full(1, HEADER)], TIMEOUT)?)
}
fn finish(cmd: Pending<'_>, rows: usize) -> Result<()> {
    Ok(cmd.finish(&[Span::full(2, rows * 4)])?)
}

// The decoder writes 8 pairs of interleaved 16-float lanes. Unstripe into
// the next command's mapped input and preserve the original finite check.
fn forward(src: &mut Plan, dst: &mut Plan, n: usize, cmd: [f32; 8]) -> Result<()> {
    let a: &[f32] = bytemuck::cast_slice(src.buffer(2)?);
    let b: &mut [f32] = bytemuck::cast_slice_mut(dst.buffer(1)?);
    unstripe(a, b, n, cmd)
}
fn unstripe(a: &[f32], b: &mut [f32], n: usize, cmd: [f32; 8]) -> Result<()> {
    ensure(
        a.len() == n && b.len() == HEADER / 4 && (n == 2 * FF || n == FF),
        "Bad dense handoff",
    )?;
    for (pair, out) in a.chunks_exact(n / 8).zip(b[..n].chunks_exact_mut(n / 8)) {
        let (lo, hi) = out.split_at_mut(n / 16);
        for (j, block) in pair.chunks_exact(32).enumerate() {
            lo[j * 16..][..16].copy_from_slice(&block[..16]);
            hi[j * 16..][..16].copy_from_slice(&block[16..]);
        }
    }
    if let Some(i) = b[..n].iter().position(|x| !x.is_finite()) {
        return Err(format!("Nonfinite NPU result at lane {i} of {n}").into());
    }
    b[n..6144].fill(0.);
    b[6144..6152].copy_from_slice(&cmd);
    b[6152..].fill(0.);
    Ok(())
}

fn down_input(act: &mut Plan, gate: &mut Matrix, down: &mut Matrix) -> Result<()> {
    ensure(
        gate.rows == FF * 2 && down.cols == FF && down.rows <= 1024,
        "Unexpected FF shape",
    )?;
    forward(
        &mut gate.plan,
        act,
        FF * 2,
        [6., 10., 0., FF as f32, 0., 0., 0., 0.],
    )?;
    act.execute(&[Span::full(1, HEADER)], &[Span::full(2, FF * 4)], TIMEOUT)?;
    let cmd = down.command(None);
    forward(act, &mut down.plan, FF, cmd)
}

pub(super) fn ff(d: &mut Device, parts: &mut [(Matrix, Matrix)], x: &[f32]) -> Result<Vec<f32>> {
    let act = d.vecs.get_mut(&FF).ok_or("Missing activation plan")?;
    let [(gate0, down0), (gate1, down1)] = parts else {
        return Err("Expected two FF partitions".into());
    };
    // Only independent plans can be outstanding. Drain in partition order.
    gate0.prepare(x, None)?;
    let left = submit(&mut gate0.plan)?;
    gate1.prepare(x, None)?;
    let right = submit(&mut gate1.plan)?;
    finish(left, 2 * FF)?;
    down_input(act, gate0, down0)?;
    let first = submit(&mut down0.plan)?;
    finish(right, 2 * FF)?;
    down_input(act, gate1, down1)?;
    let second = submit(&mut down1.plan)?;
    finish(first, 1024)?;
    let u = down0.collect(false)?;
    finish(second, 1024)?;
    d.add(&u, &down1.collect(false)?)
}
pub(super) fn head(ms: &mut [Matrix], starts: &[usize], x: &[f32]) -> Result<Vec<f32>> {
    ensure(ms.len() == starts.len(), "Head split mismatch")?;
    let mut out = Vec::with_capacity(ms.len() * 32);
    for (banks, offsets) in ms.chunks_mut(2).zip(starts.chunks(2)) {
        match banks {
            [a, b] => {
                a.prepare(x, Some(offsets[0]))?;
                let first = submit(&mut a.plan)?;
                b.prepare(x, Some(offsets[1]))?;
                let second = submit(&mut b.plan)?;
                finish(first, HEAD)?;
                out.extend(a.collect(true)?);
                finish(second, HEAD)?;
                out.extend(b.collect(true)?);
            }
            [a] => out.extend(a.project(x, Some(offsets[0]))?),
            _ => unreachable!(),
        }
    }
    Ok(out)
}

#[test]
fn mapped_handoff_matches_lane_order_and_scrubs_padding() {
    let cmd = [1., 2., 3., 4., 5., 6., 7., 8.];
    let mut dst = vec![f32::NAN; HEADER / 4];
    for n in [2 * FF, FF] {
        let mut wire: Vec<_> = (0..n).map(|i| i as f32).collect();
        unstripe(&wire, &mut dst, n, cmd).unwrap();
        for (i, &v) in dst[..n].iter().enumerate() {
            let lane = i / (n / 16);
            let k = i % (n / 16);
            let source = lane / 2 * (n / 8) + (k / 16) * 32 + lane % 2 * 16 + k % 16;
            assert_eq!(v, source as f32);
        }
        assert_eq!(dst[6144..6152], cmd);
        assert!(dst[n..6144].iter().chain(&dst[6152..]).all(|&v| v == 0.));
        assert!(unstripe(&wire[..n - 1], &mut dst, n, cmd).is_err());
        wire[n - 1] = f32::NAN;
        assert!(unstripe(&wire, &mut dst, n, cmd).is_err());
    }
}
