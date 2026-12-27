use super::*;

#[test]
#[ignore = "requires the pinned checkpoint and an idle Phoenix NPU"]
fn paired_trace() -> Result<()> {
    let _power = phoenix_xrt::power::Power::enter()?;
    let path = std::env::var("PHOENIX_MODEL")?;
    let file = gguf::File::read(
        &path,
        "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
    )?;
    let g = Flow::inspect(&file)?;
    let mut s = Session::open(file, g)?;
    check("[1,2,3,4]")?;
    // Compare two serial replays before comparing the warm serial and paired paths.
    let mut cold = json!({"layers":[]});
    s.step(151644, false, false, Some(&mut cold))?;
    s.reset();
    let mut warm = json!({"layers":[]});
    s.step(151644, false, false, Some(&mut warm))?;
    eprintln!(
        "serial cold={} warm={} same={}",
        cold["layers"][0]["residual"],
        warm["layers"][0]["residual"],
        cold == warm
    );
    for (prefix, ids) in [(false, [151644, 872]), (true, [198, 7035])] {
        s.reset();
        if prefix {
            s.step(123, false, false, None)?;
        }
        let pos = s.history.len();
        let mut serial = [json!({"layers":[]}), json!({"layers":[]})];
        for i in 0..2 {
            s.step(ids[i], false, false, Some(&mut serial[i]))?;
        }
        let mut reference = json!({"layers":[]});
        let old = s.step(207, true, true, Some(&mut reference))?;
        s.history.truncate(pos);
        let mut paired = [json!({"layers":[]}), json!({"layers":[]})];
        s.prefill_two(ids, Some(&mut paired))?;
        for i in 0..2 {
            for layer in 0..24 {
                for field in ["attention", "cache", "residual"] {
                    assert_eq!(
                        paired[i]["layers"][layer][field], serial[i]["layers"][layer][field],
                        "pos {pos} token {i} layer {layer} {field}"
                    );
                }
            }
        }
        let mut after = json!({"layers":[]});
        let new = s.step(207, true, true, Some(&mut after))?;
        ensure(old == new && after == reference, "Decode/logits parity")?;
        eprintln!("PASS pos={pos} both positions, 24 layers, next logits and selection");
    }
    for (r, c) in [(1024, 1024), (1792, 1024), (5120, 1024), (1024, 2560)] {
        let m = match (r, c) {
            (1792, _) => &mut s.layers[0].qkv[0],
            (5120, _) => &mut s.layers[0].ff[0].0,
            (_, 2560) => &mut s.layers[0].ff[0].1,
            _ => &mut s.layers[0].out,
        };
        let x: Pair = std::array::from_fn(|i| {
            (0..m.cols)
                .map(|j| ((j * (i + 3) % 137) as f32 - 68.) / 31.)
                .collect()
        });
        let mut copy;
        let check = if r==5120 {
            let mut plan=unsafe{s.d.vecs[&256].variant(&s.d.streams["m5120_1024"],&[10485760,HEADER,20480])?};
            plan.buffer(0)?.copy_from_slice(m.plan.buffer(0)?);
            plan.transfer(Span::full(0,10485760),false)?;
            // Same first-write ownership contract as 246 prefill, on this new test-only control BO.
            plan.buffer(2)?.fill(0xff);
            plan.transfer(Span::full(2,20480),false)?;
            copy=Matrix{plan,rows:m.rows,cols:m.cols};
            Some(&mut copy)
        } else {None};
        let result = match check {
            Some(c) => {
                let pair=s.d.project_two(c, &x)?;
                for i in 0..2 {
                    let z=c.project(&x[i],None)?;
                    assert_eq!(bytemuck::cast_slice::<f32,u8>(&pair[i]),bytemuck::cast_slice::<f32,u8>(&z),"fresh BO differs");
                }
                pair
            }
            None => s.d.project_two(m, &x)?,
        };
        for i in 0..2 {
            let expected = m.project(&x[i], None)?;
            let diff: Vec<_> = result[i]
                .iter()
                .zip(&expected)
                .enumerate()
                .filter(|(_, (a, b))| a.to_bits() != b.to_bits())
                .collect();
            assert!(
                diff.is_empty(),
                "{r}x{c} token {i} differences {} first {:?}",
                diff.len(),
                diff.first()
            );
        }
    }
    check("[1,2,3,4]")?;
    Ok(())
}
#[test]
#[ignore = "requires an idle Phoenix NPU"]
fn paired_mask() -> Result<()> {
    let _power = phoenix_xrt::power::Power::enter()?;
    let mut d = Device::open()?;
    let mut cache =
        unsafe { d.vecs[&256].variant(&d.streams["a2048"], &[8192 * 2048, HEADER, 4096])? };
    let rows: &mut [f32] = bytemuck::cast_slice_mut(cache.buffer(0)?);
    for (i, row) in rows.chunks_exact_mut(2048).enumerate() {
        for (h, chunk) in row.chunks_exact_mut(128).enumerate() {
            for (j, v) in chunk.iter_mut().enumerate() {
                *v = ((i * 13 + j * 3 + h * 7) % 89) as f32 / 73.;
            }
        }
    }
    cache.transfer(Span::full(0, 2048 * 8192), false)?;
    let q = [vec![0.625; 896], vec![-0.5; 896]];
    for pos in [0, 62, 63, 254, 255, 1022, 1023, 1875, 2046, 1] {
        let end = (pos + 2) * 8192;
        let old=cache.buffer(0)?[end..].to_vec();
        cache.buffer(0)?[end..].fill(0xff);
        cache.transfer(Span::full(0,2048*8192),false)?;
        let pair = d.attend_two(&mut cache, &q, pos, 14)?;
        cache.buffer(0)?[end..].copy_from_slice(&old);
        cache.transfer(Span::full(0,2048*8192),false)?;
        for i in 0..2 {
            let r = d.attend(&mut cache, 2048, &q[i], pos + i + 1, 14)?;
            ensure(pair[i].iter().map(|v|v.to_bits()).eq(r.iter().map(|v|v.to_bits())), "Attention bits changed")?;
        }
        eprintln!("PASS paired attention starts {pos}");
    }
    Ok(())
}
#[test]
#[ignore = "diagnostic with pinned weights, no host inference"]
fn isolate_packets() -> Result<()> {
    let _power=phoenix_xrt::power::Power::enter()?;
    let path=std::env::var("PHOENIX_MODEL")?;
    let file=gguf::File::read(&path,"74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db")?;
    let g=Flow::inspect(&file)?;
    let mut s=Session::open(file,g)?;
    check("[1,2,3,4]")?;
    let d=&mut s.d;
    // Run all paired commands before any reference calculation. Tests both
    // cold packets and a second sweep with changed, nonidentical inputs.
    for k in 0..2 {
        let mut packets=vec![];
        for l in &mut s.layers{
            for m in [&mut l.qkv[0],&mut l.out].into_iter().chain(l.ff.iter_mut().flat_map(|(a,b)|[a,b])){
                let n=packets.len();
                let x:Pair=std::array::from_fn(|i|(0..m.cols).map(|j|((j*(i+3+k)%137) as f32-68.+n as f32)/31.).collect());
                let z=d.project_two(m,&x)?;
                packets.push((x,z));
            }
        }
        let mut pk=packets.into_iter();
        let mut errors=0;
        for (layer,l) in s.layers.iter_mut().enumerate(){
            for m in [&mut l.qkv[0],&mut l.out].into_iter().chain(l.ff.iter_mut().flat_map(|(a,b)|[a,b])){
                let (x,z)=pk.next().unwrap();
                for i in 0..2{
                    let y=m.project(&x[i],None)?;
                    let diff:Vec<_>=z[i].iter().zip(y).enumerate().filter(|(_, (a,b))|a.to_bits()!=b.to_bits()).collect();
                    if !diff.is_empty(){
                        errors+=1;
                        if errors<=8 {eprintln!("BAD k={k} L{layer} {}x{} token {i} lanes {} first {:?} last {:?}",m.rows,m.cols,diff.len(),diff.first(),diff.last());}
                    }
                }
            }
        }
        eprintln!("Isolated pass {k}: {errors} differing projections across 288");
        assert_eq!(errors,0);
    }
    Ok(())
}

