//! Only compose shapes for which we have reviewed XDNA1 programs.
use super::*;
use flow::Flow;
pub const FF: usize = 2560;
pub const HEAD: usize = 8192;
#[cfg(not(feature = "dense-2048"))]
pub const TIERS: [usize; 3] = [64, 256, 1024];
#[cfg(feature = "dense-2048")]
pub const TIERS: [usize; 4] = [64, 256, 1024, 2048];
pub const DENSE_LIMIT: usize = TIERS[TIERS.len() - 1];
pub fn tier(len: usize) -> Result<usize> {
    TIERS
        .iter()
        .copied()
        .find(|&n| len > 0 && len <= n)
        .ok_or_else(|| "No verified NPU attention tier".into())
}
#[test]
fn attention_limits() {
    for (n, want) in [
        (1, 64),
        (64, 64),
        (65, 256),
        (256, 256),
        (257, 1024),
        (1024, 1024),
    ] {
        assert_eq!(tier(n).unwrap(), want)
    }
    #[cfg(feature = "dense-2048")]
    for n in [1025, 1877, 2048] {
        assert_eq!(tier(n).unwrap(), 2048);
    }
    for n in [0, DENSE_LIMIT + 1] {
        assert!(tier(n).is_err())
    }
}
#[cfg(not(feature = "dense-2048"))]
pub(super) const PROGRAM: &str = "dev/core2/dense-b";
#[cfg(all(feature = "dense-2048", not(feature = "dense-prefill")))]
pub(super) const PROGRAM: &str = "dev/core2/dense-2048";
#[cfg(feature = "dense-prefill")]
pub(super) const PROGRAM: &str = "dev/core2/dense-prefill";
#[cfg(not(feature = "dense-2048"))]
pub(super) const MANIFEST: &str = include_str!("../../../dev/core2/dense-b/streams.json");
#[cfg(all(feature = "dense-2048", not(feature = "dense-prefill")))]
pub(super) const MANIFEST: &str = include_str!("../../../dev/core2/dense-2048/streams.json");
#[cfg(feature = "dense-prefill")]
pub(super) const MANIFEST: &str = include_str!("../../../dev/core2/dense-prefill/streams.json");

pub struct Schedule {
    pub qkv: Vec<usize>,
    pub ff_parts: usize,
    pub cache: usize,
    pub buffers: usize,
}
fn project(rows: usize, streams: &Value) -> Result<Vec<usize>> {
    ensure((1..=3072).contains(&rows), "Unsupported QKV width")?;
    // Rank legal decompositions by submission count, then transferred bytes.
    let mut options = Vec::new();
    for a in 0..=3 {
        for b in 0..=2 {
            if a * 1024 + b * 1792 >= rows
                && (a == 0 || streams["m1024_1024"].is_string())
                && (b == 0 || streams["m1792_1024"].is_string())
            {
                options.push((a + b, a * 1024 + b * 1792, a, b));
            }
        }
    }
    let (_, _, a, b) = options
        .into_iter()
        .min()
        .ok_or("Missing NPU QKV projection")?;
    let mut parts = vec![1792; b];
    parts.extend(vec![1024; a]);
    Ok(parts)
}
impl Schedule {
    /// Two independent gate/up packets can share an input. A single packet
    /// has no second branch to keep in flight. Other providers use their own ABI.
    pub(super) fn paired_dense(&self) -> bool {
        cfg!(feature = "dense-pipeline") && self.ff_parts == 2
    }

    pub fn build(
        width: usize,
        kv: usize,
        layers: usize,
        ff: usize,
        vocab: usize,
        limit: usize,
    ) -> Result<Self> {
        let manifest: Value = serde_json::from_str(MANIFEST)?;
        let s = &manifest["streams"];
        let qkv = project(width + kv * 128, s)?;
        let cache = tier(limit)?;
        let missing: Vec<_> = [
            "v256",
            "v1024",
            "v2048",
            "v2560",
            "m1024_1024",
            "m5120_1024",
            "m1024_2560",
            "m8192_1024",
        ]
        .into_iter()
        .filter(|k| !s[*k].is_string())
        .collect();
        ensure(
            missing.is_empty() && TIERS.iter().all(|t| s[format!("a{t}")].is_string()),
            &format!("Missing NPU streams: {}", missing.join(", ")),
        )?;
        let ff_parts = ff.div_ceil(FF);
        let buffers = layers
            * ((qkv.iter().sum::<usize>() + 1024 + 3 * FF * ff_parts) * 1024 * 2 + cache * 8192)
            + vocab.div_ceil(HEAD) * HEAD * 1024 * 2;
        Ok(Self {
            qkv,
            ff_parts,
            cache,
            buffers,
        })
    }
}
pub struct Prepared {
    pub graph: Flow,
    pub file: gguf::File,
    pub codec: chat::Codec,
    pub report: Value,
}
impl Prepared {
    pub fn inspect(mut file: gguf::File) -> Result<Self> {
        let graph = Flow::inspect(&file)?;
        let codec = chat::Codec::load(&mut file)?;
        let s = &graph.plan;
        let resident = s.buffers + graph.width * graph.vocab * 2;
        let peak = resident
            + file.bytes()
            + if graph.tied {
                0
            } else {
                graph.width * graph.vocab * 2
            }
            + (128 << 20);
        let report = json!({"arch":file.meta["general.architecture"],"placement":"NPU","tiles":16,
        "layers":graph.layers,"width":graph.width,"heads":graph.heads,"kv":graph.kv,
        "qkv_rows":s.qkv,"qkv_bias":graph.split,"ff_parts":s.ff_parts,"ff_width":graph.ff,
        "tied":graph.tied,"vocab_blocks":graph.starts.len(),"capacity":graph.limit,"cache_tier":s.cache,
        "disk_bytes":file.bytes(),"estimated_resident_mib":resident.div_ceil(1<<20),
        "estimated_setup_mib":peak.div_ceil(1<<20)});
        Ok(Self {
            file,
            graph,
            codec,
            report,
        })
    }
}
#[test]
fn placement() {
    for (ff, split) in [(2560, false), (4864, true), (5120, true)] {
        let schedule = Schedule::build(896, 2, 24, ff, 151936, 1024).unwrap();
        assert_eq!(schedule.paired_dense(), split && cfg!(feature = "dense-pipeline"));
    }
    let streams = serde_json::from_str::<Value>(MANIFEST).unwrap()["streams"].clone();
    for (n, expected) in [
        (768, vec![1024]),
        (1600, vec![1792]),
        (2048, vec![1024, 1024]),
        (3072, vec![1792, 1792]),
    ] {
        assert_eq!(project(n, &streams).unwrap(), expected)
    }
    assert_eq!(
        project(1664, &json!({"m1024_1024":"ok"})).unwrap(),
        [1024, 1024]
    );
    assert!(project(1024, &Value::Null).is_err());
    assert!(project(3073, &streams).is_err());
    let p = Schedule::build(896, 2, 24, 4864, 151936, 128).unwrap();
    assert_eq!((p.cache, p.ff_parts), (256, 2));
}
