use phoenix_xrt::{digest::sha, report};
use serde_json::{Value, json};
use std::io::{BufRead, Write};
use std::time::Instant;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn ensure(ok: bool, reason: &str) -> Result<()> {
    if !ok {
        return Err(reason.into());
    }
    Ok(())
}
mod breath;
mod chat;
mod desktop;
mod device;
mod flow;
mod gguf;
mod optimizer;
mod scheduler;
mod target;
#[link(name = "psapi")]
unsafe extern "system" {
    fn GetProcessMemoryInfo(p: isize, info: *mut usize, len: u32) -> i32;
}
fn peak() -> usize {
    let mut b = [0usize; 10];
    if unsafe { GetProcessMemoryInfo(-1, b.as_mut_ptr(), 80) } == 0 {
        0
    } else {
        b[1] >> 20
    }
}
use phoenix_xrt::power::{idle, performance};
fn check(cols: &str) -> Result<()> {
    performance()?;
    let partition = report("aie-partitions")?;
    eprintln!("{partition}");
    ensure(
        partition
            .split('|')
            .any(|s| s.trim() == std::process::id().to_string())
            && partition.matches("Columns:").count() == 1
            && partition
                .replace(' ', "")
                .contains(&format!("Columns:{cols}")),
        "NPU ownership mismatch",
    )
}

const MODEL: &str = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
const TOKENIZER: &str = "acdd2cd720ac04cda0479691a427665a9692930aaffc51105cf792add57887e8";
fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args().skip(1).collect();
    ensure(
        args.len() == 2 && matches!(args[0].as_str(), "validate" | "desktop"),
        "Usage: phoenix-core validate|desktop FILE.gguf",
    )?;
    let path = std::path::Path::new(&args[1]);
    ensure(
        path.is_file()
            && path
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("gguf")),
        "Local Qwen2.5 0.5B Instruct Q4_K_M GGUF required",
    )?;
    args[1] = std::path::absolute(path)?
        .to_str()
        .ok_or("Invalid model path")?
        .into();
    target::check_machine()?;
    if args[0] == "validate" {
        optimizer::validate(&args[1])
    } else {
        desktop::entry(&args)
    }
}
