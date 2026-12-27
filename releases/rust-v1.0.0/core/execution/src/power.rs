use crate::report;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn ensure(ok: bool, msg: &str) -> Result<()> {
    if !ok {
        return Err(msg.into());
    }
    Ok(())
}
pub fn performance() -> Result<()> {
    ensure(
        report("platform")?
            .lines()
            .any(|l| l.contains("Power Mode") && l.trim_end().ends_with("Performance")),
        "NPU Performance mode required",
    )
}
pub fn idle() -> Result<()> {
    ensure(
        report("aie-partitions")?.contains("No hardware contexts running"),
        "NPU busy",
    )?;
    performance()
}
pub struct Power;
impl Power {
    pub fn enter() -> Result<Self> {
        idle()?;
        Ok(Self)
    }
}
