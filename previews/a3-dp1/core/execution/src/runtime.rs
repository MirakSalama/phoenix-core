//! One deployment root for the native worker and both client entry points.
use std::{
    cell::RefCell,
    path::PathBuf,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub struct Paths {
    pub core: PathBuf,
    pub state: PathBuf,
}

pub fn paths() -> &'static Paths {
    static ROOT: OnceLock<Paths> = OnceLock::new();
    ROOT.get_or_init(|| {
        let exe = std::env::current_exe().expect("worker location");
        let base = exe.parent().unwrap();
        #[cfg(test)]
        let base = base.parent().unwrap();
        Paths {
            core: base.join("program"),
            state: base.join("state"),
        }
    })
}
// The XRT owner stays on one thread. The input reader can only request a stop.
thread_local! { static STOP: RefCell<Option<Arc<AtomicBool>>> = const {RefCell::new(None)}; }
pub fn scoped<T>(flag: Arc<AtomicBool>, run: impl FnOnce() -> T) -> T {
    let prev = STOP.replace(Some(flag));
    let out = run();
    STOP.replace(prev);
    out
}
pub fn checkpoint() -> Result<()> {
    if STOP.with_borrow(|flag| flag.as_ref().is_some_and(|v| v.load(Ordering::Acquire))) {
        return Err("Generation cancelled".into());
    }
    Ok(())
}
#[test]
fn cancellation_is_scoped() {
    scoped(Arc::new(AtomicBool::new(true)), || {
        assert!(checkpoint().is_err())
    });
    assert!(checkpoint().is_ok());
}
