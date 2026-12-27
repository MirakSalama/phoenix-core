//! XDNA1 plan. One owner, one prepared command, fixed device buffers.
use std::{
    ffi::{CStr, CString, c_char, c_void},
    ptr::NonNull,
    slice,
};
type Handle = *mut c_void;
// Count API requests on the owning thread. A sync range is not physical DDR traffic.
#[derive(Clone, Copy, Default)]
pub struct Activity {
    pub submissions:u64,
    pub upload_bytes:u64,
    pub read_bytes:u64,
}
thread_local! {
    static ACTIVITY: std::cell::Cell<Activity> = const {std::cell::Cell::new(Activity{submissions:0,upload_bytes:0,read_bytes:0})};
}
pub fn activity()->Activity { ACTIVITY.get() }
unsafe extern "C" {
    fn px_open(
        parent: Handle,
        file: *const c_char,
        code: *const u8,
        len: u32,
        sizes: *const usize,
        n: usize,
        maps: *mut Handle,
    ) -> Handle;
    fn px_swap(p: Handle, a: usize, b: usize) -> i32;
    fn px_view(
        p: Handle,
        arg: usize,
        source: Handle,
        index: usize,
        offset: usize,
        len: usize,
    ) -> i32;
    fn px_detail() -> *const c_char;
    fn px_sync(p: Handle, i: usize, read: i32, offset: usize, size: usize) -> i32;
    fn px_start(p: Handle) -> i32;
    fn px_wait(p: Handle, ms: u32) -> i32;
    fn px_drain(p: Handle) -> i32;
    fn px_close(p: Handle);
}
fn detail() -> String {
    unsafe { CStr::from_ptr(px_detail()) }
        .to_string_lossy()
        .into_owned()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum State {
    Ready,
    InFlight,
    Failed,
    Undrained,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Span {
    pub index: usize,
    pub offset: usize,
    pub bytes: usize,
}
impl Span {
    pub fn full(index: usize, bytes: usize) -> Self {
        Self {
            index,
            offset: 0,
            bytes,
        }
    }
    fn valid(&self, sizes: &[usize]) -> bool {
        sizes
            .get(self.index)
            .is_some_and(|&n| self.bytes > 0 && self.offset <= n && self.bytes <= n - self.offset)
    }
}

pub struct Plan {
    handle: NonNull<c_void>,
    maps: Vec<Handle>,
    sizes: Vec<usize>,
    state: State,
    #[cfg(feature = "dense-prefill")]
    prefill: [Option<(Vec<u8>,Box<Plan>)>; 4],
}
/// Exclusive borrow until the device finishes. Dropping early still retires
/// the request, including when preparing another independent plan fails.
#[must_use]
pub struct Pending<'a> {
    plan: &'a mut Plan,
    timeout_ms: u32,
}
impl Pending<'_> {
    pub fn read_into(mut self, span: Span, dst: &mut [u8]) -> Result<(), String> {
        if dst.len() != span.bytes || !span.valid(&self.plan.sizes) {
            return Err("Invalid read destination".into());
        }
        self.wait()?;
        self.plan.sync(&[span], true)?;
        dst.copy_from_slice(&self.plan.buffer(span.index)?[span.offset..][..span.bytes]);
        Ok(())
    }
    pub fn finish(mut self, reads: &[Span]) -> Result<(), String> {
        self.wait()?;
        if !reads.iter().all(|s| s.valid(&self.plan.sizes)) {
            return Err("Invalid read range".into());
        }
        self.plan.sync(reads, true)
    }
    fn wait(&mut self) -> Result<(), String> {
        if unsafe { px_wait(self.plan.handle.as_ptr(), self.timeout_ms) } != 0 {
            return Err(self.plan.retire());
        }
        self.plan.state = State::Ready;
        Ok(())
    }
}
impl Drop for Pending<'_> {
    fn drop(&mut self) {
        if self.plan.state == State::InFlight {
            let _ = self.wait();
        }
    }
}
impl Plan {
    /// Run synchronously while borrowing a resident operand, then restore the original binding.
    /// # Safety
    /// Both programs must share a context and the span must cover the compiled DMA extent.
    pub unsafe fn execute_view(
        &mut self,
        arg: usize,
        source: &mut Plan,
        span: Span,
        uploads: &[Span],
        reads: &[Span],
        timeout: u32,
    ) -> Result<(), String> {
        unsafe { self.execute_views(source, &[(arg, span)], uploads, reads, timeout) }
    }
    /// # Safety
    /// All bindings must follow the reviewed program's argument order, DMA extents
    /// and aliasing rules. The two contexts must address the same physical NPU.
    pub unsafe fn execute_views(
        &mut self,
        source: &mut Plan,
        views: &[(usize, Span)],
        uploads: &[Span],
        reads: &[Span],
        timeout: u32,
    ) -> Result<(), String> {
        if self.state != State::Ready
            || source.state != State::Ready
            || views.iter().enumerate().any(|(i, &(arg, s))| {
                arg >= self.sizes.len()
                    || !s.valid(&source.sizes)
                    || views[..i].iter().any(|v| v.0 == arg)
                    || uploads.iter().chain(reads).any(|v| v.index == arg)
            })
        {
            return Err("Invalid device views".into());
        }
        let p = self.handle.as_ptr();
        for &(arg, s) in views {
            if unsafe { px_view(p, arg, source.handle.as_ptr(), s.index, s.offset, s.bytes) } != 0 {
                self.state = State::Failed;
                return Err(detail());
            }
        }
        let result = self.execute(uploads, reads, timeout);
        if self.state == State::Undrained {
            source.state = State::Undrained;
        } else {
            for &(arg, _) in views {
                if unsafe { px_view(p, arg, std::ptr::null_mut(), 0, 0, 0) } != 0 {
                    self.state = State::Failed;
                    return Err(detail());
                }
            }
        }
        result
    }
    /// # Safety
    /// Supply a trusted XDNA1 MLIR_AIE program and the exact argument layout it
    /// was compiled for. Device DMA bounds cannot be inferred from instructions.
    pub unsafe fn open(file: &CStr, code: &[u8], sizes: &[usize]) -> Result<Self, String> {
        unsafe { Self::allocate(std::ptr::null_mut(), file.as_ptr(), code, sizes) }
    }
    /// # Safety
    /// The instructions and sizes must be audited for this exact XRT image.
    pub unsafe fn variant(&self, code: &[u8], sizes: &[usize]) -> Result<Self, String> {
        if self.state != State::Ready {
            return Err("Retired context".into());
        }
        unsafe { Self::allocate(self.handle.as_ptr(), std::ptr::null(), code, sizes) }
    }
    unsafe fn allocate(
        parent: Handle,
        file: *const c_char,
        code: &[u8],
        sizes: &[usize],
    ) -> Result<Self, String> {
        if code.is_empty()
            || code.len() % 4 != 0
            || code.len() > u32::MAX as usize
            || !(1..=64).contains(&sizes.len())
            || sizes.iter().any(|&s| s == 0 || s > isize::MAX as usize)
        {
            return Err("Invalid instruction or buffer size".into());
        }
        let mut maps = vec![std::ptr::null_mut(); sizes.len()];
        let raw = unsafe {
            px_open(
                parent,
                file,
                code.as_ptr(),
                code.len() as u32,
                sizes.as_ptr(),
                sizes.len(),
                maps.as_mut_ptr(),
            )
        };
        let handle = NonNull::new(raw).ok_or_else(detail)?;
        let plan = Self {
            handle,
            maps,
            sizes: sizes.to_owned(),
            state: State::Ready,
            #[cfg(feature = "dense-prefill")]
            prefill: std::array::from_fn(|_| None),
        };
        for i in 0..sizes.len() {
            unsafe { std::ptr::write_bytes(plan.maps[i].cast::<u8>(), 0, sizes[i]) };
        }
        Ok(plan)
    }
    /// A dedicated prefill run shares this plan's first BO for its entire lifetime.
    /// A synchronous borrow prevents concurrent writes to the shared input.
    /// # Safety
    /// The caller must verify the program reads only the pinned prefix of BO 0, uses the supplied
    /// header size for BO 1, and writes only the declared output range of BO 2.
    #[cfg(feature = "dense-prefill")]
    pub unsafe fn execute_prefill(&mut self, window: Option<usize>, code: &[u8], header: usize, output: usize,
        timeout: u32, fill: impl FnOnce(&mut [u8])) -> Result<&[u8], String> {
        if self.state != State::Ready {return Err("Retired prefill owner".into());}
        // Each run retains a single immutable view until its owner is dropped.
        let (slot,extent) = match window {
            None => (0, self.sizes[0]),
            Some(rows) if self.sizes[0] == 2048*8192 && output == 8192 => {
                let slot = [64,256,1024,2048].iter().position(|&t| t == rows)
                    .ok_or("Unknown XDNA1 attention window")?;
                (slot, rows*8192)
            },
            _ => return Err("Invalid XDNA1 window contract".into()),
        };
        if self.prefill[slot].is_none() {
            let mut p = Box::new(unsafe { self.variant(code,&[1024,header,output])? });
            // Give the device ownership of initialized output pages before the first
            // dispatch. An unwritten FP32 lane must fail the finite-result check.
            p.buffer(2)?.fill(0xff);
            p.transfer(Span::full(2,output),false)?;
            if unsafe { px_view(p.handle.as_ptr(),0,self.handle.as_ptr(),0,0,extent) } != 0 {
                return Err(detail());
            }
            self.prefill[slot]=Some((code.to_vec(),p));
        }
        let (pinned,p)=self.prefill[slot].as_mut().unwrap();
        if code!=pinned.as_slice() || p.sizes[1]!=header || p.sizes[2]!=output {
            return Err("Prefill binding changed".into());
        }
        fill(p.buffer(1)?);
        let result=p.execute(&[Span::full(1,header)], &[Span::full(2,output)],timeout);
        if p.state==State::Undrained {self.state=State::Undrained;}
        result?;
        Ok(p.buffer(2)?)
    }
    /// Swap only completed, identically sized state buffers.
    pub fn swap_state(&mut self, a: usize, b: usize) -> Result<(), String> {
        #[cfg(feature = "dense-prefill")]
        if self.prefill.iter().any(Option::is_some) && (a==0 || b==0){return Err("Pinned prefill source".into());}
        if self.state != State::Ready
            || a >= self.sizes.len()
            || b >= self.sizes.len()
            || self.sizes[a] != self.sizes[b]
            || a == b
        {
            return Err("Invalid state buffer swap".into());
        }
        if unsafe { px_swap(self.handle.as_ptr(), a, b) } != 0 {
            self.state = State::Failed;
            return Err(detail());
        }
        self.maps.swap(a, b);
        Ok(())
    }
    pub fn transfer(&mut self, span: Span, read: bool) -> Result<(), String> {
        if self.state != State::Ready || !span.valid(&self.sizes) {
            return Err("Invalid transfer".into());
        }
        self.sync(&[span], read)
    }
    pub fn buffer(&mut self, i: usize) -> Result<&mut [u8], String> {
        if self.state != State::Ready || i >= self.sizes.len() {
            return Err("Buffer unavailable".into());
        }
        // The plan holds the underlying BOs until drop. Its mutable borrow
        // excludes submission or another mapping while the slice is live.
        Ok(unsafe { slice::from_raw_parts_mut(self.maps[i].cast(), self.sizes[i]) })
    }
    fn sync(&mut self, ranges: &[Span], read: bool) -> Result<(), String> {
        for s in ranges {
            if unsafe {
                px_sync(
                    self.handle.as_ptr(),
                    s.index,
                    read.into(),
                    s.offset,
                    s.bytes,
                )
            } != 0
            {
                self.state = State::Failed;
                return Err(detail());
            }
            let mut a=ACTIVITY.get();
            if read {a.read_bytes+=s.bytes as u64;}else{a.upload_bytes+=s.bytes as u64;}
            ACTIVITY.set(a);
        }
        Ok(())
    }
    pub fn execute(
        &mut self,
        uploads: &[Span],
        reads: &[Span],
        timeout_ms: u32,
    ) -> Result<(), String> {
        if !reads.iter().all(|s| s.valid(&self.sizes)) {
            return Err("Invalid read range".into());
        }
        self.submit(uploads, timeout_ms)?.finish(reads)
    }
    /// Queue one command without blocking independent plans. Buffers cannot
    /// be mapped, rebound or uploaded until the pending handle is consumed.
    pub fn submit(&mut self, uploads: &[Span], timeout_ms: u32) -> Result<Pending<'_>, String> {
        if self.state != State::Ready
            || timeout_ms == 0
            || !uploads.iter().all(|s| s.valid(&self.sizes))
        {
            return Err("Invalid submission".into());
        }
        self.sync(uploads, false)?;
        self.state = State::InFlight;
        if unsafe { px_start(self.handle.as_ptr()) } != 0 {
            return Err(self.retire());
        }
        let mut a=ACTIVITY.get();
        a.submissions+=1;
        ACTIVITY.set(a);
        Ok(Pending {
            plan: self,
            timeout_ms,
        })
    }
    fn retire(&mut self) -> String {
        let p = self.handle.as_ptr();
        let cause = detail();
        // Never replay an ambiguous submission. Fail the owning worker
        // if XRT cannot confirm that the command has stopped.
        self.state = if unsafe { px_drain(p) } == 0 {
            State::Failed
        } else {
            State::Undrained
        };
        format!("{cause} ({:?})", self.state)
    }
}
impl Drop for Plan {
    fn drop(&mut self) {
        #[cfg(feature = "dense-prefill")]
        for slot in &mut self.prefill { drop(slot.take()); }
        // Quarantine an unconfirmed command until process exit.
        if matches!(self.state, State::Ready | State::Failed) {
            unsafe { px_close(self.handle.as_ptr()) }
        }
    }
}

// Optional C ABI for existing workers. The Rust path has no Python dependency.
mod bridge {
    use super::*;
    use std::cell::RefCell;
    thread_local! {static LAST:RefCell<CString>=RefCell::new(CString::default());}
    fn fail(msg: String) {
        LAST.with(|e| *e.borrow_mut() = CString::new(msg).unwrap_or_default());
    }
    #[unsafe(no_mangle)]
    extern "C" fn phoenix_error() -> *const c_char {
        LAST.with(|s| s.borrow().as_ptr())
    }
    // Caller owns pointer lifetimes, excludes concurrent use and discards
    // every mapping on error. Mapping storage belongs to the plan.
    #[unsafe(no_mangle)]
    unsafe extern "C" fn phoenix_open(
        file: *const c_char,
        code: *const u8,
        len: usize,
        sizes: *const usize,
        n: usize,
    ) -> *mut Plan {
        if file.is_null() || code.is_null() || sizes.is_null() || n > 64 || len > u32::MAX as usize
        {
            fail("Invalid arguments".into());
            return std::ptr::null_mut();
        }
        match unsafe {
            Plan::open(
                CStr::from_ptr(file),
                slice::from_raw_parts(code, len),
                slice::from_raw_parts(sizes, n),
            )
        } {
            Ok(p) => Box::into_raw(Box::new(p)),
            Err(e) => {
                fail(e);
                std::ptr::null_mut()
            }
        }
    }
    #[unsafe(no_mangle)]
    unsafe extern "C" fn phoenix_buffer(p: *mut Plan, i: usize) -> *mut u8 {
        unsafe { p.as_mut() }
            .and_then(|plan| plan.buffer(i).ok())
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr())
    }
    #[unsafe(no_mangle)]
    unsafe extern "C" fn phoenix_execute(
        p: *mut Plan,
        s: *const Span,
        n: usize,
        split: usize,
        ms: u32,
    ) -> i32 {
        if s.is_null() || n > 4096 || split > n || p.is_null() {
            fail("Invalid plan or range list".into());
            return -1;
        }
        let (tx, rx) = unsafe { slice::from_raw_parts(s, n) }.split_at(split);
        match unsafe { &mut *p }.execute(tx, rx, ms) {
            Ok(()) => 0,
            Err(e) => {
                fail(e);
                -1
            }
        }
    }
    #[unsafe(no_mangle)]
    unsafe extern "C" fn phoenix_close(p: *mut Plan) {
        if !p.is_null() {
            drop(unsafe { Box::from_raw(p) })
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounds() {
        assert!(
            Span {
                index: 1,
                offset: 8,
                bytes: 8
            }
            .valid(&[1, 16])
        );
        for (index, offset, bytes) in [
            (0, usize::MAX, 1),
            (0, 1, usize::MAX),
            (1, 0, 1),
            (0, 0, 0),
            (0, 8, 9),
        ] {
            assert!(
                !Span {
                    index,
                    offset,
                    bytes
                }
                .valid(&[16])
            );
        }
    }
}
use std::{path::PathBuf, process::Command};
pub fn report(name: &str) -> Result<String, String> {
    let output = Command::new(
        PathBuf::from(std::env::var_os("SystemRoot").ok_or("Missing Windows root")?)
            .join("System32/AMD/xrt-smi.exe"),
    )
    .args(["examine", "--report", name])
    .output()
    .map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err("Cannot query XRT".into());
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}
pub mod digest;
pub mod power;
pub mod runtime;
