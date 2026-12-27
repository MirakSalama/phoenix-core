type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
use std::{ffi::c_void, ptr};
type Handle = *mut c_void;
#[link(name = "bcrypt")]
unsafe extern "system" {
    fn BCryptOpenAlgorithmProvider(
        p: *mut Handle,
        alg: *const u16,
        provider: *const u16,
        flags: u32,
    ) -> i32;
    fn BCryptHash(
        p: Handle,
        key: *const u8,
        n: u32,
        data: *const u8,
        len: u32,
        out: *mut u8,
        size: u32,
    ) -> i32;
    fn BCryptCloseAlgorithmProvider(p: Handle, flags: u32) -> i32;
    fn BCryptCreateHash(
        p: Handle,
        h: *mut Handle,
        object: Handle,
        len: u32,
        key: Handle,
        n: u32,
        flags: u32,
    ) -> i32;
    fn BCryptHashData(h: Handle, data: *const u8, len: u32, flags: u32) -> i32;
    fn BCryptFinishHash(h: Handle, out: *mut u8, len: u32, flags: u32) -> i32;
    fn BCryptDestroyHash(h: Handle) -> i32;
}

pub fn stream(reader: &mut impl std::io::Read) -> Result<String> {
    let mut buf = vec![0; 4 << 20];
    let alg: Vec<u16> = "SHA256\0".encode_utf16().collect();
    let mut p = ptr::null_mut();
    let mut h = ptr::null_mut();
    unsafe {
        if BCryptOpenAlgorithmProvider(&mut p, alg.as_ptr(), ptr::null(), 0) != 0 {
            return Err("Missing SHA256".into());
        }
        let result = (|| -> Result<String> {
            if BCryptCreateHash(p, &mut h, ptr::null_mut(), 0, ptr::null_mut(), 0, 0) != 0 {
                return Err("Hash creation failed".into());
            }
            loop {
                let n = reader.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                if BCryptHashData(h, buf.as_ptr(), n as u32, 0) != 0 {
                    return Err("Hash update failed".into());
                }
            }
            let mut bytes = [0; 32];
            if BCryptFinishHash(h, bytes.as_mut_ptr(), 32, 0) != 0 {
                return Err("Hash finish failed".into());
            }
            Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
        })();
        if !h.is_null() {
            BCryptDestroyHash(h);
        }
        BCryptCloseAlgorithmProvider(p, 0);
        result
    }
}

pub fn sha(bytes: &[u8]) -> Result<String> {
    let len = u32::try_from(bytes.len())?;
    let alg: Vec<u16> = "SHA256\0".encode_utf16().collect();
    let mut provider = ptr::null_mut();
    let mut out = [0u8; 32];
    unsafe {
        if BCryptOpenAlgorithmProvider(&mut provider, alg.as_ptr(), ptr::null(), 0) != 0 {
            return Err("SHA256 unavailable".into());
        }
        let status = BCryptHash(
            provider,
            ptr::null(),
            0,
            bytes.as_ptr(),
            len,
            out.as_mut_ptr(),
            32,
        );
        BCryptCloseAlgorithmProvider(provider, 0);
        if status != 0 {
            return Err("SHA256 failed".into());
        }
    }
    Ok(out.iter().map(|b| format!("{b:02x}")).collect())
}
