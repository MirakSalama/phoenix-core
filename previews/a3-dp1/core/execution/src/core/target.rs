//! Deliberately narrow developer-preview boundary. Read-only driver checks.
use super::*;
use std::{os::windows::process::CommandExt, path::PathBuf, process::Command, ptr};
use windows_sys::Win32::{Foundation::LocalFree, Security::Cryptography::*};
pub fn available() -> usize {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(p: *mut u64) -> i32;
    }
    let mut m = [0u64; 8];
    m[0] = 64;
    if unsafe { GlobalMemoryStatusEx(m.as_mut_ptr()) } == 0 {
        return 0;
    }
    (m[2] >> 20) as usize
}
pub fn check_machine() -> Result<()> {
    use std::arch::x86_64::__cpuid;
    let mut cpu = Vec::new();
    for i in 0x80000002..=0x80000004 {
        let r = __cpuid(i);
        for n in [r.eax, r.ebx, r.ecx, r.edx] {
            cpu.extend(n.to_le_bytes())
        }
    }
    ensure(
        String::from_utf8_lossy(&cpu).contains("8645HS"),
        "Qualified only on Ryzen 5 8645HS",
    )?;
    let windows = PathBuf::from(std::env::var_os("SystemRoot").ok_or("Missing Windows root")?);
    let query = |name: &str, args: &[&str]| -> Result<String> {
        let r = Command::new(windows.join("System32").join(name))
            .args(args)
            .creation_flags(0x08000000)
            .output()?;
        ensure(
            r.status.success(),
            "Unavailable Windows or AMD device query",
        )?;
        Ok(String::from_utf8_lossy(&r.stdout).to_string())
    };
    let xrt = query("AMD/xrt-smi.exe", &["--version"])?;
    ensure(
        xrt.contains("15e6319be8de1e76a6150111a3861729e988fdb5")
            && xrt.contains("2.21.0")
            && xrt.contains("1.5.5.391"),
        "Need the qualified XRT 2.21.0 and NPU firmware 1.5.5.391",
    )?;
    let devices = query(
        "pnputil.exe",
        &[
            "/enum-devices",
            "/connected",
            "/class",
            "ComputeAccelerator",
        ],
    )?;
    let driver = devices
        .split_whitespace()
        .filter(|n| {
            n.starts_with("oem")
                && n.ends_with(".inf")
                && n[3..n.len() - 4].bytes().all(|c| c.is_ascii_digit())
        })
        .any(|inf| {
            std::fs::read(windows.join("INF").join(inf)).is_ok_and(|v| {
                sha(&v).is_ok_and(|id| {
                    id == "79ccf7b466ed9a86358053f342230283f8e91e3e4da006c9091c6258038b9c3e"
                })
            })
        });
    ensure(
        driver && report("platform")?.contains("NPU Phoenix"),
        "Need Phoenix NPU driver 32.00.20102.4480 (reviewed INF)",
    )?;
    idle()
}
// Windows per-user DPAPI. Detect corruption or a copied profile, not an attestation of host integrity.
pub fn protect(data: &[u8], seal: bool) -> Result<Vec<u8>> {
    let input = CRYPT_INTEGER_BLOB {
        cbData: data.len().try_into()?,
        pbData: data.as_ptr() as *mut u8,
    };
    let mut out = CRYPT_INTEGER_BLOB::default();
    unsafe {
        let ok = if seal {
            CryptProtectData(
                &input,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        } else {
            CryptUnprotectData(
                &input,
                ptr::null_mut(),
                ptr::null(),
                ptr::null(),
                ptr::null(),
                CRYPTPROTECT_UI_FORBIDDEN,
                &mut out,
            )
        };
        ensure(
            ok != 0 && out.cbData > 0 && !out.pbData.is_null(),
            "Invalid local profile or unavailable Windows DPAPI. Validate locally.",
        )?;
        let bytes = std::slice::from_raw_parts(out.pbData, out.cbData as usize).to_vec();
        LocalFree(out.pbData.cast());
        Ok(bytes)
    }
}
