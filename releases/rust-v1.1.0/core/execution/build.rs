use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=xrt.cpp");
    println!("cargo:rerun-if-env-changed=XRT_ROOT");
    let sdk = PathBuf::from(env::var_os("XRT_ROOT").expect("Use build.cmd or set XRT_ROOT"));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let obj = out.join("xrt.obj");
    let status = Command::new("cl.exe")
        .args([
            "/nologo",
            "/std:c++17",
            "/Zc:__cplusplus",
            "/EHsc",
            "/MD",
            "/O2",
            "/c",
            "xrt.cpp",
            "/I",
        ])
        .arg(sdk.join("include"))
        .arg(format!("/Fo{}", obj.display()))
        .status()
        .unwrap();
    assert!(status.success());
    assert!(
        Command::new("lib.exe")
            .arg("/nologo")
            .arg(format!("/OUT:{}", out.join("px_native.lib").display()))
            .arg(obj)
            .status()
            .unwrap()
            .success()
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        sdk.join("lib").display()
    );
    println!("cargo:rustc-link-lib=static=px_native");
    println!("cargo:rustc-link-lib=dylib=xrt_coreutil");
}
