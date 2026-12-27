# Reproduce the private DP1 candidate

Start in this source folder in **PowerShell 7 x64**. No driver or tool installation is performed. Use a trusted local writable tree, preserve source bytes, avoid synced folders, and begin with no core/dev, out or run directory. Retain disposable build products outside any files selected for public review.

## 1. Supply prerequisites locally

* Windows x64 Ryzen 5 8645HS, idle AMD NPU Phoenix, Performance already selected. Driver INF SHA-256 `79ccf7b466ed9a86358053f342230283f8e91e3e4da006c9091c6258038b9c3e`, package 32.00.20102.4480. Windows XRT CLI and runtime DLL file versions 32.00.20102.4481, reported XRT 2.21.0 revision `15e6319be8de1e76a6150111a3861729e988fdb5`, firmware 1.5.5.391. English diagnostic output required. No other inference processes. Allow at least 4 GiB of free RAM and additional build space.
* Rust and Cargo 1.98.1, x86_64-pc-windows-msvc, VS x64 Build Tools (cl 19.44.35229), Windows SDK, Visual C++ runtime. Python 3.12.10 for the smoke test (3.11+ file_digest API). Use a local developer shell without unrelated Python or compiler overrides. Cargo.lock pins the crate versions. The verified offline command assumes those Windows-target crates are locally available. If missing, provision in advance with `cargo fetch --locked --target x86_64-pc-windows-msvc --manifest-path ./core/execution/Cargo.toml` using your authorized registry. No fetch was needed for the tested host builds.
* Supply a compatible Windows IRON environment at `$iron`. Keep the exact two wheel files at its root, Python 3.13.5 at `python313/python.exe`, the IRON environment under `mlir-aie/ironenv/Lib/site-packages`, and the XRT SDK under `xrt_sdk/xrt` including lib, include, python and tools. The SDK header records 2.21.0 revision `4eb1f4392a012b4e6eca759762389c612537f7c7`. It differs from the installed driver runtime. Require MLIR-AIE 1.4.3 for CPython 3.13 x64, LLVM-AIE 22.0.0.2026090701+3e93bf7b, NumPy 2.5.4, ml_dtypes 0.6.0, aiofiles 25.1.0, cloudpickle 3.1.2, rich and dependencies. See [compiler hashes](compiler.json) and [upstreams](CREDITS.md). This is a verified layout for an existing environment. Fresh acquisition of this exact Windows toolchain on another PC remains unverified. Stop if unavailable.
* Supply the [publisher's exact checkpoint](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/9217f5db79a29953eb74d5343926648285ec7e67/qwen2.5-0.5b-instruct-q4_k_m.gguf). Require 491400032 bytes, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`. Core codec fingerprint `acdd2cd720ac04cda0479691a427665a9692930aaffc51105cf792add57887e8` includes template, BPE, special stops and defaults. Similar filenames are insufficient.

## Local formatting input

The build invokes currency.ps1, adapted from the original Phase D generator. It uses the local .NET RegionInfo English names and ISO currency symbols. It writes only a verified map under core/dense_b. No table is distributed. The matched build used PowerShell host pwsh 7.7.0, .NET 11.0.0, en-US and a CRLF JSON serialization. Check the hash before compiling. If globalization data differs, stop. Never borrow another user's generated data. The names apply to optional formatting and do not identify the currency of a country.

## 2. Build once from the empty tree

Edit the three placeholders. Scratch must be new, writable and have **no spaces**. Model input can point to a local GGUF file or your own model directory. The scripts never change Performance mode.

```powershell
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$iron = (Resolve-Path '<IRON root>').Path
$scratch = '<new absolute scratch path>'
$model = & ./check.ps1 -Model '<model file or directory>'
& ./verify.ps1 -Iron $iron
pwsh -NoProfile -File ./device.ps1 -Iron $iron -Scratch $scratch
pwsh -NoProfile -File ./worker.ps1 -Xrt "$iron/xrt_sdk/xrt"
& ./verify.ps1 -Iron $iron -Built
Get-FileHash ./run/phoenix-core.exe
```

The device builder compiles all 21 streams, requires one common CDO signature, checks the source tag, then compares every stream with the retained A3 ledger. Keep the preceding QKV projection and rounding state. Do not swap in an unprimed attention packet. Container IDs and timestamps can change. `expected.json` records the historical image, while the new local image hash is compiled into the worker. Before opening the image the worker verifies it and all instruction bytes. Build checks detect drift, not malicious replacement of the toolchain.

## 3. Qualify and run

```powershell
pwsh -NoProfile -File ./numerical.ps1 -Model $model
& ./run/phoenix-core.exe validate $model
python -B ./smoke.py $model
```

Check every exit code. Run only one worker at a time. Qualification performs real inference including 1,067 positions and may take several minutes. It replaces only this tree's own validation record. A failed revalidation revokes that record. Never import a prior profile. The DPAPI-protected result under `run/state` belongs to the validating Windows user. Keep it private. A changed build, model or plan requires validation. Use a fresh tree for a different build.

Expect four ignored-by-default hardware tests selected by numerical.ps1. The smoke command starts the headless desktop pipe, verifies the backend, reads the actual first answer, appends a question and checks 52 reused positions. Expect Monday through Thursday, then Friday, with exact ID and EOS checks. It also tests one-token overflow, grammar and project memory refusal, cancellation after streamed text, retry and a scope switch. Run with normal Python assertions enabled. The command records local transcripts, diagnostics, placement and monotonic timings under `raw`. Never publish that directory. For normal use the worker takes `desktop` and the full local model path, then UTF-8 JSON lines on stdin. See smoke.py for the exact protocol. Close stdin to end the session.

If preflight fails, compare the named hash, file, platform, driver and mode first. For a busy device wait for it to become idle. For a changed image rebuild in an empty tree. For an invalid or absent profile rerun local validation only after verifying the package. No alternative device is selected.
