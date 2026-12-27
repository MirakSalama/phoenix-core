# Phoenix Core · Rust v1.0.0

**Source-only developer release for Windows XDNA 1.** Build a local Rust text worker, validate it on your own NPU and connect over a JSON-lines pipe. The scope is one verified configuration, the Ryzen 5 8645HS and the exact Qwen2.5-0.5B-Instruct Q4_K_M checkpoint. Bring your own model, AMD driver and build tools.

[Build and validate](REPRODUCE.md) · [Matched results](../../research/253-256.md) · [Attribution](CREDITS.md) · [Publication terms](../../PUBLICATION.md)

This release keeps the A3 device arithmetic, adds session ownership from 252 and selects a shorter attention history for paired prefill from 254. The four immutable bindings cover 64, 256, 1,024 and 2,048 positions. Scalar decode, cache allocation and projection order stay fixed. Packed arithmetic failed its quality checks and is excluded.

Use the **rust-v1.0.0** tag and this 42-file subtree to identify the release. The historical v1.0.0 snapshot and [DP1 preview](../../previews/a3-dp1/) are separate. The inherited crate version and experimental 254 diagnostic remain unchanged so the reviewed implementation matches the tested worker.

## What to expect

Median time from a loaded request to first text on the desktop pipe, two observations per arm in Performance mode.

| Input | 252 | Rust v1 |
|---|---:|---:|
| Fresh, 45 tokens | 4.978 s | 4.396 s |
| Warm, 72 tokens with 52 reused | 2.398 s | 2.165 s |
| Long, 1,067 tokens | 185.373 s | 177.449 s |

Long prompts still take minutes. Fresh post-first decode measured 6.86 versus 6.77 IDs/s. An isolated Phoenix AI composer showed text after 4.383 s fresh and 2.161 s warm in one automated check. This source release contains the worker and its checks. The private desktop harness and installed applications are outside the release.

## Supported configuration

This is a local build recipe for one Windows machine and one model. It runs greedy dense text generation on the first-generation Ryzen AI NPU. Use an isolated writable folder. There is no service, installer, model download or automatic device fallback.

[Project](https://miraksalama.github.io/phoenix-core/) · [Repository](https://github.com/MirakSalama/phoenix-core) · [Build and smoke test](REPRODUCE.md) · [Credits and boundaries](CREDITS.md)

| Area | Demonstrated boundary |
|---|---|
| Device | Ryzen 5 8645HS on Windows x64, Phoenix driver 32.00.20102.4480, XRT 2.21.0, firmware 1.5.5.391. Performance, four columns with 16 compute tiles. |
| Model | Exactly Qwen2.5 0.5B Instruct Q4_K_M with embedded vocabulary, merges and template. SHA-256 in setup guide. |
| Runtime | Rust command-line process with a C++ XRT boundary and compiled AIE2 device code. One model and serialized text requests per process. Host rendering, tokenization, weight preparation, sampling, formatting and transfer orchestration. No CPU or GPU inference provider. |
| Context | 2,048 total positions including instructions, template, reply and reserve. Supply full history and trusted project and session identifiers. Verified exact reuse within a session. |
| Verification | Local qualification first. The smoke test checks raw text, delivery, token IDs, EOS, cache reuse, cancellation, retry and scope change. |

On the earlier DP1 build the process was ready after 6.54 s with a local validation record. First text after sending took 5.07 s for 45 input tokens, then 2.43 s for a 72-token continuation with 52 reused. These are single headless pipe observations. The historical A3 run needed 423.3 s for first text on a synthetic 1,877-token request. Long prompts remain slow.

Raw model output can differ from displayed text. The inherited host can add a direct-answer instruction, recognize a literal from the transcript, extract one-word fields or try an NPU completion. Inspect `raw`, `raw_eos`, `assistance`, `instruction_added`, `completion_prefix`, `generated_ids` and `response` separately. Only irrevocable text streams incrementally. Both smoke answers must match raw output. The original warm tool-result test produced extra prose and stopped at its limit. Only 2 of 4 held-out strict answers passed in the historical assessment.

**Unsupported** — autonomous actions, tool or schema correctness, general GGUF support, other devices, hybrid inference, persistent project memory, unrelated-client isolation inside a shared security domain, HTTP servers, desktop installation and installed application support. A project key partitions reuse within one trusted process. Use distinct processes for mutually untrusted clients. Keep the build and state under your own account.

No general license grant or promise of binary distribution. See [publication policy](https://github.com/MirakSalama/phoenix-core/blob/93bcff61275b321fedc0044a3d21f017e32ffeed/PUBLICATION.md).
