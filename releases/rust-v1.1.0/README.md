# Phoenix Core · Rust v1.1.0

**Source-only developer release for Windows XDNA 1.** Build a local Rust text worker, validate it on your own NPU and connect over a JSON-lines pipe. The scope is one verified configuration, the Ryzen 5 8645HS and the exact Qwen2.5-0.5B-Instruct Q4_K_M checkpoint. Bring your own model, AMD driver and build tools.

[Build and validate](REPRODUCE.md) · [Matched results](../../research/257-259.md) · [Attribution](CREDITS.md) · [Publication terms](../../PUBLICATION.md)

**Phoenix Fusion** computes the gate and up projections and the SiLU product in one command per paired prompt partition. The intermediate stays on the tile. Rust reorders the activated values for a separate down projection. The last scored position and scalar decode retain the previous route. A3 arithmetic, scoped session ownership and adaptive attention at 64, 256, 1,024 and 2,048 positions remain in place.

Use **rust-v1.1.0** and the [42-file manifest](../rust-v1.1.0.sha256). The internal crate version is inherited. The ready diagnostic identifies Fusion 258 and the 254 attention schedule. [Rust v1.0.0](../rust-v1.0.0/), [DP1](../../previews/a3-dp1/) and the historical v1.0.0 snapshot remain separate.

## What to expect

See [the matched comparison](../../research/257-259.md) for loaded first text, startup, completion, and limitations. Only a staged Phoenix AI preview was tested. The application and UI harness are outside this release. Long prompts still take minutes. There is no claim of faster scalar decode or improved answer quality.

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
