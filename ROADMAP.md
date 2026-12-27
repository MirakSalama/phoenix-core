# Phoenix Core: Rust-first roadmap

[Project](https://miraksalama.github.io/phoenix-core/) · [Silicon Lab](https://miraksalama.github.io/silicon-lab/results.html) · [Experiments 244–250](research/244-250.md)

Updated 27 December 2026. [A3/DP1 source-only developer preview](previews/a3-dp1/) is now published under existing component-specific terms, with the reviewed tree and external prerequisites. Precompiled distribution and broader support remain separate. Phoenix Core 1.0 remains the historical public source snapshot. The development direction is now a hardware-aware Rust inference core for Windows XDNA 1, with a narrow A3/DP1 text path. The goal is a useful, reproducible runtime, not a peak-TOPS record. The milestones below distinguish completed local checks from planned work.

## Current checkpoint

- **Qualified locally:** one Ryzen 5 8645HS, Windows x64, XRT, Performance mode, four columns / 16 compute tiles, and the exact Qwen2.5 0.5B Instruct Q4_K_M checkpoint. 2,048 positions include both input and output. Device code stays in AIE2; Rust handles model admission, scheduling, buffer/session lifecycle, tokenization, prefix reuse, sampling and delivery through a small C++ XRT boundary. No silent CPU or RTX inference fallback.
- **DP1 source published:** two clean host targets produced byte-identical workers using the locally regenerated device image; 21 instruction streams and 336 tile ELF entries matched the A3 baseline. The source-review ZIP rebuilt the same worker and passed 15 host tests. On the tested PC, the isolated smoke delivered first text at 5.066 s (45-token input) and 2.431 s (72-token continuation, 52 reused), after readiness. Startup with local validation already present took 6.543 s. All 68,515 submitted NPU jobs completed without errors in the smoke process. These are single headless observations, not GUI or broad model-quality results.
- **Performance frontier:** paired prefill and exact A3 arithmetic improved the matched 1,877-token synthetic request from 464.644 to 423.325 s; the warm 100-new-token fixture improved from 40.026 to 35.477 s. B1/B2 showed insufficient benefit and were not promoted. Strict tool output remained 2/4 on held-out tests. No autonomous Agent support. Full application and additional device qualification remain open.

## 251–252 research checkpoint

[252 results](research/251-252.md): verified structured session separation, exact full-layer replay and 568,602 completed NPU commands, no reported errors. Compact KV snapshots and split reads lost inclusive wall time, so neither is adopted. The next step is a staged Phoenix AI plain-text adapter with trusted conversation scope, followed by live client qualification. The reviewed DP1 source is the public baseline; later candidate code and binaries remain separate.

## Delivery trajectory

| Priority | Workstream | Acceptance |
|---|---|---|
| P0 | Publish reviewed research and the narrow Rust source preview | A3/DP1 source published with component notices, exact tree and build guide; one-PC local smoke. Publish later qualified changes incrementally. Keep precompiled artifact distribution separate. |
| P0 | Hardware-fit runtime | Map arithmetic, memory banks, program/data limits, tiles, DMA routes and scheduling constraints to tested shapes. Preserve the required preceding projection and arithmetic state. No unsupported device claims. |
| P0 | End-to-end latency | Prioritize attention weighted-value dataflow, feed-forward cost and resident execution; measure readiness, prefill, first delivered text, fixed-token decode, total time, memory and actual placement. Promote only correctness-preserving, repeatable gains on matched requests. |
| P1 | Phoenix Breath 3 | Count final rendered tokens and reserve output; reuse exact prefixes before optional history compaction; scope and validate memory, preserve corrections and tool exchanges. Measure compaction plus new prefill and subsequent warm turns separately. |
| P1 | Core/client contract | Share verified capability, session and streaming APIs across Phoenix AI, Bionic and the Optimizer. Keep actual device receipts, cancellation, retries, scope isolation and explicit refusal. Validate each installed client separately before changing defaults. |
| P1 | Useful local AI | Select workloads by output quality, responsiveness and real benefit; qualify models and offline speech/embedding experiments independently. Do not infer usefulness from isolated kernel throughput. |
| P2 | Independent reproduction and coverage | Start with [Experiment 234's model-free direct-XRT starter](https://github.com/MirakSalama/xdna-first-gen-is-alive/tree/main/results/234). Expand only after a fresh model-specific smoke on each compatible configuration. Report platform, driver, model and power mode; no claim of compatibility based on family name alone. |
| P2 | Binary distribution | Resolve incorporated toolchain/device support and applicable notices, validate the exact package, and preserve third-party permissions. No drivers, firmware, weights or private state bundled without verified rights. |

## Agile release policy

Publish each reviewed, independently useful research increment without tying it to an unrelated binary release. Keep public research, source previews, and downloadable/installed runtime releases distinct. A one-machine source preview may ship with that limitation explicitly stated; further device coverage is a follow-up, not a claim already proven. Use one bounded measured change at a time, retain negative results, and protect the last known-good configuration. No permanent changes to installed clients from experimental results.

Credit the original [Ryzen AI NPU Lab](https://github.com/AbhiramJayasankar/ryzenai-npu-lab), [Tibrezus's independent XDNA research and benchmarking correction](https://github.com/tibrezus/xdna-npu-toolkit/pull/196), AMD/Xilinx, IRON/MLIR-AIE, LLVM/Peano, XRT, GGML/llama.cpp and the Qwen team. See [publication notes](PUBLICATION.md). This roadmap grants no new license rights.
