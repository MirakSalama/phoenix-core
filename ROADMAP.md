# Phoenix Core: Rust-first roadmap

[Project](https://miraksalama.github.io/phoenix-core/) · [Silicon Lab](https://miraksalama.github.io/silicon-lab/results.html) · [Experiments 244–250](research/244-250.md)

Updated 2 January 2027. [Phoenix Fusion Rust v1.1.0](https://github.com/MirakSalama/phoenix-core/tree/rust-v1.1.0/releases/rust-v1.1.0) is the current source-only release. [Rust v1.0.0 source](https://github.com/MirakSalama/phoenix-core/tree/44b4526b89f2243c646e8c79e7b7143c4d879816/releases/rust-v1.0.0) is published for one Windows configuration. [DP1](previews/a3-dp1/) and the original 1.0 snapshot remain intact. Existing terms apply. Compiled distribution remains unresolved.

## Current checkpoint

- **Qualified locally:** one Ryzen 5 8645HS, Windows x64, XRT, Performance mode, four columns / 16 compute tiles, and the exact Qwen2.5 0.5B Instruct Q4_K_M checkpoint. 2,048 positions include both input and output. Device code stays in AIE2; Rust handles model admission, scheduling, buffer/session lifecycle, tokenization, prefix reuse, sampling and delivery through a small C++ XRT boundary. No silent CPU or RTX inference fallback.
- **DP1 source published:** two clean host targets produced byte-identical workers using the locally regenerated device image; 21 instruction streams and 336 tile ELF entries matched the A3 baseline. The source-review ZIP rebuilt the same worker and passed 15 host tests. On the tested PC, the isolated smoke delivered first text at 5.066 s (45-token input) and 2.431 s (72-token continuation, 52 reused), after readiness. Startup with local validation already present took 6.543 s. All 68,515 submitted NPU jobs completed without errors in the smoke process. These are single headless observations, not GUI or broad model-quality results.
- **Performance frontier:** paired prefill and exact A3 arithmetic improved the matched 1,877-token synthetic request from 464.644 to 423.325 s; the warm 100-new-token fixture improved from 40.026 to 35.477 s. B1/B2 showed insufficient benefit and were not promoted. Strict tool output remained 2/4 on held-out tests. No autonomous Agent support. Full application and additional device qualification remain open.

## 251–252 research checkpoint

[252 results](research/251-252.md): verified structured session separation, exact full-layer replay and 568,602 completed NPU commands, no reported errors. Compact KV snapshots and split reads lost inclusive wall time, so neither is adopted. The staged adapter and live app checks followed in 253 and 256. The DP1 baseline remains available alongside Rust v1.

## Rust v1 gate · Experiments 253–256

Rust v1 retains A3 arithmetic and 252 session ownership. The 254 scheduler picks the smallest paired attention window. [Measured results](research/253-256.md) include an 11.7% fresh and 9.7% warm reduction in time to first text on the loaded pipe. Both isolated Phoenix AI tests passed. No general desktop, Agent or model support is implied.

## Rust v1.1 qualification · Experiments 257–259

[Bounded handoff and measured results](research/257-259.md). We qualified paired gate/up and SiLU on the regular staged composer. Median time to first visible text in a staged Phoenix AI composer fell from 4.399 to 4.092 s fresh and 2.165 to 2.045 s warm. One 1,067-token desktop pipe comparison measured 177.527 → 169.227 s to first text. Long prompts still take minutes. The down projection still uses a separate submission. Arbitrary command lists, new arithmetic formats and installed clients remain outside this release.

## Rust v1.2 candidate · in development

[Experiment 260 and follow-up Liquid measurements](research/260-liquid.md) cover separate development workers. The next release gate is one Rust entry point for the three measured Liquid paths and Qwen Fusion. Each profile needs its own verified program files, clean build instructions and comparison against the existing worker. Keep the previous release available throughout qualification.

## Next priorities

1. **Private capability planning.** Describe existing validated paths with explicit device, shape, arithmetic, memory, ownership and cancellation constraints. Require exact outputs and matched application timings before changing runtime selection. No new planner is included in v1.1.
2. Scale context efficiently toward 4K and 8K. Measure memory and active-history cost before raising the current 2,048-position limit.
3. Investigate EBS8 correction separately. The best weight exceptions still missed 3 of 384 new projection checks. Keep packed arithmetic and caches out of the release.
4. Reproduce on a second Windows machine, beginning with Experiment 234. Qualify each application separately before claiming installed support. Resolve binary and device-asset rights before distributing compiled packages.

## Delivery trajectory

| Priority | Workstream | Acceptance |
|---|---|---|
| Done | Scoped Rust source | DP1 and Rust v1.0.0 published with existing component notices, measured limits and local validation instructions. |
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
