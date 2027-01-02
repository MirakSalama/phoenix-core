# Phoenix Core

## Phoenix Fusion · Rust v1.1.0 · source only

**[Reviewed 42-file source](https://github.com/MirakSalama/phoenix-core/tree/rust-v1.1.0/releases/rust-v1.1.0)** · [Build and validate](releases/rust-v1.1.0/REPRODUCE.md) · [Checksums](releases/rust-v1.1.0.sha256) · [Experiments 257–259](research/257-259.md) · [Silicon Lab](https://miraksalama.github.io/silicon-lab/results.html#rust-259) · [Credits](releases/rust-v1.1.0/CREDITS.md)

This release computes paired gate/up and SiLU together on the NPU. It preserves the earlier projection order, attention schedule, session boundaries and scalar decode. We tested greedy Qwen2.5-0.5B-Instruct Q4_K_M, 2,048 total positions, on one Windows Ryzen 5 8645HS in Performance mode with 16 tiles.

Median time to first visible text in a staged Phoenix AI composer fell from 4.399 to 4.092 s fresh and 2.165 to 2.045 s warm. One 1,067-token desktop pipe comparison measured 177.527 → 169.227 s to first text. Long prompts still take minutes. All four matched preview runs passed seven scenarios each, including cancellation, navigation, overflow and retry. No installed application qualification or sustained decode improvement is claimed.

Use **rust-v1.1.0**, source tree `a87b6c2f1190b900401e839fc182bd8536c8909e`. GitHub's automatic archives contain the entire repository. Supply your own checkpoint, driver and tools. [Component-specific terms](PUBLICATION.md) continue unchanged.

## Liquid research · 2 January 2027

[Single-chat and four-chat results](research/260-liquid.md) from three private Rust workers on the same Ryzen 5 8645HS. The 230M worker delivered 105.65–106.54 tokens/s after first text. Sharing vocabulary weights helped the four-chat experiment, but sequential Rust replies still finished sooner. Rust v1.1.0 remains the Qwen source release.

## Previous release · Rust v1.0.0 · Windows XDNA 1 · source-only developer release

**[Get the reviewed 42-file source](https://github.com/MirakSalama/phoenix-core/tree/44b4526b89f2243c646e8c79e7b7143c4d879816/releases/rust-v1.0.0)** · [Build and validate](https://github.com/MirakSalama/phoenix-core/blob/44b4526b89f2243c646e8c79e7b7143c4d879816/releases/rust-v1.0.0/REPRODUCE.md) · [Experiment 256](research/253-256.md) · [Silicon Lab](https://miraksalama.github.io/silicon-lab/results.html#rust-256) · [Credits](releases/rust-v1.0.0/CREDITS.md)

Build a local greedy text worker for Qwen2.5-0.5B-Instruct Q4_K_M. Verified on one Windows Ryzen 5 8645HS in Performance mode, columns 1–4, 16 tiles and 2,048 total positions. The worker retains A3 arithmetic, adds session ownership and selects the smallest attention window covering each query pair. No weights, installer, generated programs or installed-client support are included. Existing [component terms](PUBLICATION.md) apply without a new license grant.

Median first text on the loaded pipe versus 252 fell from 4.978 to 4.396 s fresh, 2.398 to 2.165 s warm and 185.373 to 177.449 s long. Two samples per arm after replacing two standby interruptions. Both seven-scenario Phoenix AI preview checks passed, including the regular composer via UI Automation. Long prompts still take minutes and sustained decode did not improve.

Use tag **rust-v1.0.0**, source tree `c7f8ea57da321b3e7ba4826b2d603f3814a9922a`. GitHub's automatic archives contain the whole repository. The older [v1.0.0 snapshot](https://github.com/MirakSalama/phoenix-core/tree/v1.0.0) and earlier previews remain available.

## Earlier releases and research

**Rust developer preview 1 (A3/DP1) · 27 December 2026 · Source only.** The first Rust preview is now published as a separate, reviewed 42-file source tree. [Inspect the source and scope](previews/a3-dp1/) · [Build and local qualification guide](previews/a3-dp1/REPRODUCE.md) · [Credits and terms](previews/a3-dp1/CREDITS.md). The historical Phoenix Core 1.0 snapshot remains intact. No binaries, models, drivers, installers or generated device images are distributed.

**Research update · Experiments 244–250.** On a Windows Ryzen 5 8645HS, the A3 device program reduced the wait for first text from 464.6 to 423.3 seconds on a synthetic 1,877-token request. The warm tool-result answer still failed. This research update contains no DP1 executable and changes no supported configuration. [Measurements, limits and credits](research/244-250.md) · [Project page](https://miraksalama.github.io/phoenix-core/)

**Historical project scope · local text and vision inference on first-generation AMD Ryzen AI NPUs.** Phoenix Core is a Windows development runtime for XDNA 1. Phoenix Flow picks a validated execution plan for each workload. Phoenix Breath checks whether the request and its answer will fit before the NPU begins processing the prompt.

[Personal website](https://miraksalama.github.io/) · [Project page](https://miraksalama.github.io/phoenix-core/) · [Silicon Lab](https://miraksalama.github.io/silicon-lab/) · [Phase 6 results](Phoenix%20Core/qa/PHASE6.md) · [Research archive](https://github.com/MirakSalama/xdna-first-gen-is-alive)

**Research update · Experiments 251–252.** A later isolated Rust session-ownership candidate completed 568,602 NPU commands without reported errors on the same 8645HS. Lossless compact KV snapshots and split reads were slower in the measured paths and were not promoted. Shared-client integration remains under development. [Research and methodology](research/251-252.md).

## Rust v1 qualification

[Experiments 253–256](research/253-256.md) cover a staged Phoenix AI conversation, adaptive attention history and packed arithmetic. First pipe text arrived 11.7% earlier fresh and 9.7% earlier warm versus 252 in Performance mode on one Ryzen 5 8645HS. In an isolated Phoenix AI preview, first rendered text took 4.383 / 2.161 seconds fresh / warm via the ordinary composer. One automated UI run, no installed application claim. The available [A3 source preview](previews/a3-dp1/) remains separate. No v1 executable is offered.

## Rust-first development direction

Rust v1 builds on DP1. The earlier DP1 headless smoke test delivered first text in 5.07 s fresh and 2.43 s warm. The next priorities are prefill latency and context scaling. Strict tool accuracy remains open.

[A3/DP1 source](previews/a3-dp1/) · [Development roadmap](ROADMAP.md) · [Silicon Lab: DP1 results](https://miraksalama.github.io/silicon-lab/results.html#rust-dp1)

## Research update · 25 December 2026

The local Rust RC12 candidate recorded nine passing worker rows and one Bionic desktop check. Bonsai 4B and full Phoenix AI verification remain open. The scoped LFM filler timings do not establish general chat accuracy. This earlier update describes the published 1.0 line; DP1 is a separate source-only preview and changes no installed defaults.

[Experiments 242–243](https://miraksalama.github.io/silicon-lab/results.html#delivery) · In four matched rounds, a staged worker delivered Qwen text to the Phoenix AI client callback 22.4% sooner than RC12. Full replies finished 6.1% sooner. Qwen scored 5/8 on both builds. This headless test does not verify window rendering or change installed apps.

[Experiments 238–241](https://miraksalama.github.io/silicon-lab/results.html#comparisons) measured faster INT4 streaming, 16-worker attention and two LFM3 projections. Offline dictation under RTX load fell from 1.467 to 0.721 seconds across four synthetic voices. Full-model throughput remains unverified. These tests change no runtime defaults.

[Silicon Lab 227–243](https://miraksalama.github.io/silicon-lab/results.html) · [Windows XRT starter](https://github.com/MirakSalama/xdna-first-gen-is-alive/blob/main/results/234/RESULTS.md) · [Development QA](https://github.com/MirakSalama/xdna-first-gen-is-alive/blob/main/results/rc12.md) · [Credits and licenses](https://github.com/MirakSalama/xdna-first-gen-is-alive/blob/main/results/SOURCES.md)

## Historical Phoenix Core 1.0 runtime

## Ternary Bonsai on AMD XDNA 1

Phoenix Flow selects the resident 225 kernel for 2B and 226 for the larger checkpoints. New profiles must match the reference token, full vocabulary scores and recurrent and attention state before caching.

Phoenix Core, Phoenix AI and Bionic returned identical token IDs on one shared prompt per model. Generation ranged from 5.50–5.55 tokens/s for 2B to 0.61 tokens/s for 27B. These are NPU-only text results with 16 compute tiles. This source update requires the matching checkpoints, runtime and compiled NPU programs.

[Validation results](https://github.com/MirakSalama/phoenix-core/blob/main/Phoenix%20Core/qa/bonsai226/RESULTS.md) · [Bonsai experiments](https://github.com/MirakSalama/xdna-first-gen-is-alive#219) · [Replay the recurrent update](https://miraksalama.github.io/silicon-lab/#226)


## One conversation across Phoenix AI and Bionic

The same LFM3 1.7B model answered a scheduling question and a follow-up identically in the compiled Phoenix AI engine and Bionic’s desktop service. The second turn reused 184 tokens. [Read the validation record](Phoenix%20Core/qa/consolidation-1.0/RESULTS.md).

Version 1.0 publishes the shared text adapter, standalone terminal, desktop integration and local API. The [Bionic pack](https://github.com/MirakSalama/phoenix-xdna1-runtime/tree/main/lfm3-int8) targets one verified checkpoint. This is a source release. Running it on hardware requires the matching models, device programs and local runtime dependencies.

## What happens when you ask a question?

A greeting can run on LFM 2.5 230M using eight tiles. A substantive question moves to LFM3 1.7B on twenty tiles. Follow-ups reuse the resident LFM3 worker. In the [terminal check](Phoenix%20Core/terminal6.py), the host handled a correction, held an oversized prompt, and answered the next question without reloading LFM3.

The CPU handles scheduling, tokenization, I/O and verification. The validated paths run model arithmetic on the NPU. The CPU handles straightforward routing. The optional D1 adviser uses RTX Vulkan for ambiguous requests in the tested configuration. Unsupported models and operations are rejected.

## Where did the time go?

Two tasks in a six-task LFM3 replay contained three copies of the same source. Phase 6 kept one copy of each identical source and text pair. **Total response time fell from 13.869 to 10.149 seconds.** Uncached input fell from 548 to 372 tokens. Peak worker memory was 2,016.6 MiB in both runs.

All six visible answers matched the previous engine. Five met the strict reference wording. One returned “South gate” when the request asked for the direction alone. The tests used a Ryzen 5 8645HS in Performance mode with a warm worker and twelve-token answer caps. The two duplicated inputs accounted for most of the gain. Raw decoding speed and general model quality need separate measurements.

[Review the measurements](Phoenix%20Core/qa/comparison6.json) · [Read the test design](Phoenix%20Core/compare6.py)

## Start without a model

Use Python 3.12 on Windows from the repository root. The report reads saved measurements. The policy tests exercise budgeting, handoffs, autonomy limits and terminal rendering without loading any model.

```powershell
python -B "Phoenix Core/review6.py"
python -m pip install -r requirements-policy.txt
python -B "Phoenix Core/check6.py"
```

## Run on an NPU

This is a **source preview**. A clone alone cannot run hardware inference. The live harness uses AMD XRT, the matching Phoenix portable Python environment, verified model exports, compiled device programs and calibration fixtures. Several paths still refer to the original Windows development layout. The [runtime guide](Phoenix%20Core/README.md) describes those inputs and their locations. Keep the original model and program verification checks enabled.

- [Core and Flow](Phoenix%20Core/) own resident model sessions, scheduling, input validation and XRT partition checks. Text adapters cover LFM 2.5 230M and 350M, LFM3 1.7B, Gemma 4 E2B and the four Ternary Bonsai checkpoints. Separate vision paths cover YOLOv8, LFM2-VL 450M and luma denoising.
- [Phoenix Intelligence](Phoenix%20Core/intelligence.py) deduplicates explicitly sourced evidence and checks the token budget. Guided is the default. Assisted and independent modes require reviewed evidence. No policy can grant new permissions.
- [Local API](npu-openai/README.md) serves text on loopback. The development tests used the OpenAI and Ollama SDKs, OpenCode, llama.cpp in client mode, an LM Studio REST format and the Bionic desktop service. There is no general GGML device backend here.
- [Terminal](Phoenix%20AI/apps/phoenix_terminal/) and [WinUI](Phoenix%20AI/apps/npu_chat_winui/) contain the client changes. [Device work](Phoenix%20AI/experiments/) includes the relevant calibration code, kernel sources and selected fixtures. The host owns test execution and edit approval. Run repairs only in a trusted project.

## Repository scope

This snapshot preserves the sibling project layout so imports and integrity checks keep their original meaning. It omits trained weights, external application packages, proprietary runtimes, generated binaries, personal sessions, raw machine logs and mutable local caches. Some historical QA notes refer to files kept on the development machine. See [publication notes](PUBLICATION.md) for attribution and limits.

## Credits and license scope

Phoenix AI’s initial XDNA 1 chat and dictation work builds on [Abhiram Jayasankar’s Ryzen AI NPU Lab](https://github.com/AbhiramJayasankar/ryzenai-npu-lab/tree/a9531b87b770fd3142164b61254fb6f74fed2d22). The derived XRT submission layer, device-program design, and LFM2.5 model runner remain under [`Phoenix AI/experiments`](Phoenix%20AI/experiments). The [upstream MIT notice](Phoenix%20AI/LICENSES/ryzenai-npu-lab.txt) and the [original Phoenix AI license](Phoenix%20AI/LICENSE) are preserved with that material. This source preview does not grant a repository-wide license. See [publication and attribution notes](PUBLICATION.md) for the scope and upstream references.
