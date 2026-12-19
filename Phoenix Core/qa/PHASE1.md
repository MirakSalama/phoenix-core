# Phoenix Core 1.0 Phase 1 validation

## Scope

Development build for the existing Ryzen 5 8645HS workspace. Validate the integrated XRT paths against archived data. No new kernels, tuning, engine races, model downloads or portable runtime changes. The hardware checks cover the stored cases only. No comparative speed claim.

## Results

Eleven offline checks passed. See ../phase1-offline.log for the final result. The seven original tests also passed before edits in ../phase1-before.log. New checks cover rejecting changed bindings, invalid inputs, an attempted follow-up to an internal verification image and a damaged encoder-to-decoder handoff.

Across the final checks for each path, 21 user requests passed. Internal first-use reference requests are excluded. On each batch, the initial mode was Default, inference ran in Performance mode, and the final mode was Default with no remaining NPU context. The controller checked XRT partitions, worker PID and mode, and the suite checked process exit and zero repeat load time when reusing the same worker. These are partition checks, not per-tile telemetry.

- **phase1-20261218-162431** contains the first batch and the original denoising failure. The two LFM 350M and two Gemma requests matched the 203 and 204 generated IDs including 40-token sequences. Gemma restored the packed banks. The four LFM3 bakery turns matched 188 including live reuse, correction and resumed checkpoint, all 69 generated IDs, cached counts, prompt batch counts and stop flags. Both YOLO images matched the saved 208 raw and decoded tensor hashes.
- In that batch both LFM2-VL images and both follow-ups matched their exact 214 reference IDs. The bus image used the same vectors as the first-use verification and reset its answer state. The dog image used a fresh 909-call projection on 20 tiles. The eight-tile decoder retained 95 and 96 positions for the two follow-ups, with zero additional image submissions and about 305 ms per reply. The cold profile check separately validates the bus vector hash. Same-image reuse and an image change were exercised.
- **phase1-20261218-162707** contains the corrected denoiser check. The initial input copy kept two dimensions per lane where the destination required one packed span. Flattening each lane before dispatch fixed the mismatch. All output values matched the saved 207 small and full arrays, 16 and 80 patches respectively. No full-frame denoising claim.
- **phase1-20261218-162901** supersedes the first 230M checks after enabling native history tiers. Two original 066 prompts plus the 071 short, long and short-again sequence matched 38 IDs including EOS. The 24, 1,149 and 24 position sequence used 0, 9 and 0 adaptive steps. The 4,096-position limit itself was not stress-tested.

The initial batch used a clean temporary profile location under its QA folder. Each targeted rerun used its own new profiles. Only affected paths were repeated. The initial failed record is retained for diagnosis. See ../phase1-live.log, ../phase1-denoise.log and ../phase1-history.log, and each evidence directory's power.json and per-model JSON.

## Reproduction

Run from Phoenix Core with system Python 3.12 and NumPy, psutil, Pillow, ONNX, the portable Python/XRT installation and the original pinned files. Keep the sibling Phoenix AI project, denoiser programs, 204 packed Gemma cache, 214 checkpoint, 215 programs and archived fixtures. The 204 cache must already exist and pass manifest and bank checks. Validation never regenerates it.

1. Run `python -B check.py` offline.
2. Connect AC and leave the NPU free. Allow at least 3.1 GiB available RAM before loading either large text model and sufficient Windows commit space. Run `python -Bu validate.py`. To rerun a subset, append the model aliases, for example `python -Bu validate.py denoise`.
3. Check the exit code, new qa/phase1-* records, and power.json. Each suite is sequential and has per-request worker timeouts. Avoid interrupting mode changes. Per-request data separates worker initialization, inference and caller wall time. Peak working set excludes driver allocations and host controller memory.

## Boundaries

The encoder and decoder use overlapping partitions and separate worker lifetimes. The image worker closes after projection. Only the current image and its live decoder state remain reusable. The local development engine still depends on the pinned workspace and programs, with no CPU or GPU inference fallback. The suite covers functional regression, not new-model compatibility, general accuracy, real-time throughput, full-length contexts or an independent installer.
