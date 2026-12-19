# 212 · Phoenix Flow request audit and LFM prefill

## Decision

Adopt the existing X8Model.prefill method for the local eight-tile LFM 2.5 230M worker only. No new kernels, release or application edits. Leave YOLO and LFM3 unchanged. The portable app and Bionic remain separate.

## Evidence before execution

Run python -B audit.py here with system Python and NumPy. It reads saved warm resident calls in Phoenix Core/benchmarks/20261218-155323 and lfm3-188. It reconstructs YOLO packet counts from the 208 export and confirms both totals against recorded calls. See audit.json. Residual times include everything outside the timed model path and cannot be assigned to a particular cause. Scheduled buffer sizes do not establish physical DRAM bandwidth.

- YOLO at 640 took 11,987 ms per warm request in the saved pair. A 5% win requires 599 ms. Twenty tiles made 1,642 submissions, 1,309 for 3×3 convolutions. Sixteen made 2,053. Each layout scheduled approximately 4.84 GB in each direction. Each return packet exposes its last quarter as the output region. This is a packing opportunity, but the actual recoverable time is unknown. Convolution 114 has 80 calls on 20 tiles. The first convolution in 210 was too small to justify rebuilding. Next review should isolate time in repeated patch packing, device calls and readback before committing to a different packet format.
- LFM3's nine saved warm requests averaged 6,303 ms, including 310 ms outside measured model work. Even eliminating that entire residual would fall short of 5% in aggregate. This does not rule out savings inside the model or for individual short turns. The first profile check and model hashing are separate setup costs. No new LFM3 or YOLO inference was needed for this audit.
- LFM 230M averaged 751 ms. Removing 37.6 ms required just over 10% of its time to first token. The resident loop selected after every prompt position. On the recorded 23-position inputs, 22 predictions were discarded. The compiled head schedules a 128 MiB table for each such selection. The existing four-position path reduces 23 prompt submissions to eight, including two scalar body steps and the final selection. This uses the fused engine rather than the 210 staged probe.

## Controlled validation

Run python -B compare.py here on AC with an idle NPU. Requires the sibling Phoenix Core, its original portable model and drivers, 066 and 209 dependencies and worker_before.py. The script creates isolated worker variants with the same path adjustment and records per-request results. Performance mode surrounds the batch. The order was original, candidate, wide control, candidate, original. The second pair used reversed case order. Each session loaded once and warmed up separately. The eight-tile path is the verified fastest prior engine. The 16-tile engine has no equivalent batched entry. There is no verified 20-tile 230M adapter in this registry. No CPU or GPU inference fallback.

Results in data-20261218-142630. Across six prompts repeated twice, the candidate won 12 of 12. Mean caller latency fell from 765.72 to 551.80 ms, median paired saving 29.66%, median absolute deviation 2.51 percentage points. Maximum fell from 1,051 to 848 ms. Mean worker time to first token fell from 331 to 117 ms. Decode rates were 69.13 and 70.40 tokens/s for the original blocks versus 68.43 and 68.77 for the candidate. Peak worker working set was 714.22 versus 714.46 MiB, excluding driver allocations. Model loads were 1.21–1.23 versus 1.17–1.21 seconds using existing programs. No cold conversion was measured. The 16-tile control averaged 814 ms and peaked at 955 MiB. The candidate won all six of those comparisons.

All 140 output IDs and stop flags matched across the main comparison. The four archived cases matched their reference IDs. Arithmetic and capital facts were preserved. The sequence error and two capped responses per block remained. These are small, fixed short-prompt samples. No improved answer quality or long-context claim.

Post-change validation used the identical candidate substitution in Phoenix Core/worker.py. Run python -B check.py then python -B check.py lfm from Phoenix Core. Seven offline checks and the profile miss and hit checks passed. See offline.log and smoke.log. The NPU returned to Default and idle.
