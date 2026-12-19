# 187 • Skip unused vocabulary calculations during prompt processing

Goal: reduce fresh prompt time while staying below 3 GB and preserving 186 token IDs. No changes to production.

Use the existing 177 four-position program. Derive the final two task groups from the single-position full/body boundary. Verify the opcode suffix, all removed transfer addresses and sizes against the single-position output stage, and unchanged attention reads and writes. Keep the full single-position program for generation. The prompt-only path also skips returning discarded IDs to the host. No time is attributed to an individual component.

One four-position batch removes 171 instruction records and 262,447,104 scheduled weight bytes. For 237 batches this removes 62.2 GB of scheduled reads per ten turns. This is neither RAM capacity nor a hardware traffic counter.

Rerun with the portable interpreter using -B -u run.py here, then -B report.py followed by the new output directory name. Keep 186 prerequisites, 177 binaries and transfers.py, archived 185 and 186 runs, AC, idle NPU and warm 163 disk cache. Leave ARMS and RESUME unset. Performance checked around turns. NPU inference only, host handles layout, state, tokenization and control. Peak Windows process working set excludes external driver allocations. Three fresh workers, 526 generated tokens each over ten capped turns. Archived comparisons were separate batches. Incomplete data-20261217-163327 from an interrupted session excluded. Idle checked and Default restored before restarting.

## Results • data-20261217-163711
Three runs passed. Performance mode, Default restored, idle verified. Median turn totals for 185 combined / 186 / 187 were 69.93 / 76.51 / 73.27 seconds, including setup 75.60 / 78.34 / 75.26. Peak GiB 5.23 / 1.97 / 1.97. Average first token 3.94 / 4.57 / 4.20 seconds. Sum of fresh first-token waits 23.65 / 29.97 / 26.11 seconds. Generation 16.88 / 16.75 / 16.53 tokens per second. Treat small differences as inconclusive. All 187 inputs and replies matched 186 exactly in each run. Raw facts 10/10, final answer 9/10 due to the same capped bakery restart as 186. Four exact matches with 185 combined which scored 10/10. No natural completion claims.
