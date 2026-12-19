# 188 • Adaptive prompt batching

Use 187 prompt-only groups of four from the exact cursor after fresh reset, live reuse or checkpoint restore. Remove the 256 batching cap within the 1024 context. Reserve the last prompt token for selection. Use scalar steps for tails and fewer than eight eligible positions. Keep the existing snapshot memory limit. No production changes.

## Results data-20261217-165507
Three fresh processes against archived 187 data-20261217-163711. AC Performance before and after turns, NPU only for model math, host layout, tokenization and state handling. Default restored, idle verified. Ten capped turns per run, same inputs and all 526 generated IDs identical to 187 each time. Raw facts 10/10, final segment 9/10 due to the same capped restart. No claim about natural completion, very short tails or the full 1024 boundary.

Median seconds 187 to 188. Active 73.27 to 61.45, including setup 75.26 to 63.41, average first token 4.20 to 3.01. Four initial turns 39.855 to 37.002, five live follow-ups 25.889 to 20.206, one forced resume 7.523 to 4.245. Streamed tokens/s 16.53 to 16.44. Process peak 2016.48 to 2016.61 MiB excluding driver allocations. Each run under 3 GB. 237 to 327 four-position calls, 952 to 544 singles. Of 408 fewer singles, 360 positions were batched and 48 reused via the longer checkpoint. Resume gains include both changes.

Run portable Python -B -u run.py here, then -B report.py data-20261217-165507 substituting the new folder. Keep 187 prompt4.bin and original dependencies, 185 report and 187 archive, warm 163 cache, AC, idle NPU, 3.1 GiB free and 8 GiB commit. Unset ARMS and RESUME. See report.txt and comparison.json in the data folder.
