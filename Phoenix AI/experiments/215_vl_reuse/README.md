# Experiment 215 — Weight reuse for LFM2-VL 450M

## Verified results

Run data-20261218-151818 compared fresh 214 controls with 215. The 20-tile candidate was fastest on both images. The NPU was idle and restored to Default after Performance mode.

- **20 vision tiles.** Mean image time fell from 21.743 to 9.500 seconds, 56.31% less. Mean first complete answer fell from 22.902 to 10.662 seconds, or from 24.240 to 11.892 including setup. Per image, calls fell from 3,225 to 909 and scheduled traffic from 11.889 to 5.026 GB. Peak vision working set went from 308.00 to 310.81 MiB and decoder peak from 983.38 to 983.98 MiB. Mean cached follow-up went from 303.7 to 304.5 ms.
- **16 vision tiles.** Mean image time fell from 25.151 to 10.934 seconds, 56.53% less. Mean first complete answer fell from 26.307 to 12.087 seconds, or from 27.615 to 13.366 including setup. Calls fell from 3,935 to 1,083 and traffic from 11.605 to 4.791 GB. Peak vision working set went from 307.47 to 309.27 MiB and decoder peak from 983.93 to 983.71 MiB. Mean cached follow-up went from 301.2 to 304.0 ms.
- **Correctness.** Both widths matched the 214 projected arrays byte for byte. All eight candidate answers including four follow-ups matched the references exactly. The cache reset control agreed on all four follow-ups. Offline traffic analysis matched every recorded count. The three largest matrix groups together dropped from 2,808 to 720 submissions at 20 tiles. This test measures the combined changes and cannot assign individual timing gains to each one.

## Question and implementation

Can we substantially shrink the data scheduled by 214 and the number of XRT submissions, preserving the image features and conversation outputs? This standalone test leaves Phoenix Core, the installed programs, weights and experiment 214 unchanged.

- A column used to multiply 16 patch rows by 32 output channels. It now computes 64 by 32. The four tiles apply the same incoming weights to four times as many rows. Each tile holds four 4-by-32 partial blocks in FP32 using 2 KiB of the existing state. Four packets return the results after each completed product. The order of 8-element reductions and final bias and BF16 conversion are unchanged.
- The original packet has 1,024 words. Only three result slices must reach the fourth tile. Move the 192-word trailer to offset 832, freeing enough space for an eight-word header, 64 by 16 inputs and 16 by 32 weights. The last tile adds its own return. Groups of 216 packets per column instead of 144 fit a complete depth-3,072 product in one submission and four depth-768 products. This increases bytes per submission by 50%, so the reduction in submissions alone overstates the traffic savings.
- All other neural operations and the 256-square RGB inputs come from 214. Straight columns, C0 via C1. The vision programs use 20 or 16 tiles. The decoder always uses the same eight-tile NPU binaries. The host handles preparation, row packing, transfers, disk handoff, rotary constants and validation. No CPU or GPU inference or reference features in full runs. CPU arithmetic in verification only compares recorded outputs and computes statistics.

## Method and limits

Use the existing 214 frozen reference and archived projected tensors. On AC with the NPU idle, request Performance and verify partitions and mode using 214's worker checks. Gate both layouts on exact bytes for patch projection, block one and the isolated projector. Run both versions on bus then dog, reversing the order for dog. Compare projected vectors to the 214 archive and greedy IDs to the BF16 and FP32 references. Ask whether each subject is a vehicle both from the retained conversation state and by replaying the prefix with the saved image features. Require identical answers.

Timings use the 214 definitions. Vision includes packing, submissions and readback. Active time adds the completed first text response. Cold stages also include initialization of both workers, with OS file cache uncontrolled. Process launch, runtime audits and host file preparation are excluded. Worker peaks are process working sets, reported separately because the two processes run sequentially. Driver allocations are excluded. Byte counts use each full submitted input and returned output including unused slots. No physical DRAM counters were collected. Two photos and four short answers at each width allow a regression check only. They do not measure general vision accuracy or sustained token throughput.

## Files and reproduction

Keep the 214 folder and its model, fixtures, compiled programs, reference records, portable Python, IRON and XRT as described in its README. No new downloads needed.

1. Use existing binaries, or run `python -B prepare.py` then `./build.ps1`. The generator uses 214's source, the local product kernel and the measured build's 6,216-byte stack reservation. The linker checks eight selector entries and the original four exponential coefficients. The first linker diagnostic is retained in original-link.log. The compiled partition readback is in verified.json.
2. Run `python -Bu compare.py` in this directory for one paired batch. Do not interrupt power changes. Each invocation saves a new data directory with worker logs, feature arrays, partition records, conversation JSON, power restoration and results.
3. For offline verification use `python -B compare.py data-20261218-151818`, then `python -B traffic.py data-20261218-151818`. The latter derives dispatch counts independently from layer shapes and transfer lengths and checks them against the worker measurements. Use a different data directory when inspecting a rerun.
