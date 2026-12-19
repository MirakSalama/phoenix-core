# 213 · YOLOv8 compact return on XDNA 1

Keep the existing Phoenix Core engine. A smaller final return is lossless here, but fails the 5% full-image threshold at all three widths. The result narrows the search to other costs. It does not isolate compute, host staging, ingress or synchronization.

## Implementation

The first three tiles per column keep the original packet. The last tile combines the first three 256-byte answers and its own 256-byte slice, returning only 1 KiB instead of 4 KiB. The original input and 208 math.cc are unchanged. The normal 16 and 20 controls call Phoenix Core vision.Engine directly. Eight uses a new two-column build of the original full-return chain, not an existing production layout. Five columns use the existing C0 relay via C1. The linker checks the last row at 0x8400 after the output FIFO shrinks. The original failure log is preserved.

## Evidence

Run data-20261218-143405. AC, Performance, verified XRT worker, partition and power surrounding every group. Default restored and NPU idle. One bounded run, six matched 640-square inputs per width. Each half uses three images in a single resident process. Current then compact for the first half and reversed for the second. Model arithmetic on NPU only. Time includes host packing, intermediate tensor rearrangement, NPU calls and box decoding. Excludes model load, file input, camera, NMS, validation and output writes. Memory is peak process working set excluding separate driver allocations.

- 20 tiles, 1,642 calls. Mean 11.598 to 11.517 seconds. Median paired savings 0.69%, five wins. Peak 250.39 to 248.55 MiB.
- 16 tiles, 2,053 calls. Mean 14.489 to 14.286 seconds. Median paired savings 1.79%, three wins. Peak 249.23 to 247.27 MiB.
- 8 tiles, 4,051 calls. Mean 27.868 to 27.079 seconds. Median paired savings 2.49%, six wins. Peak 246.26 to 245.68 MiB.

All 18 pairs matched exact raw plus decoded tensor digests and decoded arrays. All widths agreed. Five images also match 208. Banana is additional to that benchmark. All seven expected class presences at 0.5 confidence were found. No claim on precision, recall, localization accuracy or mAP. Each program's transfer lengths were checked directly. The 20-tile path scheduled 9.685 to 6.053 GB per image including both directions. This is not a measurement of physical DRAM traffic. More than halving the number of calls from eight to twenty also increases compute width, so causal attribution requires stage timing.

## Rerun

Use this directory with the original 208 assets, current Phoenix Core vision.py, local portable Python, system Python with NumPy, XRT, IRON and VS build tools. Existing program binaries can be reused. Rebuild if needed with ./build.ps1 from PowerShell. With AC connected and the NPU idle run python -B compare.py then python -B verify.py followed by the new data directory name. See trials.log, summary.json, verified.json, power.json and per-group outputs. Retain the compiled artifacts, scripts, logs and cache during development.
