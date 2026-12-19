# 211 — LFM 2.5 230M dedicated input and output ports

Question: does reserving two XDNA ports and their memory tiles for returns speed up alternating groups of eight? Comparison is the same BF16 vocabulary projection probe as 210, using the saved final hidden vector from 209 and the trained embedding table. No normalization, selection, other layers or generation timed. Inference arithmetic on Phoenix NPU1 only. Host prepares and transfers buffers and checks. Performance confirmed by each child, original Default restored.

## Routing

For split, logical ports 0,2 each use two DMA channels to corresponding input memory tiles. Logical 1,3 have only outgoing channels from their two output memory tiles. The Windows partition uses physical columns 1 through 4, so inputs are 1,3 and outputs 2,4. These are NPU interface ports, not independent physical DRAM channels. Shared uses one input and one output channel on each of the four interfaces. Compiled flows are captured in the route files and shim BD directions checked from the instruction streams. Each input memory tile splits stripes to upper workers. Even weight packets compute upstairs, odd packets are queued and relayed downstairs. Each bank owns half the rows. Return FIFOs carry upper results down for ordered interleaving with lower outputs. Depth-two queues allow concurrent fill, compute and drain. No global eight-tile barrier or hardware trace of overlap. Lower packets still pass through upper workers. The distinct four-at-a-time staircase was not tested. The original 210 concurrent double-buffer path uses eight bidirectional lanes and different forwarding, so shared is the closer control.

## Recorded results

Two mirrored blocks (original, shared, split, split, shared, original), one warmup per mode per block, ten timed projections per configuration and ten marker-only passes. Medians include host staging into device buffers and readback but exclude one-time layout packing, file access, verification and model load. Same 16 launches and scheduled 134,742,016 bytes in, 1,052,672 out per sweep.

- 210 double-buffer control: 18.248 ms elapsed, 8.267 ms inside XRT calls, 18.162 ms marker path.
- Shared ports, alternating eight: 19.590 ms, 9.463 ms inside XRT, 19.890 ms marker path.
- Dedicated two in and two out, alternating eight: 21.571 ms, 10.065 ms inside XRT, 20.682 ms marker path. Block medians 22.360 and 20.547 ms versus 19.572 and 19.608 ms shared.

All 65,536 FP32 scores bit-identical to the 210 reference on every math pass. Markers checked on both packet halves. Worker peak about 370 MiB for both new plans vs 292 MiB for original; both new tests retain original and reordered inputs, so this is a harness effect. Output reservations did not pay off here. The traffic ratio is scheduled bytes, not a physical bandwidth measurement. Extra hops and port placement change together. No model-wide or general vision conclusion. No change to production or cached decisions.

## Rerun

Use the existing 209 and 210 saved fixtures and portable Python. In this folder run build.ps1 with the installed IRON toolchain, python -B run.py, then python summary.py. Keep the compiler cache for checking the final images against the routes. Archive runs before a repeat. Worker timeout 32 seconds per process. Logs, raw timing, markers and XRT reports stay under runs. The CPU never calculates the reference projections.
