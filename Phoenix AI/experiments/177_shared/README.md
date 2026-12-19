# 177 · LFM3 1.7B on XDNA 1

Goal: remove the two repeated matrix transfers and speed up direct generation. No changes to Phoenix or Bionic production programs.

Yes. The 20-tile NPU now reads the first two large matrices of each LFM3 layer once for up to four positions. Each position still has its own values. Attention and short convolution update in sequence. A four-position call dropped **1.078 GB of repeated matrix reads** from the compiled schedule. Total scheduled weight reads fell from 2.849 to 1.761 GB. This is a program count per four-position call, not a physical RAM measurement or a saving on every token.

The first version reached **15.41 tokens/s** but made single-position checks slightly slower. **177.1** uses a single-row calculation when there is no guess to verify and precomputes where the matrix starts. It reached **16.02 tokens/s**, versus **14.58** on 176 and **14.24** on 163 in this comparison. All six replies ended naturally, passed the fact checks and matched all 489 reference tokens. Generation alone covers 483 intervals after the first token of each turn.

**Where the time went.** Of the 2.98 seconds saved during generation versus 176, about 2.92 came from checks of three or four positions. The 267 single-position calls went from 20.03 to 19.98 seconds. That difference is small enough to be run variation. First-token waits absorbed nearly all the savings. Total time across six turns was **97.78 s** versus **97.82 s** on 176 and **95.35 s** on 163. The 30 tokens/s target remains open.

One run per method in Performance mode. 177.1 reused the 163 and 176 measurements from the first batch. Each new image ran both with and without prediction. All model calculations ran on the NPU.

## Method

- 163 uses eight tiles. 176 runs the original 174 program. Both new programs use all five columns for distributed projections. Eight input lanes feed the same signed-byte weight layout. No additional model. The host prepares buffers, chooses drafts from earlier text, dispatches NPU work, commits verified prefixes and scores results.
- 177 uses one input load on a single row, still using the wide operation. 177.1 takes the single-row operation from 164. In both, the first projection sees all rows before per-position updates. The output projection consumes all causal results together. Each convolution checkpoint is preserved until commit. Cached attention values beyond the accepted prefix are masked. Separate direct runs turn prediction off.
- 163 and 176 ran once in data-20261216-164755. Its program subfolder contains the initial 177 sources and binaries. Root sources and binaries are 177.1, measured in data-20261216-170115 with the earlier control files, recorded by controls.json. The early smoke check is probe-20261216-164646. Both full runs restored Default and confirmed the NPU was idle. See programs.json for hashes. For readability the raw score files call each current candidate 177. The combined CSV distinguishes the two.
- In each batch the direct and predictive arms alternate order by conversation. The input, greedy answer, natural stops, facts, draft source, pass shapes and accepted counts are checked offline. The state test includes a rejected suffix and verifies attention, convolution and choices against serial execution. This is a small matched test with one measurement per arm. Variations across batches can affect timings.
- Same-prefix median latency across eight samples at each width of 177.1 was 65.94, 78.23, 86.69 and 97.17 ms. Gemini independently estimated 25.93 seconds from these medians and the observed call mix. The sum of actual timed stream calls was 30.15 seconds, with 19.98 seconds in single-position work alone. The whole 30 tok/s budget is 16.10 seconds. The same-prefix probe understates conversation costs. No conclusion about physical RAM saturation follows from these timings.
- Single fallback median was 75.26 ms on 176, 77.01 on 177 and 74.43 on 177.1. With all predictions off the two candidates streamed at 12.89 and 13.27 tokens/s. The best control for full elapsed time was 163. Peak working sets were about 2,340 MiB across all programs. No verified memory-capacity saving. 

## Reproduce from this folder in PowerShell

Requires the Phoenix portable Python and local LFM3 model, 150/158/163/164/171/174/175/176 dependencies, AMD XRT, pinned local IRON toolchain and VS build tools. Use AC power, idle NPU and at least 3.1 GiB available RAM plus 4.5 GiB commit headroom. The launcher temporarily selects Performance.

```powershell
$py = (Resolve-Path '../../dist/Phoenix-AI-Portable-win-x64/App/runtime/python/python.exe').Path
# Skip compilation to use the saved program.
./build.ps1 west east join
& $py -B transfers.py
& $py -B run.py --probe
& $py -B run.py
& $py -B report.py
```

For the historical comparison, leave the two dated folders in place. Run `& $py -B combine.py data-20261216-170115` to read the original logs without running the NPU. The recheck used `run.py --controls data-20261216-164755` to rerun only the candidate. To reproduce the first version, use its archived source files in a sibling directory directly under experiments, keeping generated outputs separate. Rerun transfers.py before comparing layouts. The script checks the compiled addresses and sizes for every weight transfer. The combined CSV uses ms for call medians, MiB for peak process working set and seconds for elapsed and average first-token wait.
