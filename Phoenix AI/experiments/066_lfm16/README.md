# Experiment 066 — LFM 2.5 230M, NPU only

No app or driver changes. Derived from 065 with its 64-position test window. The CPU supplies token IDs, position metadata, buffers and timing. All layers and token selection use the NPU.

## Fix and evidence

The old packing loop omitted HEAD_OFFSET on the right side of a zip. It paired the last layer's start with W_LEN, combining two different layouts and dropping the separate vocabulary segment. The split diagnostic reproduced the timeout on part 2, the final convolution (old-packing.log). Pair consecutive boundaries including the head start and end, and validate the mode and row count of all 16 headers for every segment. With identical compiled NPU programs and only the host packing corrected, split execution completed at 59.044 vs 72.086 tokens/s (split-run.log). Then fused all stages into one submission per token for both engines.

## Results

Four timed 31-step generations per engine, 8/16/16/8 order. 72.565 vs 63.419 tokens/s, 12.6% less throughput on 16. All 150 returned token IDs across seven runs matched including repeated prompts. Five consecutive additional positions had identical 1024-element final hidden states and next IDs, with valid local candidate indices in every tile range. The three short checks scored 1/3 strict, 2/3 by meaning. Both answered 12 with extra text, Paris correctly and the sequence incorrectly. Both explained counting instead of listing the numbers. Agreement measures fidelity, not general accuracy.

## Memory

Experiment 043's eight-stream marker-checked transfer probe measured 36.90 GB/s by the 64 to 256 MiB slope. Weight and vocabulary reads per step (excluding scratch and cache) rise from 459.87 to 473.06 MB. Paired query tiles duplicate key/value projection weights and normalization inputs. Both designs use eight external streams. At the probe rate these reads alone take roughly 12.46 and 12.82 ms vs observed medians 13.66 and 15.59 ms at position zero. The extra bytes alone would cost ~0.36 ms at that rate. Body-only medians were 10.20 and 11.78 ms, with identical outputs. Additional synchronization, shared paths and repeated computation may contribute. This estimate is not a hardware stall counter. Next isolate paired broadcasts and repeated key/value work. Keep the eight-tile default.

## Rerun

Use build.ps1 for all six variants, then the portable Python interpreter with -B compare.py and -B probe.py. The latter reuses 043's compiled probes. For diagnostic stages only pass --split to compare.py. Preserve the recorded outputs before reruns. Fused programs 4 and 5 run the complete token and the body respectively. Split programs 0–3 use layers 0–6, 7–12, 13 and the vocabulary head. Program 0 was reused from 065. See results.json, run.log, memory.json, timings.json and stream.json.
