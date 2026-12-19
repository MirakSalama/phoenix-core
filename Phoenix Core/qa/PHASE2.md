# Phoenix Core 1.0 Phase 2 validation

## Scope and outcome

The local development build passed 16 offline checks and 21 saved user cases across seven NPU paths. No kernel compilation, parameter search, alternate inference providers or new workload benchmarks. The initial Default mode was restored after Performance-mode validation. The XRT report showed no active partitions at completion.

The controller selects stages from installed, bound programs. The worker checks the permitted program width and confirms PID, assigned columns and mode via XRT. Comparing the decision to the observed partition validates dispatch at column granularity. Individual tile occupancy was not traced. All comparisons use archived outputs. These tests do not establish general model accuracy, a new speed improvement or performance on another host.

## Observations

- LFM 230M passed five cases on eight tiles. The short, long and short history checks used zero, nine and zero adaptive steps respectively.
- LFM 350M passed two native eight-tile fixtures. Gemma passed the short and mixed cases on 20 tiles.
- The four LFM3 turns matched 188's output IDs, stopping behavior, prefix reuse and batch counts. Fresh, live, live and checkpoint processing batched 180, 20, 48 and 36 prompt tokens respectively on 20 tiles.
- Both YOLO full-return digests matched on 20 tiles. The 16-patch and 80-patch denoiser results matched the saved arrays on 20 tiles.
- LFM2-VL passed four questions. The internal bus check supplied reusable vectors. Changing to the dog image invoked the 20-tile encoder and then the eight-tile decoder. Both follow-ups reused the decoder without image submissions.

## Reproduction

From Phoenix Core, retain the existing models, programs, archived results, Python environments and XRT dependencies described in README.md. Run python -B check.py for offline checks. For the device suite, use AC power with an idle Phoenix NPU and at least 3.1 GiB free for Gemma and LFM3. Run python -B validate.py or append just the affected aliases. The suite uses fresh verification profiles and leaves ordinary profiles in place.

The initial offline suite exposed a mocked visual session missing its model field. The corrected fixture exercises the same feature mismatch rejection. See ../phase2-initial.log, ../phase2-offline.log, ../phase2-live.log and phase2-20261219-023938 for the saved reports and verification profiles. No model selection across families or recalibration on new hardware was tested.
