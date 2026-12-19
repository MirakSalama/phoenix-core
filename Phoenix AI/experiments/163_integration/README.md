# Experiment 163 integration verification

The portable Phoenix LFM3 single-chat NPU path uses 163's 1024-token program. It does not combine with the previous separate prompt accelerator. Four-way shared batches retain the original bank layout. Set PHOENIX_LFM3_INT8=0 before launching Phoenix to use the previous path. No change to model selection, power mode or original weights.

A per-checkpoint .phoenix-cache file stores 1,759,649,824 bytes across two banks and a checksum. Changing model identity, size, modification time, packing source or configuration invalidates the key. Temporary writes are published atomically. Simultaneous first starts may both convert. Write failure permits uncached execution. No conversation state is saved. PHOENIX_LFM3_CACHE overrides the directory for read-only storage.

Bionic side-by-side pack 0.7.1 requires Phoenix portable at the recorded portable.txt location and both verified LiquidAI checkpoints. Select Phoenix LFM3 INT8 (NPU, 1024), LFM3-1.7B-QAD-Q4_0.gguf, context 1024 and one slot. Local deterministic text only. Sampling settings have no effect. Use Auto for tools, other environments or long contexts. Other filenames and explicit larger contexts go to the bundled 0.7 Auto launcher. The original selected pack remains unchanged.

## Evidence and rerun

From Phoenix AI/experiments, use the portable App/runtime/python/python.exe with -B -u for scripts under 163_integration. Model files and XRT must be present. No download required.

- verify.py matched all 286 tensors from the GGUF to Phoenix. See verify.log.
- cache_test.py passed cold, warm, damage, invalidation and unwritable cases. See cache.log.
- check.py created 1 then check.py hit 6 in separate processes, with a writable model folder. For a fresh rerun set PHOENIX_LFM3_CACHE to a new empty directory for both runs. First load 22.366s, cached 1.805s excluding Python startup. All six cached outputs matched all 489 generated IDs from 163_full_int8/data-20261216-165344/163.json. See created.log and hit.log. First sandbox run could not write the model directory and correctly ran uncached.
- Rebuild from runtime-publication/lfm3-int8/stage.ps1 with VS C++ and the 122 final directory. bionic.py tests the staged executable or accepts an installed pack directory argument. Loopback required. Sandbox blocked sockets, local run passed in local.log. Health after 6.74s including both file hashes. Exact 98-token reply and streaming Paris check passed. deploy.ps1 verified 83 files and portable scripts, refusing overwrite.
- Bionic UI discovery, tool use, alternate models and concurrent sessions were not tested. Timings are single load measurements. No public release.
