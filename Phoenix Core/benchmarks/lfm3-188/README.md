# LFM3 resident comparison

Run python -B benchmarks/lfm3_compare.py from Phoenix Core to create a new timestamped record. Leave the NPU idle, connect AC and allow at least 3.1 GiB free RAM and 8 GiB available commit. Retain the portable runtime, pinned assets in lfm3-188.json, converted INT8 cache, original 188 dependencies and experiments 115 and 158 fixtures. The optional folder argument reuses a control if present. Use a fresh folder for independent trials. Run python -B check.py for offline coverage.

One fresh 188 control and one Phoenix Core session ran on the same device in Performance mode. Both used the cached 163 weights and the full five-column partition. Model arithmetic ran on the NPU. Host work included tokenization, memory staging, checks and timing. Original mode restored to Default, no remaining NPU contexts. All seven offline tests passed.

Ten capped requests, four fresh, five live and one checkpoint restore. All input digests, 526 output IDs, reply texts, stop flags, prefix sources, reused token counts and 327 four-position prompt batches matched. The fresh control also matched archived 188 IDs. Each resident turn used one PID and only the first loaded weights. This demonstrates parity on fixed responses, not unrestricted completion or general quality.

- Matched request timing including tokenization and model work went from 66.255 to 65.941 seconds. Mean first generated token from 3.075 to 3.077 seconds. Stream rate from 14.53 to 14.67 tokens/s. One pair does not establish a speedup.
- Worker load 2.61 to 3.01 seconds. Peak working set 2016.30 to 2016.34 MiB, final resident 1880.39 MiB. Excludes controller and driver.
- Cold-profile caller time 80.60 seconds including 3.65 seconds planning and 4.00 seconds reference inference. The original control has no identical caller timer. Its log creation to metrics write spans approximately 71.37 seconds on the original filesystem. That estimate includes worker startup and checks. Neither measure includes switching from Default to Performance. Nine subsequent resident calls took 56.73 seconds including wrapper work versus 53.94 seconds inside the worker. Profile reuse was subsequently verified by inspection only.

See comparison.json, resident.json, 188-1.json, control.log, power.json and offline.log. No application release or new kernel.
