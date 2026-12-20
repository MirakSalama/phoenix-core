# Bonsai resident integration — deployed NPU checks

Core Session, Phoenix AI portable LocalEngine via Probe.dll and the installed Bionic Bonsai llama-server via loopback. No UI automation or settings changes. Windows host orchestration with NPU-only inference in Performance mode. XRT verified worker PID and columns 1–4. Each batch restored its incoming power mode.

Each client started a new worker. Same chat input and 20-token limit. Match exact visible text and IDs. Compare worker time and decode rate with a 5% max-to-min tolerance within each model. Decode excludes first token and counts a generated stop ID when present. Times exclude worker setup and client transport. Load includes weight verification and any first-use kernel check. Peak MiB refers to the worker process.

| Model | Client | Kernel | Verified profile hit | Load s | First s | Response s | Decode tok/s | Peak MiB |
|---|---|---|---|---|---|---|---|---|
| 2B | Core | 225 | False | 2.543 | 4.331 | 6.854 | 5.548 | 1011.7 |
| 2B | Phoenix AI | 225 | True | 2.188 | 4.318 | 6.858 | 5.513 | 975.9 |
| 2B | Bionic | 225 | True | 2.127 | 4.325 | 6.868 | 5.504 | 976.5 |
| 4B | Core | 226 | False | 3.665 | 12.678 | 19.901 | 1.938 | 1828.4 |
| 4B | Phoenix AI | 226 | True | 2.882 | 12.656 | 19.880 | 1.938 | 1807.0 |
| 4B | Bionic | 226 | False | 3.392 | 12.635 | 19.856 | 1.939 | 1827.2 |
| 9B | Core | 226 | False | 5.282 | 16.201 | 25.451 | 1.514 | 2668.1 |
| 9B | Phoenix AI | 226 | True | 4.438 | 16.179 | 25.426 | 1.514 | 2647.4 |
| 9B | Bionic | 226 | True | 4.369 | 16.148 | 25.414 | 1.511 | 2647.4 |
| 27B | Core | 226 | False | 16.289 | 40.710 | 63.533 | 0.613 | 8360.9 |
| 27B | Phoenix AI | 226 | True | 13.586 | 40.827 | 63.743 | 0.611 | 8360.1 |
| 27B | Bionic | 226 | True | 13.416 | 40.848 | 63.804 | 0.610 | 8360.4 |

## Direct Core regression checks

Matched all recorded output IDs including stop IDs. 2B references come from 225. Other references come from 226. Short tests have just two timed decode steps. The continued correction carries the previous output ID and cached conversation.

| Model | Input | IDs | Archive tok/s | Current tok/s | Reused positions |
|---|---|---|---|---|---|
| 2B | answer | 15 | 4.931 | 5.548 | 0 |
| 2B | short | 3 | 5.593 | 5.621 | 0 |
| 4B | short | 3 | 2.018 | 2.006 | 0 |
| 4B | correction | 4 | 1.963 | 1.957 | 7 |
| 4B | primes | 16 | 1.980 | 1.988 | 0 |
| 9B | short | 3 | 1.550 | 1.567 | 0 |
| 9B | correction | 4 | 1.543 | 1.545 | 7 |
| 9B | primes | 16 | 1.547 | 1.543 | 0 |
| 27B | short | 3 | 0.633 | 0.640 | 0 |
| 27B | correction | 3 | 0.619 | 0.623 | 7 |
| 27B | primes | 16 | 0.624 | 0.631 | 0 |

One shared chat per model and client. No statistical equivalence or general model quality claim. Full score and state verification applies to the calibration token. The application comparison checks generated IDs and text.

## Test method

Each worker received the same request to list the first five primes, separated by commas, with no explanation. All twelve returned 2, 3, 5, 7, 11 with the same 14 visible token IDs. Times are single measurements. The tests exercised the compiled desktop engine and installed backend directly without opening windows.

The test scripts in the parent folder require the development workspace, installed adapters and compiled device programs. The included fixtures contain only the token IDs and rates for synthetic tests. The verifier reads per-run files. Raw logs and generated profiles stay local. The first sandboxed Bionic loopback check timed out. The successful check ran with local loopback access.
