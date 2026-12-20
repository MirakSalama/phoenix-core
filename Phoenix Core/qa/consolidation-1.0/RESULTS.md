# Phoenix Core 1.0 validation on AMD XDNA 1

20 December 2026 · Windows · Ryzen 5 8645HS · Performance mode

## Did the two applications agree?

Yes, on both turns of a synthetic installation scheduling task. An outdated instruction gave the north entrance. The updated instructions approved the east entrance and named the technician. Both the compiled Phoenix AI engine and Bionic's desktop service returned **East entrance**, then **Karim**. Each answer ended naturally within 32 tokens.

The test used Bionic's bundled CLI and loopback API. We checked the desktop listener, model identifier, process ancestry and per-request Core records. Bionic launched the server and its Python workers. The same NPU worker handled both requests, using a 20-tile prompt stage and reusing 184 tokens on the follow-up. We restored the previous GGUF runtime, unloaded the test model and stopped the test listener. The graphical chat panel was outside this check.

## Integration coverage

The [sanitized results](summary.json) cover 16 integration groups and 60 NPU calls including internal checks. The two desktop-service turns were a separate follow-up. The offline suites passed 21 and 14 checks.

Four text models were checked against their own expected outputs across the desktop bridge and compatible API formats. Generated IDs were compared where exposed. Terminal checks included a correction. Bionic supports only the verified LFM3 checkpoint in this pack. Matching depends on the model, full messages, tool evidence, response budget and stopping rules. These checks establish consistency on the tested inputs. They do not measure general accuracy or a speed gain.

## Reproduction

For the portable offline tests, see the [repository guide](../../../README.md). Live checks require the developer workspace, local fixtures, pinned dependencies, a built portable app, its Core marker, model weights and device programs. Keep one NPU owner active. The public tree excludes those large artifacts and private logs.

From the Phoenix Core source directory, run check.py and check6.py with Python 3.12. Build qa/consolidation-1.0/Probe.csproj in Release with .NET 10. The integration runner is qa/core-parity/review.py. Its optional cases include installed-bionic and packaged. Run desktop_reference.py for both full answers.

For bionic_desktop.py use a dedicated test installation on AC power with Bionic open, models unloaded, server stopped, loopback port 1235 and the original 0.6.1 GGUF selection. Set BIONIC_LMS_CLI to Bionic's bundled CLI and BIONIC_APP_DATA to its desktop data root. Set BIONIC_MODELS to the LiquidAI model directory. This check briefly switches engines and starts the loopback listener. Check the restoration report before resuming other work. If interrupted, unload only the QA instance, stop the test listener, select the prior runtime and verify the previous power mode.
