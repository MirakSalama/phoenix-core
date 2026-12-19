# Phase 5.1 · Local runtime validation

Development build on the Ryzen 5 8645HS. Model math runs on Phoenix NPU1 in Performance mode. CPU duties include process control, model verification, tokenization, network I/O, formatting and output comparison. No GPU or CPU inference backend is available to the gateway. The portable application and installed runtime packs were left in place.

## Scope and evidence

- The original 21 offline checks passed. The development WinUI build completed with zero warnings and zero errors. See offline51.log and build51.log.
- The OpenAI Python client checked discovery, normal chat and streamed replies against saved token IDs and answer text on four trained models. Incorrect keys, browser Origin headers, unknown model names, tool calls and empty transcripts were rejected. LFM 230M and 350M used eight tiles across four columns. Gemma 4 E2B and LFM3 used twenty tiles across five columns. These are the verified Core plans.
- api-20261219-114826 recorded ten LFM3 calls in the same NPU worker, PID 28824. This included the Ollama Python client for chat, streamed follow-up and generate, the LM Studio v0 REST format, the real llama-tokenize executable, a raw completion from its IDs, a stop string and OpenAI legacy completions. The reference conversation returned East entrance and then Karim. No external inference service was used.
- clients-20261219-114745 verified OpenCode and llama-cli --server-base with LFM3. OpenCode returned Paris and the llama.cpp CLI returned East entrance on a separate launch. The API originally exposed a duplicate answer around a closing control tag. The LFM3 chat stream now waits for the desktop formatter's final visible text before sending it. The earlier OpenCode trial with 230M answered France. Its transport worked but its answer failed. This remains a model limitation on that prompt.
- live-20261219-114916 used the actual staged Bionic llama-server executable, a verified LFM3 GGUF identifier and the native INT8 weights. It checked template application, exact response IDs and an SSE follow-up. This is the development pack. The legacy installed hybrid pack was excluded.
- clients-20261219-114509 ran the desktop worker protocol on all four models. The LFM3 conversation and follow-up were independently replayed in live-20261219-113848. The native Windows app was built but the headless checks do not establish visual behavior or extension discovery.
- clients-20261219-115010 confirmed the continuation stop reason, streamed text and generated IDs on the other three workers after forwarding that metadata. api-20261219-115040 then verified that each of those models rejected an oversized prompt and returned the same reference IDs on the next valid prompt in the same process. The NPU finished idle in its original Performance mode.

The session records include XRT column checks, resident PID, provider, Flow plan and power state. Full run metrics are stored under the runs folder named by each QA record. The CLI probes used separate listeners. Simultaneous sessions across applications were not tested. These fixtures establish output parity on those inputs only.

## Rerun

From Phoenix Core with system Python, run check.py without arguments for offline verification. Live runs require AC power, an idle NPU and the existing portable app and model exports. QA dependencies in qa/sdk51 are OpenAI 3.74.1 and Ollama 0.6.5 plus their dependencies. They are not runtime dependencies.

    python -B check.py
    python -Bu validate51.py
    python -Bu clients51.py
    python -Bu validate_live.py bionic winui

Select affected cases by passing model aliases to validate51.py or clients51.py. The latter also accepts opencode and llama. Each live harness enters Performance mode, runs one listener or worker at a time, records results and checks the previous mode and NPU idle state after exit. The development Bionic pack is restaged locally by validate_live.py. The OpenCode harness uses an isolated profile with tools disabled.

## Remaining limits

This is text compatibility through a localhost service and a separate WinUI adapter. There is no general GGML device backend, Ollama daemon plugin, or arbitrary GGUF execution. The development Bionic pack maps only the pinned LFM3 file. The Phoenix AI GUI, installed Bionic client and LM Studio desktop client have not been exercised in this batch. The OpenAI Responses API, tool execution, sampling, images and embeddings are outside these routes. Older launcher files are retained under qa/previous51-* for reference.
