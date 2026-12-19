# Phoenix Core local API

From this folder run the PowerShell launcher with one model. It uses the existing Phoenix portable Python and the sibling Phoenix Core development project.

    .\start.ps1 -Model lfm3

Choose 230m (default), 350m, lfm3, gemma4 or auto. The auto chat ID is phoenix-auto-npu. It uses 230M for a cold greeting and LFM3 for regular work. Pinned model IDs are in opencode.example.json. Start only one NPU owner at a time. Exit with Ctrl+C before switching to a different model or starting the desktop preview. This development gateway binds to loopback only. By default any local process can call it. To require a bearer key run server.py with --api-key. Browser-origin requests are rejected.

Phase 6 returns the context forecast, selected policy and worker measurements in phoenix.breath. Read /phoenix/status for the active or last request. Use the optional phoenix.evidence field for individually sourced records and phoenix.max_autonomy to cap guidance. See the sibling Phoenix Core qa/PHASE6.md for examples of the rollout and validation limits.

## Client settings

Use http://127.0.0.1:8645/v1 for OpenAI-compatible chat clients. The model list returns the currently selected ID. A local SDK that requires a placeholder key can use npu when authentication is disabled. Streaming and nonstreaming chat are supported. LFM3 chat delivers one complete visible answer in the stream because the decoder can retract earlier text. Raw LFM3 completions can stream incrementally.

For OpenCode, merge the phoenix provider from opencode.example.json and select phoenix/lfm3-1.7b-npu. Use a short custom agent prompt and disable tools, plugins and unrelated model providers. An example of a minimal isolated session is in Phoenix Core/clients51.py. A default coding agent with tool schemas is outside this text API.

Use the root address without /v1 for the Ollama client, llama-cli --server-base and the LM Studio v0 REST endpoints. Ollama routes include tags, show, chat and generate with streamed or single replies. LFM3 also accepts the llama-server template, tokenization and raw completion routes. No Ollama daemon, native GGML inference backend or installed LM Studio extension is required to talk to this listener.

## Limits

One loaded model per process. Phoenix Flow selects the validated NPU plan. Initialization and calibration checks can delay the first request. Inference is serialized. The contexts are 4096 positions for 230M, 1024 for LFM3 and 256 for 350M and Gemma. Allow space for the template, context reserve and answer. Gemma returns at most 48 tokens per call. The default generation budget is 96 before model limits.

Greedy plain text only. Sampling knobs do not change decoding. Tools, images, structured output, embedding requests and unknown model IDs are unsupported. Stop strings trim visible output after generation. Usage counts reflect the model work. No network model downloads or alternate inference providers are used.

Development diagnostics and rerun instructions are in the Phoenix Core qa folder. Programs, native weights and the matching portable app must stay in place. A port conflict should be resolved by selecting another port with -Port and updating the client address.
