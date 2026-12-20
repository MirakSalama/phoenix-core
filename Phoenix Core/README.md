# Phoenix Core 1.0 · Local production consolidation

Phoenix Intelligence adds pre-dispatch context forecasts, bounded worker handoffs and evidence-based autonomy to text chat. See qa/PHASE6.md for the architecture, limits, review gate and live checks. Guided mode remains the default. Use the sibling npu-openai/start.ps1 with -Model auto for a local listener and Start Core Terminal.cmd for the terminal. Use one NPU owner at a time.

Run from this directory on the Ryzen 5 8645HS development laptop with system Python 3.12, Pillow, NumPy, ONNX, AMD XRT and the existing Phoenix portable Python. Keep the portable model links, packaged programs and experiment directories in place. The source snapshot omits model files, binaries and the local installation.

The same Session and CLI now cover LFM 2.5 230M and 350M, LFM3 1.7B, Gemma 4 E2B text, YOLOv8, packed luma denoising and LFM2-VL 450M. Only verified exports and fixed paths are supported. All model arithmetic runs on the NPU in Performance mode. The host selects programs, tokenizes, resizes and packs input, transfers data, prepares constants, decodes output and checks results. There is no alternate inference provider.

## Local Bonsai text support

Use the Phoenix AI portable app in Manual mode with NPU selected. Under Chat model,
choose Bonsai 2 (2B, 4B or 9B) or Bonsai 2.5 (27B). The same four verified PTQ1_0
files already in the Bionic library are shared. In Bionic choose **Phoenix Core
1.0 · Bonsai NPU** as the GGUF backend, then load the matching text model. Switch
back to the previous runtime before opening unrelated models. Keep one NPU
session open at a time. Greedy text only, 1,024 positions including history
and output. Long prompts can take minutes. Image projections and tools are unsupported.

All three clients load bonsai_core.py from this workspace. Keep the numbered
Phoenix AI experiment directories and XRT programs in place. The 2B model
uses the 225 resident layer engine. The 4B, 9B and 27B models use 226's
fused recurrent update and vector transforms with 225's weight layout.
The Windows host packs weights and schedules work. Inference runs on the
NPU using 16 compute tiles and smaller eight-tile auxiliary programs.

Each worker verifies the checkpoint. On a new program, model or hardware
profile, Core runs one calibration token, reads back the device state and
checks the selected ID and a digest of all vocabulary scores, recurrence,
convolution history and attention state against the pinned reference.
A mismatch stops loading. Only the verified schedule is cached on disk.
The conversation starts empty and model buffers remain resident per worker.
Restart an existing model session to load a new engine revision.

Flow reports the selected kernel in its Bonsai stage. Older workspace
installations missing the resident programs retain the earlier 219–221 NPU
optimizer. Run metrics include synchronization and worker setup separately.
See qa/bonsai226.py and qa/verify_bonsai226.py for the deployed parity tests.

## Experiment 218 routing

Phoenix AI and the guided Core terminal use the CPU to handle clear source choices. Ambiguous requests go to D1 Omni 600M on RTX Vulkan. This optional decision step runs separately from answer generation on the NPU. The desktop keeps its decision-router setting. To disable D1 in the Core terminal, set PHOENIX_CORE_D1 to 0 before starting it. The terminal can flag a need for live sources but has no automatic browsing permission.

Plain API requests keep their existing behavior. Clients that need source selection can POST to /phoenix/route with text and routes, or include phoenix.routes in a chat request for a routing report in phoenix.routing. Use local plus any available sources from web, page, documents and memory. Call the separate route endpoint before retrieving evidence. A chat request with routes still generates a local answer. Existing listener access controls apply. See qa/218-integration/README.md for validation.

## Model admission and calibration

Supply a local file as the model argument. Core recognizes installed aliases, byte-identical copies of the text and visual safetensors exports and the verified YOLO graph. It checks exact model and program bindings. Inspection reports an approximate worker RAM peak from saved QA. This excludes controller and driver allocations. The reported peak for a compatible new BF16 checkpoint uses the native model as a proxy.

The exact 072 LFM2.5 230M Q4_K_M GGUF uses its own weights. The original loader checks the architecture and converts the 132 tensors to BF16 on the host during loading. All inference runs on the eight-tile NPU path. The existing LFM3 QAD Q4_0 GGUF serves as a verified identifier for the companion native LFM3 INT8 weights as in the original Bionic adapter. Other GGUFs fail closed.

    python -B engine.py "../../BionicData/models/LiquidAI/LFM2.5-230M-GGUF/LFM2.5-230M-Q4_K_M.gguf" "What is the capital of Italy?" --limit 24

For another local BF16 checkpoint with the exact LFM2.5 230M tensor names, shapes, layout semantics and native tokenizer, provide a trusted sibling file named <stem>.phoenix.json. Required fields are architecture (lfm25-230m), sha256 (file), tokenizer_sha256 (native tokenizer), prompt (one user message) and expected (2–32 greedy token IDs including terminal ID 7 if emitted). Supply independent reference IDs. Tensor shapes alone cannot verify training, semantics or quality. No model-supplied code is executed. A new BF16 derivative still needs a live check with its own reference.

On first use of an imported 230M file, Flow replays only its reference, alternating the order of native batched and scalar prompt processing across five pairs. Every output must match exactly. The scalar path must win every pair and save at least 5% median time to first token with a margin above three median absolute deviations. Otherwise Core keeps native batching. Flow caches the paired timings by checkpoint, reference, device, driver, sources and program bindings. A matching profile skips the comparison on reopening. Profile reuse does not eliminate weight conversion on process restart. Keep a Session open to avoid reloading. Original adapters continue using their saved width decisions. No search over new kernels or tile layouts occurs.

## Running the consolidated engine

The regular portable Phoenix AI app and its terminal use Phoenix Core for supported NPU text chat when the App directory contains the phoenix-core-1.0 marker. Keep the sibling Phoenix Core workspace and portable runtime in their current relative locations. The terminal starts a local worker on demand. Setting PHOENIX_CORE_PORT selects an existing gateway instead. The separate preview launcher sets PHOENIX_CORE_HOME explicitly and restricts manual selection to the NPU. The regular app retains explicit CPU and GPU choices.

The shared client normalizes text messages and caps each chat request at half the model context. Match the full transcript, including system messages, model, reply budget and stop rules for reproducible results. Auto greeting selection no longer depends on which model is warm. The guided terminal adds context and requests a short response. The desktop can request continuations.

The sibling npu-openai launcher serves OpenAI, Ollama and LM Studio compatible text requests. LFM3 also supports llama-server token and completion requests. Only clients of one listener share its resident worker. Close the desktop NPU session before using an independent listener, standalone terminal or Bionic pack.

The workspace-dependent Bionic pack Phoenix Core 1.0 · LFM3 NPU was tested alongside the older packs on the development machine. It supports the verified LFM3 QAD file only. It maps this file to native INT8 weights and excludes the older hybrid fallback. Existing Bionic selection remains unchanged. The server was tested directly. See qa/consolidation-1.0/RESULTS.md for validation and rollback.

## Use

    python -B engine.py lfm --inspect
    python -B engine.py lfm "What is the capital of France?" --limit 16
    python -B engine.py yolo "../Phoenix AI/experiments/208_vision_calibration/bus.jpg"
    python -B engine.py yolo --inspect
    python -B engine.py lfm350 "What is the capital of Egypt?"
    python -B engine.py gemma "Name one river in Egypt."
    python -B engine.py vl "../Phoenix AI/experiments/208_vision_calibration/bus.jpg" "What vehicle is this?" --resident
    python -B engine.py denoise "../Phoenix AI/experiments/207_phoenix_core/examples/small.npy"

The first argument can also be the installed model path. The existing 230M and YOLO recognizers still accept equivalent files. Supply up to eight requests per call. The Python entry point is engine.run(model, inputs, limit=16). Results are JSON compatible. Standard error carries power transitions.

## Phoenix Flow

Flow runs automatically inside Session and engine.run. You select the model or supply its recognized path. Flow classifies each prepared request, checks the saved evidence and selects the NPU program and tile count for each stage. It never races kernels on user input. Unknown models and unsupported layouts stop dispatch.

    python -B engine.py gemma "Describe a solar eclipse." --inspect
    python -B engine.py vl "../Phoenix AI/experiments/208_vision_calibration/bus.jpg" "What is this?" --inspect

Inspection with inputs previews the user stages from an empty session. It checks the installed model and prepares the input without starting an inference worker. It excludes internal reference work. A real first call may reuse the reference image. Each returned row includes a flow object with workload, scenario and ordered stages. These show the actual user path, including prefix selection, batching or history mode where the resident worker reports it. The top-level tiles value remains the profile width. For visual requests use the row stages to distinguish image and text work.

- LFM 2.5 230M uses the eight-tile winner from 209, the batched prompt path from 212 and adaptive history reads from 071. The 350M adapter keeps its own verified eight-tile program from 203.
- LFM3 uses the 20-tile shared INT8 path from 188. Flow checks the exact token prefix to reuse live state, restore a compatible checkpoint or start fresh. With at least eight eligible positions it fills groups of four, reserving the last prompt token for selection. A resume request cannot force a stale prefix.
- Gemma uses 207's short or mixed prompt class at the 64-byte UTF-8 boundary. Denoising uses the small or full class for 16 or 80 patches. Both models keep 20 tiles in both classes under the original paired selection rule. Patch count and tile count are independent.
- YOLO uses 208's 20-tile full-return program. The compact return in 213 missed its acceptance threshold.
- LFM2-VL uses 215's 20-tile encoder for a changed image, then switches to the eight-tile decoder from 214. Both archived scenes must agree across versions and widths. A matching image starts a new question with the same vectors. A follow-up continues the existing dialogue. Neither needs the encoder again.

Results are specific to these exports and programs. Flow keeps a compatible worker resident across a batch. It does not infer a universal tile count from model size or switch between unrelated models.

## Resident mode

    python -B engine.py lfm --resident
    python -B engine.py yolo --resident
    python -B engine.py lfm3 --resident

Enter a prompt or an unquoted image path per line. Each reply is one JSON line. Use /quit or EOF to release the model and restore the original power mode. The Python API is a context manager.

    from engine import Session
    with Session("lfm") as model:
        print(model.run(["What is 7 plus 5?"])["rows"][0]["text"])
        print(model.run(["What is the capital of France?"])["rows"][0]["text"])

The first request acquires the device. Use one session at a time because the programs share an NPU. The worker keeps model state while idle. Ordinary text and detection batches are independent. Each response reports worker PID, load time, process memory and profile state. An error ends the session. Close it to release memory and the power lease. No network listener is started.

## Phase 1 adapters

The pinned phase1.json manifest connects the new paths to their recorded NPU programs and reference outputs. A cold verification profile runs a known input before accepting results. Invalid weights or binaries stop dispatch. The device workers use the local portable interpreter. Keep the matching Phoenix AI experiments and model folders in place.

- lfm uses 212 batched prompt processing and the 071 native history optimization. The 230M engine uses 64, 256, 1,024 and 4,096 position tiers. It shortens eligible answer-time history reads after 256 positions. Plain prompts reset state. Session.ask or a list of messages supplied in a dictionary to Session.run can reuse the exact live prefix. The CLI keeps plain lfm inputs independent. lfm350 uses 203's eight-tile 350M programs with 64 and 256 position tiers. Account for chat formatting and the engine's context reserve when specifying answer limits.
- gemma loads the existing 204/207 joined INT8 banks and verifies their checksums while reading. Retain the packed cache in 204_gemma_int8/revisit/cache and the source checkpoint. Missing or corrupt banks stop loading. The 20-tile text path has a 256-position context, with a maximum output request of 48. It retains the known accuracy limitations of the original Gemma path.
- denoise accepts a local .npy file with 16 or 80 signed INT8 patches of shape [4,16,16] per patch. Use pixel-unshuffled 32-square luma minus 128. The returned patches field contains unsigned center outputs of shape [4,8,8] per patch. This is 207's trained Q34 patch operation. The caller owns full-frame tiling and reassembly.
- vl uses 215's 20-tile image path and the 214 eight-tile decoder. Start with an image and a question. Each subsequent resident input line asks about the same image. The Python API also accepts a replacement image.

    with engine.Session("vl") as model:
        result = model.ask("What do you see?", image="photo.jpg", limit=16)
        followup = model.ask("Is that a vehicle?", limit=12)

The batch form accepts a dictionary with image and prompt for each new question. A plain string continues the active visual discussion. Images are resized to 256 by 256 RGB. Include the 64 image positions, chat markers, prior dialogue and requested answer in the 256-position limit. The encoder closes before opening the overlapping text partition. The 128 KiB image embedding passes through a temporary local file with digest verification. Only the latest image is cached in the decoder. A follow-up reuses its live prefix. Supplying the same resized image explicitly resets the conversation while reusing its vectors. Changing images replaces the worker and loads the new encoder and decoder. Reported peak memory is the larger worker peak and excludes drivers and controller. The columns field describes the final worker, with vision_columns on fresh image rows. Profile verification time is separate from user inference.

The project now lives beside Phoenix AI and depends on its experiments and portable artifacts. Keep those directories in place. For the controlled comparison see benchmarks/README.md.

## LFM3 1.7B

Run the lfm3 resident command above. Each line continues the same conversation. Use /new to start fresh without reloading weights, or /quit to exit. The CLI defaults to 96 output tokens. The verified path has a 1,024-position context including formatting, reply and reserve. Start a new conversation before reaching the limit. Session errors close the worker.

    with Session("lfm3") as model:
        first = model.ask("My order is for Monday.")
        correction = model.ask("Correction, it is Tuesday. What day is it?")

For explicit transcripts use model.run([dict(messages=messages)], limit=96). The caller supplies the full list of role/content messages on each request. Use reset=True for independent conversations or resume=True to discard live state and attempt checkpoint reuse. Keep this separate from ask, which owns its own transcript. Checkpoints are session-local. The input digest is returned for verification and is excluded from engine metrics.

The fixed 188 profile uses the pinned portable LFM3 code, 177 five-column device image, 187 prompt-only instructions and the original 163 weight cache. One bank layout serves both prompt and decode. Eligible stretches of at least eight prompt positions are processed four at a time from the exact reused cursor, leaving selection to the last token. Checkpoints use the original 24 MiB budget. The first profile check uses a two-token public bakery fixture and clears its state before user work. See benchmarks/lfm3-188/README.md.

## What runs where

The CPU checks content, selects the recipe, prepares tokens and RGB inputs, orchestrates XRT transfers, handles intermediate tensor layout and formats results. The NPU performs the supported model arithmetic and selection or box decoding. No alternate inference provider is used. The host checks for an idle NPU, requests Performance and restores the initial mode on normal completion and handled errors. Run one invocation at a time. Avoid forced termination. Each worker verifies its PID, partition columns and mode before and after its batch. An assigned partition is not proof of individual tile occupancy.

YOLO uses the experiment 208 square, padded RGB input and reports the best candidate per COCO class at score 128/255 or higher. Boxes are center XY plus width and height in the padded 640 square. No NMS or original-image coordinate conversion.

## Plan selection and caching

For LFM 230M and YOLO use the five archived matched pairs per model with experiment 207's decision rule. The challenger must win every pair and exceed the noise threshold with at least 5% median savings. An unexpected winner or changed pinned dependency stops dispatch. Inspection does not create a profile. On first use or after profile invalidation, run a known reference before user requests. Save a profile only after a successful response and worker verification. Repeat calls still check bindings and re-score existing evidence, skipping the reference inference on a match. The profile stores verification metadata only. LFM3 separately reuses its converted weight cache. Single calls release their worker. A resident session binds this selection at startup and reuses the verified worker until the session closes. Restart after changing a model, program or driver.

Historical timing is reused, not measured again to tune a new machine. The worker preserves the 208 and 209 device logic in vision.py and wide.py so the archived checksummed sources remain unmodified. Treat the local source, calibration records and installed dependencies as trusted. This build is for local development on this machine.

## QA

See qa/PHASE2.md for the Flow checks. The earlier Phase 1 record remains in qa/PHASE1.md.

See [Phase 1 validation](qa/PHASE1.md) for the complete regression plan, saved outputs and limitations. Run python -B validate.py for all seven paths or supply model names to repeat only affected checks.

Experiment 212 enables the existing four-position prompt path for the eight-tile LFM 230M adapter. It reserves the last position for selection and uses single steps for the remainder. The 16-tile adapter retains its original scalar loop. Both LFM3 and YOLO retain their separate implementations. See the sibling Phoenix AI experiments/212_flow directory for the paired benchmark and limitations.

Original one-shot validation passed. Both fresh and repeat LFM batches produced the reference IDs for the arithmetic prompt and the same complete Paris answer. The measured decode range was 67.3–67.8 tokens/s on eight compute tiles, with approximately 714 MiB peak worker memory. The 20-tile YOLO bus fixture matched the stored tensor digest on both calls, including person and bus candidates. Timed inference took 12.09 and 11.58 seconds with about 251 MiB peak worker memory. Full wall times were 15.06 and 14.65 seconds for text batches, 39.21 and 25.21 seconds for vision. Initial Default mode was restored after every call.

The first text attempt failed during XRT teardown. The final worker now exits while the context is still alive as in 209. See live.log, live-2.log and offline-final.log. Offline checks covered invalid profiles, a simulated driver change, changed bindings, input rejection, renamed graph recognition and divergent reference IDs. Remaining gaps include fresh tuning on changed hardware, real-world accuracy, concurrency and cancellation. The alternative layouts were not rerun.

Run python -B check.py for offline negative cases and selection. Run python -B check.py lfm yolo for a bounded hardware comparison with isolated temporary profiles. The live suite checks reference outputs, fresh and repeat calls, batch repeatability and power restoration. It records public fixture results in qa-lfm.json and qa-yolo.json. The runs directory contains per-batch diagnostics. Peak worker memory excludes the controller and driver. Wall time includes power switching and checks. The first reference timing is separate from user inference. Do not interpret paired smoke checks as a new performance benchmark.
