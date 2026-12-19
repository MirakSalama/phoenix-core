# Phoenix Intelligence · Phase 6 development preview

Phase 6 covers the development text path. It leaves installed packages, default providers, voice services and vision kernels alone.

## 6.1 — Phoenix Breath

The four chat clients use a shared host policy. Forecasts use the rendered token count from the model tokenizer, including tokens already cached. Reserve the proposed reply once, any intermediate step, pending tool allowance and the existing safety margin. The text gateway has no tools, so those allowances are zero. At 20% free or below the forecast warns. A shortfall holds inference before prompt execution. Model loading and reference checks can precede that decision. An oversized request never authorizes deleting user instructions.

The desktop worker emits a request-specific forecast and a final report. Bio Mon keeps the existing tightest-worker display with worker name, planned space and final counters. While the reply is streaming the protected budget already includes the output. The local status endpoint exposes the latest state during a request. The TUI presents the latest completed reading per role. Unknown capacity and idle status are separate from available tokens.

## 6.2 — Autonomy

The default is guided. API clients can set phoenix.max_autonomy to guided, assisted or independent as a ceiling. Clients cannot authorize a promotion. The optional phoenix.evidence array accepts source, text and optional. Matching source and text count once. Any required copy makes the record required. Copies with different sources, changed text and ordinary chat turns remain distinct. A guided request keeps all distinct records. Assisted requests can replan once without optional material after a hold. Independent requests begin with required material. For agent roles the brief also changes how the worker chooses and verifies steps. No mode changes available tools, grants shell access or bypasses edit approval. Existing transcripts stay intact.

## 6.3 — Orchestration

The auto listener starts 230M for a cold greeting and LFM3 for substantive work, one resident session at a time. An already loaded LFM3 stays resident for subsequent greetings. Pinned listeners keep the selected model. This is a simple policy, not a ranking of arbitrary models.

The terminal has a separate Core connection and will not use the old writer as a fallback. The NPU-only launcher keeps the CPU D1 model disabled. An explicit PHOENIX_CORE_D1=1 in the host environment enables the existing CPU D1 adviser for intent, guidance and repair staffing. Low confidence or unavailable D1 falls back to guided operation. That optional mode is outside NPU-only inference and was tested with controlled router responses only. An explicit request for a team can select one writer and up to three helpers. The current NPU serves these roles sequentially. Only the writer proposes changes.

A shared allowance of 8192 generated tokens covers the terminal task, including retry and helper calls. Reservations are atomic and uncertain work consumes its reserved amount. Window capacity, generated-token allowance and memory are separate. Cancellation blocks further dispatch and applying results. An already submitted model call can finish. The terminal session retains the transcript in the existing local project store. If required history cannot fit, the host holds the request instead of truncating corrections. No automatic long-term summarizer is enabled.

Review findings have stable IDs and evidence references. Missing dispositions, an unchanged challenged candidate or unavailable review block approval. The user's existing approval and test requirements still apply. The host verifies actual changes with the original test command. A model's claim alone cannot mark a repair complete.

## 6.4 — Learning and rollback

The local policy database aggregates timings, uncached inputs, peak worker memory and incomplete or failed calls by model file signature, task and role. No prompts enter this database. The file signature is size and modification time alongside the existing engine's verified model bindings. Output completion is not treated as proof of answer correctness.

Run review6.py to reproduce the comparison and recommendations. The --stats option reads counters and --forget clears the learning database's counters and approvals only. Explicit local review via --approve takes a JSON array of paired samples for one profile. Each sample needs key, mode, case, ms, base_ms, input, base_input, passed, baseline_passed, permissions, constraints and complete. Review the independent checks first. A minimum of six observations and three different cases is required. The policy requires a 10% median paired improvement in input or latency, at most 5% regression in the other and worst observed latency, and all checks true. A tie stays guided. Errors, incomplete generation or changed profile identity return to guided behavior. No automatic promotion or training took place.

## 6.5 — Integration

Use the sibling npu-openai launcher with the auto model, then Start Core Terminal.cmd in the desired project. The terminal connects to loopback port 8645 by default. Use PHOENIX_CORE_PORT and PHOENIX_CORE_KEY for another local port or an authenticated listener. The launcher caps autonomy at guided. The regular CLI accepts the same variables, plus PHOENIX_MAX_AUTONOMY. Stop the listener before starting the separate desktop preview or Bionic development launcher. The OpenAI-compatible HTTP service also serves the existing llama.cpp CLI, Ollama SDK and LM Studio REST formats. This is protocol compatibility. Native GGML execution and installed desktop extension discovery are outside this preview.

## 6.6 — Validation

See comparison6.json and the four phase6-* folders. The Phase 5.1 control ran before the changes. The original scripts were preserved under before6. compare6.py before on current code replays the unpruned workload only. It does not revert the source. The three evaluated modes ran on LFM3, twenty tiles, one resident process per mode in Performance mode. Each replay used the same six tasks with twelve-token output caps. Timing is request wall time, excluding service startup. First-token timing is the model measurement. It can precede visible output because LFM3 HTTP chat buffers rewritable text.

- Phase 5.1 took 13.869 seconds total, with a 1.948 second median, 548 uncached input tokens and 20 generated IDs.
- Guided took 10.149 seconds total, with a 1.713 second median, 372 uncached input tokens and 17 generated IDs. Peak worker memory was unchanged at 2016.6 MiB. These are worker peaks, excluding controller and driver allocations.
- Assisted took 10.078 seconds. Independent took 10.190 seconds. All modes returned exactly the same six visible strings as the control. Five met the strict answer rule. The sixth gave “South gate.” when only the direction was requested.
- Two tasks contained three copies of a source. These explain most of the savings. This small single-pass sample cannot establish a general speedup, equal generated ID counts or faster raw decoding. The extra autonomy levels did not beat guided by the promotion threshold. No profile was promoted.

The live6 log covers all four API and WinUI worker routes, OpenCode, llama.cpp and the Bionic launcher. Windows desktop presentation and the interactive terminal screen were not manually inspected. The WinUI build completed with no warnings or errors. The original 21 checks and 12 additional policy tests passed. The 230M OpenCode quality limitation from Phase 5.1 remains.

The policy6-20261219-121306 run demonstrated an overfull guided hold, one assisted replan and zero independent replans. Both compact answers were Alexandria. The initial coding test held an incomplete investigation. After reducing diagnostic boilerplate and increasing the helper allowance, policy6-20261219-121425 produced one approved one-line change, passed the original test and all 81 held-out addition cases. The fixture accepts only the known precise diff. This is a small correctness test, not a general coding benchmark.

## Reproduction

Run from Phoenix Core. Use the Phase 5.1 prerequisites, AC power and an idle NPU for live tests. Keep the historical records for comparison. The first QA runs also populated preview counters, with no promotions. Subsequent harness runs isolate their learning databases in their QA folders.

    python -B check.py
    python -B check6.py
    python -B review6.py
    python -Bu compare6.py guided assisted independent
    python -Bu terminal6.py
    python -Bu verify6.py
    python -Bu validate51.py
    python -Bu clients51.py
    python -Bu validate_live.py bionic

The evaluation-only mode is a local server startup option for QA. Never start a daily listener with it. No GUI installation or release changes are required. To return to the existing app, close the preview and listener, then use the regular launcher without PHOENIX_CORE_PORT.
