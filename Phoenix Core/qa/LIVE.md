# Phoenix Core phases 3–5 live QA

Development preview for the local Ryzen 5 8645HS workspace. Use the Python environments and sibling directories in README.md. Preserve the 072 GGUF loader, gemma-iron-env GGUF library, 163 launcher and manifest, 188 bakery fixtures, Phase 2 observations and the first imported QA record. This build does not install or publish a release.

## Plan and rerun

From Phoenix Core with existing Windows SDK, .NET assets and models in place, use the following commands.

    dotnet build "../Phoenix AI/apps/npu_chat_winui/NpuChat.csproj" --no-restore -c Release -r win-x64 -p:PhoenixPortable=true -p:SelfContained=true -o dev/winui
    python -B check.py
    python -B validate_live.py

Use AC power and an idle Phoenix NPU. To limit live replay, append imported, winui or bionic to validate_live.py. It stages the development server when needed, binds an ephemeral loopback port and closes the process tree. Run one session at a time. The outer lease sets Performance and restores the previous setting. The normal controller verifies the worker PID and assigned NPU columns. Open Start Phoenix Core Preview.cmd for a manual LFM3 NPU text check. Avoid simultaneous use of the installed app.

## Evidence

The desktop build succeeded with zero warnings and errors in build-winui-dev.log. All 21 offline tests passed in offline-345-releasecheck.log, including unsupported layouts, changed weights, device identity changes, malformed calibration records and invalid token messages. All seven original profiles resolved offline. The original full-device regression is recorded separately in PHASE2.md.

The initial live run is live-20261219-030144. After removing duplicate startup verification and adding the memory estimate, live-20261219-030545 passed all three routes again. See qa-live-final.log and the per-route files in that directory.

- Imported 230M Q4_K_M used the eight-tile program. Five reference pairs selected batched prefill. Fresh and reopened requests matched the 11 and 8 expected IDs including EOS. Reopening reused the decision. Worker load times were 6.05 and 5.78 seconds with 1,072 MiB peak each. The two short answers decoded at 71.4 and 73.5 tokens per second. Different prompts and short lengths preclude a speedup claim.
- The Phoenix AI worker received two chat events through its actual standard streams. Both answers matched 188 token for token. The 20-tile path moved from fresh to live prefix reuse and emitted chunks.
- The staged Bionic executable handled template application, exact completion tokens and a streamed follow-up matching the expected text and completion marker. This checks the server protocol only.
- Both live batches returned from Performance to Default with no active XRT contexts.

No GUI, desktop extension discovery, general model quality, arbitrary new BF16 weights or forced-exit recovery outside the test harness was verified. The only newly admitted trained weights replayed on hardware were the archived 230M GGUF. The calibration reference is a compatibility check for its specific prompt.
