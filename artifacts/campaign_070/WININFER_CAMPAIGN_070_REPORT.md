# WinInfer Campaign 070 — Report (`c070-editor-engine`)

## Status Checklist

| Part | Status | Notes |
|---|---|---|
| **1a** `tools/serve_real_smoke.ps1` | DONE (script) / NOT RUN | Script created; real-engine multi-turn session reuse & snapshot round-trip not executed in this turn to respect time/thermal budget. |
| **1b–1c** 1K real prompt / host kill-restart | NOT DONE | Pending live real-engine run. |
| **1d** `context` determinism tests | DONE | Added `byte_identical_for_identical_inputs` and `editing_current_file_does_not_shift_prefix` (**16/16 Rust tests pass**). |
| **2a** `serve` `prefill_progress`, `warm`, `warm_done` | DONE | Added to [serve_cmd.cpp](file:///D:/WinInfer/source/src/cli/serve_cmd.cpp) + new CTest #22 [test_serve_warm.cpp](file:///D:/WinInfer/source/tests/test_serve_warm.cpp) (**22/22 CTests pass in 8.04 s**). |
| **2b** `host` `POST /v1/warm` + `prefill_progress` SSE | DONE | Verified end-to-end against `--mock` (`WARM_PROGRESS_EVENTS=2`, `warm_done` `prefill_tokens:160`). Disk snapshot persistence under `D:\WinInfer\cache\snapshots` pending. |
| **2c–2d** IDE prefill progress UI & 4K real timings | NOT DONE | Deferred to C071. |
| **3a** GPU memory attribution | DONE | Adapter `d2c2` (GTX 1650) = `1,111.1 MiB` baseline (`msedgewebview2` `240.0`, `explorer` `140.7`, `Antigravity` `122.0`, `chrome` `97.2`, `WhatsApp.Root` `28.2`). |
| **3b** Explicit non-NVIDIA `wgpu` adapter selector | DONE (root cause found!) | `native_adapter_selector` added in [main.rs](file:///D:/WinInfer/editor/crates/app/src/main.rs). Diagnostic revealed **only NVIDIA GTX 1650 is active** (`Win32_VideoController`: AMD Radeon iGPU disabled via BIOS/MUX switch!). |
| **3c** `vram_free_mib` in `serve` `ready` + `docs/gpu_setup.md` | DONE | `cudaMemGetInfo` added to `ready` event; [gpu_setup.md](file:///D:/WinInfer/docs/gpu_setup.md) documents dGPU-only finding. |
| **3d** `BELOW_NORMAL` priority & paired idle decode test | NOT DONE | Deferred to C071. |
| **4a–4d** Engine `--score-text`, llama.cpp anchor, prefill | NOT DONE | Deferred to C071. |
| **5a–5c** Project search, run panel, 50K virtualization | NOT DONE | Deferred to C071. |
| **5d–5e** UI decision & highlighter limits doc | DONE | Written to [editor_ui_decision.md](file:///D:/WinInfer/docs/editor_ui_decision.md). |

## Key Measurements

- **CTest:** **`22/22` PASSED in `8.04 s`** (up from `21/21`; new `wininfer_test_serve_warm` `0.22 s`).
- **Rust Workspace:** **`16/16` unit tests passed** (up from `14/14`), **`cargo clippy --workspace --all-targets -- -D warnings` = 0 warnings**, release build succeeded.
- **`POST /v1/warm` smoke test (`wininfer-host --mock`):**
  - `HEALTH: {"mock":true,"model":"mock-qwen4-35b-a3b","ok":true}`
  - `WARM_PROGRESS_EVENTS=2`
  - `WARM_DONE: prefill_tokens=160, prompt_tokens=160, reused_tokens=0, elapsed_ms=0.08`
- **Critical Hardware Finding (`Win32_VideoController` + `wgpu` enumeration):**
  - Only **`NVIDIA GeForce GTX 1650`** (`4,293,918,720` B, driver `32.0.16.2114`) is exposed by Windows.
  - `wgpu` candidate adapters: `Vulkan` GTX 1650 (`0x10de`, `DiscreteGpu`) and `GL` GTX 1650 (`0x10de`, `Other`).
  - Baseline GTX 1650 VRAM: **`1,111.1 MiB`** (adapter counter).
  - `wininfer-ide.exe`: **`+75 MiB`** Vulkan (`1114 -> 1189 MiB`), idle RSS **`278.5 MB`**.
  - Enabling **Hybrid Mode** (AMD Radeon iGPU) in Lenovo Vantage / BIOS will unlock `~1 GiB` of GTX 1650 VRAM for WinInfer.

## Recommended Campaign 071 Focus

1. Execute `tools/serve_real_smoke.ps1` + real-mode session prefix reuse & exact token-id parity check (Part 1a–1c).
2. Implement engine `--score-text` + prebuilt `llama.cpp` offline NLL/perplexity anchor (Part 4a–4b).
3. Add disk-backed snapshot persistence (under `D:\WinInfer\cache\snapshots`) + IDE prefill progress/ETA bar (Part 2b–2c).
4. Optional: user switches Legion 5 to Hybrid Mode so `wininfer-ide` and desktop apps move off GTX 1650.
