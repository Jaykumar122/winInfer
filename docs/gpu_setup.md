# GPU Setup for WinInfer on Dual-GPU Windows 11 Laptops

Measured on Lenovo Legion 5 (`Ryzen 5 4600H` + `NVIDIA GTX 1650 Laptop 4 GB GDDR6`).

## Critical Hardware Finding: Discrete-Only Mode Active

`Get-CimInstance Win32_VideoController` currently reports **only one active GPU**:
- `NVIDIA GeForce GTX 1650` (`4,293,918,720` bytes, driver `32.0.16.2114`, status `OK`).

No AMD Radeon iGPU is exposed (BIOS / Lenovo Vantage MUX switch is in Discrete-only mode). Because of this, **both** Windows `GpuPreference=1;` and `wgpu`'s `native_adapter_selector` only see NVIDIA Vulkan/GL adapters, explaining both:
1. The `1,111.1 MiB` baseline VRAM occupied by desktop/browser/Electron apps.
2. The `+74–75 MiB` Vulkan delta when `wininfer-ide.exe` starts.

**Action to reclaim ~1 GiB:** Enable **Hybrid Mode** (Switchable Graphics) in Lenovo Vantage / BIOS so the AMD Radeon iGPU handles `dwm`, `chrome`, `msedgewebview2`, `Antigravity`, and `wininfer-ide.exe`.

## Baseline GTX 1650 Attribution (Campaign 070 Part 3a)

Adapter counter (`\GPU Adapter Memory(*)\Dedicated Usage`):
- `luid_0x00000000_0x0000d2c2_phys_0` (GTX 1650): **`1,111.1 MiB`** used before WinInfer starts.

Per-process dedicated memory (`\GPU Process Memory(*)\Dedicated Usage`):
| Process | PID(s) | Dedicated MiB | Recommendation |
|---|---|---:|---|
| `msedgewebview2` | 10700, 16108, 21344 | 240.0 | Set **Power saving** (iGPU) |
| `explorer` | 11316 | 140.7 | OS shell (keep default) |
| `Antigravity` | 26680, 25088 | 122.0 | Set **Power saving** (iGPU) |
| `chrome` | 18048, 24528 | 97.2 | Set **Power saving** (iGPU) |
| `WhatsApp.Root` | 18796 | 28.2 | Set **Power saving** (iGPU) |
| `TextInputHost` / `SearchHost` / `StartMenu` | various | ~50.0 | OS shell |
| `dwm` (WDDM aliased display surfaces) | 1848 | 3,340.7* | *Aliased; adapter total is 1,111.1 MiB |

Moving `chrome`, `msedgewebview2`, `Antigravity`, and `WhatsApp.Root` to **Power saving** in **Settings → System → Display → Graphics** can reclaim **`~487 MiB`** of GTX 1650 VRAM for WinInfer's resident GPU tiers.

## Pinning `wininfer-ide.exe` to iGPU

1. In code (`editor/crates/app/src/main.rs`), `native_adapter_selector` explicitly rejects NVIDIA (`vendor != 0x10de`) and prefers `DeviceType::IntegratedGpu`.
2. In Windows (`editor/scripts/run-dev.ps1`), `HKCU\Software\Microsoft\DirectX\UserGpuPreferences` sets `GpuPreference=1;` for `wininfer-ide.exe`.
