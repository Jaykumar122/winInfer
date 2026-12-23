# Verified Inference Performance and IDE Footprint

## Benchmark device

The documented benchmark machine is a Windows 11 Lenovo Legion 5 with an AMD Ryzen 5 4600H (6 cores / 12 threads, Zen 2), 32 GB DDR4-3200, and an NVIDIA GTX 1650 Laptop GPU (4 GB GDDR6, SM 7.5, peak bandwidth `192.03 GB/s`). Campaign 070 observed discrete-only graphics mode, with the AMD integrated GPU unavailable to Windows. A design report recorded `3,296.75 MiB` free VRAM for its test setup; free VRAM varies with system load and is not a fixed device specification.

## Benchmark results

The table below records the supplied comparison of the previous `task-1052` baseline with the newer `task-1408` / `task-1393` / `task-1351` results. These figures describe inference performance, not editor rendering or typing latency.

| Workload | Metric | Previous baseline (`task-1052`) | New verified (`task-1408` / `1393` / `1351`) | Change |
| --- | --- | ---: | ---: | ---: |
| 1,508-token `top-5` (Fast, IDE default) | Prefill | `88.57 tok/s` (`17,026 ms`) | `123.54 tok/s` (`12,207 ms`) | `+39.5%` (`−4.82 s`) |
| 1,508-token `top-5` | Decode | `20.57 tok/s` (`99.6 ms` batch) | `19.45–22.01 tok/s` (`100.1 ms` batch, `39.2 ms` ITL) | `+7.0%` peak |
| 1,508-token `top-4` (Fastest) | Prefill | `96.50 tok/s` (`15,627 ms`) | `130.36 tok/s` (`11,568 ms`) | `+35.1%` (`−4.06 s`) |
| 1,508-token `top-4` | Decode | `13.97 tok/s` (incoherent) | `20.90 tok/s` (`62.5%` accept, coherent) | `+49.6%` |
| 1,508-token `top-8` (Exact) | Prefill | `73.41 tok/s` (`20,543 ms`) | `106.55–109.76 tok/s` (`13.7–14.2 s`) | `+45–50%` |
| 1,508-token `top-8` | Decode | `16.36 tok/s` (`119.1 ms` batch) | `17.65–17.96 tok/s` (`115.8 ms` batch) | `+9.8%` |
| Short (20-token) `top-4` | Decode | — (`26.20` at `71.8%` acceptance) | `24.50 tok/s` (`83.8 ms` batch, Run 2; `32.8 ms` ITL) | `ac = 0.044 ms` |
| 1,508-token MTP draft `ac` | Attention core | `1.754 ms/draft` | `0.418 ms/draft` | `4.20×` faster |
| 1,508-token `prefill_attn_ms` | Full-attention total | `1,954 ms` | `1,616–1,685 ms` | `−15%` |
| 1,508-token `verify_attn_ms` | Decode attention | `5.34 ms/token` | `4.82–4.99 ms/token` | `−9.7%` |

## What this means in the IDE

For long prompts, the largest user-visible improvement should be a shorter wait before the model starts responding (prefill / time to first token):

- `top-5`: about **4.82 seconds less** prefill time (`17.03 s` → `12.21 s`).
- `top-4`: about **4.06 seconds less** (`15.63 s` → `11.57 s`).
- `top-8`: about **6.3–6.8 seconds less** (`20.54 s` → `13.7–14.2 s`).

After generation begins, the supplied results show decode throughput changes ranging from about `+7–10%` for `top-5` / `top-8` to `+49.6%` for the coherent `top-4` comparison. The `top-4` baseline was marked incoherent, so that percentage is not a like-for-like quality comparison.

These are **inference** improvements. They do not establish that editor typing, syntax highlighting, or UI drawing is 35–50% faster; those UI paths have not been benchmarked here.

## IDE memory use

Campaign 070 measured `wininfer-ide.exe` at about **278.5 MB resident system RAM while idle**. Starting the IDE added about **75 MiB of dedicated GPU memory** on the measured GTX 1650 Vulkan setup. GPU memory is separate from system RAM.

The idle IDE figure does **not** include the local model host and loaded model. Total system RAM during inference depends on the GGUF model and quantization, context/KV-cache size, and CPU/GPU offload settings; the checked measurements do not establish one total RAM requirement. These IDE footprint measurements were recorded in Campaign 070.

## Provenance

The throughput and attention figures above are transcribed from the benchmark summary supplied for this update. The corresponding `task-1052`, `task-1408`, `task-1393`, and `task-1351` raw task artifacts are not present in this checkout, so they have not been independently rerun here. IDE memory figures are documented in Campaign 070.
