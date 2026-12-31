# Faster Strata

Faster Strata is an independent [Strata](https://github.com/Niko1221/Strata) derivative tuned for local MoE inference on an **RTX 4080 Laptop GPU with 12 GB of VRAM and a host with 32 GB of RAM**. On the reference laptop, the tuned Qwen4 configuration generated code at **176.8 tok/s** versus **109.7 tok/s** on the installed baseline in a warmed, three-round A/B.

[中文使用说明](rtx4080m/README.md) · [Benchmark method](rtx4080m/bench/README.md) · [Upstream documentation](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5)

<a id="how-does-it-work"></a>
## Target configuration

| Component | Reference system |
| --- | --- |
| GPU | NVIDIA RTX 4080 Laptop, 12 GB GDDR6, Ada `sm_89`, PCIe 4.0 ×16 |
| CPU and RAM | Intel Core i9-13900HX, 8 P-cores and 16 E-cores, 32 GB DDR5 |
| Software | Ubuntu 24.04, NVIDIA driver 595.112, CUDA 12.8, Intel VT-d enabled |
| Qwen4 preset | Qwen4-35B-A3B abliterated UD-IQ4_XS, about 20 GB of weights, 512K configured context |
| Gyro-S preset | Qwen3.8-Flash-Next Gyro-S abliterated TQ1_0, 256K configured context with streamed KV |
| Optional cache drive | Intel Optane 900P 280 GB used in the cache experiments. The scripts accept a local cache mount you specify. |

The tuning reduces PCIe traffic and makes room for experts and KV. The CUDA engine uses 2 MiB transparent huge pages for pinned host buffers where available, with a fallback to ordinary pinned allocation. Qwen4 uses 8,192-token prefill chunks, 19 CPU expert workers, and MTP with a Q4_0 draft head. Gyro-S keeps a 32K KV window in VRAM and streams older KV from RAM. Its later preset uses 23 CPU expert workers.

## Measured throughput

Qwen4-35B-A3B UD-IQ4_XS, December 10, 2026. The installed Strata engine 0.1.75.1 with its existing setup used 4,096-token chunks and no MTP. The tuned build combined engine and configuration changes. The table shows medians of three warmed rounds on the same laptop, with engine-reported prefill and decode throughputs in tokens per second.

| Workload | Installed baseline | Tuned build | Change |
| --- | ---: | ---: | ---: |
| Code generation | 109.7 | 176.8 | +61% |
| English chat generation | 101.5 | 147.9 | +46% |
| 16K prompt prefill | 3,499.5 | 4,481.7 | +28% |
| ~128K prompt prefill | 3,188.6 | 4,093.7 | +28% |
| Generation after ~128K of input | 92.8 | 124.1 | +34% |

Both arms configured a 524,288-token window. The longest prompt in this A/B was **127,554 tokens**. [Qwen4 run data](rtx4080m/results/2026-12-10-512k-v2/README.md)

The Gyro-S long-prompt test used **241,883 input tokens**. Prefill rose from **561.0 to 1,740.3 tok/s** with streamed KV. Decode went from **28.9 to 33.2 tok/s** in this single trial, with 54–56 generated tokens per run. [Gyro-S run data](rtx4080m/results/2026-12-16-gyro-s-256k/README.md)

### Persistent KV on Optane

The SSD tier appends sealed KV blocks, shares verified prefixes between known conversation forks and saves a restorable checkpoint on orderly shutdown. The two-model launcher can place the vision embedding cache and persistent conversation state on an explicitly configured mount. The conversation cache has a 200 GiB quota with a 16 GiB free-space reserve in that launcher.

In a separate Qwen4 test, a replay after restarting the service reused **284,569 of 284,570 prompt tokens** from an Optane 900P checkpoint. The two requests generated different numbers of output tokens, so the result measures prompt reuse. Throughput in the table above was measured separately from this SSD experiment.

## Build and run

On Linux with CUDA 12.8, CMake, Ninja and a C++ toolchain:

```bash
git clone https://github.com/lhy-cpu/Faster_Strata.git
cd Faster_Strata
bash rtx4080m/build.sh "$PWD" "$PWD/build-rtx4080m"
```

The model presets use an installed Strata Terminal and local model and pack files. See the [setup and launch options](rtx4080m/README.md) and the [benchmark harness](rtx4080m/bench/README.md).

## Source and licenses

Based on [Niko1221/Strata at `3c18849d1`](https://github.com/Niko1221/Strata/commit/3c18849d1ec6a9d737c05a691b0f339f502da6e5). The source keeps Strata's [MIT license and copyright](LICENSE) and the applicable [third-party notices](notices/), including the [model-specific template terms](notices/MODEL-TEMPLATES.md). The optional [HP OMEN Linux kernel tools](rtx4080m/tools/hp_gpu_modes/) are GPL v2. The launchers and benchmarks accept separately obtained model files, which are governed by their respective licenses.
