# RTX 4080 Laptop 调优与启动

目标机器是 i9-13900HX、32 GB DDR5、RTX 4080 Laptop GPU（12 GB 显存）、Ubuntu 24.04 和 CUDA 12.8。Qwen4-35B-A3B UD-IQ4_XS 预设配置为 512K 上下文，Qwen3.8-Flash-Next Gyro-S TQ1_0 预设为 256K。Qwen4 同机 A/B 的最大输入是 127,554 token，Gyro-S 长输入试验跑到 241,883 token。

## 准备并构建

先安装 [Strata Terminal](../docs/AI_SETUP.md#2-install-the-terminal)，用 Terminal 准备对应的本地模型、专家 pack 和基础 profile。Qwen4 使用 UD-IQ4_XS 的 native GGUF，Gyro-S 使用 TQ1_0 的 native GGUF 和配套 pack。基础 profile 须有可读的运行配置，已准备好的 profile 名称可通过下表变量指定。模型文件遵循各自许可。

从仓库根目录编译。`CUDA_HOME` 可指向 CUDA 12.8，例如 `/usr/local/cuda-12.8`。

```bash
bash rtx4080m/build.sh "$PWD" "$PWD/build-rtx4080m"
bash rtx4080m/build.sh "$PWD" "$PWD/build-gyro" -DSTRATA_GEOMETRY=flash_next

export STRATA_RTX4080M_ENGINE="$PWD/build-rtx4080m/strata"
export STRATA_RTX4080M_GYRO_ENGINE="$PWD/build-gyro/strata"

bash rtx4080m/start-qwen4-abliterated-UD-IQ4_XS-rtx4080m.sh --plan
bash rtx4080m/start-qwen38-gyro-s-abliterated-TQ1_0-rtx4080m.sh --plan
```

确认计划后去掉 `--plan` 启动。独立启动默认用 `127.0.0.1:8080`，可用 `--stop` 停止。

| 变量 | 用途 |
| --- | --- |
| `STRATA_BIN` | Terminal 的 `bin/strata`。默认在 `PATH` 查找，再尝试 `~/.local/bin/strata`。 |
| `STRATA_RTX4080M_QWEN4_PROFILE` | Qwen4 基础 profile，默认 `launch-qwen4-abliterated-ud-iq4-xs`。 |
| `STRATA_RTX4080M_GYRO_PROFILE` | Gyro-S 基础 profile，默认 `launch-gyro-s-256k`。 |
| `STRATA_RTX4080M_QWEN4_MTP_GGUF` | 用于提取第 40 层 MTP 的完整模型首分片或 MTP sidecar。已准备的 MTP 可从基础 profile 复用。 |
| `STRATA_CONTEXT` | 覆盖预设窗口，例如 `128k`。 |
| `STRATA_DRAFT` | 草稿模式。Qwen4 默认 `mtp`，Gyro-S 默认 `dflash2`，需要在基础 profile 里准备对应的草稿文件。可设为 `off`。 |
| `STRATA_KV` | Gyro-S 的 KV 策略。默认 `stream`，也可选择 `vram` 或 `grow`。 |
| `STRATA_LOCK_CLOCKS` | 设为 `1` 时尝试锁 GPU 最低频率，需要当前用户有 `nvidia-smi` 的 sudo 权限。默认由驱动管理频率。 |

## 一个端口按需切换模型

安装 [llama-swap](https://github.com/mostlygeek/llama-swap)。准备两个独立 profile 后，可以让 llama-swap 在同一个 OpenAI 兼容地址上根据请求的模型名称选择后端。每次只加载一个模型。启动脚本从 `STRATA_API_KEY` 或 `STRATA_RTX4080M_API_KEY_FILE` 指定的本机文件读取共享密钥。端口默认为代理 8080、后端 18080，均绑定回环地址。

```bash
bash rtx4080m/start-combine-rtx4080m.sh --plan
bash rtx4080m/start-combine-rtx4080m.sh
bash rtx4080m/start-combine-rtx4080m.sh --status
```

SSD 缓存通过 `STRATA_RTX4080M_CACHE_MOUNT` 指定一个独立、可写的实际挂载点，可再用 `STRATA_RTX4080M_CACHE_UUID` 固定磁盘 UUID。默认把缓存写到挂载点的 `strata` 子目录，缺盘时自动禁用持久缓存。会话 KV 配额默认 200 GiB，保留至少 16 GiB 可用空间，可以分别用 `STRATA_RTX4080M_CACHE_MIB` 和 `STRATA_RTX4080M_CACHE_MIN_FREE_MIB` 设置。

[Qwen4 实测数据](results/2026-12-10-512k-v2/README.md) · [Gyro-S 实测数据](results/2026-12-16-gyro-s-256k/README.md) · [复测方法](bench/README.md)
