# Qwen3.8-Flash-Next Gyro-S TQ1_0

这个预设针对 RTX 4080 Laptop GPU（12 GB 显存）和 32 GB 主机内存。默认上下文为 256K，GPU 常驻 32K KV，更早的 KV 从主机内存流式读取。DFlash2 默认使用 `--spec 6 --draft-conf 0.8`。较新的预设使用 23 个 CPU 专家 worker，覆盖 i9-13900HX 的全部 E 核簇。

在 241,883 token 的长输入测试中，已安装的 0.1.73 引擎将 KV 全放显存，prefill 为 561.0 tok/s。优化版保留全显存 KV 时为 566.1 tok/s，流式 KV 为 1,740.3 tok/s。三种配置各运行一次，输出约 55 token。

- [构建和启动](README.md)
- [测试数据](results/2026-12-16-gyro-s-256k/README.md)
- [复测方法](bench/README.md)
