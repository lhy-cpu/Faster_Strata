# GGUF intake fixtures

The compressed JSON files record public GGUF headers for offline tests. Each
record identifies the source Hugging Face repository, revision, and filename.
It includes tensor names, shapes, types, offsets, and selected tokenizer
metadata. The tests reconstruct headers with synthetic vocabulary entries
outside the recorded special tokens. The fixtures contain no tensor weights.

For the Qwen3.8-Flash-Next and Swift 1.5 text-model fixtures, the
`tokenizer.chat_template` field contains a synthetic XML and reasoning-tag
probe. These fields exercise template classification without embedding the
models' authored templates. The source revision fields still describe the
recorded header data. Changed gzip files use a zero modification timestamp.

## Third-party chat templates

- `qwen3-0.6b.chat_template.jinja` is the unmodified UTF-8 value of
  `chat_template` in the official Qwen3-0.6B tokenizer configuration. It
  documents the JSON tool-call dialect. Copyright 2024 Alibaba Cloud,
  Apache License 2.0. [Pinned tokenizer configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer_config.json)
  · [License](LICENSE.Qwen3-0.6B)
- `q36_q8_0.json.gz` and `q36_ud_q4_k_xl.json.gz` preserve the
  Qwen3.6 template as embedded by Unsloth. The recorded conversion's
  model card designates Apache License 2.0 and links to the Qwen model
  license. Copyright 2026 Alibaba Cloud.
  [Pinned Unsloth conversion](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d)
  · [Upstream Qwen model](https://huggingface.co/Qwen/Qwen3.6-35B-A3B)
  · [License](LICENSE.Qwen3.6-35B-A3B)
- `qwen4_35b_ud_q4_k_xl.json.gz` preserves the Qwen4 tokenizer
  compatibility template as embedded by Unsloth. The GGUF metadata and
  the model card designate Apache License 2.0.
  Copyright 2026 Alibaba Cloud.
  [Unsloth conversion](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
  · [Upstream Qwen compatibility template](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/tokenizer-compat/chat_template.jinja)
  · [License](LICENSE.Qwen4-35B-A3B)
- `ds41_ud_q8_k_xl.json.gz` preserves Unsloth's MIT-licensed port of the
  DeepSeek-V4.1 template. Copyright (c) 2023 DeepSeek.
  [Pinned Unsloth conversion](https://huggingface.co/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/tree/8a6ec9cf118e785a362ea94ee123c61c70553be6)
  · [Upstream DeepSeek model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)
  · [License](LICENSE.DeepSeek-V4.1-Flash-1017)
