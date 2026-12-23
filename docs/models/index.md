# Models

A model is one `.basalt` file, mixture-of-experts or dense. The server reads the architecture from the
file and picks the chat format, tool syntax and thinking switch. Several models can share one address ([router](../configuration/models.md)).

|  | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
| --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4exp` |
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | `Qwen4-35B-A3B-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), built from Qwen's BF16 checkpoint ([model file](../model-file/qwen4-35b-a3b.md)) |
| Layers, experts | 48 (36 GDN, 12 QSA); 512 per layer, top-10 | 40 (30 GDN, 10 QSA); 256 per layer, top-8, plus one shared |
| Context | default 8,192; `--max-context` sets it | default 8,192; `--max-context` sets it, up to 1,048,576 |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | DFlash 2 block drafter in the pack, on one card; the pack's MTP drafter with several cards or `--drafter mtp`; `--spec` default 8 |
| Chat, tools, thinking | yes; `<tool_call>` tools | yes; `<tool_call>` tools, Qwen's own encoder |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | `none` (off), `low`, `medium` and `high` (`high`), `max` (`xhigh`); a number is refused |
| Images | `--vision dynamic`, a GPU number or `cpu` | `--vision dynamic` |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | with images, and FFmpeg on the machine |
| `--kv` | fp16 (default), int8, nvfp4, k8v4, k8v5 | fp16 (default), int8 (recommended), nvfp4; k8v4 and k8v5 are accepted and not measured |
| `gpu-mode peer` | up to 4 cards: experts and prompt layers | as Flash-Next (up to 4 cards), not measured on this model; the MTP drafts |
| `gpu-mode split` | up to 8 cards | as Flash-Next (up to 8 cards), not measured on this model; the MTP drafts |
| Cards by default | the main card alone | the main card alone; on a 16 GB card the experts it cannot hold in RAM |
| Parallel slots | yes; each slot drafts | yes; each slot drafts; up to 64 (`--max-running`, default 1) |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off) | as Flash-Next (off) |
| Prompt skip | no | no |
| Idle sleep, wake | yes (Linux) | yes (Linux) |
| `stralith-bench --quality` | yes | yes |
| Guide | [guide](qwen38-flash-next.md) | [guide](qwen4-35b-a3b.md) |
| Precision | [precision](../precision/qwen38-flash-next.md) | [precision](../precision/qwen4-35b-a3b.md) |
