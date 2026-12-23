# Models

A model is one `.basalt` file, mixture-of-experts or dense. The server reads the architecture from the
file and picks the chat format, tool syntax and thinking switch. Several models can share one address ([router](../configuration/models.md)).

|  | Qwen3.8-Flash-Next | Qwen4-35B-A3B | Nemotron-H | Muse-Glimmer 1.5 |
| --- | --- | --- | --- | --- |
| Architecture id | `qwen4exp` | `qwen4exp` | `nemotron_h` | `museglimmer` |
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | `Qwen4-35B-A3B-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt), built from Qwen's BF16 checkpoint ([model file](../model-file/qwen4-35b-a3b.md)) | `Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`, built from NVIDIA's BF16 checkpoint ([model file](../model-file/nemotron-h.md)) | local NVFP4 pack from Meta's release ([model file](../model-file/museglimmer.md)) |
| Layers, experts | 48 (36 GDN, 12 QSA); 512 per layer, top-10 | 40 (30 GDN, 10 QSA); 256 per layer, top-8, plus one shared | 52 (23 Mamba2, 6 NoPE GQA, 23 MoE); 128 experts per MoE layer, top-6, plus one shared | 52 (39 sliding-window, 13 global gated attention); dense, SwiGLU 19,968 wide |
| Context | default 8,192; `--max-context` sets it | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, up to 1,048,576 |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | DFlash 2 block drafter in the pack, on one card; the pack's MTP drafter with several cards or `--drafter mtp`; `--spec` default 8 | no drafter in the pack; one token per window | DFlash 2 drafter code ported; the local pack has none (plain decode) |
| Chat, tools, thinking | yes; `<tool_call>` tools | yes; `<tool_call>` tools, Qwen's own encoder | yes; `<tool_call>` tools, thinking on or off | yes; `<atem:...>` tool-call messages, recipient messages |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | `none` (off), `low`, `medium` and `high` (`high`), `max` (`xhigh`); a number is refused | no effort levels; thinking on or off | `low`, `medium`, `high`, `xhigh` (`max` = `xhigh`); no off switch (`none` maps to `low`); messages to self (thinking) or user |
| Images | `--vision dynamic`, a GPU number or `cpu` | `--vision dynamic` | no (text only) | not ported yet (text-only first light; upstream vision tower source present, not built) |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | with images, and FFmpeg on the machine | no | no |
| `--kv` | fp16 (default), int8, nvfp4, k8v4, k8v5 | fp16 (default), int8 (recommended), nvfp4; k8v4 and k8v5 are accepted and not measured | fp16 (default) | fp16 (default), fp8, int8, nvfp4 |
| `gpu-mode peer` | up to 4 cards: experts and prompt layers | as Flash-Next (up to 4 cards), not measured on this model; the MTP drafts | no (one card) | no (dense model) |
| `gpu-mode split` | up to 8 cards | as Flash-Next (up to 8 cards), not measured on this model; the MTP drafts | no (one card) | up to 8 cards in code; not validated in this first light |
| Cards by default | the main card alone | the main card alone; on a 16 GB card the experts it cannot hold in RAM | the main card alone; routed experts stay in the mapped pack and are staged per layer | the main card alone; 14.6 GiB of NVFP4 text weights |
| Parallel slots | yes; each slot drafts | yes; each slot drafts; up to 64 (`--max-running`, default 1) | no (one slot) | batch-slot code ported; verified one slot |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off) | as Flash-Next (off) | none | none |
| Prompt skip | no | no | no | no |
| Idle sleep, wake | yes (Linux) | yes (Linux) | no | no (first light) |
| `stralith-bench --quality` | yes | yes | not yet | not yet |
| Guide | [guide](qwen38-flash-next.md) | [guide](qwen4-35b-a3b.md) | [guide](nemotron-h.md) | [guide](museglimmer.md) |
| Precision | [precision](../precision/qwen38-flash-next.md) | [precision](../precision/qwen4-35b-a3b.md) | — | [precision](../precision/museglimmer.md) |
