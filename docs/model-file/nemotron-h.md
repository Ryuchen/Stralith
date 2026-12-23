# Nemotron-H pack

`Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt` is built from NVIDIA's BF16 checkpoint
(`Nemotron-Labs-Cascade-3-30B-A3B`) by `tools/convert/checkpoint_nemotron_h.py`. The engine-facing contract, with
every tensor name and metadata key, is [tools/convert/NEMOTRON_H_PACK.md](../../tools/convert/NEMOTRON_H_PACK.md);
the model itself is described in [docs/models/nemotron-h.md](../models/nemotron-h.md).

```sh
python tools/convert/convert.py \
    --checkpoint Nemotron-Labs-Cascade-3-30B-A3B \
    --out Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt --workers 16
```

Sections (one file, version 2, 20,960,447,148 B):

| Section | Bytes | Contents |
| --- | ---: | --- |
| `gguf` | 4,408,594,432 | 355 non-expert tensors, 4096-aligned: BF16 matrices (embedding, untied head, Mamba2 `ssm_in`/`ssm_out`, attention q/k/v/o, router gate, shared-expert up/down) and F32 norms, Mamba2 `ssm_a` (`-exp(A_log)`), `ssm_dt.bias`, `ssm_d`, conv1d weight/bias and the router's `exp_probs_b.bias` |
| `experts` | 16,523,753,472 | 23 MoE layers × 128 NVFP4 experts, 5,612,688 B each: `[up (1856×2688) | down (2688×1856)]` in 36-byte NVFP4 blocks, then FP32 `{s_up, s_up, s_down, 0}`, zero-padded to 144 B |
| `experts.layout` | 797 | header `# experts nemotron_h v1: layer up_type down_type offset blob_bytes …` and one `layer 40 40 offset blob_bytes` line per MoE layer (1, 3, 6, … 51); offsets are relative to `experts` |
| `tokenizer/*` | 6,266,570 | `vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json` (`"pre": "nemotron_h"`, `ignore_merges`), `chat_template.jinja` |
| `meta` | ≈ 5.7 MB | `arch: "nemotron_h"`, `gguf_kv` (`nemotron_h.*` geometry, `tokenizer.ggml.*`, `tokenizer.chat_protocol: "nemotron"`), `tensors` (offsets relative to `gguf`), `geometry`, `experts`, `checkpoint`, license/provenance |

No `dense`, `dense.index`, `hc8`, `mtp/*` or vision section is written. `meta.tensors` lists only the `gguf`
tensors (with `type`, `type_id`, `shape`, `bytes`, `offset`); the routed experts are reached through
`experts.layout`.

The adapter validates the geometry before any weight is read: the 52-character pattern and `layer.kind` agree
(`M` mamba, `E` moe, `*` attention), `attention.position_encoding == "none"`, `ssm.norm_before_gate` false,
`expert_activation == "relu2"`, `expert_weights_norm` true, the Mamba2 derived widths and GQA group match the
kernels, and every expected tensor has its contract type and shape.

On load, every `gguf` tensor is copied to the card through the shared `LoadPlan`; the `experts` section is mapped
read-only from the pack and the selected expert blobs are staged to the card per MoE layer. `ssm_a` is inverted to
`A_log = log(-ssm_a)` once in `attach` because the shared Mamba2 mixer core evaluates `-exp(A_log)` itself.
