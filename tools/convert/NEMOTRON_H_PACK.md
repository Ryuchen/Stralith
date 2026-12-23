# Nemotron-H (`nemotron_h`) `.basalt` pack — converter contract

This is the engine-facing contract of the pack built by `tools/convert/checkpoint_nemotron_h.py`, from NVIDIA's
BF16 checkpoint `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (local path used for the first conversion:
`E:\迅雷下载\Nemotron-Labs-Cascade-3-30B-A3B`). `tools/convert/arch/nemotron_h.py` is the single source of truth
for the names, shapes, forms and metadata keys; this page explains them and the model semantics the engine must
implement. The converter is `tools/convert/checkpoint_nemotron_h.py`; no C++ code is touched by the converter.

```sh
python3 tools/convert/convert.py \
    --checkpoint "E:\迅雷下载\Nemotron-Labs-Cascade-3-30B-A3B" \
    --out Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt \
    --workers 16
```

Optional: `--name NAME` (default `Nemotron-Labs-Cascade-3-30B-A3B NVFP4`), `--force`. No other flag applies: there is
no `--sections-from`, drafter, vision, `--dense-q8-0`, `--experts-mxfp8`, `--head` etc. for this architecture.
In this workspace run it with the project environment's interpreter (`.venv\Scripts\python.exe`), which has numpy.

Measured on the real checkpoint: **20,960,447,148 bytes ≈ 19.52 GiB (20.96 GB)**.

| Section | Bytes | Notes |
| --- | ---: | --- |
| `gguf` | 4,408,594,432 | 355 tensors, each 4096-aligned inside the section |
| `experts` | 16,523,753,472 | 23 MoE layers × 128 experts × 5,612,688 B |
| `experts.layout` | 797 | 23 lines + header |
| `tokenizer/*` | 6,266,570 | 5 files |
| `meta` | 5,704,364 | `gguf_kv` carries the 131,072-token vocabulary and its 269,443 merges |

Time: CPU-only, 16 workers. The first full run on this machine took **659.6 s (≈ 11 min)** end to end with other
work running on the box (gguf 4.106 GiB at 111 MB/s, experts 15.389 GiB at 26 MB/s, meta 1.1 GB/s); the routed-expert
rounding alone is ≈ 0.44 s per 1856×2688 BF16 matrix on an idle core (5,888 matrices) so ≈ 3 min of pure CPU at 16
workers, and a quieter machine should land nearer 5–7 min. Peak RSS is small: the parent streams the BF16 matrices
straight from the source shards (`add_parts` copies the shard range) and the workers round one expert at a time (≈ 8
experts / 16 matrices per job, depth 8 jobs in flight). Disk: the source is read in place (63 GB; no copy), the
output needs 21 GB. The full pack was verified after the run: every section's SHA-256 (`model_file.verify_all`),
355/355 gguf tensor records against `expected_tensors`, 23 layout lines, sampled expert tails/padding, and sampled
gguf tensors bit-identical to the HF shards.

The pack has **no** `dense`/`dense.index`, no `hc8` (the model has no hyper-connections), no `mtp/*`, no vision.
All sections are written version 2 (one file).

---

## 1. Sections

| Section | Contents |
| --- | --- |
| `gguf` | every non-expert tensor, at 4096-byte alignment; `meta.tensors[name]` has `type`, `type_id`, `shape`, `bytes`, `offset` (relative to the section start). `shape` is the engine shape `[ne0, ne1, ...]`: `ne0` is the contiguous axis, i.e. the row length of the stored numpy/HF row-major matrix `[out, in]` is `ne0 = in`, `ne1 = out`. `y = W x`, `y[o] = Σ_i x[i] * W[o][i]`; row `o` is contiguous. |
| `experts` | NVFP4 (ggml type 40) blobs: for each MoE layer in increasing layer id, expert `0..127`, one blob `[up | down]` + tail, zero-padded to 144 bytes. |
| `experts.layout` | text, header below, then one `layer up_type down_type offset blob_bytes` line per MoE layer (5 whitespace columns so `program/model_registry.cpp:experts_quant` still names the pack NVFP4). |
| `tokenizer/vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, `chat_template.jinja` | extracted by `tools/tokenizer.extract_metadata` from `gguf_kv`; `tokenizer.json` has `"pre": "nemotron_h"`, `"pre_patterns": [<the checkpoint Split regex>]`. |
| `meta` | JSON, described in §4. |

`experts.layout` (exact header — **not** the `v8` name, which is an unrelated engine layout):

```
# experts nemotron_h v1: layer up_type down_type offset blob_bytes (n_expert 128, total 16523753472); a blob is [up | down] then FP32 {s_up, s_up, s_down, 0}
1 40 40 0 5612688
3 40 40 718424064 5612688
... (23 lines, the MoE layers in increasing id: 1,3,6,8,10,13,15,17,20,22,24,27,29,31,34,36,38,40,43,45,47,49,51)
```

`offset` is relative to the `experts` section; layer `i` starts at `i × 128 × 5,612,688`; total 16,523,753,472 bytes.

---

## 2. `gguf` tensors

All sizes are from the real checkpoint. `ne0` = contiguous axis = input width for a matrix; `ne1` = output width.
The stored bytes are row-major `[out, in]` (the HF tensor's own orientation) unless a row below says otherwise.

### Globals

| Pack name | Type | `shape` (`ne0`, `ne1`) | HF source | Bytes |
| --- | --- | --- | --- | ---: |
| `token_embd.weight` | BF16 | [2688, 131072] | `backbone.embeddings.weight` [131072, 2688], bits as stored | 704,643,072 |
| `output_norm.weight` | F32 | [2688] | `backbone.norm_f.weight` (BF16 widened) | 10,752 |
| `output.weight` | BF16 | [2688, 131072] | `lm_head.weight` [131072, 2688], bits as stored (untied) | 704,643,072 |

### Every layer `blk.{N}.` (all 52)

| Pack name | Type | `shape` | HF source | Notes |
| --- | --- | --- | --- | --- |
| `blk.N.attn_norm.weight` | F32 | [2688] | `norm.weight` | the single pre-mixer RMSNorm; **no +1** (plain `w * x / rms`) |

Layer kinds (from `hybrid_override_pattern` at index N, `M`=Mamba2, `*`=attention, `E`=ReLU² MoE):

- Mamba2: `0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 41, 44, 46, 48, 50` (23)
- MoE: `1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51` (23)
- attention: `5, 12, 19, 26, 33, 42` (6)

#### Mamba2 layer (`M`)

| Pack name | Type | `shape` | HF source | Bytes (each) |
| --- | --- | --- | --- | ---: |
| `blk.N.ssm_in.weight` | BF16 | [2688, 10304] | `mixer.in_proj.weight` [10304, 2688], bits as stored | 55,394,304 |
| `blk.N.ssm_out.weight` | BF16 | [4096, 2688] | `mixer.out_proj.weight` [2688, 4096], bits as stored | 22,020,096 |
| `blk.N.ssm_conv1d.weight` | F32 | [4, 6144] | `mixer.conv1d.weight` [6144, 1, 4] | 98,304 |
| `blk.N.ssm_conv1d.bias` | F32 | [6144] | `mixer.conv1d.bias` | 24,576 |
| `blk.N.ssm_a` | F32 | [64] | `mixer.A_log` → **A = -exp(A_log)** in float32 | 256 |
| `blk.N.ssm_dt.bias` | F32 | [64] | `mixer.dt_bias` | 256 |
| `blk.N.ssm_d` | F32 | [64] | `mixer.D` | 256 |
| `blk.N.ssm_norm.weight` | F32 | [4096] | `mixer.norm.weight` | 16,384 |

- **`ssm_in.weight` rows** are `[z (4096) | xBC (6144) | dt (64)]` — `z = rows 0..4095` (gate), `xBC = 4096..10239`
  (`x` 4096, then `B` 1024 = 8 groups × 128, then `C` 1024), `dt = 10240..10303`. 10304 = 4096 + 6144 + 64.
- **`ssm_conv1d.weight` bytes** are rows `[channel][tap]`: channel `c`, tap `k` is at `c*4 + k` (i.e. the HF
  `[6144, 1, 4]` tensor flattened without any transpose). `meta.tensors[...]["shape"]` is `[4, 6144]` because the
  engine's `ne0` is the tap axis (one row = 4 taps = 16 bytes); qwen4exp's `ssm_conv1d.weight` is the same layout.
  `y[t, c] = bias[c] + Σ_{k=0..3} w[c, k] * x[t - 3 + k, c]` (causal, left zero-padded by 3), then SiLU.
- `ssm_a` is already `-exp(A_log)`: the engine reads the negative decay rate directly; do not exp it again.
- `ssm_norm.weight` has **no +1**; `norm_before_gate=False` (see §5).

#### Attention layer (`*`) — **NoPE**

| Pack name | Type | `shape` | HF source | Bytes |
| --- | --- | --- | --- | ---: |
| `blk.N.attn_q.weight` | BF16 | [2688, 4096] | `mixer.q_proj.weight` [4096, 2688] | 22,020,096 |
| `blk.N.attn_k.weight` | BF16 | [2688, 256] | `mixer.k_proj.weight` [256, 2688] | 1,376,256 |
| `blk.N.attn_v.weight` | BF16 | [2688, 256] | `mixer.v_proj.weight` [256, 2688] | 1,376,256 |
| `blk.N.attn_output.weight` | BF16 | [4096, 2688] | `mixer.o_proj.weight` [2688, 4096] | 22,020,096 |

- **No rotary positional encoding, no q/k norm, no bias, no sliding window.** `modeling_nemotron_h.py` never calls a
  rotary and `NemotronHConfig` has no rope fields; `config.json`'s `rope_theta`/`partial_rotary_factor` are unused.
  Plain causal scaled-dot-product attention, GQA 32 query heads / 2 KV heads, `head_dim = 128`, scale
  `1/sqrt(128)`; KV repeated 16×. Position information comes only from the Mamba2 layers.
- q/k/v are the HF `[out, in]` matrices unchanged: `q = W_q x` gives 32×128 values in head order.

#### MoE layer (`E`) — ReLU², no gate projection

| Pack name | Type | `shape` | HF source | Bytes |
| --- | --- | --- | --- | ---: |
| `blk.N.ffn_gate_inp.weight` | BF16 | [2688, 128] | `mixer.gate.weight` [128, 2688], bits as stored; logits are computed in F32 | 688,128 |
| `blk.N.exp_probs_b.bias` | F32 | [128] | `mixer.gate.e_score_correction_bias` (F32 as stored) | 512 |
| `blk.N.ffn_up_shexp.weight` | BF16 | [2688, 3712] | `mixer.shared_experts.up_proj.weight` [3712, 2688] | 19,955,712 |
| `blk.N.ffn_down_shexp.weight` | BF16 | [3712, 2688] | `mixer.shared_experts.down_proj.weight` [2688, 3712] | 19,955,712 |

The shared expert is `down(relu(up(x))^2)` — a ReLU² MLP, **ungated** (there is no `ffn_gate_shexp`,
`ffn_gate_inp_shexp` or `ffn_up_exps`/`ffn_gate_exps` tensor). Routed experts live in `experts` (§3).

---

## 3. `experts` — NVFP4 routed experts

23 MoE layers × 128 experts. Each expert has two matrices, both **rounded once from BF16** (the source is BF16; there
is no pre-quantized checkpoint):

- `up` = `mixer.experts.E.up_proj.weight` [1856, 2688]
- `down` = `mixer.experts.E.down_proj.weight` [2688, 1856]

Forward: `expert(x) = down(relu(up(x))^2)`. There is **no gate_proj** in the source (128 experts × 2 matrices).

### Blob layout (5,612,688 bytes, 144-aligned)

| Part | Offset | Bytes |
| --- | ---: | ---: |
| `up` NVFP4 rows | 0 | 1,856 × 1,512 = 2,806,272 |
| `down` NVFP4 rows | 2,806,272 | 2,688 × 1,044 = 2,806,272 |
| FP32 tail | 5,612,544 | 16 |
| zero padding | 5,612,560 | 128 |

- A Stralith NVFP4 block is **36 bytes per 64 values**: 4 UE4M3 group scales (one per 16 values), then 32 code bytes.
  In the code bytes, sub-block `s` (0..3) is bytes `8s..8s+7`; low nibbles are values `16s..16s+7` in order and high
  nibbles are values `16s+8..16s+15`. `E2M1` code values: `0,.5,1,1.5,2,3,4,6` and their negatives (bit 3 = sign).
  This is the existing type 40 (`S.NVFP4`) layout produced by `checkpoint_experts.nvfp4_rows`.
- Padding `[expert_ff, hidden]` row lengths: `hidden = 2688 = 42×64`, `expert_ff = 1856 = 29×64`. Both are whole
  NVFP4 rows; do not pad the pack to 2816 (the engine's generic per-entry kernels take `n_embd` / `n_ff` at runtime;
  the `native_expert_supported()` `n_embd % 256` guard has to be relaxed for 2688 — engine task).
- **FP32 tail = `{s_up, s_up, s_down, 0}`**, where `s_up` is the up matrix's tensor scale and `s_down` the down
  matrix's. The engine's ReLU² path (`kernels::native_expert_gateless` / `Relu2`, `native_expert_grouped`) splits the
  up rows into gate and up halves; the gate/up kernels read tail[0] and tail[1], so both must be `s_up`
  (`tail[0] == tail[1] == s_up`); down reads tail[2]. `tail[3]` is 0.
- Rounding rule (identical to `checkpoint_qwen35moe` / `checkpoint_experts.nvfp4_quantize`): per matrix
  `s = amax / (6 × 448)`; per 16-value group the UE4M3 scale of least squared error among the 25 codes
  `amax/6` half to four times; E2M1 magnitudes rounded to nearest. CPU only (no CUDA dependency); deterministic.
- Layer ordering: MoE layers in increasing id; expert `0..127`; within an expert `up` then `down`.

`meta.experts` and `meta.checkpoint.experts` record this; `meta.checkpoint.experts.tail`,
`meta.experts.tail` state `{s_up, s_up, s_down, 0}`.

---

## 4. `meta` and `gguf_kv`

`meta` keys: `format` ("stralith"), `version` (2), `name`, `arch` ("nemotron_h"), `converter` (`{"tool": "tools/convert/convert.py"}`),
`sources` (13 shards: name, size, first/last-64MiB fingerprint), `gguf_kv`, `tensors` (the 355 gguf tensors, records
`{type, type_id, shape, bytes, offset}` — **no** `"section"`; default `gguf`), `conversions` (`{compat_bf16: false,
tensors: [...]}` records for the BF16→F32 / ssm_a / conv1d conversions, with `source_sha256`), `license` (`id`
"openmdw-1.1", `name` "OpenMDW License Agreement, version 1.1", `url`; the HF dir has no LICENSE file, only the
README front matter, so no text is embedded), `hf_config` (the raw `config.json`), `geometry` (the `nemotron_h.*`
keys without the prefix), `experts` (`format: "nvfp4"`, `count: 128`, `used: 6`, `ff: 1856`, `hidden: 2688`,
`layers: 23`, `blob_bytes: 5612688`, `total_bytes: 16523753472`, `roles: ["up","down"]`, `layout: "nemotron_h v1"`,
`tail`). `meta.checkpoint` holds `dir`, `config_sha256`, `tokenizer_sha256`, `dense` (form, `stored <- source`
counts, transforms), `experts` (source/repack/tail details).

`gguf_kv` — **the keys the engine must validate** (all geometry keys are under `nemotron_h.`):

| Key | Real value | Meaning / engine check |
| --- | --- | --- |
| `general.architecture` | `"nemotron_h"` | selects the adapter |
| `nemotron_h.block_count` | 52 | == `len(layer.kind)`; 52 tensors per layer table |
| `nemotron_h.context_length` | 1048576 | max position (the model's config; no RoPE) |
| `nemotron_h.embedding_length` | 2688 | hidden size |
| `nemotron_h.vocab_size` | 131072 | token embedding rows |
| `nemotron_h.hybrid_override_pattern` | `MEMEM*EMEMEM*…` | exact 52-char pattern |
| `nemotron_h.layer.kind` | `["mamba","moe",…]` | 52 strings; per-layer mixer kind; must equal the pattern (`M`→mamba, `*`→attention, `E`→moe). The HF `NemotronHConfig` assert only allows `[*-M]`; `E` is MoE (its dispatch falls through to the else branch) — the pack's alphabet is explicit. |
| `nemotron_h.attention.head_count` | 32 | query heads |
| `nemotron_h.attention.head_count_kv` | 2 | KV heads (GQA repeat 16) |
| `nemotron_h.attention.key_length` | 128 | head_dim |
| `nemotron_h.attention.value_length` | 128 | == key_length |
| `nemotron_h.attention.layer_norm_rms_epsilon` | 1e-05 | all RMSNorms |
| **`nemotron_h.attention.position_encoding`** | **`"none"`** | **NoPE: do NOT apply RoPE.** No `rope.*` keys are emitted. Failing to honor this silently changes logits. |
| `nemotron_h.attention.sliding_window` | 0 | 0 = none; causal full attention |
| `nemotron_h.ssm.conv_kernel` | 4 | depthwise conv1d taps |
| `nemotron_h.ssm.state_size` | 128 | N (per head) |
| `nemotron_h.ssm.head_count` | 64 | Mamba2 heads (`mamba_num_heads`) |
| `nemotron_h.ssm.head_dim` | 64 | P |
| `nemotron_h.ssm.group_count` | 8 | B/C groups (`n_groups`; not the MoE `n_group`) |
| `nemotron_h.ssm.time_step_rank` | 64 | dt width (== head_count) |
| `nemotron_h.ssm.inner_size` | 4096 | = head_count × head_dim |
| `nemotron_h.ssm.conv_channels` | 6144 | = inner_size + 2 × group_count × state_size |
| `nemotron_h.ssm.in_proj_width` | 10304 | = inner_size + conv_channels + time_step_rank |
| `nemotron_h.ssm.norm_group_size` | 512 | gated RMSNorm group size = inner_size / group_count |
| `nemotron_h.ssm.hidden_act` | `"silu"` | conv activation (and the gate's SiLU) |
| `nemotron_h.ssm.norm_before_gate` | `false` | gate is applied **before** the group RMSNorm (§5) |
| `nemotron_h.expert_count` | 128 | routed experts per MoE layer |
| `nemotron_h.expert_used_count` | 6 | top-k |
| `nemotron_h.expert_feed_forward_length` | 1856 | routed expert width (up rows, down columns) |
| `nemotron_h.expert_shared_feed_forward_length` | 3712 | shared expert width |
| `nemotron_h.expert_shared_count` | 1 | one shared ReLU² MLP |
| `nemotron_h.expert_weights_norm` | `true` | normalize the top-k sigmoid weights before scaling |
| `nemotron_h.expert_weights_scale` | 2.5 | routed_scaling_factor |
| `nemotron_h.expert_group_count` | 1 | n_group (group-limited routing is a no-op at 1) |
| `nemotron_h.expert_group_used_count` | 1 | topk_group |
| `nemotron_h.expert_activation` | `"relu2"` | `down(relu(up(x))²)`, no gate matrix |

Also in `gguf_kv`: `general.type` ("model"), `general.name`, `general.file_type` (40), `general.quantization_version`
(2), `general.license` ("other"), `general.license.name` ("openmdw-1.1"), `general.license.link`
("https://openmdw.ai/license/1-1/"), `general.base_model.*` (from the README front matter), `general.sampling.temp`
1.0 / `top_p` 0.95 / `top_k` -1 (the README's documented server defaults; overridden from `generation_config.json`
when it carries sampling values), and the tokenizer keys:

- `tokenizer.ggml.model` = `"gpt2"`, `tokenizer.ggml.pre` = **`"nemotron_h"`**, `tokens` (131072), `token_type`
  (NORMAL 1 / CONTROL 3 / USER_DEFINED 4), `merges` (269443), `bos_token_id` 1, `eos_token_id` 11 (`<|im_end|>`),
  `padding_token_id` 11, `add_bos_token` false.
- `tokenizer.ggml.eos_token_ids` = `[2, 11]`: the **generation config's** full stop set (`</s>` and `<|im_end|>`);
  the scalar `eos_token_id` stays the tokenizer's own one. The engine's `TokenNames.eos` should list both names
  (`</s>`, `<|im_end|>`), as the model card's generation config does; the server dialect is selected by arch
  `nemotron_h`.
- `tokenizer.chat_template` = the root `chat_template.jinja` (10,667 bytes, ChatML boundaries; thinking default on,
  `truncate_history_thinking` false; see the README), also written as `tokenizer/chat_template.jinja`.
- `tokenizer.chat_protocol` = **`"nemotron"`** (the Qwen-style serve dialect for this model; NOT qwen4's Python
  encoder).

Tokenizer modelling notes: byte-level BPE, `ignore_merges=true` (a piece that is a vocabulary entry is that token),
`byte_fallback=false`, `normalizer=null`; pre-tokenizer is the checkpoint's own single Split regex followed by
`ByteLevel(use_regex=false)`:
`[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
It is registered in `tools/tokenizer.py` as `NEMOTRON_H_SPLIT` → `PRE_PATTERNS["nemotron_h"]`,
`PRE_SOURCES["nemotron_h"]`, and `"nemotron_h"` in `IGNORE_MERGES`; the C++ pre-tokenizer must carry the same
regex/ignore_merges (owner: nemotron-tokenizer). Token types: ids 0–11 CONTROL, 12–17 (`<think>`, `</think>`,
`<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`) USER_DEFINED, 18–999 CONTROL, rest NORMAL.

---

## 5. Forward semantics the engine must implement (from `modeling_nemotron_h.py`)

`h = embedding[token]` (BF16); for each layer `l`:

```
x = rms_norm(h)               # NemotronHRMSNorm, weight blk.l.attn_norm.weight, eps 1e-5, no +1
h = h + mixer_kind(x)         # residual_in_fp32 = false
```

Final: `logits = lm_head(rms_norm_f(h))` (F32 logits) where `output_norm.weight` is `norm_f`, no +1, no bias.

**Mamba2 (`M`)** — weights `ssm_in`, `ssm_conv1d.weight/bias`, `ssm_a`, `ssm_dt.bias`, `ssm_d`, `ssm_norm.weight`,
`ssm_out`:

```
p = W_in x                                       # 10304 = z[0:4096] | xBC[4096:10240] | dt_raw[10240:10304]
z = p[0:4096]; xbc = p[4096:10240]; dt_raw = p[10240:10304]
xbc = silu(conv1d_causal(xbc))                   # depthwise k=4, bias, left pad 3, then SiLU
x = xbc[0:4096]; B = xbc[4096:5120]; C = xbc[5120:6144]   # B,C: 8 groups × state 128
dt = softplus(dt_raw + dt_bias)                  # NO clamp (time_step_limit = (0, inf))
A = ssm_a                                        # already -exp(A_log), 64 heads
y[h, p, n] = Σ_{t'<=t} exp(Σ_{s=t'+1..t} dt[s,h] * A[h]) * (dt[t',h] * B[g, t', n]) * x[t',h,p] * C[g, t, n]
y[h, p] = y[h, p] + D[h] * x[h, p]               # D = ssm_d, per head
# gated group RMSNorm, norm_before_gate = False: the gate is applied BEFORE the norm
xg = y * silu(z)
for each group of 512 values: out = xg * rsqrt(mean(xg^2) + 1e-5) * ssm_norm.weight
out = W_out out                                  # ssm_out: 4096 -> 2688
```

The scan is the standard Mamba2 chunked scan (chunk_size 128); B and C have 8 groups (heads 0..7 share group 0, etc.
— `head h` uses group `h // (64/8)`), each of 128 state values; `x`, `y` are 64 heads × head_dim 64.
`ssm_a` is negative; `dt` is not clamped; initial conv/SSM state zero.

**Attention (`*`)** — no positional encoding, no q/k norm, no bias:

```
q = W_q x  (32 × 128); k = W_k x, v = W_v x (2 × 128)
k,v repeated 16× to 32 heads; causal SDPA scale 1/sqrt(128)
out = W_o (attention_output)
```

**MoE (`E`)** — router + 128 routed ReLU² experts + 1 shared ReLU² expert:

```
logits = x @ ffn_gate_inp^T              # in F32
scores = sigmoid(logits)
choice = scores + exp_probs_b.bias       # selection only; n_group=1/topk_group=1
idx = topk(choice, 6)                    # k = expert_used_count
w = scores[idx]; w = w / (sum(w) + 1e-20) * 2.5   # expert_weights_norm true, routed_scaling_factor
routed = Σ_j w_j * down_{idx_j}(relu(up_{idx_j}(x))^2)
shared = down_shexp(relu(up_shexp(x))^2)          # same normed x; ungated ReLU²
mixer_out = routed + shared
```

`relu(u)^2` (`relu2`) is the activation for both routed and shared experts. The shared expert input is the same
block-normalized `x` as the router and the routed experts (`NemotronHMOE.forward` takes `residuals = hidden_states`
and `shared_experts(residuals)`).

No MTP layer, no vision tower, no hyper-connections, no MTP/DFlash drafter in this checkpoint.

---

## 6. What this pass does and does not do

Done:

- `tools/convert/arch/nemotron_h.py`: geometry, expected-tensor contract, `experts.layout` text, metadata keys,
  validation (`Geometry.from_config` / `from_kv`), `FORM`, `NemotronH` arch registration.
- `tools/convert/checkpoint_nemotron_h.py`: streaming HF safetensors → `.basalt` (BF16 gguf copies + F32 conversions
  + NVFP4 experts on workers + tokenizer/chat metadata + license/provenance).
- `tools/convert/convert.py`: `--checkpoint DIR` dispatches `model_type == "nemotron_h"` here; `--gguf` for
  `nemotron_h` refuses with a pointer to the checkpoint path; `--help`/docstring updated.
- `tools/tokenizer.py`: `NEMOTRON_H_SPLIT` / `PRE_PATTERNS` / `PRE_SOURCES` / `IGNORE_MERGES` for `nemotron_h`.
- `tools/convert/test_nemotron_h.py`: synthetic `MEME*` checkpoint end-to-end + contract + tokenizer + (when the
  real checkpoint is present) real config/tokenizer/Plan checks.

Not in this pass (documented as remaining work):

- **Dense tensors are BF16, not NVFP4/Q8_0.** Only the routed experts are NVFP4. `ssm_in`, `ssm_out`, attention
  q/k/v/o, `ffn_gate_inp`, shared experts, embeddings and the head are BF16; norms/1-D/conv/routing bias are F32.
  This is the lossless v0 pack (19.5 GiB); shrinking dense projections would need Q8_0/Q6_K/NVFP4 dense kernels and a
  converter switch, not a new tensor layout.
- **No C++ engine support** in this task (no `src/models/nemotron_h` yet; owned by the engine implementer). The
  engine's `native_expert_supported()` currently rejects `n_embd % 256 != 0`; 2688 has to be allowed for the generic
  NVFP4 per-entry kernels (do not pad the pack).
- **C++ pre-tokenizer**: the serve/engine tokenizer must know `nemotron_h` = the regex above + `ignore_merges`
  (Python side added; C++ side is nemotron-tokenizer's task).
- No `--sections-from`, `--stream-shards`, `--dense-q8-0`, `--experts-mxfp8`, drafter, vision or MTP options for
  this architecture (the checkpoint has none of those).
- The final 63 GB → 21 GB conversion is to be run by the lead after this converter and its tests are stable (it has
  been validated on a synthetic checkpoint and the real config/tokenizer/Plan; the full run is the remaining step).
