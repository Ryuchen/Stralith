# Muse-Glimmer 1.5 `.basalt` pack contract (and the Cyber-NVFP4 build)

This documents the `museglimmer` pack produced by `tools/convert/checkpoint_museglimmer.py` (with
`checkpoint_museglimmer_vision.py`, and `checkpoint_museglimmer_drafter.py` when `--drafter` is given), what its
sections, metadata and tensors mean, and the real build from
`E:\迅雷下载\Muse-Glimmer-1.5-30B-Cyber-NVFP4`.

The converter is ported from `upstream/main` and adapted to this branch:

- `meta.format` is `"stralith"` (this branch's pack format name; upstream writes `"basalt"`). The file extension and
  magic are still `.basalt` / `BASALTMF`, version 2.
- `tokenizer.chat_protocol = "museglimmer"` is written into `gguf_kv` so `serve/models/__init__.py` can select the
  dialect. Upstream selected the dialect by `arch` alone; the converter still writes the same tokenizer metadata
  (`tokenizer.ggml.pre = "museglimmer"`).
- `tools/tokenizer.py` registers `museglimmer` as `INKLING2_PATTERNS` with `PRE_SOURCES["museglimmer"] = "GPT4O"` and in
  `IGNORE_MERGES`. The release's `tokenizer.json` Split regex is byte-identical to `INKLING2_PATTERNS[0]` (verified:
  both 274 chars, equal strings), and `model.ignore_merges` is `true`.
- Nothing in the tensor/byte layout differs from upstream.

## Result of the real build

| | |
| --- | --- |
| source | `E:\迅雷下载\Muse-Glimmer-1.5-30B-Cyber-NVFP4` (5 shards, 2,778 tensors, `index.total_size` 17,401,429,896 B) |
| source files | `model-00001-of-00005.safetensors` 4,453,729,620; `-00002` 4,486,716,256; `-00003` 4,486,716,240; `-00004` 2,243,357,852; `-00005` 1,730,909,928 |
| command | `python tools/convert/convert.py --checkpoint "E:\迅雷下载\Muse-Glimmer-1.5-30B-Cyber-NVFP4" --out "G:\Stralith\models\Muse-Glimmer-1.5-30B-Cyber-NVFP4.basalt" --name "Muse-Glimmer-1.5-30B Cyber NVFP4" --workers 16` |
| output | `G:\Stralith\models\Muse-Glimmer-1.5-30B-Cyber-NVFP4.basalt` |
| output size | **17,437,004,074 bytes** = 16.2395 GiB = 17.437 GB (expected 17,437,004,074; matches) |
| output SHA-256 | `6529975ee26789d2a252e2a787ad56d8104a1070d82a49e586b916a74f23056b` |
| conversion time | 128.7 s converter-reported, 129.4 s wall (the text+vision pack copies release bytes; `--workers` is unused by this path) |
| verify time | 303 s (verify reports 304.5 s wall) |
| `meta.name` | `Muse-Glimmer-1.5-30B Cyber NVFP4` |
| `meta.arch` | `museglimmer` |
| `meta.format` / version | `stralith` / 2 |
| sections | 7: 5 × `tokenizer/*`, `gguf`, `meta` |
| license | Apache-2.0 (card `license: apache-2.0`) |

The model card says "17.40 GB": that is the decimal size of the five source shards. The pack is 17.437 GB decimal
because of section alignment, the padded embedding/head rows, and the tokenizer + meta sections (the `meta` section is
9,670,954 B because it embeds the 202,048-token vocabulary, 439,802 merges and chat template).

### Expected size, from the plan

| part | bytes |
| --- | ---: |
| tensor bytes, text (`token_embd`, `output`, `output_norm`, `blk.*`) | 15,670,794,888 |
| tensor bytes, vision (`v.*`) | 1,730,770,120 |
| all tensor bytes | 17,401,565,008 |
| 4096-byte tensor alignment padding in `gguf` | 3,150,000 |
| `gguf` section | 17,404,715,008 |
| tokenizer sections and alignment before `gguf` | 20,971,520 |
| `meta` section + its 2 MiB section alignment | 11,317,546 |
| **whole file** | **17,437,004,074** |

Reconciliation with the release: its 2,778 tensor payloads total 17,401,086,400 B; the five shard files total
17,401,429,896 B (the 343,496 B difference is safetensors headers/index overhead, which the pack does not copy). The
pack's 17,401,565,008 B of tensor payload is +478,608 B over the release's payloads: +479,232 B because the embedding
and head each grow from 202,048 to 202,112 rows (zero padding), offset by -624 B because each layer's q/gate/k/v
projections share one `weight_scale_2` in the pack (4 B `.scale`) where the release stores four identical copies
(16 B): 52 × 12 B. `gguf` contains each tensor once at a 4096-byte multiple; the 3,150,000 B difference between
17,401,565,008 and the 17,404,715,008 `gguf` section is that 4096-byte alignment padding.

## Sections (file order)

| section | offset | bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `tokenizer/chat_template.jinja` | 2,097,152 | 17,034 | `ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3` |
| `tokenizer/merges.txt` | 4,194,304 | 5,431,037 | `c764d0b89fe342cb9c0fe69cd027ef70b0318fd9ce80a6c8fedb98c848768f51` |
| `tokenizer/token_type.json` | 10,485,760 | 606,144 | `b7cc55d74bfd62384abf68ab165e771aa4150ca22d8b84416684f74cee7072ed` |
| `tokenizer/tokenizer.json` | 12,582,912 | 703 | `2f50abc3c168abd7138a3f6fffc197d0adf102d1b72b20a1c77769cf23117ccb` |
| `tokenizer/vocab.json` | 14,680,064 | 4,442,420 | `a22c018797d1e8b9fffb71950110a0bde98647c46972dff8e72bc8d896de98fa` |
| `gguf` | 20,971,520 | 17,404,715,008 | `0c69a2f3bb04c5f691d617bd8b944b638b3085f64efc1ae522d49b5e141ac2e0` |
| `meta` | 17,427,333,120 | 9,670,954 | `21aa0ab4e17a6ab4b96efb3abf36d42d5b18137c9715236aa52f6baf0ec775c3` |

Every section starts at a multiple of 2 MiB (`SECTION_ALIGN`). Section order is the converter's write order:
`tokenizer/*` sorted by name, `gguf`, `meta`. `meta` names each tensor's byte offset inside `gguf`; there is only one
`gguf` tensor area (no `dense`, `dense.index`, `experts`, `hc8`, `dflash`/drafter or separate vision section).

### `tokenizer/*`

`tools/tokenizer.extract_metadata(kv, tmp)` writes the five files from `gguf_kv`; the bytes are the engine/server's
reference tokenizer input, not the release's `tokenizer.json` itself:

- `vocab.json`: 202,048 token strings -> ids (200,000 BPE entries then 2,048 added `<|...|>` tokens).
- `merges.txt`: 439,802 merge pairs, rank order.
- `token_type.json`: 202,048 ints: 1 (`NORMAL`) for ids 0..199,999, 3 (`CONTROL`) for 200,000..202,047.
- `tokenizer.json`: `{model:"gpt2", pre:"museglimmer", vocab_size:202048, n_merges:439802, special_ids:{...},
  add_bos_token:false, pre_patterns:[<the checkpoint Split regex>], pre_pattern_source:"...GPT4O..."}`.
- `chat_template.jinja`: the release's `chat_template.jinja` verbatim (17,034 B).

`gguf_kv` tokenizer keys: `tokenizer.ggml.model="gpt2"`, `tokenizer.ggml.pre="museglimmer"`,
`tokenizer.ggml.tokens` (202,048), `tokenizer.ggml.token_type`, `tokenizer.ggml.merges`, `tokenizer.ggml.bos_token_id=200000`,
`tokenizer.ggml.eos_token_id=200001`, `tokenizer.ggml.padding_token_id=200018`, `tokenizer.ggml.add_bos_token=false`,
`tokenizer.chat_template`, `tokenizer.chat_protocol="museglimmer"`. The release's `generation_config.json` stop list is
`[200001, 200008]` (`<|end_of_text|>`, `<|eot|>`); only the scalar `eos_token_id` is in `tokenizer.ggml.*` (upstream
behaviour), and the full list is in `generation_config.json` next to the source, not in the pack. The scalar is kept on
purpose: `serve/models/museglimmer.py` stops on the textual `(EOT, END_TEXT)` pair and the C++ adapter's `TokenNames.eos`
covers both 200001/200008, so no `tokenizer.ggml.eos_token_ids` key is needed. Cross-checked by the tokenizer owner
(task-11) against this pack: it loads through `serve.server.tokenizer_of` as pre `museglimmer`, `ignore_merges=True`,
202,048 tokens / 439,802 merges, and the golden prompt ids match the Hugging Face tokenizer.

## `meta` section

Keys: `format`, `version`, `name`, `arch`, `converter`, `sources`, `gguf_kv`, `tensors`, `license`, `checkpoint`.

- `sources`: the five shard names, sizes and `fingerprint_sha256_first_last_64mib_and_size` (first/last 64 MiB + size).
- `converter`: `{"tool": "tools/convert/convert.py"}`.
- `license`: `{"name": "Apache-2.0"}`.
- `checkpoint`: `dir`, `config_sha256` (`9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e`), and prose records
  `nvfp4`, `norms`, `bits`, `vision` describing the byte moves (see below).
- `tensors`: 1,548 entries keyed by GGUF name, each `{type, type_id, shape, bytes, offset, how}`:
  - `how` ∈ `as_stored` (724), `nvfp4_as_stored` (312), `weight_scale_2` (312), `mxfp8_blocks` (150),
    `bf16_stacked` (50).
  - types: `NVFP4_PLANES` type_id 45 (312), `MXFP8` type_id 46 (150), `BF16` type_id 30 (618), `F32` type_id 0 (468).
  - `shape` is the GGUF/engine order `[K, rows]` (contiguous axis first); `offset` is inside `gguf` and a multiple of
    4096; `bytes` is the exact tensor size.

### `gguf_kv`

60 keys:

- `general.architecture="museglimmer"`, `general.type="model"`, `general.name`, `general.license="apache-2.0"`,
  `general.file_type=45`, `general.quantization_version=2`;
  `general.sampling.top_k=64`, `general.sampling.top_p=0.95f`, `general.sampling.temp=1.0` (from
  `generation_config.json`, stored as F32); `general.base_model.count=1`, `general.base_model.0.name="Muse Glimmer 1.5
  30B Cyber"`, `.organization="sergiogmn"`, `.repo_url="https://huggingface.co/sergiogmn/Muse-Glimmer-1.5-30B-Cyber"`
  (from the README front matter).
- Text geometry (`museglimmer.*`): `block_count=52`, `context_length=1048576`, `embedding_length=6656`,
  `feed_forward_length=19968`, `vocab_size=202048`, `attention.head_count=32`, `attention.head_count_kv=2`,
  `attention.key_length=128`, `attention.value_length=128`, `attention.sliding_window=2048`,
  `attention.sliding_window_pattern` = 52 bools (39 `true` sliding / 13 `false` full; every 4th layer is full),
  `attention.layer_norm_rms_epsilon=1e-5`, `attention.post_norm_epsilon=1e-8`, `attention.q_scale=3.87`,
  `rope.freq_base=500000.0`, `output_multiplier=0.19611613513818404`, `final_logit_softcapping=20.0`,
  `image_token_id=200092`, `video_token_id=200091`. Values cast to F32 where the release stores them as float.
- Vision geometry (`museglimmer.vision.*`): `block_count=50`, `embedding_length=1536`, `feed_forward_length=8960`,
  `attention.head_count=16`, `attention.layer_norm_epsilon=1e-5`, `full_attention_pattern` = 50 bools (every 4th layer
  full), `patch_size=14`, `merge_size=2`, `temporal_patch_size=2`, `position_grid=32`, `rope.freq_base=10000.0`,
  `projector_hidden_size=4096`, `max_image_tokens=4096`, `max_video_frame_tokens=256`, `video_fps=2.0`,
  `video_max_frames=600`, `video_compression_ratio=4` (from `processor_config.json` where present).
- Tokenizer keys as above.

There is no `museglimmer.dflash.*` key in this pack (no drafter was supplied). `gguf_kv` is checked by `verify_museglimmer`
against a fresh `model_kv` recomputation from the release.

## Tensor contract

### Text (GGUF names)

`gguf` starts with `token_embd`, `output`, `output_norm`, then for `l = 0..51` the block `blk.{l}.*`:

| pack tensor | type | shape `[K, rows]` | source (`model.language_model.`) |
| --- | --- | --- | --- |
| `token_embd.weight` | `NVFP4_PLANES` | `[6656, 202112]` | `embed_tokens.weight` + `.weight_scale` (padded from 202,048 rows) |
| `token_embd.scale` | F32 `[1]` | | `embed_tokens.weight_scale_2` |
| `output.weight` | `NVFP4_PLANES` | `[6656, 202112]` | `lm_head.weight` + `.weight_scale` (padded) |
| `output.scale` | F32 `[1]` | | `lm_head.weight_scale_2` |
| `output_norm.weight` | BF16 `[6656]` | | `norm.weight` |
| `blk.{l}.attn_norm.weight` | BF16 `[6656]` | | `layers.{l}.input_layernorm.weight` |
| `blk.{l}.attn_qgkv.weight` | `NVFP4_PLANES` | `[6656, 8704]` | `self_attn.{q,gate,k,v}_proj` stacked by rows in that order: 4096+4096+256+256 |
| `blk.{l}.attn_qgkv.scale` | F32 `[1]` | | their one shared `weight_scale_2` |
| `blk.{l}.attn_output.weight` | `NVFP4_PLANES` | `[4096, 6656]` | `self_attn.o_proj` |
| `blk.{l}.attn_output.scale` | F32 `[1]` | | `self_attn.o_proj.weight_scale_2` |
| `blk.{l}.post_attention_norm.weight` | BF16 `[6656]` | | `post_attention_layernorm.weight` |
| `blk.{l}.ffn_norm.weight` | BF16 `[6656]` | | `pre_feedforward_layernorm.weight` |
| `blk.{l}.ffn_gate.weight` | `NVFP4_PLANES` | `[6656, 19968]` | `mlp.gate_proj.weight` + `.weight_scale` |
| `blk.{l}.ffn_gate.scale` | F32 `[1]` | | `mlp.gate_proj.weight_scale_2` (must equal `up_proj`'s) |
| `blk.{l}.ffn_gate.input_scale` | F32 `[1]` | | `mlp.gate_proj.input_scale` (must equal `up_proj`'s) |
| `blk.{l}.ffn_up.weight` | `NVFP4_PLANES` | `[6656, 19968]` | `mlp.up_proj` |
| `blk.{l}.ffn_up.scale` | F32 `[1]` | | `mlp.up_proj.weight_scale_2` |
| `blk.{l}.ffn_up.input_scale` | F32 `[1]` | | `mlp.up_proj.input_scale` |
| `blk.{l}.ffn_down.weight` | `NVFP4_PLANES` | `[19968, 6656]` | `mlp.down_proj` |
| `blk.{l}.ffn_down.scale` | F32 `[1]` | | `mlp.down_proj.weight_scale_2` |
| `blk.{l}.ffn_down.input_scale` | F32 `[1]` | | `mlp.down_proj.input_scale` |
| `blk.{l}.post_ffw_norm.weight` | BF16 `[6656]` | | `post_feedforward_layernorm.weight` |

Per-layer order in `gguf` is: `attn_norm`, `attn_qgkv`(+scale), `attn_output`(+scale), `post_attention_norm`,
`ffn_norm`, `ffn_gate`(+scale, input_scale), `ffn_up`(+scale, input_scale), `ffn_down`(+scale, input_scale),
`post_ffw_norm`.

### Vision (GGUF names, 659 tensors)

`v.*` comes after the text tensors. `W=1536`, `F=8960`, `text_w=6656`, `proj=4096`, `out=6144`.

| pack tensor | type | shape `[K, rows]` | source |
| --- | --- | --- | --- |
| `v.patch_embd` | BF16 | `[1176, 1536]` | `model.vision_tower.patch_embedder.patch_embedding.weight` (release `[1536, 2*3*14*14]`) |
| `v.position_embd` | BF16 | `[1536, 1024]` | `...patch_embedder.position_embedding_table.weight` (release `[1024, 1536]`) |
| `v.ln_pre.weight` / `.bias` | BF16 | `[1536]` | `model.vision_tower.ln_pre.*` |
| `v.ln_post.weight` / `.bias` | BF16 | `[1536]` | `model.vision_tower.ln_post.*` |
| `v.adapter_fc1` | BF16 | `[6144, 4096]` | `model.vision_adapter.fc1.weight` (release `[4096, 6144]`) |
| `v.adapter_fc2` | BF16 | `[4096, 4096]` | `model.vision_adapter.fc2.weight` |
| `v.projection` | BF16 | `[4096, 6656]` | `model.vision_projection.weight` (release `[6656, 4096]`) |
| `v.blk.{l}.ln1.weight` / `.bias` | BF16 | `[1536]` | `layers.{l}.norm1.*` |
| `v.blk.{l}.ln2.weight` / `.bias` | BF16 | `[1536]` | `layers.{l}.norm2.*` |
| `v.blk.{l}.attn_qkv.weight` | `MXFP8` (46) | `[1536, 4608]` | `attn.{q,k,v}_proj` stacked q, k, v by rows |
| `v.blk.{l}.attn_qkv.bias` | BF16 | `[4608]` | the three biases one after another (`bf16_stacked`) |
| `v.blk.{l}.attn_out.weight` | `MXFP8` (46) | `[1536, 1536]` | `attn.proj` |
| `v.blk.{l}.attn_out.bias` | BF16 | `[1536]` | `attn.proj.bias` |
| `v.blk.{l}.ffn_up.weight` | `NVFP4_PLANES` (45) | `[1536, 8960]` | `mlp.fc1` (W4A16 NVFP4) |
| `v.blk.{l}.ffn_up.scale` | F32 `[1]` | | `mlp.fc1.weight_scale_2` |
| `v.blk.{l}.ffn_up.bias` | BF16 | `[8960]` | `mlp.fc1.bias` |
| `v.blk.{l}.ffn_down.weight` | `MXFP8` (46) | `[8960, 1536]` | `mlp.fc2` |
| `v.blk.{l}.ffn_down.bias` | BF16 | `[1536]` | `mlp.fc2.bias` |

Per vision layer order: `ln1.weight`, `ln1.bias`, `ln2.weight`, `ln2.bias`, `attn_out.bias`, `ffn_up.bias`,
`ffn_down.bias`, `attn_qkv.weight`, `attn_qkv.bias`, `attn_out.weight`, `ffn_up.weight`, `ffn_up.scale`, `ffn_down.weight`.
The release's vision attention/MLP has no separate q/k norm/rope tensors; only these.

### Quantized byte layouts

- **`NVFP4_PLANES` (type_id 45)** — shape `[K, R]` where `R` is a multiple of 128:
  - bytes `[0, R*K/2)`: E2M1 codes, row-major `[R][K/2]`, release bytes unchanged.
  - bytes `[R*K/2, R*K/2 + R*K/16)`: UE4M3 block scales (one per 16 values) re-tiled: for each 128-row block and
    4-group block (64 values), a 512-byte tile in row-block-major order; within a tile byte index is
    `(r % 32) * 16 + ((r % 128) // 32) * 4 + (g % 4)` (r = row in block, g = group in block).
  - `bytes = R*K/2 + R*K/16`; for `R = 8704, K = 6656`: 32,587,776 B. The embedding/head have `R = 202112` with
    the last 64 rows zero in both the code and scale planes.
  - `.scale` is the release's FP32 `weight_scale_2` as one F32.
- **`MXFP8` (type_id 46)** — shape `[K, R]`, `K % 128 == 0`, bytes `= R*K/128*132`: per 128 values along K,
  4 UE8M0 scale bytes (for the four 32-value groups), then the 128 E4M3 codes. That is the release's codes/scales
  moved into blocks; `rows` are stacked in the order given above.
- **BF16** — raw release BF16 bytes (2 per value). Centered text norms are stored as-is (`w`); the engine applies `1+w`.
  No norm is folded.
- **F32** — `weight_scale_2` and `MLP input_scale` copies, 4 bytes each.
- 52 layers × 5 text NVFP4 matrices = 260, + embedding + head = 262, + 50 vision fc1 = 312 `NVFP4_PLANES`;
  52 × 3 = 156 MLP `input_scale`s; text BF16 = 52 × 4 norms + 1 final = 209; vision BF16 = 9 global + 50 × 8 = 409;
  MXFP8 = 50 × 3 = 150.

No `blk.*.ffn_*_exps.*`, `dense*`, `hc8`, `experts*`, `mtp*`, `vision/*` sections exist in a `museglimmer` pack.
The `gguf` section holds all 1,548 tensors; `meta.tensors` is the only index.

## Verify

```powershell
.venv\Scripts\python.exe tools\convert\convert.py --verify "G:\Stralith\models\Muse-Glimmer-1.5-30B-Cyber-NVFP4.basalt" `
    --checkpoint "E:\迅雷下载\Muse-Glimmer-1.5-30B-Cyber-NVFP4" --workers 16
```

or directly:

```powershell
.venv\Scripts\python.exe tools\convert\verify_museglimmer.py "G:\Stralith\models\Muse-Glimmer-1.5-30B-Cyber-NVFP4.basalt" `
    --checkpoint "E:\迅雷下载\Muse-Glimmer-1.5-30B-Cyber-NVFP4"
```

`verify_museglimmer.py` writes nothing. It checks: every section's SHA-256 and 2 MiB alignment; the source shard list,
sizes and fingerprints and `config.json` hash against `meta`; the tensor table (names, order, types, shapes, bytes,
offsets) against a re-run of the converter's plan; every `gguf` tensor's bytes against the conversion from the release;
`gguf_kv` and the `tokenizer/*` sections against a fresh recomputation; and independently of the converter, undoes the
moves (splits `attn_qgkv`, q/k/v stacks and `attn_qkv.bias`, checks the zero padding rows and drops them, untiles the
NVFP4 block scales, splits MXFP8 blocks) and compares every release tensor byte for byte, checking that no release
text/vision tensor is missing. With `--drafter DIR` (a pack built with `--drafter`) it also checks the drafter's
`config.json`, sources and every `dflash.*` tensor; this pack has no drafter, so `--drafter` must be omitted.

Observed on this build:

```
G:\Stralith\models\Muse-Glimmer-1.5-30B-Cyber-NVFP4.basalt: 7 sections, 17437004074 bytes; release 5 shards, 2778 tensors
  ... all 7 sections sha256 ok ...
  gguf: 1548 tensors repeated from the release
  bits: 2778 release tensors byte-identical in the pack
OK (303 s)
```

A pack whose `meta` carries `dflash.*` without `--drafter`, or the other way round, is refused; a changed byte, a changed
source, a different `config.json` or a mis-ordered tensor table fails verify.

## Cyber-NVFP4 specifics and Geometry checks

No Cyber-specific schema change was needed. The checkpoint's `README.md` says layers 12..47's
`self_attn.o_proj`/`mlp.down_proj` (72 block writers) were re-packed from BF16 "baked" weights; they use the same
tensor names, shapes, NVFP4 codes/UE4M3 scales and shared `weight_scale_2` as the base release, so they pass the same
checks and are copied byte-for-byte. The config has `quantization_config.quant_method="modelopt"`,
`quant_algo="MIXED_PRECISION"`, `exclude_modules=[patch_embedding, vision_adapter.fc1, vision_adapter.fc2,
vision_projection]`, and 718 `quantized_layers` entries: text MLP `gate/up/down` = `NVFP4` group 16, text attention
`q/k/v/o/gate_proj` and `embed_tokens`/`lm_head` = `W4A16_NVFP4` group 16, vision `attn.{q,k,v,proj}`/`mlp.fc2` =
`MXFP8` group 32, vision `mlp.fc1` = `W4A16_NVFP4` group 16.

`checkpoint_museglimmer.Geometry` / `VisionGeometry` run before any output is staged. On this release they accept:

- `model_type` `muse_glimmer` / text `muse_glimmer_text`, `attention_bias=false`, `hidden_activation="silu"`,
  `tie_word_embeddings=false`; 52 layers = 39 `sliding_attention` + 13 `full_attention`; every sliding layer has
  `layer_rope_theta=500000.0` and every full layer `0.0`, matching `rope_parameters={rope_type:"default",
  rope_theta:500000.0}`; `hidden=6656`, `ff=19968`, `heads=32`, `kv=2`, `head_dim=128` and all widths multiples of 256;
  `rms_norm_eps=1e-5`, `post_norm_eps=1e-8`, `qk_scale_factor=3.87`, `output_multiplier=0.19611613513818404`,
  `final_logit_softcapping=20.0`, `max_position_embeddings=1048576`, `vocab_size=202048`.
- Vision: 50 layers, 16 heads of 96, hidden 1536, intermediate 8960 (both %128), `patch_size=14`, `merge_size=2`,
  `patch_temporal=2`, 32×32 position grid, `layer_norm_eps=1e-5`, `rope_theta=10000`, `hidden_act="gelu"`,
  `projector_hidden_act="gelu"`, `video_compression_ratio=4`, `projector_hidden_size=4096`,
  `out_hidden_size=6144=1536*4`, text width 6656; every vision layer is `window_attention`/`full_attention`.
- `Plan` maps all 2,778 release tensors: every `model.language_model.*`/`lm_head` tensor and every vision tensor is
  used exactly once (the `left` guards found none); per-layer scale checks pass: `attn_qgkv`'s four projections share
  one `weight_scale_2`, `ffn_gate`/`ffn_up` share `weight_scale_2` and `input_scale`, and the stacked q/g/k/v rows are
  `[4096, 4096, 256, 256]` with shared scale `s`.

There is no drafter in this checkpoint directory (no `model.safetensors` alongside the five shards, no `dflash.*`
tensors); the build did not pass `--drafter`.

## Tests run

```powershell
.venv\Scripts\python.exe -m pytest tools/convert/test_checkpoint_museglimmer.py `
    tools/convert/test_checkpoint_museglimmer_vision.py tools/convert/test_checkpoint_museglimmer_drafter.py `
    tools/convert/test_verify_museglimmer_stq.py -q
# 29 passed in 4.35s

.venv\Scripts\python.exe -m pytest tools/convert/test_convert.py tools/convert/test_checkpoint.py `
    tools/convert/test_model_sections.py tools/convert/test_parts.py tools/convert/test_format_and_perf.py `
    tools/convert/test_nemotron_h.py tools/convert/test_tiktoken_tokenizer.py -q
# 167 passed, 1 skipped, 50 subtests passed in 11.94s
```

The four new test files cover: a synthetic two-layer release (one sliding, one global, vocabulary 300 not a multiple of
128) converted through `convert.py --checkpoint`, verified by `verify_museglimmer`, the `[q;gate;k;v]` stack and
padding bytes, metadata, refusals (stack of different tensor scales, changed pack byte, NaN MXFP8 scale); a synthetic
mini vision tower (MXFP8 blocks, NVFP4 fc1, BF16 adapter) through `convert.py --checkpoint` and verify; a synthetic
DFlash 2 drafter through `--drafter` and verify, refusal without the right drafter and for a wrong width; and
`verify_museglimmer_stq` structure/dequant/refusal tests. Full `tools/convert/test_*.py` plus
`tools/test_tokenizer.py` (logged in `logs/museglimmer-tests-full.log`): **612 passed, 8 skipped, 224 subtests passed in
164.86s**. The 8 skips are environment-gated: `test_checkpoint_qwen4moe.py` (2, needs torch with a CUDA GPU),
`test_convert_qwen4exp_gguf.py` (3, `STRALITH_QWEN4_GGUF_DIR`), `test_tiktoken_tokenizer.py` (1, `STRALITH_QWEN4_DIR`),
`tools/test_tokenizer.py` (2: `STRALITH_TOKENIZER_DIR`, missing `tokenizers` package). The added test
`test_convert_verify_cli_passes` runs `convert.py --verify PACK --checkpoint DIR` on the synthetic release and checks
the `OK` / `byte-identical` output.

Artifacts from the real build: `logs/museglimmer-convert.log`, `logs/museglimmer-verify.log`,
`logs/museglimmer-tests-full.log`.

## Files ported / changed

| file | change |
| --- | --- |
| `tools/convert/checkpoint_museglimmer.py` | upstream port; `meta.format="stralith"`; adds `tokenizer.chat_protocol="museglimmer"` |
| `tools/convert/checkpoint_museglimmer_vision.py` | upstream port, unchanged |
| `tools/convert/checkpoint_museglimmer_drafter.py` | upstream port, unchanged |
| `tools/convert/verify_museglimmer.py` | upstream port, unchanged |
| `tools/convert/verify_museglimmer_stq.py` | upstream port, unchanged |
| `tools/convert/test_checkpoint_museglimmer*.py`, `test_verify_museglimmer_stq.py` | upstream ports; STQ test meta uses `stralith` |
| `tools/convert/convert.py` | dispatch on `model_type == "muse_glimmer"`; `--verify PACK --checkpoint DIR [--drafter DIR]`; CLI docs/help |
| `tools/tokenizer.py` | `museglimmer` pre-tokenizer registration (`INKLING2_PATTERNS`, source `GPT4O`, `IGNORE_MERGES`) |
| `tools/convert/MUSEGLIMMER_PACK.md` | this document |

No C++ engine or `serve/` file was modified by this task. The engine side (port of `src/models/museglimmer/*`) is
expected to read the pack as upstream's `pack.cpp`: `meta.arch == "museglimmer"`, `meta.gguf_kv` geometry keys, and
`meta.tensors` names/types/shapes with offsets inside `gguf`; `tokenizer.chat_protocol` is an extra key this branch's
server may use and is ignored by the upstream engine parser.
