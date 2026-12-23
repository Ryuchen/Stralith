# Nemotron-H native support: implementation design

Status: implemented (M1 first-light; see `docs/models/nemotron-h.md`). Target pack: Nemotron-Labs-Cascade-3-30B-A3B (`E:\迅雷下载\Nemotron-Labs-Cascade-3-30B-A3B`),
`general.architecture = nemotron_h`, NVFP4 `.basalt`, one RTX 5070 Ti 16 GB + 32 GB RAM, CLI and server.

## Bottom line

Feasible, but **not full qwen4exp parity in one pass**. The 23 routed-expert layers are 29.37 B of the 31.58 B
parameters: NVFP4 experts alone are 16.52 GB (15.39 GiB), more than the 16 GB card's usable VRAM once dense weights,
KV and workspaces exist. Every viable one-GPU start keeps the expert tier **off the card** (pinned/mapped host RAM or a
VRAM LRU for a fraction of experts). A "reserve every expert in VRAM" design cannot run here.

Much smaller path than writing a new engine (and much smaller than restoring the deleted `src/dense` stack): return
`nullopt` from `ModelAdapter::run()` and plug a `LoadedModel` + `ModelSession` into the shared session seam
(`src/model/start.cpp`, `src/program/generate/adapter.cpp`, `src/program/serve/session_engine.cpp`). That gives the CLI,
the `--serve` protocol and the Python server for free. Most math already exists in `src/kernels/`:
sigmoid router, the gateless ReLU² expert path (`native_expert_gateless`, built for Mistral 5's MXFP4 experts; its
per-entry kernels accept NVFP4 too), causal head-dim-128 GQA, BF16/Q8_0 GEMV and prefill GEMM, RMSNorm, sampling.
**Only Mamba2 is genuinely new**, plus glue (KV append, embedding gather, combine/reset, planner).

## Verified architecture (`modeling_nemotron_h.py`, `config.json`)

- 52 layers, pattern `MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME`: Mamba2 at 0,2,4,7,9,11,14,16,18,21,23,25,28,
  30,32,35,37,39,41,44,46,48,50 (23); MoE at 1,3,6,8,10,13,15,17,20,22,24,27,29,31,34,36,38,40,43,45,47,49,51 (23);
  attention at 5,12,19,26,33,42 (6). `n_embd=2688`, `vocab=131072`, untied.
- Each block: `h = h + mixer(RMSNorm(h))`; one pre-norm, no post-norm, no embed scaling. `rescale_prenorm_residual` is
  only a weight-init rule (lines 1240-1255); it has no forward effect. Eps 1e-5 everywhere (`layer_norm_epsilon`).
- Mamba2 (`NemotronHMamba2Mixer`, lines 281-721): 64 heads x head_dim 64 (intermediate 4096); 8 groups x state 128;
  conv kernel 4. `in_proj` rows `[z 4096 | xBC 6144 | dt 64]` = 10304 (no d_mlp branch). `xBC` = `[x 4096 | B 8*128 |
  C 8*128]`. Head h uses group h/8. Weights: `conv1d.weight [6144,1,4]`, `conv1d.bias [6144]`, `A_log [64]`,
  `D [64]`, `dt_bias [64]`, `norm.weight [4096]`, `out_proj [2688,4096]`.
  - conv: causal depthwise, `y_t = silu(sum_{k=0..3} w[c,k] * xBC[t-3+k] + bias[c])`, zero before t=0. State is the last
    **4** raw xBC columns per channel (HF's cache doc says 3; its actual `causal_conv1d`/pad uses kernel 4). HF's
    `HybridMambaAttentionDynamicCache` allocates 4096 conv channels, but xBC is 6144: the real state is 6144.
  - `dt = softplus(dt_raw + dt_bias)`. `config.json` has no `time_step_limit`; the config default is (0, inf), so **no
    clamp**. `time_step_min/max/floor` are init-only fields.
  - `A = -exp(A_log)`; per head, broadcast over 64 head-dims and 128 states:
    `s_t = exp(dt*A) * s_{t-1} + dt * B_g * x_t`; `y_t = C_g . s_t + D_h * x_t` (fp32 scan; state [64][128][64] fp32 is
    2 MiB/layer/session, 46 MiB for 23 layers).
  - gated norm (lines 263-279): group size 512, 8 groups, `norm_before_gate=False` means the **gate is applied before the
    norm**: `v = y * silu(z)`; per 512-group `out = v * rsqrt(mean(v^2)+1e-5) * norm.weight`. (mamba_ssm
    `rmsnorm_fn`'s documented semantics; not `rmsnorm(y)*silu(z)`.)
  - `out = out_proj(norm_out)`; no projection biases (`use_bias=false`, `mamba_proj_bias` is unused).
- Attention (`NemotronHAttention`, lines 928-1011): plain causal GQA, **NoPE** (no rotary class/argument anywhere;
  `rope_theta`/`partial_rotary_factor` are dead config). q 32x128, k/v 2x128 (group 16), no q/k norm, no bias, scale
  1/sqrt(128), SDPA causal; `o_proj [2688,4096]`. No sliding window.
- MoE: pre-norm input; router `gate.weight [128,2688]` BF16 computed fp32; `scores = sigmoid(logits)`;
  `choice = scores + e_score_correction_bias` (F32 [128]); with `n_group=1, topk_group=1` the group mask is all-true, so
  it is **plain top-6 of `choice`**; `w = scores[top6] / (sum + 1e-20) * 2.5` (`norm_topk_prob=true`,
  `routed_scaling_factor=2.5`). The bias is **not zero**: measured per layer it is ~43.8-67.0 with within-layer spread
  up to 0.08 (layer 1: 57.2136-57.2265; layer 3: 66.9402-66.9852), so it must be loaded as F32, added to the choice
  only, and never folded/quantized; the weight uses the unbiased sigmoid score. Experts: no gate projection: `down(relu(up(x))^2)`, up `[1856,2688]`, down
  `[2688,1856]`, x128. Shared expert: up `[3712,2688]`, down `[2688,3712]`, ReLU², **added ungated** (no sigmoid, no
  scale); routed sum and shared sum both added to the residual. `ACT2FN["relu2"]` is `relu(x)^2`, not a soft cap.
- Head: `backbone.embeddings.weight [131072,2688]` (no scale), `backbone.norm_f.weight [2688]` RMSNorm, `lm_head.weight
  [131072,2688]` untied, fp32 logits.
- Sampling/tokens: `generation_config.json` eos `[2, 11]` = `</s>`, `<|im_end|>`; bos 1 but `add_bos_token=false` and the
  template opens with `<|im_start|>`. No MTP/draft/vision tensors in the 6243-tensor index (no `mtp.*`, `vision.*`,
  `mmproj`); no image token. `num_logits_to_keep` is unused by this modeling file.

## Tensor inventory and pack names

6243 tensors: all BF16 except the 23 F32 `e_score_correction_bias` [128]. Proposed pack names (converter `task-2`;
raw numpy rows are `[out,in]`, `meta.tensors` shape is GGUF order `[ne0=in, ne1=out]`):

| HF tensor (`backbone.` prefix) | pack name (in `gguf` unless noted) | stored | shape `[out,in]` |
| --- | --- | --- | --- |
| `embeddings.weight` | `token_embd.weight` | BF16 | [131072,2688] |
| `norm_f.weight` | `output_norm.weight` | F32 | [2688] |
| `lm_head.weight` | `output.weight` | BF16 | [131072,2688] |
| any layer `norm.weight` | `blk.N.attn_norm.weight` | F32 | [2688] |
| Mamba `in_proj.weight` | `blk.N.ssm_in.weight` | BF16 | [10304,2688] (z\|xBC\|dt) |
| Mamba `out_proj.weight` | `blk.N.ssm_out.weight` | BF16 | [2688,4096] |
| Mamba `conv1d.weight` | `blk.N.ssm_conv1d.weight` | F32 | raw [6144,4], meta shape [4,6144] |
| Mamba `conv1d.bias` / `norm.weight` | `.ssm_conv1d.bias` / `.ssm_norm.weight` | F32 | [6144] / [4096] |
| Mamba `A_log` / `D` / `dt_bias` | `.ssm_a` / `.ssm_d` / `.ssm_dt.bias` | F32 | [64] (`ssm_a` already `-exp(A_log)`) |
| Attention q/k/v/o | `.attn_q` / `.attn_k` / `.attn_v` / `.attn_output` `.weight` | BF16 | q [4096,2688], k/v [256,2688], o [2688,4096] |
| `mixer.gate.weight` | `blk.N.ffn_gate_inp.weight` | BF16 | [128,2688] |
| `mixer.gate.e_score_correction_bias` | `blk.N.exp_probs_b.bias` | F32 | [128] |
| shared up/down | `.ffn_up_shexp.weight` / `.ffn_down_shexp.weight` | BF16 | [3712,2688] / [2688,3712] |
| 128 x experts up/down | `experts` section only | NVFP4 | blobs below |

## Pack sections and NVFP4

Reuse the container unchanged (`include/stralith/core/model_format.hpp`, `tools/model_file.py`): version 3, 64 KiB
header, 2 MiB-aligned sections. Sections: `meta`, `tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json,
chat_template.jinja}`, `gguf`, `experts`, `experts.layout`. No `dense`, `hc8`, `mtp*`, `vision/*`. A 21 GB pack fits one
file (or several parts; the expert section is 16.5 GB, so `--max-part-gb` 480 keeps one part; joining parts is
supported).

- `gguf`: every non-expert tensor, 4096-aligned; `meta.tensors[name] = {type: "BF16"|"F32", type_id: 30|0, shape,
  bytes, offset}` so `ModelFile::register_gguf_view` serves it through `GgufFile` and `program/model_registry.cpp` reads
  the quant. v0 stores dense BF16 (and norms/A/D/dt/conv as F32); later Q8_0 (`type_id` 8, all input widths are
  multiples of 32) or Q6_K only where the input width is a multiple of 256 (out_proj, o_proj). Embeddings/head Q8_0 or
  Q6_K would cut their per-token read; keep BF16 first.
- `experts.layout`: uniform v6-style 5-column lines but with a **distinct header**, e.g. `# experts nemotron_h v1:
  layer up_type down_type offset blob_bytes (n_expert 128, total ...)`; do not use `v8`, which already means per-expert
  types (`src/kernels/cpu/expert_layout.cpp`, `docs/stralith-file-changelog.md`). 23 lines, layer ids of the MoE layers
  (1,3,...), offset = index * 128 * 5,612,688. `program/model_registry.cpp:experts_quant` reads the first five fields
  and names it NVFP4.
- Expert blob: `[up rows (1856) | down rows (2688)]` of NVFP4 blocks, then FP32 tail, zero-padded to 144 B.
  NVFP4 block = 64 values in 36 B: four UE4M3 per-16 scales, then 32 code bytes (group s: value j low nibble of byte
  8s+j, value j+8 high nibble); E2M1 codes; `s2 = amax/(6*448)`. up 1856x2688 = 2,806,272 B; down 2688x1856 =
  2,806,272 B; tail 16 B; `native_expert_stride(40, 5612544+16) = 5,612,688` B. Layer 718,424,064 B; total
  16,523,753,472 B.
- **Tail of the ReLU² (gateless) blob is `{s_up, s_up, s_down, 0}`**: the engine splits the up rows into two halves
  and feeds them through the gate/up kernels as "gate" (reads tail[0]) and "up" (tail[1]); both are the same up
  matrix scale. `{0, s_up, s_down, 0}` would zero half the up rows.
- Quantization helpers (existing, reuse): `tools/convert/checkpoint_experts.py::nvfp4_quantize` + `nvfp4_rows`
  (per 16-value least-squares UE4M3 scale; GPTQ/weighted variants via `hessian`/`col_weight`,
  `tools/convert/checkpoint_qwen35.py::fp4q_rows/fp4q_gptq`, GPU `tools/convert/nvfp4_gptq_cuda.py`); dense Q8_0/Q6_K
  in `tools/convert/quant_codecs.py`. Convert layer-at-a-time/per-expert batches: one layer's BF16 up+down is 10.2 GB
  of float32 if widened at once. Record rules in `meta.checkpoint`.
- Converter: new `tools/convert/checkpoint_nemotron_h.py` (HF index + shards, config, tokenizer, chat template,
  `gguf_kv` with `general.architecture=nemotron_h`, geometry (`block_count`, `embedding_length`,
  `attention.head_count/kv/key_length/value_length`, `attention.layer_norm_rms_epsilon`,
  `attention.position_encoding="none"`, `ssm.*`, `expert_*`, `hybrid_override_pattern`), `tokenizer.ggml.model="gpt2"`,
  `tokenizer.ggml.tokens/merges/token_type`, tokenizer.ggml.pre="nemotron_h", `tokenizer.chat_protocol="nemotron"`,
  `tokenizer.chat_template`, special-token ids). Dispatch from
  `tools/convert/convert.py::main` on `checkpoint_model_type()=="nemotron_h"` (existing `--checkpoint` paths are
  NVFP4/QAT/MXFP4/EXL3 releases; reuse `Checkpoint`/safetensors header reads, `model_sections` and the quant helpers,
  and reuse the `tokenizer` metadata builder with the new pre-tokenizer name/split).

## Engine integration: the small path

`ModelAdapter::run()` returning `nullopt` routes to `run_session_model`
(`src/program/generate/configure.cpp:35-36`, `src/program/generate/adapter.cpp:479`), which then calls
`adapter->start()` (`src/model/start.cpp`); with `--serve`, `serve::run_session` (`src/program/serve/session_engine.cpp`)
drives the same `ModelSession`. This is the documented design in `docs/architecture/adding-a-model.md`.

- `max_slots()=1`, `pooled_slots=false`, `gpu_modes()={0,0,0}`; `finish_flags` accepts `--kv fp16` only and refuses
  spec/draft/rope/vision/multi-card. `prefill_window_rows()=0`, `prompt_fold_window()=1`. Single slot avoids batching,
  KV pool, peer/split and graph capture. Client requests run one at a time.
- Session owns: fp32 residual/logit workspace; Mamba conv state [23][6144][4] f32 and ssm state [23][64][128][64] f32;
  fp16 KV cache [6][cap][2][128] for K and V (cap = max_context; 6 KB/token; 192 MB at 32k); q/k/v and MoE scratch.
  **Reset conv/ssm/KV at `pos == 0`** (no reset hook exists; see adding-a-model).
- Decode (T=1): embed row → per layer: RMSNorm → mixer → residual. Mamba: `ssm_in` GEMV (`native_bf16_mmvq`), conv step,
  SSM step, gated norm, `ssm_out` GEMV. Attention: q/k/v GEMV, append KV, `gqa_window_attn_segs` (or the equivalent
  causal `gqa_decode` path; see below), o GEMV. MoE: normed input → `router_bf16(Sigmoid, k=6, weight_scale=2.5,
  bias=exp_probs_b.bias)` → `moe_plan` → copy 6 host expert blobs into a device staging buffer →
  `native_expert_grouped` with a gateless Relu2 layout → weighted sum + shared expert (two BF16 GEMVs + relu²) →
  residual. Final norm → `output.weight` GEMV → sampler (`sample_tokens`; `SamplerParams` from `DecodeRequest`).
  Do **not** write a new router or ReLU² expert kernel. Caveat: the shared gateless path computes
  `relu(cap*tanh(u/cap))^2` (a soft ReLU²; Mistral 5 used cap 16); the shared kernel needs `relu2_cap > 0`. For exact
  ReLU² pass a large cap (e.g. 1e6, where it equals `relu(u)^2` to fp32 rounding over realistic activations) or add an
  exact-ReLU² flag after a KLD check. Never pass a small clamp.
- Prompt (`prefill_chunk`): v0 loops tokens through the same step path (after the last prompt token the shared path
  calls `decode_window` for its pick). `PrefillRequest::progress/stop` respected; chunk internally if `n_tokens` is
  large. No prompt-specific kernels needed for first light.
- One-slot server gaps: no `running_state`/`save_cells`/`restore_cells` initially, so turn checkpoints and parked
  conversations are declined and the shared serve re-reads from pos 0 (the reset above makes that safe); no KV pool,
  no batching, no graph capture, no drafter.
- **Reuse (no new code)**: `kernels::router_bf16` (`include/stralith/kernels/router.hpp`; n_embd=2688 passes the
  multiple-of-128 check, n_expert=128, k=6, `RouterGate::Sigmoid`, weight_scale 2.5, bias arg); `iq_kernels.hpp`
  `native_expert_layout(40,40,2688,1856)`, `native_expert_gateless(L, cap)`, `native_expert_grouped`,
  `native_expert_scratch_bytes`, `native_expert_act_rows`; `moe_plan`/`moe_sort` (`kernels/expert_plan.hpp`);
  `native_bf16_mmvq` / `native_q8_0_mmvq` / `native_mmvq` + `native_quantize_q8_1` (`kernels/native_mmvq.hpp`);
  `prefill::q8::gemm_segmented` (`include/stralith/prefill/q8_gemm.hpp`) and `wgemm` (`kernels/window_gemm.hpp`) for
  later prompt GEMM; `rms_norm_rows` (`kernels/row_norm.hpp` or `dense_ops.hpp`), `bf16_rows_dot`, `f32_rows_dot`,
  `add_scaled`; `gqa_window_attn_segs` (`kernels/gqa_attn.hpp`: head_dim 128, causal per segment, fp16 cache, scale
  1/sqrt(128), 16 heads/KV head = `kGqaMaxGroup`) or `gqa_decode_attn` (`head_dim` hard-coded 256 — not usable);
  `gqa_prompt_attn` is 256-wide only; `sampler.hpp`. `iq_embed_rows` asserts `n_embd%256` (2688 fails) and
  `attn_qk_prepare` requires `rope.rot>0`, so embedding gather and NoPE KV append are tiny new kernels, not reusable.
  CPU pool for an off-card expert tier: `include/stralith/kernels/cpu/pool.hpp`, `native_expert.hpp`
  (`native_fmt_gateless`), `src/core/expert_tier*.cpp`; not used in v0 (GPU computes staged experts).
- **New kernels** (in `src/models/nemotron_h/kernels/`, not shared unless another model needs them):
  1. `mamba2_conv_step` (state roll + depthwise k=4 + bias + SiLU; 6144 channels);
  2. `mamba2_ssm_step` (fp32 scan, state layout `[head][state][head_dim]` for coalescing; dt=softplus(dt+dt_bias),
     A/B/C/D as above; also D*x), optionally fused conv+gate-norm;
  3. `mamba2_gated_norm` (512-groups, gate-before-norm; 4096 values) — may be fused into 2.;
  4. `nope_kv_prepare` (q fp32 [T][32][128], k/v [T][2][128] → fp16 cache at cells pos0+t; no norm/rope);
  5. `embed_bf16_rows` (token ids → f32 rows; supports host-mapped table);
  6. `relu2_combine` glue for the ungated shared expert + routed weights (or two tiny kernels);
  7. later: `mamba2_chunk_scan` (SSD chunked prefill, chunks 128) for prompt speed — not needed for first light.
- Memory/load plan (`plan`/`attach` with `core::LoadPlan`): dense tensors copied to VRAM (BF16 dense ≈ 3.7 GB without
  embedding, 4.4 GB with it; embedding may stay mapped in host memory via the gather kernel). Experts stay in the pack
  (mapped read-only) or a pinned host copy; v0 simplest is reading selected expert blobs from the mapped pack into a
  per-layer device staging buffer (33.7 MB for a decode token's 6 experts; 718 MB if a prompt chunk stages a whole
  layer). Estimate on this machine: decode moves ~775 MB/token over PCIe (bound by measured H2D bandwidth: at 25-50
  GB/s that is 15-31 ms/token before compute) plus ~3 GB dense VRAM traffic; a 128-token grouped prompt read of a
  layer's 128 experts is 16.5 GB/chunk (0.33-0.66 s at that range), so prompt throughput needs chunking, not
  token-at-a-time. Add a VRAM LRU expert cache (or reuse `core::ExpertTier`, whose
  `ExpertTierSpec::Layer` already has `relu2` and v6 uniform blobs) as the first speed step; do not promise numbers
  before measurement.
- **Constraint to clear first**: `native_expert_supported` rejects `n_embd % 256 != 0` (2688 fails). The per-entry
  `native_gu_kernel`/`native_down_kernel` compute `nb = n_embd/qk`, `xb = n_embd/32` at runtime and look
  width-generic; the Relu2 path already avoids the 2304/2048 fast paths. Either relax the guard for NVFP4/Q8_0 after
  parity tests at 2688/1856, or (fallback) add a small per-expert NVFP4 GEMV in the model library.

## Files to create or change

| Area | Files | Notes |
| --- | --- | --- |
| Model | **new** `src/models/nemotron_h/{adapter.cpp,adapter.hpp,meta.hpp,model.cpp,model.hpp,session*.cpp,session*.hpp,memory_plan.cpp,flags.cpp,*cmake}` and `include/stralith/models/nemotron_h/*.hpp` | adapter/meta/loader/session per above; split files (<~800 lines each; docs<300) |
| Kernels | **new** `src/models/nemotron_h/kernels/*.cu/*.cuh` (+ parity/bench in `tests/models/nemotron_h/kernels/`) | Mamba2, KV append, embed, relu2 glue; parity vs a CPU/double reference and a vLLM/HF BF16 oracle |
| Build | `cmake/models.cmake` (`STRALITH_BUILTIN_MODELS` add `nemotron_h`), `cmake/model_libs.cmake` (gated `model_nemotron_h` + kernels lib), `cmake/core_libs.cmake` only if new flags needed | `src/models/builtin.cpp` is generated via `builtin_models.inc`; `src/models/registry_table.cpp` add `{"Nemotron-Labs-Cascade-3-30B-A3B","nemotron_h","nemotron_h",52,2688,128,"fp16",nullptr}` (`community_kv` "fp16": this model takes no int8) |
| Flags | `data/flags.toml` (new flags only; e.g. expert staging/cache mode) + `python3 tools/flags/gen.py` | adding a model changes the model-mask sha; generated `flag_table.inc`, `flag_defaults.hpp`, help/docs must be regenerated; qwen4exp-only flags stay gated |
| Tokenizer | `tools/tokenizer.py` (add `PRE_PATTERNS["nemotron_h"]`, `IGNORE_MERGES`; exact split from HF `tokenizer.json`), `src/program/tokenizer/pretok_cased.{hpp,cpp}` (new `pretok_nemotron_h`: o200k-style cased split, `contractions=false`, single-digit alternative), register in adapter `pretokenizer()`/`pretokenizers()` | C++ pretokenizer is needed for `program/serve/protocol.cpp` text tokenizer (`GENT`, suffix); Python `tools/tokenizer.py` is what the server tokenizes with (`serve/server.py:362`). `ignore_merges=True` |
| Server dialect | **new** `serve/models/nemotron.py` (subclass `Qwen`: same `<think>`/`<tool_call><function=...>` parser; override `template_kwargs` for `truncate_history_thinking`/`preserve_reasoning`, `stop_texts=("<|im_end|>","</s>")`, caps), `serve/models/__init__.py::dialect_for`; `serve/tests/test_reasoning_effort.py::dialect_services` + fixture | template is Qwen-style (`<|im_start|>`, `<think>`, `<tool_call>\n<function=...>`); parser reuse is the big saving; verify effort/tool-call/streaming tests |
| Converter | **new** `tools/convert/checkpoint_nemotron_h.py`, dispatch in `tools/convert/convert.py`, docs in `tools/convert/NEMOTRON_H_PACK.md` (+ converter tests) | uses `checkpoint_experts`/`checkpoint_qwen35`/`quant_codecs`; `--out` pack; `--workers` |
| Registry/docs/tests | `src/models/registry_table.cpp`, `tests/model/adapter_builtin_test.cpp` (`#ifdef STRALITH_MODEL_NEMOTRON_H`), `tests/program/model_registry_test.cpp`, `tools/test_model_registry.py` / `test_model_metadata.py` expectations, `docs/models/models.json` (+ entry in `MODELS` of `tools/check_benchmarks.py`), `docs/models/index.md`, **new** `docs/model-file/nemotron-h.md`, `docs/models/nemotron-h.md`, changelog entry, `data/bench/nemotron_h/*.ids` | `docs/architecture/adding-a-model.md` is the checklist; `tests/model/adapter_builtin_test.cpp` hard-codes built-model expectations and will fail until updated |
| Tests | `tests/models/nemotron_h/{meta,layout,plan}_test.cpp`; kernel parity/microbench; a tiny synthetic pack (1-2 layers, 4 experts, vocab 256) for CPU/GPU session tests; `tools/convert/test_checkpoint_nemotron_h.py`; tokenizer round-trip; dialect tests | full 52-layer run only after oracle parity on a small synthetic model; PR needs the CONTRIBUTING parity/profile/quality evidence |

## Milestones, effort, risk

1. **M0, pack + skeleton (2-4 days)**: converter writes HF→`.basalt`; adapter validates meta, describes geometry,
   registers; `stralith --model pack.basalt --tokens ...` loads dense BF16 and reports (no generation). Tokenizer/dialect
   smoke tests (Python tokenizer round-trip vs HF `tokenizer.json`).
2. **M1, one token at a time (1.5-3 weeks)**: Mamba2 conv/SSM/gated-norm step kernels, NoPE KV append +
   `gqa_window_attn_segs`, router + `native_expert_grouped` Relu2 with host-staged experts, shared expert, head+sample,
   resets, `prefill_chunk` token loop, `finish_flags` refusals. Deliverable: `stralith generate` greedy text and
   `stralith serve --model ...` chat, single slot, one GPU. Validate against a vLLM/transformers BF16 reference (not
   installed in `.venv`; install it for the oracle or use the model's own reference) on a short prompt: logits error,
   greedy identity, Mamba state drift over 512+ tokens.
3. **M2, usable speed (1-2 weeks)**: chunked prefill (SSD scan, `prefill::q8`/`wgemm` prompt GEMM, grouped experts),
   VRAM LRU expert cache or `ExpertTier`, KV/state memory plan, `plan_memory` dry run, info words. Risk: the 16 GB card
   keeps this streaming-bound; measure PCIe/DRAM before claiming tok/s.
4. **Deferred, explicitly out of first pass**: multiple slots/batching (`decode_batch`), KV pool/elastic KV, checkpoint
   save/restore and parked conversations, `--kv int8/nvfp4`, graph capture, layer split/peer/tensor multi-GPU, drafters
   (the model has none), vision (the model has none), host-side launcher catalog/`models.json` discovery, quantized
   dense packs. `--rope-*`, `--vision`, `--spec`, `--gpu-mode` non-one, `--max-running>1` must be refused, not ignored.

Risks that make "full support in one pass" infeasible: the 16.5 GB NVFP4 expert tier vs 16 GB VRAM (needs host tier +
cache); the `n_embd%256` guard in the shared expert path; shared server seam has no in-tree session model since the
cleanup (no end-to-end test now — add a synthetic model test early); Mamba2 scan numerics (fp32 state, gate-before-norm,
conv state width 4 vs HF's doc/cache discrepancy); no RoPE and no MTP to lean on; converter is a first plain-BF16-HF
path and expert quantization of 29.4 B parameters is hours of CPU; server dialect/template effort
(`enable_thinking`, `truncate_history_thinking`, `reasoning_content`, tool call format) and tokenizer split need their
own parity checks.

## Verify these before trusting a run

- **Oracle**: this repo's `.venv` has no `transformers`/`mamba_ssm`; install a reference (transformers 4.56.1 +
  mamba_ssm, or vLLM) and compare a short prompt's logits and greedy tokens against the BF16 model. The torch
  fallback in `modeling_nemotron_h.py::torch_forward` is the formula reference; its `cuda_kernels_forward` is the fast
  path the release actually ran.
- **Gate-before-norm**: the HF class comment says `norm_before_gate=False` is "norm(x * silu(z))"; confirm against
  `mamba_ssm.ops.triton.layernorm_gated.rmsnorm_fn` (done here) before changing kernel math.
- **Router**: `router_bf16` must be compared with the PyTorch router on real layer-1 logits (ties: lower expert wins
  in the kernel, `torch.topk(sorted=False)` is unspecified); bias F32, weights unbiased, normalize then x2.5.
- **Gateless NVFP4**: relax `native_expert_supported`'s `n_embd%256` guard for type 40 and add a 2688x1856 parity
  test (per-entry kernels look width-generic); compare with a double-precision dequant+ReLU² reference. Check the
  chosen `relu2_cap` against exact ReLU² and against the model's quality reference.
- **GQA**: confirm `gqa_window_attn_segs` (head_dim 128, `causal=true`, full-window `window>=pos+T`, `min_pos=0`) is
  exactly target attention (the path was built for a drafter); otherwise write the ~80-line causal hd-128 kernel and
  keep `gqa_decode_attn` out (it is 256-wide only).
- **Shared seam**: exercise `run_session_model` + `run_session` with a synthetic 1-2 layer pack; confirm `prefill_chunk`
  leaves state after exactly `pos + n_tokens` (the shared CLI decodes the last prompt token separately), `pos==0`
  resets, and the server's `GENT`/suffix path has its C++ pretokenizer or degrades cleanly.
