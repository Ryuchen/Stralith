# Nemotron-H reference forward and tiny HF fixture

`tools/nemotron_reference.py` is the pure-NumPy (no torch / transformers / mamba_ssm) forward of the Nemotron-H
architecture in `modeling_nemotron_h.py` (transformers 4.56.1). It is the oracle for the engine's Nemotron-H backend:
Mamba2 mixer parity, the converter's NVFP4 pack, and end-to-end logits / greedy tokens.

- `test_nemotron_reference.py` — 23 tests; validates the Mamba2 mixer against the real HF torch golden in
  `tests/models/nemotron_h/hf_mamba2_golden.inc`, every mixer and the whole model against independent float64
  `naive_*` loops, the committed oracles, the CLI, conversion through `tools/convert`, and the real checkpoint's
  tensor contract.
- `tiny_oracle.json`, `tiny_oracle_nvfp4.json` — committed golden oracles for the tiny fixture and known prompt.
- `logs/tiny-nemotron-hf/` (gitignored, generated) — the tiny HF-layout checkpoint plus the same two oracle JSONs
  (`oracle.json`, `oracle_nvfp4.json`). Regenerate with
  `.venv/Scripts/python tools/nemotron_reference.py generate-tiny --force`.
- `logs/nemotron_h_tiny.basalt` — the converter's pack of that fixture (`--checkpoint logs/tiny-nemotron-hf`); its
  config hash and BF16 tensors match the fixture (`token_embd.weight` bytes and widened `output_norm.weight` are
  bit-identical).

Run the tests:

```
.venv/Scripts/python -m pytest tests/models/nemotron_h/reference -q
```

## Tiny fixture (agreed geometry, deterministic seed 20261223)

5 layers `MEME*` (Mamba2 at 0, 2; MoE at 1, 3; attention at 4), vocab 64, hidden 128:

| part | widths |
| --- | --- |
| Mamba2 | 4 heads x 16 = inner 64, groups 2 (heads/group 2, norm group 32), state 8, conv kernel 4 -> conv channels 96, in_proj 164 (`z 64 | xBC 96 | dt 4`), out_proj [128, 64] |
| attention | 2 heads x 128, 1 KV head (GQA group 2), NoPE causal, scale 1/sqrt(128), q [256,128], k/v [128,128], o [128,256] |
| MoE | 4 routed experts, top-2 of sigmoid + bias, weights unbiased sigmoid normalised x 2.5, expert ff 64, shared ff 64 (ungated ReLU^2), `n_group=1`, `topk_group=1` |
| head | embeddings [64,128], final RMSNorm, untied lm_head [64,128], F32 logits |
| eps | 1e-5 everywhere; `time_step_limit` absent -> `(0, inf)` -> no dt clamp |

hidden 128 keeps the engine's `n_embd % 256` relaxation exercised; attention head_dim 128 exercises the shared GQA
kernel at real-model width; Mamba2 4 heads / 2 groups (`heads_per_group = 2`) makes the group map observable
(`h // 2` differs from `h % 2`); hidden/ff are multiples of 64 so `tools/convert` accepts the NVFP4 rows.

Fixture files (`logs/tiny-nemotron-hf/`): `config.json`, `generation_config.json`, `README.md`, `tokenizer.json`,
`tokenizer_config.json`, `chat_template.jinja`, `model.safetensors.index.json`,
`model-00001-of-00001.safetensors` (52 tensors: 50 BF16 + 2 F32 routing biases, 685,168 bytes), `oracle.json`,
`oracle_nvfp4.json`. Tokens: 0..15 = `'a'..'p'`; 16..63 = `<|sp16|>..<|sp63|>` (`<|sp61|>` pad, `<|sp62|>` bos,
`<|sp63|>` eos). Deterministic: the shard hash is recorded in both oracles
(`b6302bd3…eac73`); regeneration is byte-identical. The BPE table has `ignore_merges: true` and **no merges**
(two toy merges like `["a","b"]` would name `"ab"`, a token outside the 64-entry vocabulary, which the Python and
C++ tokenizers correctly reject); the toy vocabulary is not byte-complete, so text prompts for GENT tests must stay
within `a..p` and the special tokens (no spaces), e.g. `"ehho"` (ids 4,7,7,14).

Weights are random (not trained), scaled so activity stays O(1): logit std ~2.1, range ~[-6.1, 6.1]. Routing bias is
`[0.24, -0.18, 0.10, -0.16]` and measurably changes selection: on the known prompt, layer 1 token position 5 picks
`{0, 2}` with the bias vs `{2, 3}` from the plain sigmoid scores alone; the weights use the unbiased scores. Routed
expert matrices are drawn on the converter's NVFP4 grid (`nvfp4_roundtrip` before the BF16 cast), so the `bf16` and
`nvfp4` oracles agree on every greedy token and differ by at most 0.033 / on average 0.006 in logits (0.022 / 0.006
on the prompt rows); dense tensors and the shared expert stay plain BF16.

## Known prompt and oracle

Prompt ids `[62, 4, 7, 7, 14, 32]` (`<|sp62|> e h h o <|sp32|>`), 10 greedy tokens:

```
generated_ids = [44, 33, 5, 53, 18, 17, 22, 14, 62, 51]
full_ids      = [62, 4, 7, 7, 14, 32, 44, 33, 5, 53, 18, 17, 22, 14, 62, 51]
```

No EOS (`63`) is generated (`greedy_hits_eos: false`). Smallest top-1 margin over the 10 greedy-pick positions is
0.183 (position 7: 5 over 14); earlier prompt-position margins are 0.13..1.3. The last `full_ids` position has a
look-ahead logit row, so `logits` is `[16, 64]` and `generated_ids[i] == argmax(logits[5 + i])`.

Each oracle JSON (`format: nemotron_h_numpy_oracle_v1`) has: `prompt_ids`, `generated_ids`, `full_ids`, `positions`
(per position `argmax` + `top_k` id/logit, k=5), `last_logits` (full 64), `logits` (full `[16][64]`),
`routing` (`{"1"|"3": {"experts": [[...]], "weights": [[...]]}}` for all 16 token positions, prefill + steps),
`geometry`, `config_sha256`, `shard_sha256`, `tensors`, `data_bytes`, flags (`mamba_group_map`, `experts`,
`compute_dtype`). `oracle.json` is `experts: "bf16"`; `oracle_nvfp4.json` is `experts: "nvfp4 (converter-exact
rounding + dequant)"`.

Use `oracle_nvfp4.json` for a pack whose routed experts are NVFP4 (the normal engine path): the reference rounds each
routed `up`/`down` matrix exactly like `tools/convert/checkpoint_nemotron_h.py` (`fp4q_global` + `fp4q_rows` +
`nvfp4_rows`, then the E2M1 x UE4M3 x gs dequant) and computes with those values. `oracle.json` is the un-quantized
BF16-expert oracle. Engine differences still expected: the reference computes every activation in F32 while the pack's
dense BF16 GEMMs and the engine's ReLU^2 (shared kernel soft-cap; pass a large cap for exact ReLU^2) round
differently; NVFP4 expert dequant arithmetic may differ slightly. Compare `logits` with a tolerance, and the greedy ids
are expected to match while the logits are within ~0.1.

## Mamba2 against real HF torch output

`tests/models/nemotron_h/hf_mamba2_golden.inc` (generated by `hf_mamba2_reference.py` from the real
`modeling_nemotron_h.py` under torch 2.16.0+cpu, float32, tiny geometry hidden 24 / 4 heads x 4 / groups 2 / state 8 /
conv 4) pins the mixer. `test_mamba2_matches_hf_torch_golden` checks (measured with this reference):

| check | rel_l2 | max abs |
| --- | --- | --- |
| prompt, normative `h // (heads/groups)` vs `kHfOutFixedPrompt` | 1.63e-7 | 7.2e-7 |
| prompt gated-norm output vs `kHfOutNormFixedPrompt` | 1.53e-7 | 8.9e-7 |
| cached single-token decode vs `kHfOutDecode` | 2.75e-7 | 1.4e-6 |
| prompt with `--mamba-group-map repeat` vs `kHfOutOrigPrompt` | 1.78e-7 | 1.4e-6 |
| `repeat` token-by-token vs `kHfOutDecode` | 0.547 | — (the HF slow prompt-branch bug) |
| final conv state vs `kHfConvState` | 1.16e-7 | 1.2e-6 |
| final SSM state vs `kHfSsmState` | 2.65e-7 | 2.4e-6 |

The group map: `head h -> group h // (heads // groups)` is what HF's cached decode branch, the fast `mamba_ssm` kernels
and the engine use. The shipped `torch_forward` **prompt** branch's `B.repeat(1, 1, nheads // n_groups, 1)` maps
`h % groups`; the reference defaults to the normative map (`--mamba-group-map repeat` reproduces the buggy branch for
this diagnostic only). State layouts match the engine's: conv `[conv_channels, 4]` (oldest first, the 4 most recent
raw xBC rows after the last token), SSM `[heads, head_dim, dstate]`.

Normative tiny-model parity: `naive_forward` (independent float64 loops) vs the F32 reference on the 16-token
`full_ids`: rel_l2 6.5e-7, max_abs 6.2e-6. The F32 reference's full-sequence prefill vs its prefill+step greedy path:
max_abs 7.0e-6.

## Real 52-layer checkpoint

`info --model "E:\迅雷下载\Nemotron-Labs-Cascade-3-30B-A3B"` (header reads only) validates the full contract: 52
pattern chars -> 23 Mamba2 / 23 MoE / 6 attention layers; 6243 tensors (6220 BF16 + 23 F32 routing biases); 13 shards,
63,155,886,464 data bytes; Mamba2 64 heads x 64 / 8 groups / state 128 -> inner 4096, conv channels 6144, in_proj
10304; attention 32 query heads x 128, 2 KV heads x 128; 128 experts top-6, expert ff 1856, shared ff 3712, bias
scale 2.5; hidden 2688, vocab 131072, 1,048,576 context.

`forward` streams the real checkpoint: `--mode auto` picks streaming when the F32 weights exceed 1 GiB. Weights are
mmap'd per tensor from their shard, only the prompt tokens' embedding rows are read, `lm_head` is applied in
8192-row chunks, one layer (and one routed expert at a time) is materialised, and the Mamba2 conv/SSM state plus the
attention K/V caches live per `Session`, so greedy tokens are one-token steps. `--mode full` caches everything (for
tiny/medium checkpoints); `--mode stream` forces no cache; `--cache-mb N` sets a budget. Add `--logits-scope last`
for the real model (131072-wide logits per token).

Real-model smoke (2026-12-23, this machine): a 1-token streaming forward of the 52-layer checkpoint with prompt id 1
(`<s>`) completed in 108 s (CPU/IO-bound read of ~6.5 GB: dense weights + 23 x 6 routed experts + the lm_head):

```
python tools/nemotron_reference.py forward --model "E:\迅雷下载\Nemotron-Labs-Cascade-3-30B-A3B" \
    --tokens 1 --logits-scope last --mode stream --out logs/real_forward_1tok.json
```

131072 finite logits (mean 0.470, std 2.266, min -11.444, max 12.210); top-5 ids 1048:12.210, 1049:11.951,
1050:11.870, 1115:11.500, 1051:11.455 — tokenizer ids 1048..1054 are `"0".."6"`, 1115=`"s"`, 1120=`"x"`, a sensible
next-token distribution for a base model after `<s>`.

### Real-model parity with the engine (2026-12-23)

The engine runs the same checkpoint as `models/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt` (20.96 GB, config sha
`10c3e105…`; 16,523,753,472 expert bytes = 23 MoE layers x 128 experts x 5,612,688 B). The comparison run
(`logs/real_numref.py`, gitignored) caches the 7.40 GB of dense F32 weights in RAM and decodes routed experts
straight from the pack's `experts` section, so it evaluates the exact pack values:

- pack dense bytes == HF bytes for sampled tensors (`token_embd`, `blk.0.ssm_in`, `blk.1.ffn_gate_inp`,
  `blk.5.attn_q`, `blk.1.ffn_up_shexp`); `blk.1.exp_probs_b.bias` F32 and `blk.0.ssm_a` = -exp(A_log) are exact;
  layer-1 expert 0's pack decode equals `nvfp4_roundtrip(HF BF16 matrix)` bit-for-bit (tail `s_up` 5.413237e-5,
  `s_down` 7.992699e-5, pad zero). Reference prefill vs incremental step on real widths: logits rows 0 and 1
  max_abs 2e-5.
- Prompt `[1]` + 8 greedy steps (66 s): reference greedy `[1048, 1063, 1032, 1267, 1048, 1046, 1048, 1048]`;
  engine greedy `[1048, 1395, 1261, 1032, 1050, 1048, 1049, 1054]`. Token 1 agrees; at position 1 (context
  `[1,1048]`) the reference top-4 are `1063:10.0151, 1395:9.9828, 1319:9.9656, 1032:9.9442` (top-1 - top-2 = 0.032;
  all within 0.07). The engine picked 1395, the reference's rank 2, so the chains diverge at a near-tie. Position-0
  top-20 (pack experts): `1048:12.105, 1049:11.646, 1050:11.594, 1052:11.199, 1051:11.154, 1115:11.134, 1053:10.962,
  1057:10.714, 1054:10.702, 1120:10.502, 1056:10.499, 1034:10.495, 1044:10.378, 1055:10.376, 1041:10.350,
  1010:10.289, 1092:10.277, 1046:10.243, 1438:10.033, 1072:9.996`.
- Same-sequence teacher-forced logits (engine `--diag-logits` vs these `.npy` rows): on the reference trajectory
  `[1,1048,1063,1032,1267,1048,1046,1048,1048]` top-1 agrees at **8/9** positions. Row 1 is a near-tie: reference
  top-1 `1063:10.015` with `1395:9.983` second; the engine's top-1 is `1395` (reference rank 2), and `1063`
  falls to engine rank 4. Top-5 sets match at 7/9; max_abs 0.061-0.796; cos 0.999165-0.999990; rel_l2
  0.00447-0.04118 (0.0045-0.0074 on rows 0,1,2,4,5,6; 0.0135 / 0.038 / 0.041 on rows 7 / 3 / 8). On the engine
  trajectory `[1,1048,1395,1261,1032,1050,1048,1049,1054]`: top-1 8/9, top-5 overlap 5/5 on every row, rel_l2
  0.00219-0.09438 with row 4 at 0.0944 (max_abs 0.053-1.024), cos 0.995536-0.999998.
- There is no independent HF/torch run of the 30B model here; the oracle is this packet's NumPy F32 forward over
  the pack's exact dense/NVFP4 values. The real-pack result is therefore "consistent with the numerical reference
  except near-ties", not a certificate against the model authors' BF16 logits.
- Cause: the router's top-6/top-7 boundary is frequently a near-tie. `e_score_correction_bias` is ~43-67, so the
  choice scores (sigmoid + bias) are clustered and the margin is often 1e-4..1e-2. On the reference trajectory,
  position 3 has 18/23 MoE layers with margin < 0.01 (min 0.00023 at layer 36: selected `[26,40,78,123,12,53]`,
  7th 118 = 47.8068 vs 53 = 47.8070); position 8 has 11/23 (min ~0.00000 at layer 13: selected
  `[11,19,127,4,78,32]`, 7th 107 = 45.5572 vs 32 = 45.5572). Under Gaussian choice noise (the scale of BF16-vs-F32
  router GEMV roundoff) the expected number of layers whose top-6 *set* flips is 3.8 (position 3) / 2.7
  (position 8) at sigma 0.003, 8.9 / 5.5 at sigma 0.01. The engine's own router log showed 42/207 exact-order
  mismatches, nearly all permutations of the same six, with single 6th-place flips on these near-ties; mismatch
  counts per position (1,3,5,12,0,1,2,9,9) track the logit error. This is set sensitivity of a near-tied router, not
  a MoE/expert-math disagreement. Engine precision: BF16 dense GEMV with F32 accumulation, Mamba2 F32 scan, FP16 KV
  cache (the one systematic difference from this F32-KV reference), exact NVFP4 pack experts, relu^2 cap 1e6.
- Artifacts (logs/, gitignored): `real_numref_prompt1_greedy8_logits.npy` / `.json` and
  `real_numref_prompt1-1048-1395-1261-1032-1050-1048-1049-1054_greedy0_logits.npy` / `.json` (each `[9,131072]`
  float32, top-20 per position in the JSON), `real_routing_margins.log`,
  `real_routing_margins_my_traj.log`, scripts `real_numref.py`, `real_verify_pack.py`, `real_routing_margins.py`.

## CLI

```
python tools/nemotron_reference.py generate-tiny [--out DIR] [--seed N] [--force] [--no-oracle]
python tools/nemotron_reference.py forward --model DIR --tokens 62,4,7,7,14,32 \
    [--greedy 10] [--topk 5] [--out FILE] [--logits-npy FILE] [--include-logits] \
    [--experts-quant bf16|nvfp4] [--mamba-group-map interleave|repeat] \
    [--mode auto|full|stream] [--cache-mb N] [--logits-scope all|last] [--trace-routing] [--stop-on-eos]
python tools/nemotron_reference.py info --model DIR [--json]
python tools/nemotron_reference.py oracle [--out DIR] [--prompt IDS] [--max-new-tokens N]
```
