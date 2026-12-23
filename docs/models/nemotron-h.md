# Nemotron-H (Nemotron-Labs-Cascade-3-30B-A3B)

`nemotron_h` is NVIDIA's hybrid Mamba2 / NoPE-attention / ReLU²-MoE model, run by Stralith's native Nemotron-H
session on one Blackwell card with one slot. Architecture support is first-light (M1): decode and the prompt read run
one token at a time through the shared `LoadedModel` / `ModelSession` seam, so `stralith generate`, `stralith --serve`
and the Python server all drive the same code.

## The model

- **52 layers** (`hybrid_override_pattern` `MEMEM*…`; `nemotron_h.layer.kind`): **23 Mamba2** (64 heads × 64,
  8 groups × 128 state, conv kernel 4, `in_proj` rows `[z | xBC | dt]` = 10304, gated group RMSNorm with the gate
  applied **before** the norm, no bias), **23 MoE** (128 routed experts, top-6, width 1856, `down(relu(up(x))²)`,
  sigmoid router with `e_score_correction_bias` added to selection only, normalised weights × 2.5, one ungated
  shared ReLU² expert of width 3712) and **6 attention** layers (32 query heads / 2 KV heads, head width 128,
  causal GQA, **no positional encoding**, no q/k norm, no bias).
- One pre-norm per layer (`blk.N.attn_norm.weight`, plain weight, no `+1`), 1e-5 eps; untied BF16 embedding and
  head (`token_embd.weight`, `output.weight`), final `output_norm.weight`; no MTP/drafter, no vision tower.
- `modeling_nemotron_h.py` never applies RoPE, so the pack's `attention.position_encoding = "none"` is required and
  enforced by the adapter; `rope_theta` / `partial_rotary_factor` in `config.json` are unused.

## The pack

Built from the BF16 checkpoint by the converter (contract: [NEMOTRON_H_PACK.md](../../tools/convert/NEMOTRON_H_PACK.md)):

```sh
python tools/convert/convert.py --checkpoint Nemotron-Labs-Cascade-3-30B-A3B \
    --out Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt --workers 16
```

About 20.96 GB: `gguf` holds all 355 dense tensors (BF16 matrices; F32 norms, Mamba2 1-D/conv parameters and the
router's correction bias), `experts` holds the 23 MoE layers' 128 NVFP4 experts each (`[up | down]` + FP32
`{s_up, s_up, s_down, 0}`, 5,612,688 B per expert, 16.52 GB), and `tokenizer/*` holds the byte-level BPE files with
pre-tokenizer `nemotron_h` (`ignore_merges`, single digits) and the model's chat template. There is no `dense` pool,
no `hc8`, no drafter and no vision section. Layout details are in the [model-file page](../model-file/nemotron-h.md).

## Running it

```sh
# token ids (greedy by default with --greedy or temperature 0)
stralith --model Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt --tokens 62,4,7,7,14,32 --max-new 32 --greedy

# served (one slot, one request at a time)
stralith --model Nemotron-Labs-Cascade-3-30B-A3B-NVFP4.basalt --serve --max-context 8192
```

- **Memory**: dense weights (~4.1 GiB) and one session's fp16 KV (6 KiB per token: 6 attention layers × 2 arrays ×
  2 KV heads × 128 × 2 B) + Mamba2 state (~48 MiB: 23 × conv 96 KiB + SSM 2 MiB) live on the card. The routed NVFP4
  experts (16.52 GB) stay in the **mapped pack**; for each MoE layer one token's 6 selected blobs are copied to a
staging buffer on the card (32.1 MiB) and run through the shared NVFP4 gateless-ReLU² grouped kernel. No expert
  cache or VRAM tier exists yet: decode reads ~775 MB per token over PCIe from the pack.
- **Flags**: `--max-context` (default 8,192, at most the model's 1,048,576), `--kv fp16` (the only accepted KV
  format). `--vision`, several GPUs (`gpu-mode peer/split`), `--spec`/drafting, rope flags, `--max-running > 1`,
  quantized KV and sleep/wake are refused or unknown for this model. The expert-tier flags are not wired.
- **State**: the Mamba2 conv/SSM state and fp16 KV are zeroed at `pos == 0`; the session keeps no checkpoint or
  parked-conversation support, so the shared server re-reads prompts from position 0 between conversations.
- **Precision**: BF16 dense GEMVs on fp32 activations (`bf16_gemv_fp32_mmvf`), `mamba2::mixer_cuda` fp32 scan,
  fp16 KV, NVFP4 routed experts (converter rounded once from BF16) and BF16 shared expert, fp32 logits, shared
  sampler.

## Status and validation

First-light (M1): one token at a time, single slot, single card, no prompt-specific GEMMs, no expert cache, no
chunked scan, no checkpoints. The tiny synthetic pack (`logs/nemotron_h_tiny.basalt`, 5 layers `MEME*`, hidden 128,
NVFP4 experts) is validated end-to-end against the NumPy oracle (`tests/models/nemotron_h/forward_test.cpp`): greedy
continuation 10/10 identical, argmax at every position, logits max abs error 0.066 / mean 0.013 / cosine 0.99992
against the fp32-KV oracle (the engine uses fp16 KV per the model contract); the prefill path and the token-by-token
path produce identical logits.

The real pack is validated against an independent NumPy F32 forward that decodes the routed experts straight from
the pack's NVFP4 bytes (`tools/nemotron_reference.py`; artifacts under the gitignored `logs/`). This is a numerical
reference, not an independent HF/torch run of the 30B model. On short prompts (`[1]` and its 8-token continuation)
the same-sequence comparison agrees on top-1 at **8 of 9 positions** on both trajectories; the exception is
position 1, where the reference top-1 is `1063: 10.015`, the engine top-1 is `1395: 10.008` (0.032 apart), and the
other token is the near runner-up. On the reference trajectory top-5 sets match at 7/9, cosine is 0.99917–0.99999,
rel-L2 0.0045–0.0412 and max abs 0.061–0.796; on the engine trajectory top-5 overlap is 5/5 at every row, cosine
0.9955–0.999998, rel-L2 0.0022–0.0944 (one outlier row) and max abs 0.053–1.024. The baseline difference is the
engine's fp16 KV and fp16 attention operands versus the oracle's fp32; the larger rows are MoE router near-ties:
the trained router's bias dominates its sigmoid scores, so the 6th/7th `choice` margin is often 1e-5–1e-3 and the
BF16-gate GEMV's fp32 summation order can flip which expert takes 6th place (the reference's own margins confirm
this; logged routing mismatches are mostly permutations of the same six experts, with flips only at those
boundaries). Greedy trajectories therefore diverge at the position-1 near-tie (`[1048, 1063, ...]` vs
`[1048, 1395, ...]`), which is expected from precision, not a proven math error.

`stralith --serve` and the Python server were exercised on the real pack: a ChatML "What is 2+2?" question
(thinking off) answered `4` and stopped on `<|im_end|>`; a second request on the same server answered `Paris`,
confirming the `pos == 0` reset between conversations. On this 16 GB card with the experts read from the mapped pack
per token, a 26-token prompt read took about 7.8 s cold (2.8 s warm) and 2-token replies decoded at ~6–8 tok/s;
those are first-light figures, not a benchmark claim.

Standard bench fixtures for this model are generated from the pack's own tokenizer and chat template under
`data/bench/nemotron_h/` (`conv.ids`, `struct.ids`, `prose.ids`, `prefill.ids`). On the 16 GB RTX 5070 Ti with
`stralith-bench --no-windows --fixtures data/bench/nemotron_h --seed 1`, decode measured **13.8 tok/s conv
(842 tokens), 15.8 tok/s struct (7,629 tokens), 16.0 tok/s prose (1,144 tokens)**; a 1,024-token prefill ran at
**~13 tok/s** (1.5 min). The standard 16K prefill was not run yet. The default fixtures are Qwen-tokenized and cannot be
used here (their ids exceed this model's 131,072 vocabulary); the standard (non-draft) runs above used `--no-windows`
without enabling a drafter. `stralith-bench --quality` fixtures are still not built.

**DFlash2 integration (greedy baseline).** A second pack,
`Nemotron-Labs-Cascade-3-30B-A3B-NVFP4-DFlash2.basalt`, is the original pack plus a `dflash2` section converted from
[`leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2`](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2)
(BF16 download, 5 layers, block 8, targets `[20,27,34,43,49]`, window 2048, causal). `nemotron_h` reads
`meta.dflash2`, records the five target-layer residual taps, borrows the target's BF16 `token_embd` / `output.weight`
through the shared `Dflash2Drafter` path (requires a build with qwen4exp), and snapshots the Mamba2 conv/SSM state
before a window and after each row for an exact rollback. The 2688-wide hidden width is not a multiple of the NVFP4
window-gemm chunk (256), so `fc`/`q`/`k`/`v`/`gate`/`up` are attached as Q8_0 (chunk 128); `o` and `down` stay NVFP4.
The BF16 embedding gather uses a dedicated arbitrary-width kernel (`bf16_embed_rows`).

Run it with `stralith --model ...-DFlash2.basalt --spec 8 --greedy ...` (the `--spec` flag is accepted for
`nemotron_h`; non-greedy verification is refused for now). Correctness: 16 plain/spec greedy tokens are identical, and
16 tokens with `--spec-oracle` drafts deliberately forced to token 0 also match plain decode (rejection/rollback path).
Measured acceptance is currently low: **6/63 drafts on the 43-token conv prompt (1.67 tokens/window)** and **8/49 on a
258-token prompt (2.14 tokens/window)**; 16 tokens took 7.3 s vs 4.2 s plain, so **there is no speed-up yet**. Draft
acceptance/performance optimization is follow-up work; the standard (non-draft) bench numbers above are unchanged.

Not yet built: chunked prefill / SSD scan, a VRAM expert cache or `ExpertTier`, multi-slot batching, KV pools and
checkpoints, quantized dense weights, `stralith-bench --quality` fixtures, an independent tokenizer for the tiny
fixture's toy vocabulary (the real pack's tokenizer works; `--tokens` and `GEN` work on both).
