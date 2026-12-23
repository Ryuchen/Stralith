# Muse Glimmer 1.5

Meta's Muse Glimmer 1.5 30B (Apache-2.0): text, images and video, with Meta's DFlash 2 drafter upstream. This fork's
first-light port runs text only — see [Status in Stralith](#status-in-stralith) below. Runs with the same command as any
model: `stralith --model PACK --tokens ...`, or `stralith serve PACK` for the API. What it supports next to the others:
[models](index.md). Rounding and quality: [precision](../precision/museglimmer.md).

## Status in Stralith

This branch ports the upstream Muse-Glimmer backend **text-first**. What is built and validated here:

- the adapter and metadata (`museglimmer` architecture, 52 layers, hidden 6,656, vocabulary 202,048, `--kv` fp16/fp8/int8/nvfp4);
- the NVFP4 text path: pack open, weight load, KV pool, decode windows, the W4A4 prompt path (upstream `fp4_dense` static-input-scale
  functions) and the upstream attention/glue/STQ kernels — kernel parity for attention, glue and the NVFP4 KV cache passes
  (`museglimmer_attn_parity`, `museglimmer_glue_parity`, `museglimmer_kv_nvfp4_parity`);
- the dense STQ-Trellis text kernels: the double-precision and CPU reference functions (`stq_dense_ref_f64`,
  `stq_dense_rows_cpu`) and the GPU parity tests for decode and prompt (`museglimmer_stq_dense_parity`,
  `museglimmer_stq_prompt_parity`) pass; the STQ pack parser is covered by `museglimmer_stq_pack`;
- the CLI text path on a tiny synthetic pack: greedy decode with `--kv fp16`, `fp8`, `int8` and `nvfp4`, prompt and decode
  windows both exercised (reproducible tokens).

Not built or not validated yet (the upstream sources and CMake are ported but left out of this first-light build):

- **Images and video** (`--vision`): the vision tower and its preprocessing are not compiled; the loader ignores the `v.*`
  tensors and `--vision` is not advertised.
- **DFlash 2 drafter**: the source is compiled (and its kernels are in the build) but no drafter pack was available to validate;
  the local NVFP4 pack has no `dflash.*` tensors and runs plain decode.
- **Several cards** (`--gpu-mode split`): the split source is compiled, but current develop's `GpuModes` has no
  `split_main_first`, so a split follows the usual shares cut; only one card was validated.
- **A real published STQ-Trellis (`PAIR1`) pack end-to-end**: the STQ kernels, parser and parity tests are in place, but no
  STQ pack has been downloaded and run through an actual load and request in this tree yet; the pack parser test skips
  without such a pack. Only the NVFP4 pack was exercised end-to-end.

Memory: the full NVFP4 pack's text weights are about 14.59 GiB of tensor bytes (**15,177 MiB after cudaMalloc rounding**).
At `--max-context 1024` one conversation (prompt-path scratch, window rings and global cells, session buffers) costs about
820 MiB with fp16 KV (811 MiB with nvfp4 KV), and the default reserve is another 1 GiB. With `--vram-reserve-mib 0` a
1,024-token start therefore needs about 15.6 GiB of free device memory (~16.6 GiB with the default reserve); larger
contexts need more, mostly for the prompt buffers. On this port's 16 GiB card (15.89 GiB total) desktop applications held
about 1.88 GiB and left ~14.0 GiB free, so even `--max-context 1024 --kv nvfp4 --vram-reserve-mib 0` is refused before any
allocation: `museglimmer: out of device memory for 15177 MiB of weights, 14348 MiB are free`. The real 30B pack therefore
was not run on this machine; a card with enough free VRAM, a smaller pack (STQ, below), or host/CPU offload (not part of
this first-light port) is needed. The tiny pack validates the text path.

## Pack

An NVFP4 pack built from Meta's NVFP4 release is 17,437,004,074 bytes: 16.24 GiB with the 1.61 GiB vision tower and the
5 tokenizer files; 14.60 GiB of text tensors. Build it with `tools/convert/convert.py --checkpoint DIR --out NAME.basalt`
(`--drafter DIR` would add the assistant checkpoint's DFlash 2 tensors, 1.74 GiB). Every tensor in it is the release's
bytes, the vision tower's included, and `convert.py --verify` checks that ([model file](../model-file/museglimmer.md)).
This tree currently has no local NVFP4 Muse-Glimmer pack (the Cyber fine-tune pack was removed).

### STQ packs

Upstream ships dense STQ-Trellis packs. This fork's first-light build compiles the STQ text kernels and now carries the
CPU STQ reference functions and GPU parity tests for dense decode and prompt; a real published STQ pack has not been
downloaded and run end-to-end here yet (and vision/DFlash 2 remain not built in this fork).

Dense STQ-Trellis (`PAIR1`) packs use Hadamard-rotated trellis coding and adaptive per-projection mixed-bitrate
allocation directly from `meta-models/Muse-Glimmer-1.5-30B` BF16 (1.50 to 4.00 bpw, type IDs 192..212 in the `stq`
section) while keeping the token embedding, output head (`1.41 GiB`), norms, ViT-G/14 vision tower (`1.61 GiB`) and
DFlash 2 drafter (`1.74 GiB`) in their original formats ([model file](../model-file/museglimmer.md#stq-packs),
[precision](../precision/museglimmer.md#stq-packs)). They run on a single card or across cards with `--gpu-mode split`,
including `--spec 16`, `--max-running` continuous batching, and `--vision dynamic`. Published on
[Hugging Face](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-stralith) (4-tier lineup):

| Pack | Avg bpw *(MLP / Attn)* | Text weights | File size | Target GPU tier |
|---|---:|---:|---:|---|
| `Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` | 3.59 *(3.50 / 4.00)* | 11.93 GiB | 15.32 GiB | 24 GB / 2× 16 GB split *(or 1× 16 GB `--spec 0`)* |
| `Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt` | 3.09 *(3.00 / 3.50)* | 10.47 GiB | 13.86 GiB | 16 GB all-in *(+DFlash 2 + Vision + 128K KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt` | 2.59 *(2.50 / 3.00)* | 9.00 GiB | 12.39 GiB | 12 GB *(text + 128K KV)* / 16 GB *(all-in + 256K+ KV)* |
| `Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt` | 2.09 *(2.00 / 2.50)* | 7.54 GiB | 10.93 GiB | 12 GB all-in *(+DFlash 2 + Vision + 128K KV)* |

Each upstream `.basalt` file bundles both the `1.74 GiB` DFlash 2 drafter (loaded only when `--spec > 0`) and the `1.61 GiB`
vision tower (staged in pinned host RAM with `--vision dynamic`, `0 GiB` idle VRAM). In this fork's first-light text build
`--vision` is not available and the DFlash 2 path is not validated, so use `--spec 0` here. Prefer `--kv int8` (`~0.31 GiB`
at 32K, `~0.95 GiB` at 128K) over `--kv nvfp4` to preserve STQ fidelity:

```sh
bin/stralith serve Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --gpu 0,1 --gpu-mode split --kv int8 --max-context 524288 --spec 0
bin/stralith serve Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 0 --vram-reserve-mib 300
bin/stralith serve Muse-Glimmer-1.5-30B-STQ-2.50bpw-Attn3.00.basalt --gpu 0 --kv int8 --max-context 131072 --spec 0
bin/stralith serve Muse-Glimmer-1.5-30B-STQ-2.00bpw-Attn2.50.basalt --gpu 0 --kv int8 --max-context 131072 --spec 0 --vram-reserve-mib 300
```

## Architecture

The `museglimmer` architecture (code in `src/models/museglimmer`): 52 layers, 6,656 wide, dense.

- **Attention:** 32 query heads, 2 key/value heads of 128. Every fourth layer (3, 7, ..., 51) attends every position with
  no rotary positions; the other 39 attend a window of 2,048 with NeoX rotary positions. Queries and keys pass a weightless
  RMS norm, the queries scaled by a learned constant; a sigmoid gate per query channel on the attention's output.
- **MLP:** SwiGLU, 19,968 wide.
- **Norms:** centered RMS norms (weight 1 + w) before and after the attention and the MLP; the embedding's rows pass a
  weightless RMS norm.
- **Head:** 202,048 tokens, softcapped (`20 tanh(x / 20)` after a fixed scale).

## Arithmetic

- **Weights:** every product reads the release's NVFP4 codes, E4M3 scales and FP32 tensor scale as stored.
- **Decode:** the projections and the head read their weights once per window of up to 16 rows against bf16 activations;
  the attention splits each row's keys in chunks by its own position on the fp16 tensor cores (the query as two fp16 terms)
  and merges them, so a row's result does not depend on the rows beside it.
- **Prompt:** chunks of up to 2,048 positions, each ending at a multiple of 2,048 (a piece that ends within its chunk's
  first 16 rows runs as a decode window), so a prompt's rows get the same arithmetic in one call or in parts, unless a
  part ends within a chunk's first 16 rows. Every product runs W4A4 on the FP4 tensor cores: the MLP's activations
  rounded to NVFP4 with the release's static input scales (the SwiGLU and its rounding in one kernel), the attention
  projections' (the normed residual, the gated attention) with per-token scales. The attention runs flash style on the
  fp16 tensor cores. The chunk does not run the head.
- **Prompt precision, measured:** rows whose context was read as a prompt (every 32nd assistant row of the quality
  suite's conversations, 10,151 rows, `--kv int8`), against Meta's BF16 model and against the NVFP4 release
  as vLLM serves it (mean KLD over the top 256 / its p99 / same top-1):

  | prompt attention projections | vs BF16 | vs the NVFP4 release in vLLM |
  | --- | --- | --- |
  | W4A4, per-token scales (this path) | 0.0612 / 0.691 / 92.32% | 0.0430 / 0.472 / 93.60% |
  | A16 (the release's recipe) | 0.0534 / 0.618 / 92.77% | 0.0354 / 0.383 / 94.37% |

  Decode is A16 either way.
- **STQ packs (`PAIR1`):** decode windows (`T = 1..64`) decode trellis weights on the fly against FP16 activations using
  overflow-safe FP16 block-MMA accumulation with FP32 outer folding, preserving exact 32-bit row identity across batch and
  window widths, CUDA graph replay, and `--gpu-mode split`. Prompt chunks run block-scaled MXFP8 (`mxf8f6f4`, FP32
  accumulation) with row-invariant chunk splits and alias STQ activation scratch onto dead attention buffers.

## Memory

Weights 14.6 GiB on the main card. Each slot's caches: the 39 window layers keep rings of 4,096 positions (the window and
a chunk; 156 MiB with fp16 keys and values), and the 13 global layers grow with `--max-context`, up to 1,048,576:

| `--kv` | per position (13 global layers) | a cell (a layer's keys, or values, at one position) |
| --- | --- | --- |
| `fp16` (default) | 13 KiB | 512 bytes |
| `int8` | 6.9 KiB | 272 bytes: 256 signed codes, an fp16 scale per 64 channels |
| `fp8` | 6.5 KiB | 256 bytes, unit-scale E4M3 |
| `nvfp4` | 3.7 KiB | 144 bytes: 128 bytes of E2M1 codes (two channels a byte) and 16 E4M3 scale bytes, a scale per 16 channels |

`nvfp4` is Meta's recipe for the release (its model card and GETTING_STARTED: global layers NVFP4 in 1x16 blocks without a
tensor scale, sliding-window layers BF16): only the 13 global layers' cells are quantized, and the 39 rings stay fp16. A
group's scale is its largest magnitude divided by 6 rounded to E4M3, and each channel takes the nearest E2M1 code
(0, 0.5, 1, 1.5, 2, 3, 4 or 6, ties to the even code) against that scale; a decoded value is exact in fp16. `fp8` and `int8`
quantize the rings too. Every reader decodes the cells to fp16 tiles for the same attention: a decode window, a prompt chunk
(the same tensor-core kernel), the slots' batch windows, a split's cards, a parked conversation's cells (stored as
quantized) and a tree window's kept path.

## Slots

One request runs at a time unless `--max-running N` asks for up to 64 ([running](../running.md#concurrent-requests)). A
slot's caches, its logits and the drafter's rings come from the KV pool ([continuous batching](../architecture/continuous.md))
while it holds a conversation, beside one conversation of the whole `--max-context`, so an idle slot costs only a few
small buffers; the batch windows' scratch is sized for N slots' rows. `--kv-pool N` and `--kv-pool full` hold a floor as
for every pooled model, and a start whose `--max-context` or floor does not fit is refused with the numbers.

The running slots decode together in batch windows of up to 64 rows, which read the weights once. A request's tokens and
log probabilities are the same alone and batched, drafted or not (greedy). Below 16 running slots each slot drafts into
its share of the window's rows, and the slots' drafter blocks run together in passes of four; from 16 slots a round takes
one row a slot without drafts, which is faster there, and those rounds skip the drafter's view of the rows: once fewer
slots run, a slot's drafter reads its context from its first drafted round on.

## Drafter

A pack converted with `--drafter` carries Meta's DFlash 2 drafter (`dflash.*`, 1.74 GiB):
five layers that read the target's hidden rows at layers 1, 13, 25, 37 and 49 and draft a block of 16 tokens in one
pass. `--spec 16` is the default with such a pack (`--spec 0` decodes plainly); a window checks the drafts against the target,
so greedy output is the target's token for token. On one card with one slot and the NVFP4 pack, a greedy request at
`--spec 16` can check up to 32 rows of repeated text or up to 64 rows of a series in one pass. These copies stay
within the KV pages a regular 16-row block would need. When a whole series window matches and the series fills
another window, the engine skips the intervening DFlash pass. The target checks every proposal. Sampling and
grammars keep the regular window.

## Images and video

`--vision dynamic` (the only mode) reads pictures and video with the release's vision tower (a 50-layer ViT: its attention and
second MLP products MXFP8 as released, the first MLP's NVFP4 codes widened to BF16 on the card), on the main card. The tower's weights stay in page-locked RAM and
stream in two layers at a time while a request's pictures are encoded, into the prompt path's buffers and the room the
model keeps free beside its caches, so the tower holds no VRAM between requests. What staging its kernels leaves on the
card comes out of the card's spare (at most half of it), so `--gpu-plan` and the start size the same context. Pictures
are sized and cut as Meta's processor does (cells of 56 pixels); a video is sampled at 2 frames a second (at most 600), each two-frame group one picture
with its time in the prompt, each 2 x 2 square of its patches averaged as the release's video compression ratio asks
([video](../running.md#video)).

## Several cards

`--gpu 0,1 --gpu-mode split` (up to 8 cards) divides the layers in order: each card holds its layers' weights and their
cells, the main card also the embedding, the head, sampling and the drafter. Without `--gpu-share` the main card takes every layer it has
room for at the context and the later cards the rest, so a model that nearly fits one card keeps its decode speed there;
`--gpu-share` divides by the shares instead. The split's tokens and logits are bitwise those of one card, at every
`--kv` ([several GPUs](../architecture/multi-gpu.md)). Uses: a context whose cells do not fit one card (1,048,576 positions
with fp16 cells), or two 16 GB cards for the pack.

## Chat

The dialect (`serve/models/museglimmer.py`) renders the checkpoint's template, its `Current date` line included, except that
`<|`, `<image>` and `<video>` inside a text stay as written (the template puts a space in them). A reply
is addressed: `<|start|>assistant to=self<|message|>` holds reasoning, `to=user` the answer, `to=commentary` an update,
and `to=NAME` a call of tool NAME written as `<atem:function_calls>`, `<atem:invoke name="...">` and
`<atem:parameter name="...">` blocks; the parser turns them into JSON arguments, a parameter the tool's schema types as
other than a string read as JSON. The schema of a `json_schema` response format is stated in the system message, as the template
writes it. Reasoning effort `low`, `medium`, `high` and `xhigh` (8, 32, 256 and 512 in the template); `max`
is `xhigh`, `none` and `minimal` are `low`, and a number picks the nearest.

A JSON response format holds the answer's message: the model reasons before it as always, with tools offered it may call one
instead, and an update it writes first is returned with the reasoning, so the content is the JSON value alone.

The server uses its local date on each render by default. To keep the same prompt prefix across midnight, send
`"chat_template_kwargs": {"current_date": "2026-01-02"}` with the conversation's start date on each request to
`/v1/chat/completions` or `/apply-template`. An omitted or null date uses the server clock. A supplied date must be
a calendar date in `YYYY-MM-DD` form. The server stores no date between turns. If the conversation crosses midnight,
include the new date in a later message when the answer depends on it.

## Quality

Against Meta's BF16 model over [quality suite v2](../precision/quality-suite.md) (417 conversations, 322,164 assistant
rows, `--kv int8`, decode): mean KLD 0.0493, top-1 agreement 93.09% (`--kv nvfp4`: 0.0538, 92.74%); the prompt path's rows and the per-kind numbers are on
the [precision](../precision/museglimmer.md) page.

## Speed

`stralith-bench`, `--kv int8`, `--seed 1`, one RTX 5090 at 400 W, each row a cold engine (the mean of two runs). Decode, one
request at a time, tok/s (the fixtures are `conv`, `struct` and `prose`):

| Drafter | Conversation | Structured output | Prose |
| --- | ---: | ---: | ---: |
| off (`--spec 0`) | 91 | 89 | 90 |
| DFlash 2 (`--spec 16`, the default) | 292 | 999 | 199 |

The drafter's acceptance on the three: 22% of the drafts in conversation, 97% in structured output, 13% in prose, about 15
drafts a window.

Prompt read, tok/s (`-p`):

| Prompt | 2K | 4K | 8K | 16K | 32K | 64K | 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tok/s | 9,637 | 11,715 | 10,964 | 10,268 | 9,154 | 7,409 | 5,295 |

Several requests at once (`--slots`, `tools/batch_identity.py`: each slot decodes 256 tokens of one of the three fixtures,
all slots together), tok/s of all of them; every slot's tokens are the ones it decodes alone:

| Requests | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| drafter on (`--spec 16`) | 236 | 388 | 476 | 635 | 921 | 1,276 | 1,545 |
| drafter off (`--spec 0`) | 90 | 176 | 336 | 620 | 985 | 1,277 | 1,433 |

The drafter pays most where its drafts are taken: structured output accepts nearly every draft, conversation about one in
five, prose about one in eight. From 8 requests on the drafter adds little: the two stay within 8% of each other.

## Not supported

- `--gpu-mode peer`: a dense model has no experts to lend; it runs split.
