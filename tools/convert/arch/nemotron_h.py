"""Nemotron-H (architecture `nemotron_h`), NVIDIA's hybrid Mamba2 / NoPE-attention / ReLU²-MoE pack.

One model is converted this way: `tools/convert/checkpoint_nemotron_h.py`, from NVIDIA's BF16 Hugging Face checkpoint
(`nvidia/Nemotron-Labs-Cascade-3-30B-A3B`: `backbone.layers.*`, 52 layers: 23 Mamba2, 23 MoE, 6 attention). The
engine-facing contract is `tools/convert/NEMOTRON_H_PACK.md`; this module is the single source of truth for the names,
shapes, forms and metadata keys both the converter and the engine tests use.

Sections of a pack (nothing else: no `dense`, no `hc8`, no `mtp/*`, no vision):

  tokenizer/<file>    from the Hugging Face directory (tokenizer.json, tokenizer_config.json, chat_template.jinja)
  gguf                every non-expert tensor (the 355 described by `expected_tensors`), aligned to 4096:
                        token_embd.weight        BF16  [hidden, vocab]  (source backbone.embeddings.weight, rows vocab)
                        output_norm.weight       F32   [hidden]
                        output.weight            BF16  [hidden, vocab]  (source lm_head.weight; untied)
                        blk.N.attn_norm.weight   F32   [hidden]          (the single pre-mixer RMSNorm of every layer)
                      Mamba2 layers (`M`):
                        blk.N.ssm_in.weight      BF16  [hidden, in_proj_width]   fused in_proj, rows [z | xBC | dt]
                        blk.N.ssm_out.weight     BF16  [ssm_inner, hidden]       out_proj
                        blk.N.ssm_conv1d.weight  F32   [conv_kernel, conv_channels]  depthwise conv1d, meta shape [4, 6144];
                                                                                  bytes are rows [channel][tap] (source [C, 1, K])
                        blk.N.ssm_conv1d.bias    F32   [conv_channels]
                        blk.N.ssm_a              F32   [ssm_heads]  A = -exp(A_log), already the negative decay rate
                        blk.N.ssm_dt.bias        F32   [ssm_heads]
                        blk.N.ssm_d              F32   [ssm_heads]  D
                        blk.N.ssm_norm.weight    F32   [ssm_inner]  gated RMSNorm weight (no +1; group_size norm_group_size)
                      attention layers (`*`, NO positional encoding: plain causal GQA):
                        blk.N.attn_q.weight      BF16  [hidden, heads * head_dim]
                        blk.N.attn_k.weight      BF16  [hidden, kv_heads * head_dim]
                        blk.N.attn_v.weight      BF16  [hidden, kv_heads * head_dim]
                        blk.N.attn_output.weight BF16  [heads * head_dim, hidden]
                        (no q/k norm, no biases: attention_bias is false)
                      MoE layers (`E`, ReLU² experts: down(relu(up(x))^2), no gate_proj anywhere):
                        blk.N.ffn_gate_inp.weight    BF16  [hidden, expert_count]   router rows; logits computed in F32
                        blk.N.exp_probs_b.bias       F32   [expert_count]           e_score_correction_bias (selection only)
                        blk.N.ffn_up_shexp.weight    BF16  [hidden, shared_ff]      shared expert up_proj
                        blk.N.ffn_down_shexp.weight  BF16  [shared_ff, hidden]      shared expert down_proj
  experts             the 23 MoE layers' 128 routed experts each, NVFP4 (type 40) blobs: per expert [up | down]
                      followed by FP32 {s_up, s_up, s_down, 0}, zero-padded to BLOB_ALIGN (144) bytes
  experts.layout      `nemotron_h v1` text: one `layer 40 40 offset blob_bytes` line per MoE layer, in layer-id order
  meta                JSON: arch "nemotron_h", geometry, gguf_kv, tensors, checkpoint records, license

NVFP4 blob of one expert (`up` [expert_ff, hidden], `down` [hidden, expert_ff]): each row is Stralith's 36-byte block
per 64 values (4 UE4M3 group scales of 16 values, then 32 code bytes; `model_sections.nvfp4_row_bytes`,
`checkpoint_experts.nvfp4_rows`). The tail is `{s_up, s_up, s_down, 0}`: the engine's `native_expert_gateless` /
`Relu2` path splits the up rows into gate and up halves, runs them through the gate/up kernels (which read tail[0] and
tail[1]) and squares the rectified sum; both halves are the same matrix scale, so tail[0] == tail[1] == s_up. Down
reads tail[2]; tail[3] is 0. Blob offsets: up at 0, down at expert_ff * row_bytes(hidden), tail after down.

Geometry metadata (`gguf_kv`, all under `nemotron_h.`): the keys `Geometry.geometry_kv()` writes. `attention.position_encoding`
is `"none"` (the HF `config.json` has `rope_theta`/`partial_rotary_factor`, but `modeling_nemotron_h.py` applies no rotary
anywhere); `ssm.*` gives the Mamba2 widths; `expert_*` the routing. The engine must validate `block_count`, the per-layer
`layer.kind`, `embedding_length`, `attention.head_count/kv`, `ssm.*`, `expert_count/used_count`, and
`attention.position_encoding == "none"` before reading tensors: a RoPE applied here, or the wrong dt, silently changes
logits.
"""
from __future__ import annotations

import re
import struct
from dataclasses import dataclass

from . import Arch, register

P = "nemotron_h."
# M = Mamba2, * = attention (NoPE), E = ReLU² MoE. The checkpoint's `hybrid_override_pattern` is not validated by the
# HF config class for 'E' (its assert only allows [*-M]); the model's own layer dispatch treats 'E' as MoE, so the pack
# fixes the alphabet explicitly.
PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"
KINDS = {"M": "mamba", "*": "attention", "E": "moe"}

NVFP4_TYPE_ID = 40
NVFP4_TAIL = 16            # per expert after down: FP32 {s_up, s_up, s_down, 0} (the two up halves share s_up)
BLOB_ALIGN = 144           # lcm(36, 16): MMQ strides experts in 36-byte blocks and reads them 16-byte aligned
ROW_BLOCK = 64             # NVFP4 rows are whole 64-value blocks of 36 bytes
ROW_BYTES = 36

# The HF tokenizer.json Split regex the engine's `nemotron_h` pre-tokenizer is (tools/tokenizer.NEMOTRON_H_SPLIT); the
# checkpoint converter passes it to checkpoint.tokenizer_kv and reads it from tools/tokenizer.py.
PRE_NAME = "nemotron_h"
# the sampling defaults the model card documents for the release (the server defaults for this model)
SAMPLING = {"general.sampling.temp": 1.0, "general.sampling.top_p": 0.95, "general.sampling.top_k": -1}


def _f32(v) -> float:
    """A Python float as float32 (the value a GGUF f32 metadata entry holds)."""
    return float(struct.unpack("<f", struct.pack("<f", float(v)))[0])


def _error(msg: str):
    from model_sections import ConvertError
    raise ConvertError(msg)


def _req(d: dict, key: str, where: str = "config.json"):
    if not isinstance(d, dict) or key not in d or d[key] is None:
        _error(f"{where}: missing required key {key!r}")
    return d[key]


@dataclass(frozen=True)
class Geometry:
    """The widths a `nemotron_h` pack is built for, from the checkpoint's config.json."""
    vocab: int
    hidden: int
    layers: int
    pattern: str
    heads: int
    kv_heads: int
    head_dim: int
    norm_eps: float
    context: int
    ssm_state: int
    ssm_heads: int
    ssm_head_dim: int
    ssm_groups: int
    conv_kernel: int
    expert_count: int
    expert_used: int
    expert_ff: int
    shared_ff: int
    shared_count: int
    expert_groups: int
    expert_groups_used: int
    expert_norm: bool
    expert_scale: float

    # ---- derived widths and the layer table
    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(KINDS[ch] for ch in self.pattern)

    @property
    def mamba_layers(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.kinds) if k == "mamba")

    @property
    def attention_layers(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.kinds) if k == "attention")

    @property
    def moe_layers(self) -> tuple[int, ...]:
        return tuple(i for i, k in enumerate(self.kinds) if k == "moe")

    @property
    def ssm_inner(self) -> int:
        return self.ssm_heads * self.ssm_head_dim

    @property
    def ssm_conv_channels(self) -> int:
        return self.ssm_inner + 2 * self.ssm_groups * self.ssm_state

    @property
    def ssm_in_proj(self) -> int:
        """Width of the fused in_proj: z (ssm_inner) | xBC (ssm_conv_channels) | dt (ssm_heads)."""
        return self.ssm_inner + self.ssm_conv_channels + self.ssm_heads

    @property
    def ssm_norm_group(self) -> int:
        return self.ssm_inner // self.ssm_groups

    @property
    def expert_up_bytes(self) -> int:
        return self.expert_ff * nvfp4_row_bytes(self.hidden)

    @property
    def expert_down_bytes(self) -> int:
        return self.hidden * nvfp4_row_bytes(self.expert_ff)

    @property
    def expert_blob(self) -> int:
        """Bytes of one routed expert in `experts`: [up | down] NVFP4 blocks, tail, pad to BLOB_ALIGN."""
        raw = self.expert_up_bytes + self.expert_down_bytes + NVFP4_TAIL
        return -(-raw // BLOB_ALIGN) * BLOB_ALIGN

    @property
    def expert_pad(self) -> int:
        return self.expert_blob - (self.expert_up_bytes + self.expert_down_bytes + NVFP4_TAIL)

    @property
    def experts_total(self) -> int:
        return len(self.moe_layers) * self.expert_count * self.expert_blob

    # ---- construction / metadata
    @classmethod
    def from_config(cls, tc: dict) -> "Geometry":
        """The geometry a checkpoint's config.json states; every key this converter relies on is required and checked."""
        if tc.get("model_type") not in (None, "nemotron_h"):
            _error(f"config.json: model_type {tc.get('model_type')!r}, expected 'nemotron_h'")
        g = cls(
            vocab=int(_req(tc, "vocab_size")),
            hidden=int(_req(tc, "hidden_size")),
            layers=int(_req(tc, "num_hidden_layers")),
            pattern=str(_req(tc, "hybrid_override_pattern")),
            heads=int(_req(tc, "num_attention_heads")),
            kv_heads=int(_req(tc, "num_key_value_heads")),
            head_dim=int(_req(tc, "head_dim")),
            norm_eps=_f32(_req(tc, "layer_norm_epsilon")),
            context=int(_req(tc, "max_position_embeddings")),
            ssm_state=int(_req(tc, "ssm_state_size")),
            ssm_heads=int(_req(tc, "mamba_num_heads")),
            ssm_head_dim=int(_req(tc, "mamba_head_dim")),
            ssm_groups=int(_req(tc, "n_groups")),
            conv_kernel=int(_req(tc, "conv_kernel")),
            expert_count=int(_req(tc, "n_routed_experts")),
            expert_used=int(_req(tc, "num_experts_per_tok")),
            expert_ff=int(_req(tc, "moe_intermediate_size")),
            shared_ff=int(_req(tc, "moe_shared_expert_intermediate_size")),
            shared_count=int(_req(tc, "n_shared_experts")),
            expert_groups=int(_req(tc, "n_group")),
            expert_groups_used=int(_req(tc, "topk_group")),
            expert_norm=bool(_req(tc, "norm_topk_prob")),
            expert_scale=_f32(_req(tc, "routed_scaling_factor")),
        )
        # the switches the reference model's forward relies on; anything else is a different model than the pack contract
        expect = {
            "tie_word_embeddings": False, "attention_bias": False, "mlp_bias": False, "use_bias": False,
            "mamba_proj_bias": False, "use_conv_bias": True, "mamba_hidden_act": "silu", "mlp_hidden_act": "relu2",
        }
        for key, want in expect.items():
            if key in tc and tc[key] != want:
                _error(f"config.json: {key} is {tc[key]!r}; the pack contract is {want!r}")
        if tc.get("sliding_window") not in (None, 0):
            _error(f"config.json: sliding_window {tc['sliding_window']!r} is not supported (the checkpoint has none)")
        limit = tc.get("time_step_limit")
        if limit is not None and not (isinstance(limit, (list, tuple)) and len(limit) == 2 and limit[0] == 0.0
                                      and limit[1] in (float("inf"), None)):
            _error(f"config.json: time_step_limit {limit!r} clamps dt, which the pack contract does not carry "
                   f"(the checkpoint runs with the default (0.0, inf))")
        # config.json carries rope_theta / partial_rotary_factor, but modeling_nemotron_h.py never applies a rotary to
        # attention: the pack is NoPE whatever those values say (they are recorded nowhere as a RoPE to run).
        _check(g)
        return g

    def geometry_kv(self) -> dict:
        """The `nemotron_h.*` metadata keys of a pack, in a stable order."""
        return {
            P + "block_count": self.layers,
            P + "context_length": self.context,
            P + "embedding_length": self.hidden,
            P + "vocab_size": self.vocab,
            P + "hybrid_override_pattern": self.pattern,
            P + "layer.kind": list(self.kinds),
            P + "attention.head_count": self.heads,
            P + "attention.head_count_kv": self.kv_heads,
            P + "attention.key_length": self.head_dim,
            P + "attention.value_length": self.head_dim,
            P + "attention.layer_norm_rms_epsilon": _f32(self.norm_eps),
            P + "attention.position_encoding": "none",
            P + "attention.sliding_window": 0,
            P + "ssm.conv_kernel": self.conv_kernel,
            P + "ssm.state_size": self.ssm_state,
            P + "ssm.head_count": self.ssm_heads,
            P + "ssm.head_dim": self.ssm_head_dim,
            P + "ssm.group_count": self.ssm_groups,
            P + "ssm.time_step_rank": self.ssm_heads,
            P + "ssm.inner_size": self.ssm_inner,
            P + "ssm.conv_channels": self.ssm_conv_channels,
            P + "ssm.in_proj_width": self.ssm_in_proj,
            P + "ssm.norm_group_size": self.ssm_norm_group,
            P + "ssm.hidden_act": "silu",
            P + "ssm.norm_before_gate": False,
            P + "expert_count": self.expert_count,
            P + "expert_used_count": self.expert_used,
            P + "expert_feed_forward_length": self.expert_ff,
            P + "expert_shared_feed_forward_length": self.shared_ff,
            P + "expert_shared_count": self.shared_count,
            P + "expert_weights_norm": self.expert_norm,
            P + "expert_weights_scale": _f32(self.expert_scale),
            P + "expert_group_count": self.expert_groups,
            P + "expert_group_used_count": self.expert_groups_used,
            P + "expert_activation": "relu2",
        }

    @classmethod
    def from_kv(cls, kv: dict) -> "Geometry":
        """The geometry a pack's `gguf_kv` states; refuses a pack whose keys disagree with one another."""
        def need(name):
            if P + name not in kv or kv[P + name] is None:
                _error(f"the pack lacks {P + name}")
            return kv[P + name]

        ssm_heads, ssm_head_dim = int(need("ssm.head_count")), int(need("ssm.head_dim"))
        g = cls(
            vocab=int(need("vocab_size")),
            hidden=int(need("embedding_length")),
            layers=int(need("block_count")),
            pattern=str(need("hybrid_override_pattern")),
            heads=int(need("attention.head_count")),
            kv_heads=int(need("attention.head_count_kv")),
            head_dim=int(need("attention.key_length")),
            norm_eps=float(need("attention.layer_norm_rms_epsilon")),
            context=int(need("context_length")),
            ssm_state=int(need("ssm.state_size")),
            ssm_heads=ssm_heads,
            ssm_head_dim=ssm_head_dim,
            ssm_groups=int(need("ssm.group_count")),
            conv_kernel=int(need("ssm.conv_kernel")),
            expert_count=int(need("expert_count")),
            expert_used=int(need("expert_used_count")),
            expert_ff=int(need("expert_feed_forward_length")),
            shared_ff=int(need("expert_shared_feed_forward_length")),
            shared_count=int(need("expert_shared_count")),
            expert_groups=int(need("expert_group_count")),
            expert_groups_used=int(need("expert_group_used_count")),
            expert_norm=bool(need("expert_weights_norm")),
            expert_scale=float(need("expert_weights_scale")),
        )
        _check(g)
        if str(need("attention.position_encoding")) != "none":
            _error(f"{P}attention.position_encoding is {need('attention.position_encoding')!r}; this pack is NoPE ('none')")
        if int(need("attention.value_length")) != g.head_dim:
            _error(f"{P}attention.value_length is not attention.key_length")
        if int(need("ssm.time_step_rank")) != g.ssm_heads:
            _error(f"{P}ssm.time_step_rank is not ssm.head_count")
        if str(need("ssm.hidden_act")) != "silu" or bool(need("ssm.norm_before_gate")) is not False:
            _error(f"{P}ssm.hidden_act / ssm.norm_before_gate are not the checkpoint's silu RMSNorm (norm after the gate input)")
        if int(need("attention.sliding_window")) != 0:
            _error(f"{P}attention.sliding_window is not 0")
        if int(need("ssm.inner_size")) != g.ssm_inner or int(need("ssm.conv_channels")) != g.ssm_conv_channels \
                or int(need("ssm.in_proj_width")) != g.ssm_in_proj or int(need("ssm.norm_group_size")) != g.ssm_norm_group:
            _error("the pack's derived ssm widths disagree with its ssm.head_count / head_dim / state_size / group_count")
        if str(need("expert_activation")) != "relu2":
            _error(f"{P}expert_activation is {need('expert_activation')!r}, expected 'relu2'")
        if [str(x) for x in need("layer.kind")] != list(g.kinds):
            _error(f"{P}layer.kind disagrees with hybrid_override_pattern")
        return g


def _check(g: Geometry) -> None:
    """The invariants the pack contract relies on."""
    if not 1 <= len(g.pattern) == g.layers:
        _error(f"hybrid_override_pattern has {len(g.pattern)} entries for {g.layers} layers")
    bad = sorted(set(g.pattern) - set(KINDS))
    if bad:
        _error(f"hybrid_override_pattern holds {bad!r}; the converter knows M (Mamba2), * (attention) and E (ReLU² MoE)"
               + ("; dense '-' MLP layers are a different pack" if "-" in bad else ""))
    if g.hidden <= 0 or g.vocab <= 0 or g.context <= 0:
        _error("config.json: hidden_size, vocab_size and max_position_embeddings must be positive")
    if g.heads < 1 or g.kv_heads < 1 or g.heads % g.kv_heads or g.head_dim < 1:
        _error(f"config.json: attention heads {g.heads} / kv {g.kv_heads} / head_dim {g.head_dim} are inconsistent")
    if g.ssm_heads < 1 or g.ssm_head_dim < 1 or g.ssm_groups < 1 or g.ssm_state < 1 or g.conv_kernel < 1:
        _error("config.json: the Mamba2 widths must be positive")
    if g.hidden % ROW_BLOCK or g.expert_ff % ROW_BLOCK or g.shared_ff % ROW_BLOCK:
        _error(f"hidden_size {g.hidden}, moe_intermediate_size {g.expert_ff} and "
               f"moe_shared_expert_intermediate_size {g.shared_ff} must be multiples of {ROW_BLOCK} (NVFP4 rows)")
    if g.expert_count < 1 or not 1 <= g.expert_used <= g.expert_count or g.shared_count < 1:
        _error(f"config.json: {g.expert_used} of {g.expert_count} experts with {g.shared_count} shared is invalid")
    if not 1 <= g.expert_groups_used <= g.expert_groups <= g.expert_count \
            or g.expert_count % g.expert_groups or g.expert_used % g.expert_groups_used:
        _error(f"config.json: n_group {g.expert_groups} / topk_group {g.expert_groups_used} do not divide the experts")
    if not (g.expert_scale > 0):
        _error(f"config.json: routed_scaling_factor {g.expert_scale} is not positive")


def nvfp4_row_bytes(n: int) -> int:
    """Bytes of one NVFP4 row of n values: n / 64 blocks of 36 bytes (4 UE4M3 scales of 16 values, 32 code bytes)."""
    if n <= 0 or n % ROW_BLOCK:
        _error(f"an NVFP4 row of {n} values is not whole {ROW_BLOCK}-value blocks")
    return n // ROW_BLOCK * ROW_BYTES


@dataclass(frozen=True)
class TensorSpec:
    """One non-expert tensor of a nemotron_h pack: name, form, engine shape (ne0 = contiguous), source, conversion."""
    name: str
    form: str               # "BF16" or "F32": what the engine reads
    ne: tuple[int, ...]     # engine shape, innermost axis first; the gguf bytes are rows of ne[-1] values
    source: str             # the Hugging Face checkpoint tensor
    how: str                # copy | f32 | widen | ssm_a | conv

    @property
    def source_shape(self) -> tuple[int, ...]:
        """The HF tensor's shape (torch order): [out, in] for matrices, [channels, 1, kernel] for conv1d, [n] for vectors."""
        if self.how == "conv":
            return (self.ne[1], 1, self.ne[0])
        if len(self.ne) == 1:
            return (self.ne[0],)
        return (self.ne[1], self.ne[0])

    def expected_bytes(self) -> int:
        n = 1
        for d in self.ne:
            n *= d
        return n * (2 if self.form == "BF16" else 4)


EXPERT_RE = re.compile(r"^backbone\.layers\.(\d+)\.mixer\.experts\.(\d+)\.(up_proj|down_proj)\.weight$")


def expected_tensors(g: Geometry) -> list[TensorSpec]:
    """The 355 non-expert tensors of a pack, in a fixed order (globals, then layer by layer). `how` is the conversion
    the checkpoint converter applies to the source tensor:
      copy   BF16 bit for bit;  f32  F32 bit for bit;  widen  BF16 -> F32 (exact);
      ssm_a  A_log -> A = -exp(A_log) in float32;  conv  [channels, 1, kernel] -> F32 rows [channel][tap].
    """
    out = [
        TensorSpec("token_embd.weight", "BF16", (g.hidden, g.vocab), "backbone.embeddings.weight", "copy"),
        TensorSpec("output_norm.weight", "F32", (g.hidden,), "backbone.norm_f.weight", "widen"),
        TensorSpec("output.weight", "BF16", (g.hidden, g.vocab), "lm_head.weight", "copy"),
    ]
    for l, kind in enumerate(g.kinds):
        src, blk = f"backbone.layers.{l}.", f"blk.{l}."
        out.append(TensorSpec(blk + "attn_norm.weight", "F32", (g.hidden,), src + "norm.weight", "widen"))
        if kind == "mamba":
            out += [
                TensorSpec(blk + "ssm_in.weight", "BF16", (g.hidden, g.ssm_in_proj), src + "mixer.in_proj.weight", "copy"),
                TensorSpec(blk + "ssm_out.weight", "BF16", (g.ssm_inner, g.hidden), src + "mixer.out_proj.weight", "copy"),
                TensorSpec(blk + "ssm_conv1d.weight", "F32", (g.conv_kernel, g.ssm_conv_channels),
                           src + "mixer.conv1d.weight", "conv"),
                TensorSpec(blk + "ssm_conv1d.bias", "F32", (g.ssm_conv_channels,), src + "mixer.conv1d.bias", "widen"),
                TensorSpec(blk + "ssm_a", "F32", (g.ssm_heads,), src + "mixer.A_log", "ssm_a"),
                TensorSpec(blk + "ssm_dt.bias", "F32", (g.ssm_heads,), src + "mixer.dt_bias", "widen"),
                TensorSpec(blk + "ssm_d", "F32", (g.ssm_heads,), src + "mixer.D", "widen"),
                TensorSpec(blk + "ssm_norm.weight", "F32", (g.ssm_inner,), src + "mixer.norm.weight", "widen"),
            ]
        elif kind == "attention":
            out += [
                TensorSpec(blk + "attn_q.weight", "BF16", (g.hidden, g.heads * g.head_dim), src + "mixer.q_proj.weight", "copy"),
                TensorSpec(blk + "attn_k.weight", "BF16", (g.hidden, g.kv_heads * g.head_dim), src + "mixer.k_proj.weight", "copy"),
                TensorSpec(blk + "attn_v.weight", "BF16", (g.hidden, g.kv_heads * g.head_dim), src + "mixer.v_proj.weight", "copy"),
                TensorSpec(blk + "attn_output.weight", "BF16", (g.heads * g.head_dim, g.hidden), src + "mixer.o_proj.weight", "copy"),
            ]
        else:  # moe
            out += [
                TensorSpec(blk + "ffn_gate_inp.weight", "BF16", (g.hidden, g.expert_count), src + "mixer.gate.weight", "copy"),
                TensorSpec(blk + "exp_probs_b.bias", "F32", (g.expert_count,), src + "mixer.gate.e_score_correction_bias", "f32"),
                TensorSpec(blk + "ffn_up_shexp.weight", "BF16", (g.hidden, g.shared_ff),
                           src + "mixer.shared_experts.up_proj.weight", "copy"),
                TensorSpec(blk + "ffn_down_shexp.weight", "BF16", (g.shared_ff, g.hidden),
                           src + "mixer.shared_experts.down_proj.weight", "copy"),
            ]
    return out


def expert_sources(g: Geometry) -> list[tuple[int, int, str, str]]:
    """Every routed-expert source tensor: (layer, expert, role, HF tensor name), layer/expert/role in pack order."""
    out = []
    for l in g.moe_layers:
        for e in range(g.expert_count):
            for role in ("up", "down"):
                out.append((l, e, role, f"backbone.layers.{l}.mixer.experts.{e}.{role}_proj.weight"))
    return out


def expert_layout_text(g: Geometry) -> bytes:
    """`experts.layout` nemotron_h v1: one line per MoE layer (layer id, up type, down type, offset, blob bytes).
    Not "v8": that version name is another per-expert-type layout in the engine; the five whitespace columns per line
    stay readable by `program/model_registry.cpp:experts_quant` (both types are 40, so the pack names its experts NVFP4)."""
    head = ("# experts nemotron_h v1: layer up_type down_type offset blob_bytes (n_expert %d, total %d); a blob is "
            "[up | down] then FP32 {s_up, s_up, s_down, 0}\n" % (g.expert_count, g.experts_total))
    body = "".join("%d %d %d %d %d\n" % (l, NVFP4_TYPE_ID, NVFP4_TYPE_ID, i * g.expert_count * g.expert_blob, g.expert_blob)
                   for i, l in enumerate(g.moe_layers))
    return (head + body).encode("utf-8")


# GGUF-side form table (the `Arch` contract): the target form of every tensor name, `blk.N.` stripped. The checkpoint
# converter is the supported path; this table lets a GGUF that already holds a pack's names be checked.
FORM = {
    "token_embd.weight": "BF16", "output_norm.weight": "F32", "output.weight": "BF16",
    "attn_norm.weight": "F32",
    "ssm_in.weight": "BF16", "ssm_out.weight": "BF16", "ssm_conv1d.weight": "F32", "ssm_conv1d.bias": "F32",
    "ssm_a": "F32", "ssm_dt.bias": "F32", "ssm_d": "F32", "ssm_norm.weight": "F32",
    "attn_q.weight": "BF16", "attn_k.weight": "BF16", "attn_v.weight": "BF16", "attn_output.weight": "BF16",
    "ffn_gate_inp.weight": "BF16", "exp_probs_b.bias": "F32",
    "ffn_up_shexp.weight": "BF16", "ffn_down_shexp.weight": "BF16",
}


class NemotronH(Arch):
    name = "nemotron_h"
    form_table = FORM
    side_sections = False
    mmproj_only = False
    needs_hf_dir = False
    sampling_kv = SAMPLING

    def license(self, kv):
        lic = {"name": "OpenMDW License Agreement, version 1.1", "url": "https://openmdw.ai/license/1-1/"}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        return "Nemotron-Labs Cascade-3-30B-A3B NVFP4"

    def check(self, kv, own):
        """The GGUF's metadata must state a geometry the pack contract can read."""
        self._kv = kv
        Geometry.from_kv(kv)

    def check_tensors(self, tensors):
        """Every non-expert tensor of a GGUF carrying a pack's names must be one of `expected_tensors` at its shape."""
        kv = getattr(self, "_kv", None)
        if kv is None:
            _error("nemotron_h check_tensors is called after check(kv, own)")
        g = Geometry.from_kv(kv)
        want = {t.name: t for t in expected_tensors(g)}
        for name, t in tensors.items():
            spec = want.get(name)
            if spec is None:
                _error(f"{name} is not a nemotron_h pack tensor")
            got = tuple(int(d) for d in t.shape)
            if got != spec.ne:
                _error(f"{name}: {list(got)}, a nemotron_h pack holds {list(spec.ne)}")
            if t.type_name != spec.form:
                _error(f"{name}: {t.type_name}, a nemotron_h pack holds {spec.form}")

    def meta_extra(self, kv, tensors, own):
        return {"arch": self.name,
                "geometry": {k[len(P):]: v for k, v in kv.items() if k.startswith(P)}}


register(NemotronH())
