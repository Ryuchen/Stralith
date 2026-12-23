#!/usr/bin/env python3
"""Pure NumPy reference forward for Nemotron-H (Nemotron-Labs-Cascade-3-30B-A3B) and a tiny synthetic HF fixture.

This is the *oracle* the engine's Nemotron-H backend is checked against: it transcribes the forward of
`modeling_nemotron_h.py` (transformers 4.56.1) without torch, without transformers and without mamba_ssm, so it can
run in the repository's `.venv` (numpy + safetensors only). It reads an HF-layout checkpoint directory (13 shards of
BF16 weights for the real model, or the tiny generated fixture) directly from the safetensors files.

Subcommands:

    generate-tiny [--out logs/tiny-nemotron-hf] [--seed N] [--force] [--no-oracle]
        Write the deterministic `MEME*` 5-layer fixture agreed with tools/convert and the engine: vocab 64, hidden
        128, Mamba2 4 heads x 16 / groups 2 / state 8 / conv 4 (inner 64, conv channels 96, in_proj 164, norm
        group 32), attention 2 heads x 128 / 1 KV head (NoPE causal GQA), ReLU^2 MoE 4 routed experts top-2 +
        shared ff 64, F32 routing bias. BF16 matrices except the two F32 biases; routed expert matrices are drawn on
        the converter's NVFP4 grid so the BF16 and NVFP4 oracles agree. Also writes oracle.json (bf16 experts) and
        oracle_nvfp4.json (converter-exact NVFP4 experts) for TINY_PROMPT = [62, 4, 7, 7, 14, 32] + 10 greedy
        tokens; the committed golden copies and the tests are in tests/models/nemotron_h/reference/.

    forward --model DIR --tokens 62,4,7,7,14,32 [--greedy N] [--topk K] [--out FILE] [--logits-npy FILE]
            [--experts-quant bf16|nvfp4] [--mamba-group-map interleave|repeat] [--mode auto|full|stream]
            [--cache-mb N] [--logits-scope all|last] [--trace-routing] [--stop-on-eos]
        Run the forward for token ids; dump top-k logits per position, greedy tokens and (optionally) all logits.

    info --model DIR [--json]
        Validate a checkpoint's tensor names/shapes against the config without reading weights; print the geometry
        (use it on the real 63 GB directory; header reads only).

Verified formulas (all from `modeling_nemotron_h.py`; line numbers in docs/design/nemotron-h-implementation.md):

  * RMSNorm: x * rsqrt(mean(x^2) + eps) * weight, eps = layer_norm_epsilon (1e-5). No embedding scale; one pre-norm
    per block, `h = h + mixer(norm(h))`; `rescale_prenorm_residual` is an init rule only.
  * Mamba2: `in_proj(x)` rows `[z (inner) | xBC (conv_channels) | dt (heads)]`, xBC = `[x (inner) | B (groups*state) |
    C (groups*state)]`; causal depthwise conv1d of kernel 4 + bias + SiLU; `dt = softplus(dt + dt_bias)` (clamped to
    `time_step_limit`, default (0, inf) -> no clamp); `A = -exp(A_log)`; per token
        s_t = exp(dt_t * A) * s_{t-1} + dt_t * B[g(h)] * x_t         state (heads, head_dim, state)
        y_t = sum_n s_t * C[g(h)] + D[h] * x_t
    with the normative group map `g(h) = h // (heads // groups)`; gated RMSNorm with the gate **before** the norm:
    `v = y * silu(z)`, per `inner / groups`-channel group `v * rsqrt(mean(v^2)+eps) * norm.weight`; `out_proj`.
  * Attention: plain causal GQA, **NoPE** (no positional encoding anywhere; `rope_theta` / `partial_rotary_factor`
    are dead config), scale `1/sqrt(head_dim)`, q/k/v/o with no biases, no q/k norm, no sliding window.
  * MoE: router logits in F32, `scores = sigmoid(logits)`; selection is top-k of `scores + e_score_correction_bias`
    (the bias only shifts selection); with `n_group == 1` / `topk_group == 1` that is plain top-k. The generic group
    mask of `NemotronHTopkRouter.get_topk_indices` is implemented for other configs. Weights are the **unbiased**
    sigmoid scores of the selected experts, normalised (`/ (sum + 1e-20)` when `norm_topk_prob`), then scaled by
    `routed_scaling_factor` (2.5). Experts: `down(relu(up(x))^2)` (no gate projection). Shared expert: the same
    ungated ReLU^2 MLP, added to the routed sum. Both are added to the residual.
  * Head: `embeddings` (no scale), final RMSNorm, untied `lm_head`, logits computed in F32.

Two HF slow-path quirks that a literal transcription would get wrong, kept explicit here:

  1. Group map. The shipped `NemotronHMamba2Mixer.torch_forward` **prompt** branch writes
     `B.repeat(1, 1, nheads // n_groups, 1)`, which maps head h to group `h % groups`; its own cached single-token
     branch (`expand`), `mamba_chunk_scan_combined` / `selective_state_update` and mamba_ssm map head h to
     `h // (nheads // groups)`. The h % groups prompt branch disagrees with the class's decode branch by rel_l2 0.547
     on `tests/models/nemotron_h/hf_mamba2_golden.inc`; the normative map is `h // (nheads // groups)` (also what
     docs/design/nemotron-h-implementation.md states: head h uses group h/8). This reference uses the normative map.
     `--mamba-group-map repeat` reproduces the buggy slow prompt branch for diagnostics only (see
     tests/models/nemotron_h/reference/test_nemotron_reference.py; it matches `kHfOutOrigPrompt`).
  2. Cached-decode plumbing. The shipped cached branch crashes before computing anything (`self.conv_states.device`
     on a plain list, missing `conv_kernel_size`); `tests/models/nemotron_h/hf_mamba2_reference.py` patches those
     and produces the torch golden. This reference's incremental path is the fixed/decode math.

Precision: weights are widened BF16 -> F32 (F32 tensors read as F32) and every op runs in F32 (the Mamba2 scan is
F32, matching HF). HF's real forward keeps activations/weights in BF16 for the projections and norms, so the
reference is the more accurate F32 evaluation of the same BF16 checkpoint; engine-vs-reference tolerances should
allow for that (and, for routed experts, for the pack's NVFP4 rounding -- `--experts-quant nvfp4` rounds the routed
expert matrices exactly as tools/convert/checkpoint_nemotron_h.py does and dequantizes them back, giving a
converter-exact oracle for a tiny pack).

Memory: the tiny fixture (a few MB) is cached in full. For the real 52-layer checkpoint the default `auto` mode
streams: tensor bodies are mmap'd per use, one layer at a time, only the rows of the embedding / lm_head that are
needed are read (lm_head in chunks), and only the routing-selected experts are read. State for the Mamba2 layers is
kept per session, so a prompt is processed layer by layer and greedy tokens are decoded one at a time. `--mode full`
caches every F32 weight (only sensible for tiny/medium checkpoints); `--cache-mb N` caps the cache explicitly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import re
import struct
import sys
import time
from dataclasses import dataclass

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_TINY_DIR = REPO_ROOT / "logs" / "tiny-nemotron-hf"
TINY_SEED = 20261223
# Known prompt for the fixture oracle: <|sp62|> (bos), "ehho" (ids 4, 7, 7, 14), <|sp32|>.
TINY_PROMPT = (62, 4, 7, 7, 14, 32)
TINY_MAX_NEW_TOKENS = 10
TINY_TOKENS = [chr(ord("a") + i) for i in range(16)] + [f"<|sp{i}|>" for i in range(16, 64)]

AUTO_CACHE_BYTES = 1 << 30          # auto mode: cache all F32 weights when the whole model fits in 1 GiB
LM_HEAD_CHUNK_ROWS = 8192
KIND_BY_CHAR = {"M": "mamba", "*": "attention", "E": "moe"}


class ReferenceError(RuntimeError):
    """A checkpoint / config / invocation that this reference refuses (clear message, no silent wrong math)."""


# ---------------------------------------------------------------------------------------------------------------
# Numeric helpers (F32)
# ---------------------------------------------------------------------------------------------------------------
def sigmoid(x: np.ndarray) -> np.ndarray:
    """1 / (1 + exp(-x)), overflow-free in F32."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = np.float32(1.0) / (np.float32(1.0) + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (np.float32(1.0) + ex)
    return out


def silu(x: np.ndarray) -> np.ndarray:
    """x * sigmoid(x) (`ACT2FN["silu"]` / `SiLU`)."""
    x = np.asarray(x, dtype=np.float32)
    return x * sigmoid(x)


def softplus(x: np.ndarray) -> np.ndarray:
    """log(1 + exp(x)), matching torch.nn.functional.softplus (threshold 20: above it, x)."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(x > np.float32(20.0), x, np.log1p(np.exp(np.minimum(x, np.float32(20.0)))))


def relu2(x: np.ndarray) -> np.ndarray:
    """`ACT2FN["relu2"]`: relu(x)^2 (not a soft cap; the exact ReLU^2 the shared expert also uses)."""
    return np.square(np.maximum(np.asarray(x, dtype=np.float32), np.float32(0.0)))


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """NemotronHRMSNorm: F32 variance, rsqrt(var + eps), then the F32 weight (no +1)."""
    x = np.asarray(x, dtype=np.float32)
    var = np.mean(np.square(x), axis=-1, keepdims=True)
    y = x * (np.float32(1.0) / np.sqrt(var + np.float32(eps)))
    return y * np.asarray(weight, dtype=np.float32)


def stable_topk_desc(scores: np.ndarray, k: int) -> np.ndarray:
    """Top-k indices per row, descending; exact ties resolve to the lower index (argsort is stable)."""
    return np.argsort(-np.asarray(scores, dtype=np.float32), axis=-1, kind="stable")[:, :k]


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits, round to nearest even (what torch's bf16 cast does for finite values)."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    u = u + np.uint32(0x7FFF) + lsb
    return (u >> np.uint32(16)).astype(np.uint16)


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """BF16 bits -> float32 (the high 16 bits of an IEEE float32)."""
    u = np.ascontiguousarray(bits, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


# ---------------------------------------------------------------------------------------------------------------
# Geometry: config.json -> the widths every formula needs
# ---------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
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
    chunk_size: int
    expert_count: int
    expert_used: int
    expert_ff: int
    shared_ff: int
    shared_count: int
    expert_groups: int
    expert_groups_used: int
    expert_norm: bool
    expert_scale: float
    dt_min: float
    dt_max: float

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(KIND_BY_CHAR[ch] for ch in self.pattern)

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
        return self.ssm_inner + self.ssm_conv_channels + self.ssm_heads

    @property
    def ssm_norm_group(self) -> int:
        return self.ssm_inner // self.ssm_groups

    @classmethod
    def from_config(cls, cfg: dict) -> "Geometry":
        def req(*names):
            for name in names:
                if name in cfg and cfg[name] is not None:
                    return cfg[name]
            raise ReferenceError(f"config.json: missing required key {' / '.join(names)}")

        def opt(default, *names):
            for name in names:
                if name in cfg and cfg[name] is not None:
                    return cfg[name]
            return default

        pattern = str(req("hybrid_override_pattern"))
        layers = int(req("num_hidden_layers"))
        limit = opt(None, "time_step_limit", "mamba_dt_limit")
        if limit is None:
            dt_min, dt_max = 0.0, math.inf
        else:
            if not isinstance(limit, (list, tuple)) or len(limit) != 2:
                raise ReferenceError(f"config.json: time_step_limit {limit!r} is not a [min, max] pair")
            dt_min = 0.0 if limit[0] is None else float(limit[0])
            dt_max = math.inf if limit[1] is None else float(limit[1])
        heads = int(req("num_attention_heads"))
        g = cls(
            vocab=int(req("vocab_size")),
            hidden=int(req("hidden_size")),
            layers=layers,
            pattern=pattern,
            heads=heads,
            kv_heads=int(opt(heads, "num_key_value_heads", "num_key_value_groups")),
            head_dim=int(req("head_dim")),
            norm_eps=float(opt(1e-5, "layer_norm_epsilon", "rms_norm_eps", "norm_eps")),
            context=int(opt(4096, "max_position_embeddings")),
            ssm_state=int(req("ssm_state_size")),
            ssm_heads=int(req("mamba_num_heads")),
            ssm_head_dim=int(req("mamba_head_dim")),
            ssm_groups=int(req("n_groups", "mamba_n_groups")),
            conv_kernel=int(req("conv_kernel", "mamba_d_conv")),
            chunk_size=int(opt(128, "chunk_size", "mamba_chunk_size")),
            expert_count=int(req("n_routed_experts")),
            expert_used=int(req("num_experts_per_tok")),
            expert_ff=int(req("moe_intermediate_size")),
            shared_ff=int(req("moe_shared_expert_intermediate_size")),
            shared_count=int(opt(1, "n_shared_experts")),
            expert_groups=int(opt(1, "n_group")),
            expert_groups_used=int(opt(1, "topk_group")),
            expert_norm=bool(opt(True, "norm_topk_prob")),
            expert_scale=float(opt(1.0, "routed_scaling_factor")),
            dt_min=dt_min,
            dt_max=dt_max,
        )
        g.validate(cfg)
        return g

    def validate(self, cfg: dict | None = None) -> None:
        cfg = cfg or {}
        if not 1 <= len(self.pattern) == self.layers:
            raise ReferenceError(f"hybrid_override_pattern has {len(self.pattern)} entries for {self.layers} layers")
        bad = sorted(set(self.pattern) - set(KIND_BY_CHAR))
        if bad:
            raise ReferenceError(f"hybrid_override_pattern holds {bad!r}; this reference knows M (Mamba2), "
                                 f"* (NoPE attention) and E (ReLU^2 MoE)" + ("; dense '-' MLP layers are not supported" if "-" in bad else ""))
        if self.hidden <= 0 or self.vocab <= 0 or self.context <= 0:
            raise ReferenceError("hidden_size, vocab_size and max_position_embeddings must be positive")
        if self.heads < 1 or self.kv_heads < 1 or self.heads % self.kv_heads or self.head_dim < 1:
            raise ReferenceError(f"attention heads {self.heads} / kv {self.kv_heads} / head_dim {self.head_dim} are inconsistent")
        if self.ssm_heads < 1 or self.ssm_head_dim < 1 or self.ssm_groups < 1 or self.ssm_state < 1 or self.conv_kernel < 1:
            raise ReferenceError("the Mamba2 widths (mamba_num_heads, mamba_head_dim, n_groups, ssm_state_size, conv_kernel) must be positive")
        if self.ssm_heads % self.ssm_groups or self.ssm_inner % self.ssm_groups:
            raise ReferenceError(f"mamba_num_heads {self.ssm_heads} / n_groups {self.ssm_groups} do not divide the heads")
        if self.expert_count < 1 or not 1 <= self.expert_used <= self.expert_count or self.shared_count < 1:
            raise ReferenceError(f"{self.expert_used} of {self.expert_count} routed experts with {self.shared_count} shared is invalid")
        if self.expert_ff < 1 or self.shared_ff < 1:
            raise ReferenceError("moe_intermediate_size and moe_shared_expert_intermediate_size must be positive")
        if not 1 <= self.expert_groups_used <= self.expert_groups <= self.expert_count or self.expert_count % self.expert_groups:
            raise ReferenceError(f"n_group {self.expert_groups} / topk_group {self.expert_groups_used} do not divide the experts")
        if self.expert_groups > 1 and self.expert_count // self.expert_groups < 2:
            raise ReferenceError("n_group > 1 needs at least 2 experts per group (get_topk_indices takes top-2 group scores)")
        if not self.dt_min <= self.dt_max:
            raise ReferenceError(f"time_step_limit [{self.dt_min}, {self.dt_max}] is reversed")
        if self.shared_count != 1:
            raise ReferenceError(f"n_shared_experts {self.shared_count}: the NemotronHMOE forward has exactly one shared_experts MLP")
        if cfg.get("sliding_window") not in (None, 0):
            raise ReferenceError(f"sliding_window {cfg['sliding_window']!r}: the checkpoint's attention has no sliding window")
        if cfg.get("mamba_hidden_act", "silu") not in ("silu", "swish"):
            raise ReferenceError(f"mamba_hidden_act {cfg.get('mamba_hidden_act')!r}: this reference implements silu")
        if cfg.get("mlp_hidden_act", "relu2") != "relu2":
            raise ReferenceError(f"mlp_hidden_act {cfg.get('mlp_hidden_act')!r}: this reference implements relu2")
        # the switches the real config sets; a different value changes the forward and should not be ignored silently
        for key, want in (("attention_bias", False), ("mlp_bias", False), ("use_bias", False), ("mamba_proj_bias", False)):
            if key in cfg and bool(cfg[key]) is not False:
                raise ReferenceError(f"config.json: {key}={cfg[key]!r}; the pack contract has no biases there")

    def summary(self) -> dict:
        return {
            "vocab_size": self.vocab,
            "hidden_size": self.hidden,
            "num_hidden_layers": self.layers,
            "hybrid_override_pattern": self.pattern,
            "layer_kinds": list(self.kinds),
            "mamba_layers": list(self.mamba_layers),
            "attention_layers": list(self.attention_layers),
            "moe_layers": list(self.moe_layers),
            "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "mamba_num_heads": self.ssm_heads,
            "mamba_head_dim": self.ssm_head_dim,
            "ssm_state_size": self.ssm_state,
            "ssm_groups": self.ssm_groups,
            "ssm_inner": self.ssm_inner,
            "ssm_conv_channels": self.ssm_conv_channels,
            "ssm_in_proj": self.ssm_in_proj,
            "ssm_norm_group": self.ssm_norm_group,
            "conv_kernel": self.conv_kernel,
            "expert_count": self.expert_count,
            "expert_used": self.expert_used,
            "expert_ff": self.expert_ff,
            "shared_ff": self.shared_ff,
            "expert_groups": self.expert_groups,
            "expert_groups_used": self.expert_groups_used,
            "expert_norm": self.expert_norm,
            "expert_scale": self.expert_scale,
            "layer_norm_epsilon": self.norm_eps,
            "time_step_limit": [self.dt_min, None if math.isinf(self.dt_max) else self.dt_max],
            "max_position_embeddings": self.context,
        }


# ---------------------------------------------------------------------------------------------------------------
# HF safetensors reader (mmap) + the tensor contract
# ---------------------------------------------------------------------------------------------------------------
_DTYPE = {"BF16": ("<u2", 2), "F32": ("<f4", 4), "F16": ("<f2", 2), "F64": ("<f8", 8)}


class TensorInfo:
    __slots__ = ("name", "shard", "offset", "dtype", "shape", "nbytes")

    def __init__(self, name, shard, offset, dtype, shape, nbytes):
        self.name, self.shard, self.offset, self.dtype, self.shape, self.nbytes = name, shard, offset, dtype, shape, nbytes


def read_safetensors_header(path: pathlib.Path) -> tuple[dict, int]:
    """(header, byte offset of the data area) of a safetensors file; reads only the JSON header."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ReferenceError(f"{path}: too short for a safetensors header")
        n = struct.unpack("<Q", raw)[0]
        header = json.loads(f.read(n).decode("utf-8"))
    return header, 8 + n


class WeightStore:
    """Tensor bytes of one HF-layout checkpoint, read (mmap) by name on demand; BF16 widened to F32 exactly."""

    def __init__(self, model_dir):
        self.dir = pathlib.Path(model_dir)
        index_path = self.dir / "model.safetensors.index.json"
        if index_path.is_file():
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = idx.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ReferenceError(f"{index_path}: no weight_map")
            names = sorted(set(weight_map.values()))
            shards = [self.dir / n for n in names]
            self.index = weight_map
        else:
            self.index = None
            shards = sorted(self.dir.glob("model-*.safetensors"))
            if not shards and (self.dir / "model.safetensors").is_file():
                shards = [self.dir / "model.safetensors"]
        if not shards:
            raise ReferenceError(f"{self.dir}: no model-*.safetensors / model.safetensors files")
        for s in shards:
            if not s.is_file():
                raise ReferenceError(f"{s} (named by the index) is missing")
        self.shards = sorted(shards)
        self.t: dict[str, TensorInfo] = {}
        self.order: list[str] = []
        self._maps: dict[pathlib.Path, np.memmap] = {}
        for shard in self.shards:
            header, base = read_safetensors_header(shard)
            items = sorted(((k, v) for k, v in header.items() if k != "__metadata__"),
                           key=lambda kv: kv[1]["data_offsets"][0])
            for name, v in items:
                dt = v.get("dtype")
                if dt not in _DTYPE:
                    raise ReferenceError(f"{shard.name}: {name} has dtype {dt!r}; supported: {sorted(_DTYPE)}")
                shape = tuple(int(x) for x in v["shape"])
                a, b = (int(x) for x in v["data_offsets"])
                numel = 1
                for d in shape:
                    numel *= d
                if b - a != numel * _DTYPE[dt][1]:
                    raise ReferenceError(f"{shard.name}: {name}: data_offsets span {b - a} bytes for {shape} of {dt}")
                if name in self.t:
                    raise ReferenceError(f"{shard.name}: duplicate tensor {name}")
                self.t[name] = TensorInfo(name, shard, base + a, dt, shape, b - a)
                self.order.append(name)
        if self.index is not None:
            missing = sorted(set(self.index) - set(self.t))
            extra = sorted(set(self.t) - set(self.index))
            if missing or extra:
                raise ReferenceError(f"model.safetensors.index.json disagrees with the shards (missing {missing[:5]}, "
                                     f"unindexed {extra[:5]})")
            for name, shard_name in self.index.items():
                if self.t[name].shard.name != shard_name:
                    raise ReferenceError(f"index says {name} is in {shard_name}, found it in {self.t[name].shard.name}")
        self.cache: dict[str, np.ndarray] = {}
        self.cache_bytes = 0
        self.cache_limit = 0

    # ---- reading
    def has(self, name: str) -> bool:
        return name in self.t

    def _raw(self, info: TensorInfo) -> np.ndarray:
        m = self._maps.get(info.shard)
        if m is None:
            m = np.memmap(info.shard, dtype=np.uint8, mode="r")
            self._maps[info.shard] = m
        return m[info.offset:info.offset + info.nbytes]

    def _to_f32(self, raw: np.ndarray, dtype: str) -> np.ndarray:
        if dtype == "BF16":
            return bf16_to_f32(np.ascontiguousarray(raw).view("<u2"))
        if dtype == "F32":
            return np.array(raw.view("<f4"), dtype=np.float32, copy=True)
        if dtype == "F16":
            return np.ascontiguousarray(raw).view("<f2").astype(np.float32)
        if dtype == "F64":
            return np.ascontiguousarray(raw).view("<f8").astype(np.float32)
        raise ReferenceError(f"unsupported dtype {dtype}")

    def get(self, name: str) -> np.ndarray:
        """One tensor as a fresh F32 array (cached when it fits the cache budget)."""
        info = self.t.get(name)
        if info is None:
            raise ReferenceError(f"checkpoint has no tensor {name}")
        hit = self.cache.get(name)
        if hit is not None:
            return hit
        arr = self._to_f32(self._raw(info), info.dtype)
        arr = arr.reshape(info.shape)
        if self.cache_limit and self.cache_bytes + arr.nbytes <= self.cache_limit:
            self.cache[name] = arr
            self.cache_bytes += arr.nbytes
        return arr

    def get_rows(self, name: str, ids) -> np.ndarray:
        """Rows `ids` of a 2D tensor, as F32 (no full table materialised: for the embedding on the real model)."""
        info = self.t.get(name)
        if info is None:
            raise ReferenceError(f"checkpoint has no tensor {name}")
        if len(info.shape) != 2:
            raise ReferenceError(f"{name}: get_rows needs a 2D tensor, got {info.shape}")
        rows, cols = info.shape
        item = _DTYPE[info.dtype][1]
        m = self._raw(info).reshape(rows, cols * item)
        ids = np.asarray(ids, dtype=np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= rows):
            raise ReferenceError(f"{name}: row id out of range [0, {rows})")
        sel = np.ascontiguousarray(m[ids])
        return self._to_f32(sel, info.dtype).reshape(ids.shape[0], cols)

    def get_slice(self, name: str, start: int, stop: int) -> np.ndarray:
        """Rows [start, stop) of a 2D tensor as F32 (lm_head chunks on the real model)."""
        info = self.t.get(name)
        if info is None:
            raise ReferenceError(f"checkpoint has no tensor {name}")
        if len(info.shape) != 2:
            raise ReferenceError(f"{name}: get_slice needs a 2D tensor, got {info.shape}")
        rows, cols = info.shape
        item = _DTYPE[info.dtype][1]
        m = self._raw(info).reshape(rows, cols * item)
        sel = np.ascontiguousarray(m[start:stop])
        return self._to_f32(sel, info.dtype).reshape(stop - start, cols)

    def total_f32_bytes(self) -> int:
        total = 0
        for info in self.t.values():
            numel = 1
            for d in info.shape:
                numel *= d
            total += numel * 4
        return total


def expected_hf_tensors(g: Geometry) -> dict[str, tuple[tuple[int, ...], str]]:
    """The checkpoint's tensor contract: HF name -> (torch shape, note). The tiny fixture writes exactly this set;
    `info` validates the real 52-layer directory against it (6243 tensors)."""
    out: dict[str, tuple[tuple[int, ...], str]] = {
        "backbone.embeddings.weight": ((g.vocab, g.hidden), "embedding [vocab, hidden]"),
        "lm_head.weight": ((g.vocab, g.hidden), "untied output head [vocab, hidden]"),
        "backbone.norm_f.weight": ((g.hidden,), "final RMSNorm weight"),
    }
    M, A = (g.ssm_conv_channels, 1, g.conv_kernel), (g.heads * g.head_dim, g.kv_heads * g.head_dim)
    for l, kind in enumerate(g.kinds):
        p = f"backbone.layers.{l}."
        out[p + "norm.weight"] = ((g.hidden,), "pre-mixer RMSNorm weight (every layer)")
        if kind == "mamba":
            out.update({
                p + "mixer.in_proj.weight": ((g.ssm_in_proj, g.hidden), "fused [z | xBC | dt]"),
                p + "mixer.out_proj.weight": ((g.hidden, g.ssm_inner), "out_proj"),
                p + "mixer.conv1d.weight": (M, "depthwise causal conv1d [channels, 1, kernel]"),
                p + "mixer.conv1d.bias": ((g.ssm_conv_channels,), "conv1d bias"),
                p + "mixer.A_log": ((g.ssm_heads,), "A = -exp(A_log)"),
                p + "mixer.dt_bias": ((g.ssm_heads,), "dt bias"),
                p + "mixer.D": ((g.ssm_heads,), "skip D"),
                p + "mixer.norm.weight": ((g.ssm_inner,), "gated RMSNorm weight"),
            })
        elif kind == "attention":
            out.update({
                p + "mixer.q_proj.weight": ((A[0], g.hidden), "q [heads*head_dim, hidden]"),
                p + "mixer.k_proj.weight": ((A[1], g.hidden), "k [kv_heads*head_dim, hidden]"),
                p + "mixer.v_proj.weight": ((A[1], g.hidden), "v [kv_heads*head_dim, hidden]"),
                p + "mixer.o_proj.weight": ((g.hidden, A[0]), "o [hidden, heads*head_dim]"),
            })
        else:
            out.update({
                p + "mixer.gate.weight": ((g.expert_count, g.hidden), "router weight (F32 compute)"),
                p + "mixer.gate.e_score_correction_bias": ((g.expert_count,), "routing bias (selection only; F32)"),
                p + "mixer.shared_experts.up_proj.weight": ((g.shared_ff, g.hidden), "shared expert up"),
                p + "mixer.shared_experts.down_proj.weight": ((g.hidden, g.shared_ff), "shared expert down"),
            })
            for e in range(g.expert_count):
                out[p + f"mixer.experts.{e}.up_proj.weight"] = ((g.expert_ff, g.hidden), "routed expert up (no gate_proj)")
                out[p + f"mixer.experts.{e}.down_proj.weight"] = ((g.hidden, g.expert_ff), "routed expert down")
    return out


def check_contract(store: WeightStore, g: Geometry) -> dict:
    """Compare a checkpoint's tensors with the contract (names + shapes). Returns a report; raises on mismatch."""
    want = expected_hf_tensors(g)
    have = store.t
    missing = sorted(set(want) - set(have))
    unexpected = sorted(set(have) - set(want))
    bad_shape = []
    for name in sorted(set(want) & set(have)):
        if tuple(have[name].shape) != want[name][0]:
            bad_shape.append({"tensor": name, "found": list(have[name].shape), "expected": list(want[name][0])})
    if missing or unexpected or bad_shape:
        parts = []
        if missing:
            parts.append(f"missing {len(missing)}: {', '.join(missing[:8])}")
        if unexpected:
            parts.append(f"unexpected {len(unexpected)}: {', '.join(unexpected[:8])}")
        if bad_shape:
            parts.append("shape mismatch: " + "; ".join(f"{b['tensor']} {b['found']} != {b['expected']}" for b in bad_shape[:8]))
        raise ReferenceError("checkpoint does not match the nemotron_h contract: " + " | ".join(parts))
    dtypes: dict[str, int] = {}
    for info in have.values():
        dtypes[info.dtype] = dtypes.get(info.dtype, 0) + 1
    params = 0
    for info in have.values():
        n = 1
        for d in info.shape:
            n *= d
        params += n
    return {
        "tensors": len(have),
        "expected_tensors": len(want),
        "dtypes": dict(sorted(dtypes.items())),
        "params": params,
        "shards": [s.name for s in store.shards],
        "shard_bytes": {s.name: s.stat().st_size for s in store.shards},
        "data_bytes": sum(i.nbytes for i in have.values()),
    }


# ---------------------------------------------------------------------------------------------------------------
# Forward formulas
# ---------------------------------------------------------------------------------------------------------------
def route_topk(x: np.ndarray, gate_weight: np.ndarray, bias: np.ndarray, *, top_k: int, n_group: int, topk_group: int,
               norm_topk_prob: bool, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """NemotronHTopkRouter: sigmoid scores, select top-k of (scores + bias) (with the group mask), weights from the
    unbiased scores, normalise and scale. Returns (indices [T, k], weights [T, k]) in descending choice order."""
    x = np.asarray(x, dtype=np.float32)
    T = x.shape[0]
    logits = x @ np.asarray(gate_weight, dtype=np.float32).T                 # F32 router matmul
    scores = sigmoid(logits)
    choice = scores + np.asarray(bias, dtype=np.float32)[None, :]            # bias shifts selection only
    E = scores.shape[1]
    if n_group == 1 and topk_group == 1:
        idx = stable_topk_desc(choice, top_k)                                # group mask is all-true
    else:
        gs = choice.reshape(T, n_group, E // n_group)
        group_scores = np.sort(gs, axis=-1)[..., -2:].sum(axis=-1)           # sum of the group's top 2
        gidx = stable_topk_desc(group_scores, topk_group)                    # [T, topk_group]
        mask = np.zeros((T, n_group), dtype=bool)
        mask[np.arange(T)[:, None], gidx] = True
        score_mask = np.repeat(mask, E // n_group, axis=1)
        masked = np.where(score_mask, choice, np.float32(0.0))               # HF masks with 0.0, not -inf
        idx = stable_topk_desc(masked, top_k)
    w = np.take_along_axis(scores, idx, axis=1).astype(np.float32)
    if norm_topk_prob:
        w = w / (w.sum(axis=-1, keepdims=True) + np.float32(1e-20))
    w = w * np.float32(scale)
    return idx.astype(np.int64), w.astype(np.float32)


def mamba2_mixer(x: np.ndarray, W: dict, state: dict | None, *, heads: int, head_dim: int, groups: int, dstate: int,
                 conv_kernel: int, eps: float, dt_min: float, dt_max: float, group_map: str = "interleave",
                 return_norm: bool = False):
    """NemotronHMamba2Mixer on one sequence x [T, hidden]; returns (out [T, hidden], new_state[, norm_out]).

    `state` is None (fresh sequence) or {"conv": [conv_channels, K] of the K most recent raw pre-conv xBC rows
    oldest-first (including the last processed token), "ssm": [heads, head_dim, dstate]}; it is not mutated. The window
    of the next token is `conv_state[1:] + [current xBC]`, so a fresh state is K zero rows and the same code path
    handles seq_len 1 (decode) and seq_len T (prompt)."""
    x = np.asarray(x, dtype=np.float32)
    T = x.shape[0]
    inner = heads * head_dim
    conv_channels = inner + 2 * groups * dstate
    group_size = inner // groups
    if group_map not in ("interleave", "repeat"):
        raise ReferenceError(f"mamba group map {group_map!r}: expected interleave or repeat")

    proj = x @ np.asarray(W["in_proj"], dtype=np.float32).T
    if W.get("in_proj_bias") is not None:
        proj = proj + W["in_proj_bias"]
    if proj.shape != (T, inner + conv_channels + heads):
        raise ReferenceError(f"mamba in_proj produced {proj.shape}, expected {(T, inner + conv_channels + heads)}")
    z = proj[:, :inner]
    xbc = proj[:, inner:inner + conv_channels]
    dt_raw = proj[:, inner + conv_channels:inner + conv_channels + heads]

    # 1. causal depthwise conv1d (kernel K, left padding K-1) + bias + SiLU, over the raw xBC channels
    conv_state = np.zeros((conv_channels, conv_kernel), dtype=np.float32) if state is None else state["conv"]
    conv_w = np.asarray(W["conv_weight"], dtype=np.float32)                  # [channels, kernel] (rows [channel][tap])
    if conv_w.shape != (conv_channels, conv_kernel):
        raise ReferenceError(f"conv weight {conv_w.shape}, expected {(conv_channels, conv_kernel)}")
    # The state holds the K most recent raw xBC rows after the last token, oldest first: [x[t-K+1] .. x[t]].
    # Token t's window is [x[t-K+1] .. x[t-1], x[t]] = state[1:] + current, so the oldest state row is dropped.
    xp = np.concatenate([conv_state[:, 1:].T, xbc], axis=0)                  # [K - 1 + T, C]; taps oldest -> newest
    yc = np.zeros((T, conv_channels), dtype=np.float32)
    for k in range(conv_kernel):                                             # tap 0 hits the oldest input
        yc += xp[k:k + T] * conv_w[:, k][None, :]
    if W.get("conv_bias") is not None:
        yc = yc + W["conv_bias"][None, :]
    yc = silu(yc)
    new_conv = np.ascontiguousarray(xp[-conv_kernel:].T, dtype=np.float32)   # [C, K] most recent raw xBC rows, oldest first

    # 2. selective scan (F32), A = -exp(A_log), dt = softplus(dt_raw + dt_bias) clamped to time_step_limit
    xh = yc[:, :inner].reshape(T, heads, head_dim)
    Bg = yc[:, inner:inner + groups * dstate].reshape(T, groups, dstate)
    Cg = yc[:, inner + groups * dstate:inner + 2 * groups * dstate].reshape(T, groups, dstate)
    dt = softplus(dt_raw + np.asarray(W["dt_bias"], dtype=np.float32)[None, :])
    if not (dt_min == 0.0 and math.isinf(dt_max)):
        dt = np.clip(dt, np.float32(dt_min), np.float32(dt_max))
    A = -np.exp(np.asarray(W["A_log"], dtype=np.float32))                    # [heads]
    D = np.asarray(W["D"], dtype=np.float32)                                 # [heads]
    if group_map == "interleave":
        g_of_h = np.arange(heads, dtype=np.int64) // (heads // groups)       # normative: contiguous heads share a group
    else:
        g_of_h = np.arange(heads, dtype=np.int64) % groups                   # HF slow prompt-branch bug (diagnostic)
    s = np.zeros((heads, head_dim, dstate), dtype=np.float32) if state is None else np.array(state["ssm"], dtype=np.float32, copy=True)
    out = np.empty((T, heads, head_dim), dtype=np.float32)
    for t in range(T):
        dt_t = dt[t]                                                         # [heads]
        decay = np.exp(dt_t * A)                                             # [heads]
        b_t = Bg[t][g_of_h]                                                  # [heads, dstate]
        c_t = Cg[t][g_of_h]                                                  # [heads, dstate]
        s = s * decay[:, None, None] + (dt_t[:, None] * xh[t])[:, :, None] * b_t[:, None, :]
        out[t] = (s * c_t[:, None, :]).sum(axis=-1) + xh[t] * D[:, None]
    new_state = {"conv": new_conv, "ssm": s}

    # 3. gated group RMSNorm: gate before norm, v = y * silu(z)
    v = out.reshape(T, inner) * silu(z)
    vg = v.reshape(T, groups, group_size)
    rstd = np.float32(1.0) / np.sqrt(np.mean(np.square(vg), axis=-1, keepdims=True) + np.float32(eps))
    normed = (vg * rstd).reshape(T, inner) * np.asarray(W["ssm_norm"], dtype=np.float32)
    out = normed @ np.asarray(W["out_proj"], dtype=np.float32).T
    if W.get("out_proj_bias") is not None:
        out = out + W["out_proj_bias"]
    if return_norm:
        return out, new_state, normed
    return out, new_state


def attention_mixer(x: np.ndarray, W: dict, state: dict | None, *, heads: int, kv_heads: int, head_dim: int):
    """NemotronHAttention: plain causal GQA, NoPE, scale 1/sqrt(head_dim), no biases; q/k/v/o projections.
    `state` is None or {"k": [T_prev, kv_heads, head_dim], "v": [...]}; returns (out [T, hidden], new_state)."""
    x = np.asarray(x, dtype=np.float32)
    T = x.shape[0]
    n_rep = heads // kv_heads
    q = (x @ np.asarray(W["q_proj"], dtype=np.float32).T).reshape(T, heads, head_dim)
    k = (x @ np.asarray(W["k_proj"], dtype=np.float32).T).reshape(T, kv_heads, head_dim)
    v = (x @ np.asarray(W["v_proj"], dtype=np.float32).T).reshape(T, kv_heads, head_dim)
    if state is None:
        k_all, v_all, t_prev = k, v, 0
    else:
        k_all = np.concatenate([state["k"], k], axis=0)
        v_all = np.concatenate([state["v"], v], axis=0)
        t_prev = state["k"].shape[0]
    k_rep = np.repeat(k_all, n_rep, axis=1)                                  # q head h -> kv head h // n_rep
    v_rep = np.repeat(v_all, n_rep, axis=1)
    # scores [heads, T, T_all]; query at absolute position t_prev + i attends keys j <= t_prev + i
    scores = np.matmul(q.transpose(1, 0, 2), k_rep.transpose(1, 2, 0)) * np.float32(1.0 / math.sqrt(head_dim))
    key_pos = np.arange(t_prev + T, dtype=np.int64)[None, :]
    q_pos = (t_prev + np.arange(T, dtype=np.int64))[:, None]
    scores = np.where((key_pos <= q_pos)[None, :, :], scores, np.float32(-np.inf))
    m = scores.max(axis=-1, keepdims=True)
    p = np.exp(scores - m)
    p = p / p.sum(axis=-1, keepdims=True)
    out = np.matmul(p, v_rep.transpose(1, 0, 2)).transpose(1, 0, 2).reshape(T, heads * head_dim)
    out = out @ np.asarray(W["o_proj"], dtype=np.float32).T
    return out, {"k": k_all, "v": v_all}


def moe_mixer(x: np.ndarray, W: dict, expert_get, g: Geometry, *, want_route: bool = False):
    """NemotronHMOE: routed ReLU^2 experts (top-k of scores + bias, unbiased normalised x2.5 weights) + ungated shared
    ReLU^2 expert. `expert_get(e, role)` returns the F32 matrix [out, in] for role "up"/"down"; matrices are fetched
    once per unique expert selected by any token of this call."""
    x = np.asarray(x, dtype=np.float32)
    T = x.shape[0]
    idx, w = route_topk(x, W["gate_weight"], W["bias"], top_k=g.expert_used, n_group=g.expert_groups,
                        topk_group=g.expert_groups_used, norm_topk_prob=g.expert_norm, scale=g.expert_scale)
    out = np.zeros((T, g.hidden), dtype=np.float32)
    buckets: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    for slot in range(g.expert_used):
        for e in np.unique(idx[:, slot]):
            toks = np.nonzero(idx[:, slot] == e)[0]
            buckets.setdefault(int(e), []).append((toks, w[toks, slot]))
    for e in sorted(buckets):                                               # ascending expert order, as HF's index_add_
        toks = np.concatenate([p[0] for p in buckets[e]])
        ws = np.concatenate([p[1] for p in buckets[e]])
        up = expert_get(e, "up")
        down = expert_get(e, "down")
        h = relu2(x[toks] @ up.T)
        out[toks] += (h @ down.T) * ws[:, None]
    out = out + relu2(x @ W["shared_up"].T) @ W["shared_down"].T            # shared: ungated, added to the routed sum
    if want_route:
        return out, (idx, w)
    return out, None


# ---------------------------------------------------------------------------------------------------------------
# Model + session (prefill layer by layer, greedy decode one token at a time)
# ---------------------------------------------------------------------------------------------------------------
class NemotronH:
    """The NumPy forward of one HF-layout Nemotron-H checkpoint directory."""

    def __init__(self, model_dir, *, cache_bytes: int | None = None, expert_quant: str = "bf16",
                 mamba_group_map: str = "interleave", mode: str = "auto"):
        self.dir = pathlib.Path(model_dir)
        cfg_path = self.dir / "config.json"
        if not cfg_path.is_file():
            raise ReferenceError(f"{cfg_path} not found")
        self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.g = Geometry.from_config(self.config)
        self.store = WeightStore(self.dir)
        self.expert_quant = expert_quant
        if expert_quant not in ("bf16", "nvfp4"):
            raise ReferenceError(f"expert quant {expert_quant!r}: expected bf16 or nvfp4")
        if mamba_group_map not in ("interleave", "repeat"):
            raise ReferenceError(f"mamba group map {mamba_group_map!r}: expected interleave or repeat")
        self.mamba_group_map = mamba_group_map
        if mode not in ("auto", "full", "stream"):
            raise ReferenceError(f"mode {mode!r}: expected auto, full or stream")
        total = self.store.total_f32_bytes()
        self.total_f32_bytes = total
        if cache_bytes is None:
            if mode == "full":
                cache_bytes = total
            elif mode == "stream":
                cache_bytes = 0
            else:
                cache_bytes = total if total <= AUTO_CACHE_BYTES else 0
        self.store.cache_limit = int(cache_bytes)
        self.mode = mode
        self._experts: dict[tuple[int, int, str], np.ndarray] = {}
        self._nvfp4_helpers = None

    # ---- weight access
    def layer_weights(self, l: int) -> dict:
        g, s = self.g, self.store
        p = f"backbone.layers.{l}."
        w: dict = {"pre_norm": s.get(p + "norm.weight")}
        kind = g.kinds[l]
        if kind == "mamba":
            w["in_proj"] = s.get(p + "mixer.in_proj.weight")
            w["out_proj"] = s.get(p + "mixer.out_proj.weight")
            w["conv_weight"] = s.get(p + "mixer.conv1d.weight").reshape(g.ssm_conv_channels, g.conv_kernel)
            w["conv_bias"] = s.get(p + "mixer.conv1d.bias") if s.has(p + "mixer.conv1d.bias") else None
            w["A_log"] = s.get(p + "mixer.A_log")
            w["dt_bias"] = s.get(p + "mixer.dt_bias")
            w["D"] = s.get(p + "mixer.D")
            w["ssm_norm"] = s.get(p + "mixer.norm.weight")
            w["in_proj_bias"] = s.get(p + "mixer.in_proj.bias") if s.has(p + "mixer.in_proj.bias") else None
            w["out_proj_bias"] = s.get(p + "mixer.out_proj.bias") if s.has(p + "mixer.out_proj.bias") else None
            self._check({"in_proj": (g.ssm_in_proj, g.hidden), "out_proj": (g.hidden, g.ssm_inner),
                         "A_log": (g.ssm_heads,), "dt_bias": (g.ssm_heads,), "D": (g.ssm_heads,),
                         "ssm_norm": (g.ssm_inner,), "conv_weight": (g.ssm_conv_channels, g.conv_kernel)}, w, p)
        elif kind == "attention":
            w["q_proj"] = s.get(p + "mixer.q_proj.weight")
            w["k_proj"] = s.get(p + "mixer.k_proj.weight")
            w["v_proj"] = s.get(p + "mixer.v_proj.weight")
            w["o_proj"] = s.get(p + "mixer.o_proj.weight")
            self._check({"q_proj": (g.heads * g.head_dim, g.hidden), "k_proj": (g.kv_heads * g.head_dim, g.hidden),
                         "v_proj": (g.kv_heads * g.head_dim, g.hidden), "o_proj": (g.hidden, g.heads * g.head_dim)}, w, p)
        else:
            w["gate_weight"] = s.get(p + "mixer.gate.weight")
            w["bias"] = s.get(p + "mixer.gate.e_score_correction_bias")
            w["shared_up"] = s.get(p + "mixer.shared_experts.up_proj.weight")
            w["shared_down"] = s.get(p + "mixer.shared_experts.down_proj.weight")
            self._check({"gate_weight": (g.expert_count, g.hidden), "bias": (g.expert_count,),
                         "shared_up": (g.shared_ff, g.hidden), "shared_down": (g.hidden, g.shared_ff)}, w, p)
        w["pre_norm"] = w["pre_norm"].reshape(g.hidden)
        return w

    @staticmethod
    def _check(want: dict, w: dict, where: str) -> None:
        for key, shape in want.items():
            got = tuple(int(d) for d in np.shape(w[key]))
            if got != shape:
                raise ReferenceError(f"{where}{key}: shape {got}, expected {shape} for this config")

    def expert_matrix(self, l: int, e: int, role: str) -> np.ndarray:
        name = f"backbone.layers.{l}.mixer.experts.{e}.{role}_proj.weight"
        if self.expert_quant == "nvfp4":
            key = (l, e, role)
            hit = self._experts.get(key)
            if hit is None:
                hit = nvfp4_roundtrip(self.store.get(name))
                self._experts[key] = hit
            return hit
        return self.store.get(name)

    def embed(self, ids) -> np.ndarray:
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if self.store.has("backbone.embeddings.weight"):
            return self.store.get_rows("backbone.embeddings.weight", ids)
        if self.config.get("tie_word_embeddings", False) and self.store.has("lm_head.weight"):
            return self.store.get_rows("lm_head.weight", ids)
        raise ReferenceError("checkpoint has no backbone.embeddings.weight")

    def logits(self, hidden: np.ndarray) -> np.ndarray:
        """lm_head in F32; chunked over vocabulary so the real model's 131072 x 2688 head never materialises at once."""
        hidden = np.asarray(hidden, dtype=np.float32)
        if hidden.ndim == 1:
            hidden = hidden[None, :]
        name = "lm_head.weight" if self.store.has("lm_head.weight") else "backbone.embeddings.weight"
        info = self.store.t[name]
        if len(info.shape) != 2 or info.shape[1] != hidden.shape[1]:
            raise ReferenceError(f"{name}: shape {info.shape} does not match hidden width {hidden.shape[1]}")
        vocab = info.shape[0]
        out = np.empty((hidden.shape[0], vocab), dtype=np.float32)
        cached = self.store.cache.get(name)
        if cached is not None:
            return hidden @ cached.T
        for start in range(0, vocab, LM_HEAD_CHUNK_ROWS):
            stop = min(start + LM_HEAD_CHUNK_ROWS, vocab)
            out[:, start:stop] = hidden @ self.store.get_slice(name, start, stop).T
        return out

    def forward(self, ids, *, trace: bool = False):
        """Logits [T, vocab] for token ids; optional routing trace {layer: {experts, weights}}."""
        sess = Session(self, trace=trace)
        logits = sess.prefill(ids)
        return (logits, sess.routes_out()) if trace else logits

    def generate(self, prompt_ids, max_new_tokens: int = 0, *, trace: bool = False, stop_on_eos: bool = False,
                 eos_ids=()):
        """Greedy decode from prompt_ids. Returns generated_ids, full_ids and logits for **every** full_ids position:
        logits[P-1+i] predicts generated_ids[i] (the last generated token gets one extra step so its logits exist too).
        EOS stopping is off by default so the oracle always contains exactly max_new_tokens tokens."""
        prompt_ids = [int(t) for t in prompt_ids]
        sess = Session(self, trace=trace)
        logits = sess.prefill(prompt_ids)
        parts = [logits]
        gen: list[int] = []
        z = logits[-1]
        for _ in range(int(max_new_tokens)):
            tok = int(np.argmax(z))
            gen.append(tok)
            z = sess.step(tok)
            parts.append(z[None, :])
            if stop_on_eos and tok in eos_ids:
                break
        all_logits = np.concatenate(parts, axis=0)
        full_ids = prompt_ids + gen
        if all_logits.shape[0] != len(full_ids):
            raise ReferenceError(f"internal: {all_logits.shape[0]} logit rows for {len(full_ids)} tokens")
        result = {"generated_ids": gen, "full_ids": full_ids, "logits": all_logits}
        if trace:
            result["routes"] = sess.routes_out()
        return result


class Session:
    """Per-layer recurrent state of one sequence: Mamba2 (conv window + F32 SSM state) and attention K/V caches."""

    def __init__(self, model: NemotronH, *, trace: bool = False):
        self.model = model
        self.g = model.g
        self.mamba_state: list[dict | None] = [None] * self.g.layers
        self.attn_state: list[dict | None] = [None] * self.g.layers
        self.trace = trace
        self._routes: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def _run(self, x: np.ndarray) -> np.ndarray:
        m, g = self.model, self.g
        for l in range(g.layers):
            W = m.layer_weights(l)
            h = rms_norm(x, W["pre_norm"], g.norm_eps)
            kind = g.kinds[l]
            if kind == "mamba":
                y, self.mamba_state[l] = mamba2_mixer(
                    h, W, self.mamba_state[l], heads=g.ssm_heads, head_dim=g.ssm_head_dim, groups=g.ssm_groups,
                    dstate=g.ssm_state, conv_kernel=g.conv_kernel, eps=g.norm_eps, dt_min=g.dt_min, dt_max=g.dt_max,
                    group_map=m.mamba_group_map)
            elif kind == "attention":
                y, self.attn_state[l] = attention_mixer(h, W, self.attn_state[l], heads=g.heads, kv_heads=g.kv_heads,
                                                        head_dim=g.head_dim)
            else:
                y, route = moe_mixer(h, W, lambda e, role, _l=l: m.expert_matrix(_l, e, role), g, want_route=self.trace)
                if self.trace and route is not None:
                    self._routes.setdefault(l, []).append(route)
            x = x + y
        return x

    def _final(self, x: np.ndarray) -> np.ndarray:
        h = rms_norm(x, self.model.store.get("backbone.norm_f.weight"), self.g.norm_eps)
        return self.model.logits(h)

    def prefill(self, ids) -> np.ndarray:
        """Run the whole prompt layer by layer; leaves the per-layer state after the last token."""
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            raise ReferenceError("empty token sequence")
        if ids.min() < 0 or ids.max() >= self.g.vocab:
            raise ReferenceError(f"token ids must be in [0, {self.g.vocab}); got {ids.tolist()[:8]}")
        x = self.model.embed(ids)
        x = self._run(x)
        return self._final(x)

    def step(self, token_id: int) -> np.ndarray:
        """One token through every layer and the head; updates the per-layer state. Returns logits [vocab]."""
        token_id = int(token_id)
        if not 0 <= token_id < self.g.vocab:
            raise ReferenceError(f"token id {token_id} outside [0, {self.g.vocab})")
        x = self.model.embed(np.asarray([token_id], dtype=np.int64))
        x = self._run(x)
        return self._final(x)[0]

    def routes_out(self) -> dict:
        """Routing trace per MoE layer in token order: experts [T, top_k] and weights [T, top_k] (prefill + steps)."""
        out = {}
        for l in sorted(self._routes):
            idx = np.concatenate([r[0] for r in self._routes[l]], axis=0)
            w = np.concatenate([r[1] for r in self._routes[l]], axis=0)
            out[l] = {"experts": idx.tolist(), "weights": w.tolist()}
        return out


# ---------------------------------------------------------------------------------------------------------------
# Converter-exact NVFP4 round trip (only for the tiny fixture; the real model's 29.4 B expert params are not rounded here)
# ---------------------------------------------------------------------------------------------------------------
def nvfp4_roundtrip(x: np.ndarray) -> np.ndarray:
    """Round a routed expert matrix to NVFP4 exactly as tools/convert/checkpoint_nemotron_h.py does, then dequantize.

    The converter computes `gs = fp4q_global(amax)`, `codes, scales = fp4q_rows(x, gs)` (checkpoint_qwen35 /
    fp8_fp4_codecs), packs the 36-byte Stralith blocks with `checkpoint_experts.nvfp4_rows`, and the engine reads
    them back as E2M1 * UE4M3 * gs. This helper performs the same quantization and block decode so a tiny pack's
    routed-expert contribution can be compared value for value. It needs `tools/convert` and is intended for tiny
    fixtures only (the real 29.4 B expert tier is not quantized here)."""
    x = np.asarray(x, dtype=np.float32)
    rows, cols = x.shape
    if cols % 64 or rows % 64:
        raise ReferenceError(f"nvfp4 round trip needs rows and cols multiples of 64, got {x.shape}")
    convert_dir = str(REPO_ROOT / "tools" / "convert")
    if convert_dir not in sys.path:
        sys.path.insert(0, convert_dir)
    import checkpoint_experts as X
    import checkpoint_qwen35 as Q
    import model_sections as S

    gs = Q.fp4q_global(float(np.abs(x).max()))
    codes, scales = Q.fp4q_rows(x, gs)
    raw = X.nvfp4_rows(codes, scales).tobytes()                              # [rows, cols/64, 36]
    e2m1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    ue4m3 = S.fp8_e4m3_table()[:127].astype(np.float32)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 64, 36)
    sc = ue4m3[b[..., :4].astype(np.int64)]                                  # [rows, nb, 4] per 16 values
    q = b[..., 4:].reshape(rows, cols // 64, 4, 8)
    vals = np.empty((rows, cols // 64, 4, 16), np.float32)
    vals[..., :8] = e2m1[q & np.uint8(0x0F)]                                 # byte j: low nibble value j, high value j+8
    vals[..., 8:] = e2m1[q >> np.uint8(4)]
    return (vals * sc[..., None] * np.float32(gs)).reshape(rows, cols)


# ---------------------------------------------------------------------------------------------------------------
# Tiny fixture: config, tokenizer, weights, safetensors, oracle
# ---------------------------------------------------------------------------------------------------------------
TINY_HIDDEN = 128
TINY_VOCAB = 64
TINY_PATTERN = "MEME*"
TINY_SSM_HEADS = 4
TINY_SSM_HEAD_DIM = 16
TINY_SSM_GROUPS = 2
TINY_SSM_STATE = 8
TINY_CONV_KERNEL = 4
TINY_ATTN_HEADS = 2
TINY_KV_HEADS = 1
TINY_ATTN_HEAD_DIM = 128
TINY_EXPERTS = 4
TINY_EXPERT_USED = 2
TINY_EXPERT_FF = 64
TINY_SHARED_FF = 64
TINY_BOS, TINY_PAD, TINY_EOS = 62, 61, 63


def tiny_config() -> dict:
    """The agreed tiny `MEME*` geometry. hidden=128 keeps n_embd%256 exercised; attention head_dim=128 exercises the
    shared GQA kernel at real-model width; Mamba2 heads 4 / groups 2 (heads_per_group 2) exercises the group map;
    every routed matrix is a whole NVFP4 row block (hidden 128, ff 64) so tools/convert accepts the fixture."""
    return {
        "architectures": ["NemotronHForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": TINY_BOS,
        "chunk_size": 4,
        "conv_kernel": TINY_CONV_KERNEL,
        "dtype": "float32",
        "eos_token_id": TINY_EOS,
        "expand": 2,
        "head_dim": TINY_ATTN_HEAD_DIM,
        "hidden_dropout": 0.0,
        "hidden_size": TINY_HIDDEN,
        "hybrid_override_pattern": TINY_PATTERN,
        "initializer_range": 0.02,
        "intermediate_size": TINY_EXPERT_FF,
        "layer_norm_epsilon": 1e-5,
        "mamba_head_dim": TINY_SSM_HEAD_DIM,
        "mamba_hidden_act": "silu",
        "mamba_num_heads": TINY_SSM_HEADS,
        "mamba_proj_bias": False,
        "max_position_embeddings": 256,
        "mlp_bias": False,
        "mlp_hidden_act": "relu2",
        "model_type": "nemotron_h",
        "moe_intermediate_size": TINY_EXPERT_FF,
        "moe_shared_expert_intermediate_size": TINY_SHARED_FF,
        "n_group": 1,
        "n_groups": TINY_SSM_GROUPS,
        "n_routed_experts": TINY_EXPERTS,
        "n_shared_experts": 1,
        "norm_eps": 1e-5,
        "norm_topk_prob": True,
        "num_attention_heads": TINY_ATTN_HEADS,
        "num_experts_per_tok": TINY_EXPERT_USED,
        "num_hidden_layers": len(TINY_PATTERN),
        "num_key_value_heads": TINY_KV_HEADS,
        "num_logits_to_keep": 1,
        "pad_token_id": TINY_PAD,
        "partial_rotary_factor": 1.0,
        "rescale_prenorm_residual": True,
        "residual_in_fp32": False,
        "rope_theta": 10000,
        "routed_scaling_factor": 2.5,
        "sliding_window": None,
        "ssm_state_size": TINY_SSM_STATE,
        "tie_word_embeddings": False,
        "time_step_floor": 0.0001,
        "time_step_max": 0.1,
        "time_step_min": 0.001,
        "topk_group": 1,
        "torch_dtype": "bfloat16",
        "use_bias": False,
        "use_cache": True,
        "use_conv_bias": True,
        "use_mamba_kernels": False,
        "vocab_size": TINY_VOCAB,
    }


def tiny_generation_config() -> dict:
    return {"bos_token_id": TINY_BOS, "eos_token_id": TINY_EOS, "temperature": 0.7, "top_p": 0.8, "top_k": 40}


def _nemotron_h_split() -> str:
    """The HF tokenizer.json Split regex the converter's tokenizer_kv requires for pre-tokenizer "nemotron_h"."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import tokenizer as tk
    return tk.NEMOTRON_H_SPLIT


def tiny_tokenizer_json() -> dict:
    vocab = {TINY_TOKENS[i]: i for i in range(16)}
    added = [{"id": i, "content": TINY_TOKENS[i], "special": True, "lstrip": False, "rstrip": False,
              "single_word": False, "normalized": False} for i in range(16, TINY_VOCAB)]
    return {
        "version": "1.0",
        "added_tokens": added,
        # no merges: `ignore_merges` is true, so every single character a..p maps to its own token, and the toy
        # 16-letter vocabulary is not byte-complete (a merge "ab" would be a token outside the 64-entry vocabulary and
        # both the Python and C++ tokenizers correctly reject that; see tests/models/nemotron_h/reference/README.md).
        "model": {"type": "BPE", "vocab": vocab, "merges": [], "ignore_merges": True,
                  "byte_fallback": False},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": _nemotron_h_split()}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
        ]},
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False},
    }


def tiny_tokenizer_config() -> dict:
    return {"bos_token": TINY_TOKENS[TINY_BOS], "eos_token": TINY_TOKENS[TINY_EOS], "pad_token": TINY_TOKENS[TINY_PAD],
            "add_bos_token": False, "add_eos_token": False, "model_max_length": 256,
            "tokenizer_class": "PreTrainedTokenizerFast"}


TINY_CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


def tiny_readme() -> str:
    return (
        "---\n"
        "license: other\n"
        "license_name: openmdw-1.1\n"
        "license_link: https://openmdw.ai/license/1-1/\n"
        "base_model: nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16\n"
        "---\n"
        "# tiny nemotron-h (synthetic reference fixture)\n\n"
        "Generated by `tools/nemotron_reference.py generate-tiny` (seed 20261223) as the NumPy reference oracle for the\n"
        "Nemotron-H engine: 5 layers `MEME*`, hidden 128, Mamba2 4 heads x 16 / groups 2 / state 8 / conv 4,\n"
        "attention 2 heads x 128 / 1 KV head (NoPE causal GQA), ReLU^2 MoE 4 routed experts top-2 + one shared expert\n"
        "of width 64, vocab 64. BF16 matrices, F32 router correction bias. Tokens: 0..15 = 'a'..'p';\n"
        "16..63 = `<|sp16|>`..`<|sp63|>` (`<|sp61|>` pad, `<|sp62|>` bos, `<|sp63|>` eos).\n\n"
        "Not a real model and not trained; do not redistribute as a model.\n"
    )


def _write_safetensors(path: pathlib.Path, tensors: list[tuple[str, str, np.ndarray]]) -> None:
    """Write one safetensors shard from (name, "BF16"|"F32", ndarray) entries (BF16 arrays are uint16 bit patterns)."""
    header: dict = {"__metadata__": {"format": "pt"}}
    body = bytearray()
    for name, dtype, arr in tensors:
        arr = np.ascontiguousarray(arr)
        if dtype == "BF16":
            if arr.dtype != np.uint16:
                raise ReferenceError(f"{name}: BF16 tensor must be uint16 bits, got {arr.dtype}")
        elif dtype == "F32":
            if arr.dtype != np.float32:
                raise ReferenceError(f"{name}: F32 tensor must be float32, got {arr.dtype}")
        else:
            raise ReferenceError(f"{name}: unsupported fixture dtype {dtype}")
        raw = arr.tobytes()
        off = len(body)
        body.extend(raw)
        header[name] = {"dtype": dtype, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(body))


def _tiny_weights(seed: int) -> list[tuple[str, str, np.ndarray]]:
    """Deterministic tiny weights in BF16 bits (all matrices/vectors) and F32 (routing bias only).

    Draw order is fixed (globals, then layer by layer); every matrix is BF16-rounded before it is saved, so the
    fixture is exactly what tools/convert reads and what the NumPy reference widens back to F32. Scales are chosen
    so activations stay O(1) (logits std ~2, range ~+-6), the SSM decay is slow (dt_bias = inverse softplus of
    [0.01, 0.02, 0.04, 0.08]; A = -exp(A_log) = -[1, 2, 3, 4]), attention scores are O(1), and ReLU^2 outputs are
    O(1). The routed expert matrices are drawn on the converter's NVFP4 grid (`nvfp4_roundtrip` first), so the
    converter's NVFP4 step is near-lossless and the bf16/nvfp4 oracles differ by only ~0.03 in logits and no greedy
    token; the routing bias flips some selections away from the plain sigmoid scores on the known prompt."""
    rng = np.random.default_rng(seed)
    out: list[tuple[str, str, np.ndarray]] = []

    def bf(name: str, shape, scale: float, mean: float = 0.0):
        x = (rng.standard_normal(shape) * np.float32(scale) + np.float32(mean)).astype(np.float32)
        out.append((name, "BF16", f32_to_bf16(x)))

    def bf_values(name: str, values):
        out.append((name, "BF16", f32_to_bf16(np.asarray(values, dtype=np.float32))))

    def bf_routed(name: str, shape, scale: float):
        # Routed experts are drawn on the NVFP4 grid (tools/convert's own round trip) before the BF16 cast, so the
        # converter's NVFP4 quantisation is near-lossless for this fixture: the BF16 oracle and the NVFP4 oracle agree
        # on greedy tokens and differ only by BF16 storage rounding. Dense tensors (and the shared expert, which the
        # pack keeps BF16) stay plain BF16. The converter's quantiser is exercised on arbitrary BF16 experts by
        # tools/convert/test_nemotron_h.py.
        x = (rng.standard_normal(shape) * np.float32(scale)).astype(np.float32)
        out.append((name, "BF16", f32_to_bf16(nvfp4_roundtrip(x))))

    def f32(name: str, values):
        out.append((name, "F32", np.asarray(values, dtype=np.float32)))

    H = TINY_HIDDEN
    bf("backbone.embeddings.weight", (TINY_VOCAB, H), 0.5)
    bf("backbone.norm_f.weight", (H,), 0.10, mean=1.0)
    bf("lm_head.weight", (TINY_VOCAB, H), 0.18)
    dt_target = np.array([0.01, 0.02, 0.04, 0.08], dtype=np.float32)
    dt_bias = (dt_target + np.log(-np.expm1(-dt_target))).astype(np.float32)   # inverse softplus
    a_log = np.log(np.arange(1, TINY_SSM_HEADS + 1, dtype=np.float32))
    d_skip = np.array([0.50, 0.80, 0.65, 0.90], dtype=np.float32)
    # selection-only routing bias: distinct, large enough to flip some top-2 selections away from the plain scores
    # (checked by tests/models/nemotron_h/reference/test_nemotron_reference.py on the known prompt)
    route_bias = np.array([0.24, -0.18, 0.10, -0.16], dtype=np.float32)
    for l, kind in enumerate(TINY_PATTERN):
        p = f"backbone.layers.{l}."
        bf(p + "norm.weight", (H,), 0.10, mean=1.0)
        if kind == "M":
            bf(p + "mixer.in_proj.weight", (164, H), 0.18)
            bf(p + "mixer.out_proj.weight", (H, 64), 0.12)
            bf(p + "mixer.conv1d.weight", (96, 1, 4), 0.35)
            bf(p + "mixer.conv1d.bias", (96,), 0.15)
            bf_values(p + "mixer.A_log", a_log)
            bf_values(p + "mixer.dt_bias", dt_bias)
            bf_values(p + "mixer.D", d_skip)
            bf(p + "mixer.norm.weight", (64,), 0.15, mean=1.0)
        elif kind == "*":
            bf(p + "mixer.q_proj.weight", (TINY_ATTN_HEADS * TINY_ATTN_HEAD_DIM, H), 0.10)
            bf(p + "mixer.k_proj.weight", (TINY_KV_HEADS * TINY_ATTN_HEAD_DIM, H), 0.10)
            bf(p + "mixer.v_proj.weight", (TINY_KV_HEADS * TINY_ATTN_HEAD_DIM, H), 0.10)
            bf(p + "mixer.o_proj.weight", (H, TINY_ATTN_HEADS * TINY_ATTN_HEAD_DIM), 0.10)
        else:
            bf(p + "mixer.gate.weight", (TINY_EXPERTS, H), 0.25)
            f32(p + "mixer.gate.e_score_correction_bias", route_bias)
            bf(p + "mixer.shared_experts.up_proj.weight", (TINY_SHARED_FF, H), 0.07)
            bf(p + "mixer.shared_experts.down_proj.weight", (H, TINY_SHARED_FF), 0.07)
            for e in range(TINY_EXPERTS):
                bf_routed(p + f"mixer.experts.{e}.up_proj.weight", (TINY_EXPERT_FF, H), 0.07)
                bf_routed(p + f"mixer.experts.{e}.down_proj.weight", (H, TINY_EXPERT_FF), 0.07)
    return out


def write_tiny_fixture(out_dir, *, seed: int = TINY_SEED, force: bool = False) -> dict:
    """Write the HF-layout tiny fixture (config, tokenizer, one safetensors shard + index, README). Returns a summary."""
    out = pathlib.Path(out_dir)
    existing = [n for n in ("config.json", "model-00001-of-00001.safetensors") if (out / n).exists()]
    if existing and not force:
        raise ReferenceError(f"{out} already holds a fixture ({', '.join(existing)}); pass --force to overwrite")
    out.mkdir(parents=True, exist_ok=True)
    cfg = tiny_config()
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8", newline="\n")
    (out / "generation_config.json").write_text(json.dumps(tiny_generation_config(), indent=2) + "\n", encoding="utf-8",
                                                 newline="\n")
    (out / "tokenizer.json").write_text(json.dumps(tiny_tokenizer_json(), ensure_ascii=False, indent=1) + "\n",
                                        encoding="utf-8", newline="\n")
    (out / "tokenizer_config.json").write_text(json.dumps(tiny_tokenizer_config(), ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8", newline="\n")
    (out / "chat_template.jinja").write_text(TINY_CHAT_TEMPLATE, encoding="utf-8", newline="\n")
    (out / "README.md").write_text(tiny_readme(), encoding="utf-8", newline="\n")

    tensors = _tiny_weights(seed)
    shard_name = "model-00001-of-00001.safetensors"
    _write_safetensors(out / shard_name, tensors)
    weight_map = {name: shard_name for name, _, _ in tensors}
    total = sum(int(np.asarray(arr).nbytes) for _, _, arr in tensors)
    (out / "model.safetensors.index.json").write_text(json.dumps(
        {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1) + "\n", encoding="utf-8", newline="\n")
    return {"dir": str(out), "seed": seed, "tensors": len(tensors), "shard": shard_name,
            "shard_bytes": (out / shard_name).stat().st_size, "data_bytes": total}


def _sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _topk_table(logits: np.ndarray, k: int) -> list[dict]:
    """Per-position top-k entries (descending, stable ties) + the greedy argmax id."""
    rows = []
    for t in range(logits.shape[0]):
        order = stable_topk_desc(logits[t][None, :], min(k, logits.shape[1]))[0]
        rows.append({"position": t, "argmax": int(order[0]),
                     "top_k": [{"id": int(i), "logit": float(logits[t, i])} for i in order]})
    return rows


def build_oracle(model_dir, *, prompt_ids=TINY_PROMPT, max_new_tokens: int = TINY_MAX_NEW_TOKENS,
                 expert_quant: str = "bf16", topk: int = 5, model_label: str | None = None,
                 seed: int = TINY_SEED) -> dict:
    """Run the reference on the fixture and pack everything an engine test needs into one JSON object."""
    model_dir = pathlib.Path(model_dir)
    model = NemotronH(model_dir, expert_quant=expert_quant)
    g = model.g
    t0 = time.time()
    result = model.generate(prompt_ids, max_new_tokens, trace=True)
    logits = result["logits"]
    full_ids = result["full_ids"]
    generated = result["generated_ids"]
    try:
        contract = check_contract(model.store, g)
        tensors, data_bytes = contract["tensors"], contract["data_bytes"]
    except ReferenceError:
        tensors, data_bytes = len(model.store.t), sum(i.nbytes for i in model.store.t.values())
    shard = model.store.shards[0]
    oracle = {
        "format": "nemotron_h_numpy_oracle_v1",
        "description": "Reference logits of tools/nemotron_reference.py (pure NumPy, F32 compute, BF16 weights widened). "
                       "logits[t] predicts token t+1; generated_ids[i] = argmax(logits[len(prompt_ids)-1+i]); "
                       "full_ids = prompt_ids + generated_ids; the last full_ids position has a look-ahead logit row too.",
        "model": model_label or model_dir.name,
        "seed": int(seed),
        "geometry": g.summary(),
        "eos_token_ids": [TINY_EOS],
        "compute_dtype": "float32",
        "mamba_group_map": "interleave (normative: head h -> group h // (heads // groups); NOT HF's slow prompt-branch bug)",
        "experts": "bf16 (BF16 matrices widened to F32)" if expert_quant == "bf16" else "nvfp4 (converter-exact rounding + dequant)",
        "tensors": tensors,
        "data_bytes": data_bytes,
        "config_sha256": _sha256_file(model_dir / "config.json"),
        "shard": shard.name,
        "shard_sha256": _sha256_file(shard),
        "prompt_ids": [int(t) for t in prompt_ids],
        "max_new_tokens": int(max_new_tokens),
        "generated_ids": [int(t) for t in generated],
        "full_ids": [int(t) for t in full_ids],
        "greedy_hits_eos": any(t == TINY_EOS for t in generated),
        "top_k": int(topk),
        "positions": _topk_table(logits, topk),
        "last_position": len(full_ids) - 1,
        "last_logits": [float(v) for v in logits[-1]],
        "logits": [[float(v) for v in row] for row in logits],
        "routing": {str(l): {"experts": r["experts"], "weights": r["weights"]}
                    for l, r in sorted(result["routes"].items())},
    }
    return oracle


def write_tiny_oracles(out_dir, *, prompt_ids=TINY_PROMPT, max_new_tokens: int = TINY_MAX_NEW_TOKENS,
                       topk: int = 5, seed: int = TINY_SEED) -> dict:
    """Write oracle.json (BF16 experts) and oracle_nvfp4.json (converter-exact NVFP4 experts) beside the fixture."""
    out = pathlib.Path(out_dir)
    info = {}
    for name, quant in (("oracle.json", "bf16"), ("oracle_nvfp4.json", "nvfp4")):
        t0 = time.time()
        oracle = build_oracle(out, prompt_ids=prompt_ids, max_new_tokens=max_new_tokens, expert_quant=quant, topk=topk,
                              model_label="tiny-nemotron-hf", seed=seed)
        path = out / name
        path.write_text(json.dumps(oracle, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
        info[name] = {"path": str(path), "generated_ids": oracle["generated_ids"], "greedy_hits_eos": oracle["greedy_hits_eos"],
                      "seconds": round(time.time() - t0, 3)}
    return info


# ---------------------------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------------------------
def parse_token_ids(text: str) -> list[int]:
    text = text.strip()
    if not text:
        return []
    if text.startswith("["):
        vals = json.loads(text)
    else:
        vals = [int(tok) for tok in re.split(r"[\s,]+", text) if tok]
    return [int(v) for v in vals]


def _load_tokens(args) -> list[int]:
    ids: list[int] = []
    if getattr(args, "tokens", None):
        ids += parse_token_ids(args.tokens)
    if getattr(args, "tokens_file", None):
        text = pathlib.Path(args.tokens_file).read_text(encoding="utf-8")
        ids += parse_token_ids(text)
    if not ids:
        raise ReferenceError("no token ids: pass --tokens 62,4,7,... (or --tokens-file)")
    return ids


def _cmd_info(args) -> int:
    model_dir = pathlib.Path(args.model)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    g = Geometry.from_config(cfg)
    store = WeightStore(model_dir)
    report = check_contract(store, g) if not args.allow_mismatch else None
    out = {"model": str(model_dir), "geometry": g.summary(), "checkpoint": report}
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=1))
    else:
        s = g.summary()
        print(f"model: {model_dir}")
        print(f"pattern: {g.pattern}  ({len(g.mamba_layers)} Mamba2, {len(g.attention_layers)} attention, "
              f"{len(g.moe_layers)} MoE layers)")
        print(f"hidden {g.hidden}, vocab {g.vocab}, context {g.context}, eps {g.norm_eps}")
        print(f"Mamba2: heads {g.ssm_heads} x {g.ssm_head_dim} = {g.ssm_inner}, groups {g.ssm_groups} (norm group "
              f"{g.ssm_norm_group}), state {g.ssm_state}, conv {g.conv_kernel} -> conv channels "
              f"{g.ssm_conv_channels}, in_proj {g.ssm_in_proj}")
        print(f"attention: heads {g.heads} x {g.head_dim}, kv heads {g.kv_heads}, NoPE causal GQA (no sliding window)")
        print(f"MoE: {g.expert_count} routed experts, top-{g.expert_used} of scores+bias, weight = unbiased sigmoid "
              f"normalised x{g.expert_scale}, expert ff {g.expert_ff}, shared ff {g.shared_ff} "
              f"(n_group {g.expert_groups}, topk_group {g.expert_groups_used})")
        if report:
            print(f"OK: {report['tensors']} tensors match the nemotron_h contract "
                  f"({report['dtypes']}, {report['params']} params, {report['data_bytes']} data bytes in "
                  f"{len(report['shards'])} shard(s))")
        else:
            print(f"note: contract check disabled; {len(store.t)} tensors present")
    return 0


def _eos_ids_for(model_dir: pathlib.Path, cfg: dict) -> tuple[int, ...]:
    """The stop ids `--stop-on-eos` uses in forward mode: generation_config.json's eos_token_id list (e.g. [2, 11] for
    the real checkpoint), else config.json's eos_token_id."""
    eos = None
    gen_path = model_dir / "generation_config.json"
    if gen_path.is_file():
        try:
            eos = json.loads(gen_path.read_text(encoding="utf-8")).get("eos_token_id")
        except (OSError, ValueError):
            eos = None
    if eos is None:
        eos = cfg.get("eos_token_id")
    if eos is None:
        return ()
    return tuple(int(x) for x in (eos if isinstance(eos, (list, tuple)) else [eos]))


def _cmd_forward(args) -> int:
    model_dir = pathlib.Path(args.model)
    ids = _load_tokens(args)
    t0 = time.time()
    model = NemotronH(model_dir, expert_quant=args.experts_quant, mamba_group_map=args.mamba_group_map,
                      mode=args.mode, cache_bytes=None if args.cache_mb is None else int(args.cache_mb) << 20)
    g = model.g
    result = model.generate(ids, args.greedy, trace=args.trace_routing, stop_on_eos=args.stop_on_eos,
                            eos_ids=_eos_ids_for(model_dir, model.config))
    logits = result["logits"]
    scope = args.logits_scope
    shown = logits if scope == "all" else logits[-1:]
    topk = min(args.topk, shown.shape[1])
    out = {
        "format": "nemotron_h_numpy_forward_v1",
        "model": str(model_dir),
        "geometry": g.summary(),
        "compute_dtype": "float32",
        "mamba_group_map": args.mamba_group_map,
        "experts": args.experts_quant,
        "prompt_ids": [int(t) for t in ids],
        "max_new_tokens": int(args.greedy),
        "generated_ids": [int(t) for t in result["generated_ids"]],
        "full_ids": [int(t) for t in result["full_ids"]],
        "top_k": topk,
        "logits_scope": scope,
        "positions": _topk_table(shown, topk),
        "last_logits": [float(v) for v in logits[-1]],
        "seconds": round(time.time() - t0, 3),
    }
    if args.include_logits:
        out["logits"] = [[float(v) for v in row] for row in shown]
    if args.trace_routing:
        out["routing"] = {str(l): r for l, r in sorted(result.get("routes", {}).items())}
    if args.logits_npy:
        np.save(args.logits_npy, shown.astype(np.float32))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                          newline="\n")
    if not args.quiet:
        print(f"model: {model_dir}  ({len(g.kinds)} layers, hidden {g.hidden}, vocab {g.vocab})")
        print(f"prompt ids: {ids}")
        for p in out["positions"]:
            print(f"  pos {p['position']:>3} argmax {p['argmax']:>3}  top{topk}: "
                  + "  ".join(f"{e['id']}:{e['logit']:.4f}" for e in p["top_k"]))
        if args.greedy:
            print(f"greedy generated: {result['generated_ids']}  (full ids: {result['full_ids']})")
        print(f"last logits: max {float(logits[-1].max()):.4f} at id {int(np.argmax(logits[-1]))}, "
              f"min {float(logits[-1].min()):.4f}, {logits.shape[1]} vocab")
        if args.out:
            print(f"wrote {args.out}")
        if args.logits_npy:
            print(f"wrote {args.logits_npy}  shape {shown.shape} float32")
    return 0


def _cmd_generate_tiny(args) -> int:
    out = pathlib.Path(args.out).resolve()
    info = write_tiny_fixture(out, seed=args.seed, force=args.force)
    files = sorted(p.name for p in out.iterdir() if p.is_file())
    print(f"wrote tiny fixture: {out}  ({info['tensors']} tensors, {info['shard_bytes']} shard bytes, seed {args.seed})")
    for name in files:
        print(f"  {name}")
    if not args.no_oracle:
        prompt = parse_token_ids(args.prompt) if args.prompt else list(TINY_PROMPT)
        if not prompt:
            prompt = list(TINY_PROMPT)
        oracles = write_tiny_oracles(out, prompt_ids=prompt, max_new_tokens=args.max_new_tokens, seed=args.seed)
        for name, o in oracles.items():
            print(f"wrote {o['path']}  generated {o['generated_ids']}  greedy_hits_eos={o['greedy_hits_eos']}  "
                  f"({o['seconds']} s)")
    return 0


def _cmd_oracle(args) -> int:
    out = pathlib.Path(args.out).resolve()
    prompt = parse_token_ids(args.prompt) if args.prompt else list(TINY_PROMPT)
    if not prompt:
        prompt = list(TINY_PROMPT)
    oracles = write_tiny_oracles(out, prompt_ids=prompt, max_new_tokens=args.max_new_tokens, seed=args.seed)
    for name, o in oracles.items():
        print(f"wrote {o['path']}  generated {o['generated_ids']}  greedy_hits_eos={o['greedy_hits_eos']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Pure NumPy reference forward for Nemotron-H and tiny HF fixture generator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("generate-tiny", help="write the tiny synthetic HF-layout fixture (and its oracle JSONs)")
    p.add_argument("--out", default=str(DEFAULT_TINY_DIR), help=f"fixture directory (default {DEFAULT_TINY_DIR})")
    p.add_argument("--seed", type=int, default=TINY_SEED)
    p.add_argument("--force", action="store_true", help="overwrite an existing fixture")
    p.add_argument("--no-oracle", action="store_true", help="skip oracle.json / oracle_nvfp4.json")
    p.add_argument("--prompt", default=None, help="oracle prompt token ids (default TINY_PROMPT)")
    p.add_argument("--max-new-tokens", type=int, default=TINY_MAX_NEW_TOKENS)
    p.set_defaults(func=_cmd_generate_tiny)

    p = sub.add_parser("forward", help="run the reference forward for token ids")
    p.add_argument("--model", required=True, help="HF-layout checkpoint directory (tiny fixture or the real model)")
    p.add_argument("--tokens", default=None, help="comma/space separated token ids, or a JSON list")
    p.add_argument("--tokens-file", default=None, help="file with token ids (whitespace/comma separated or JSON list)")
    p.add_argument("--greedy", type=int, default=0, help="greedy continuation tokens to generate (default 0)")
    p.add_argument("--topk", type=int, default=5, help="top-k entries per position in the summary (default 5)")
    p.add_argument("--out", default=None, help="write the summary JSON here")
    p.add_argument("--logits-npy", default=None, help="write the shown logits [T, vocab] float32 as .npy here")
    p.add_argument("--include-logits", action="store_true", help="include the full logits table in --out JSON")
    p.add_argument("--experts-quant", choices=("bf16", "nvfp4"), default="bf16",
                   help="nvfp4 = converter-exact rounded/dequantized routed experts (tiny fixtures only)")
    p.add_argument("--mamba-group-map", choices=("interleave", "repeat"), default="interleave",
                   help="interleave = normative h//(heads/groups); repeat = HF slow prompt-branch bug (diagnostic)")
    p.add_argument("--mode", choices=("auto", "full", "stream"), default="auto",
                   help="auto: cache everything when <= 1 GiB else stream; full/stream force it")
    p.add_argument("--cache-mb", type=int, default=None, help="explicit F32 weight cache budget in MiB")
    p.add_argument("--logits-scope", choices=("all", "last"), default="all",
                   help="all positions or only the last position (use last for the real model)")
    p.add_argument("--trace-routing", action="store_true", help="include per-layer MoE routing (experts+weights)")
    p.add_argument("--stop-on-eos", action="store_true",
                   help="stop greedy generation at an eos token id (generation_config.json, else config.json)")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_cmd_forward)

    p = sub.add_parser("info", help="validate a checkpoint's tensor contract and print the geometry")
    p.add_argument("--model", required=True)
    p.add_argument("--json", action="store_true")
    p.add_argument("--allow-mismatch", action="store_true", help="do not fail on tensor-contract mismatches")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("oracle", help="(re)write oracle.json / oracle_nvfp4.json for an existing tiny fixture")
    p.add_argument("--out", default=str(DEFAULT_TINY_DIR))
    p.add_argument("--prompt", default=None)
    p.add_argument("--max-new-tokens", type=int, default=TINY_MAX_NEW_TOKENS)
    p.add_argument("--seed", type=int, default=TINY_SEED, help="recorded in the oracle (the fixture's generator seed)")
    p.set_defaults(func=_cmd_oracle)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except ReferenceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
