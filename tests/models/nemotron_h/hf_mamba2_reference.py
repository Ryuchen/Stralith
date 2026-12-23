#!/usr/bin/env python3
"""Generate HF golden vectors for tests/models/nemotron_h/mamba2_parity.cpp.

Runs the real `NemotronHMamba2Mixer.torch_forward` from the Nemotron-Labs-Cascade-3-30B-A3B checkpoint directory
on a tiny float32 config, with `mamba_ssm` replaced by the published reference formula for `rmsnorm_fn` (the
Triton kernel is the only mamba_ssm symbol the slow path actually calls).  Two variants of the class are
imported from temporary copies:

  * original: the file as shipped, whose prompt branch maps head h to group h % ngroups via
    `B.repeat(1, 1, nheads // ngroups, 1)`;
  * fixed:    that one pair of lines changed to `repeat_interleave` (head h -> group h // (nheads/ngroups)),
    which is what mamba_ssm's `selective_state_update`/`mamba_chunk_scan_combined` and the class's own cached
    decode branch do.

The shipped cached path also has two latent plumbing bugs that crash it on any device / in any transformers
version before any math runs: it reads `.device` on `conv_states` / `ssm_states`, which are plain Python lists
(`self.conv_states.device`, `self.ssm_states.device`, `cache_params.ssm_states.device`).  Both variants get the
same device-lookup fixes (plus the two in `update_*_state`) so that the decode branch can execute; the only
difference between "orig" and "fixed" is then the group map in the prompt branch.

Two more cache-class plumbing gaps are worked around in the script without touching the model file: the cache
never stores `conv_kernel_size` (which the prompt-with-cache branch reads), and its `__init__` allocates
`conv_states` with `intermediate_size` (4096) columns instead of `conv_dim` (6144) and `ssm_states` as 3-D
`(batch, intermediate_size, ssm_state_size)` instead of 4-D `(batch, nheads, head_dim, dstate)` (the prompt init
overwrites both, so the decode path works once the shapes are set explicitly).  The decode probe below therefore
allocates the cache tensors with their real shapes and sets `conv_kernel_size` on the prompt-with-cache probe.

The script prints the measured disagreement between the original prompt branch and the original cached decode
branch, verifies that the fixed prompt branch agrees with decode, and writes `hf_mamba2_golden.inc` (exact
float32 bit patterns as C++ hex literals) for the C++ parity test.  torch / transformers are only needed to
regenerate the vectors, not to build or run the test.

    python hf_mamba2_reference.py --model-dir "E:/.../Nemotron-Labs-Cascade-3-30B-A3B"
"""
from __future__ import annotations

import argparse
import importlib
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------------------------------------------
# tiny model geometry (matches kGolden* in hf_mamba2_golden.inc)
# ---------------------------------------------------------------------------------------------------------------
HIDDEN = 24
NHEADS = 4
HEAD_DIM = 4
INTER = NHEADS * HEAD_DIM          # 16
DSTATE = 8
NGROUPS = 2
CONV_K = 4
CHUNK = 4
SEQ = 5
BATCH = 2
CONV_DIM = INTER + 2 * NGROUPS * DSTATE   # 48
PROJ_DIM = INTER + CONV_DIM + NHEADS      # 68
EPS = 1e-5
SEED = 20261223


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    d = np.linalg.norm(a - b)
    m = np.linalg.norm(b)
    return float(d / max(m, 1e-300))


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


def write_stub_package(root: Path) -> None:
    """A minimal mamba_ssm on sys.path: rmsnorm_fn is the published rms_norm_ref; the fused kernels are None."""
    triton = root / "mamba_ssm" / "ops" / "triton"
    triton.mkdir(parents=True, exist_ok=True)
    for d in (root / "mamba_ssm", root / "mamba_ssm" / "ops", triton):
        (d / "__init__.py").write_text("", encoding="utf-8")
    (triton / "layernorm_gated.py").write_text(
        '''"""The reference formula from state-spaces/mamba mamba_ssm/ops/triton/layernorm_gated.py (rms_norm_ref)."""
import torch
import torch.nn.functional as F


def rmsnorm_fn(x, weight, bias, z=None, eps=1e-6, group_size=None, norm_before_gate=True):
    dtype = x.dtype
    N = x.shape[-1]
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    x = x.float()
    z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    if group_size is None:
        rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    else:
        x_group = x.reshape(*x.shape[:-1], -1, group_size)
        rstd = 1 / torch.sqrt((x_group.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x_group * rstd).reshape(*x.shape[:-1], N) * weight
        if bias is not None:
            out = out + bias
    if z is not None and norm_before_gate:
        out = out * F.silu(z)
    return out.to(dtype)
''',
        encoding="utf-8",
    )
    (triton / "selective_state_update.py").write_text("selective_state_update = None\n", encoding="utf-8")
    (triton / "ssd_combined.py").write_text(
        "mamba_chunk_scan_combined = None\nmamba_split_conv1d_scan_combined = None\n", encoding="utf-8"
    )


def import_variant(name: str, root: Path, model_dir: Path, fixed: bool):
    pkg = root / name
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    text = (model_dir / "modeling_nemotron_h.py").read_text(encoding="utf-8")
    # plumbing only: list.device -> list[layer_idx].device (both variants)
    plumbing = {
        "new_conv_state.to(self.conv_states.device)": "new_conv_state.to(self.conv_states[layer_idx].device)",
        "new_ssm_state.to(self.ssm_states.device)": "new_ssm_state.to(self.ssm_states[layer_idx].device)",
        "cache_device = cache_params.ssm_states.device": "cache_device = cache_params.ssm_states[self.layer_idx].device",
    }
    for old, new in plumbing.items():
        assert old in text, old
        text = text.replace(old, new)
    assert text.count("self.conv_states.device") == 1
    text = text.replace("self.conv_states.device", "self.conv_states[layer_idx].device")
    if fixed:
        old_b = "            B = B.repeat(1, 1, self.num_heads // self.n_groups, 1)\n"
        old_c = "            C = C.repeat(1, 1, self.num_heads // self.n_groups, 1)\n"
        new_b = "            B = B.repeat_interleave(self.num_heads // self.n_groups, dim=2)\n"
        new_c = "            C = C.repeat_interleave(self.num_heads // self.n_groups, dim=2)\n"
        assert text.count(old_b) == 1 and text.count(old_c) == 1, "the slow-path repeat lines moved"
        text = text.replace(old_b, new_b).replace(old_c, new_c)
    (pkg / "modeling_nemotron_h.py").write_text(text, encoding="utf-8")
    shutil.copyfile(model_dir / "configuration_nemotron_h.py", pkg / "configuration_nemotron_h.py")
    sys.path.insert(0, str(root))
    return importlib.import_module(f"{name}.modeling_nemotron_h"), importlib.import_module(
        f"{name}.configuration_nemotron_h"
    )


def hex_floats(arr, per_line: int = 8) -> str:
    vals = np.asarray(arr, dtype=np.float32).ravel()
    items = [float(v).hex() + "f" for v in vals]
    lines = []
    for i in range(0, len(items), per_line):
        lines.append("    " + ", ".join(items[i : i + per_line]) + ",")
    return "\n".join(lines)


def emit_array(name: str, arr) -> str:
    vals = np.asarray(arr, dtype=np.float32).ravel()
    return (
        f"inline constexpr float {name}[{vals.size}] = {{\n{hex_floats(vals)}\n}};\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="the HF Nemotron-Labs-Cascade-3-30B-A3B directory")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "hf_mamba2_golden.inc"))
    args = ap.parse_args()
    model_dir = Path(args.model_dir).resolve()
    assert (model_dir / "modeling_nemotron_h.py").is_file(), model_dir

    import torch

    torch.set_num_threads(1)
    tmp = Path(tempfile.mkdtemp(prefix="nemotron_hf_ref_"))
    write_stub_package(tmp)
    orig_mod, orig_cfg_mod = import_variant("nemotron_orig", tmp, model_dir, fixed=False)
    fixed_mod, _ = import_variant("nemotron_fixed", tmp, model_dir, fixed=True)

    rng = np.random.default_rng(SEED)

    def nrm(shape, scale):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    # Weights for a real (tiny) NemotronHMamba2Mixer.  Deliberately non-trivial: biases, distinct groups, D != 1.
    w_in_proj = nrm((PROJ_DIM, HIDDEN), 0.35)
    w_conv = nrm((CONV_DIM, 1, CONV_K), 0.6)
    b_conv = nrm((CONV_DIM,), 0.3)
    dt_bias = (nrm((NHEADS,), 0.4) + 0.5).astype(np.float32)
    a_log = (np.log(np.arange(1, NHEADS + 1, dtype=np.float32)) + nrm((NHEADS,), 0.1)).astype(np.float32)
    d_skip = (nrm((NHEADS,), 0.5) + 0.7).astype(np.float32)
    w_norm = (1.0 + nrm((INTER,), 0.3)).astype(np.float32)
    w_out_proj = nrm((HIDDEN, INTER), 0.4)
    hidden = nrm((BATCH, SEQ, HIDDEN), 0.8)

    cfg = orig_cfg_mod.NemotronHConfig(
        vocab_size=64,
        hidden_size=HIDDEN,
        intermediate_size=INTER,
        num_hidden_layers=1,
        hybrid_override_pattern="M",
        num_attention_heads=NHEADS,
        head_dim=HEAD_DIM,
        num_key_value_heads=1,
        use_bias=False,
        layer_norm_epsilon=EPS,
        ssm_state_size=DSTATE,
        mamba_num_heads=NHEADS,
        mamba_n_groups=NGROUPS,
        mamba_head_dim=HEAD_DIM,
        mamba_d_conv=CONV_K,
        mamba_hidden_act="silu",
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        mamba_chunk_size=CHUNK,
        mamba_dt_min=0.001,
        mamba_dt_max=0.1,
        mamba_dt_limit=(0.0, float("inf")),
        mamba_dt_init_floor=1e-4,
        use_cache=True,
    )

    def build(mod):
        m = mod.NemotronHMamba2Mixer(cfg, layer_idx=0).float().eval()
        with torch.no_grad():
            m.in_proj.weight.copy_(torch.from_numpy(w_in_proj))
            m.conv1d.weight.copy_(torch.from_numpy(w_conv))
            m.conv1d.bias.copy_(torch.from_numpy(b_conv))
            m.dt_bias.copy_(torch.from_numpy(dt_bias))
            m.A_log.copy_(torch.from_numpy(a_log))
            m.D.copy_(torch.from_numpy(d_skip))
            m.norm.weight.copy_(torch.from_numpy(w_norm))
            m.out_proj.weight.copy_(torch.from_numpy(w_out_proj))
        return m

    mixer_orig = build(orig_mod)
    mixer_fixed = build(fixed_mod)
    hidden_t = torch.from_numpy(hidden)

    def run_with_norm(m, h, **kw):
        """torch_forward, capturing the tensor passed to out_proj (the mixer's out_proj input)."""
        seen = []
        hook = m.out_proj.register_forward_hook(lambda mod, inp, out: seen.append(inp[0].detach().clone()))
        try:
            with torch.no_grad():
                out = m.torch_forward(h, **kw)
        finally:
            hook.remove()
        return out, seen[0]

    # 1. original prompt branch (no cache), i.e. the path with the repeat() group map
    orig_prompt_out, orig_prompt_norm = run_with_norm(mixer_orig, hidden_t)

    # 2. original cached single-token decode branch, from a zero state (the h // (nheads/ngroups) map)
    cache = orig_mod.HybridMambaAttentionDynamicCache(cfg, BATCH, dtype=torch.float32)
    cache.conv_states[0] = torch.zeros(BATCH, CONV_DIM, CONV_K)
    cache.ssm_states[0] = torch.zeros(BATCH, NHEADS, HEAD_DIM, DSTATE)
    dec_outs, dec_norms = [], []
    for t in range(SEQ):
        ot, nt = run_with_norm(mixer_orig, hidden_t[:, t : t + 1, :], cache_params=cache,
                               cache_position=torch.tensor([t + 1]))
        dec_outs.append(ot)
        dec_norms.append(nt)
    decode_out = torch.cat(dec_outs, dim=1)
    decode_norm = torch.cat(dec_norms, dim=1)
    decode_conv_state = cache.conv_states[0].detach().clone()
    decode_ssm_state = cache.ssm_states[0].detach().clone()

    # 3. fixed prompt branch (repeat_interleave), with a fresh cache so its final states can be read back
    fixed_cache = fixed_mod.HybridMambaAttentionDynamicCache(cfg, BATCH, dtype=torch.float32)
    # The shipped cache class never stores conv_kernel_size, which the prompt-with-cache branch reads; plumbing.
    fixed_cache.conv_kernel_size = CONV_K
    fixed_prompt_out, fixed_prompt_norm = run_with_norm(mixer_fixed, hidden_t, cache_params=fixed_cache,
                                                        cache_position=torch.tensor([0]))
    fixed_conv_state = fixed_cache.conv_states[0].detach().clone()
    fixed_ssm_state = fixed_cache.ssm_states[0].detach().clone()

    # Projected states the mixer's in_proj produces (the input of the core, for the CUDA golden check).
    projected = torch.nn.functional.linear(hidden_t, torch.from_numpy(w_in_proj)).detach().contiguous()
    assert projected.shape == (BATCH, SEQ, PROJ_DIM)

    # ---- measurements -------------------------------------------------------------------------------------
    op = orig_prompt_out.numpy()
    dp = decode_out.numpy()
    fp = fixed_prompt_out.numpy()
    print("== HF torch_forward cross-checks (float32, tiny geometry) ==")
    print(f"orig prompt  vs orig decode  : rel_l2={rel_l2(op, dp):.6e}  max_abs={max_abs(op, dp):.6e}")
    print(f"fixed prompt vs orig decode  : rel_l2={rel_l2(fp, dp):.6e}  max_abs={max_abs(fp, dp):.6e}")
    print(f"fixed prompt vs orig prompt  : rel_l2={rel_l2(fp, op):.6e}  max_abs={max_abs(fp, op):.6e}")
    print(f"fixed prompt states vs decode: conv rel_l2={rel_l2(fixed_conv_state.numpy(), decode_conv_state.numpy()):.6e}"
          f"  ssm max_abs={max_abs(fixed_ssm_state.numpy(), decode_ssm_state.numpy()):.6e}")
    assert rel_l2(fp, dp) < 1e-4, "fixed prompt must agree with cached decode"
    assert rel_l2(op, dp) > 1e-2, "the shipped prompt branch should disagree with cached decode"

    # ---- golden vectors -----------------------------------------------------------------------------------
    chunks = [
        "// tests/models/nemotron_h/hf_mamba2_golden.inc - GENERATED by hf_mamba2_reference.py; do not edit by hand.",
        f"// Source: Nemotron-Labs-Cascade-3-30B-A3B modeling_nemotron_h.py (transformers 4.56.1), torch "
        f"{torch.__version__}, float32.",
        "// kHf*Decode are from the cached single-token branch (the h // (nheads/ngroups) group map). kHf*FixedPrompt",
        "// are from the prompt branch with B/C repeated with repeat_interleave (the same map). kHf*OrigPrompt are",
        "// from the shipped prompt branch, which uses B.repeat(...) (head h -> group h % ngroups) and disagrees with",
        "// the class's own decode branch; the C++ test asserts our reference matches decode/fixed and NOT the original.",
        "#pragma once",
        "#include <limits>",
        "",
        "namespace hf_golden {",
        f"inline constexpr int kBatch = {BATCH};",
        f"inline constexpr int kSeq = {SEQ};",
        f"inline constexpr int kHiddenSize = {HIDDEN};",
        f"inline constexpr int kHeads = {NHEADS};",
        f"inline constexpr int kHeadDim = {HEAD_DIM};",
        f"inline constexpr int kDstate = {DSTATE};",
        f"inline constexpr int kGroups = {NGROUPS};",
        f"inline constexpr int kConvKernel = {CONV_K};",
        f"inline constexpr int kChunk = {CHUNK};",
        f"inline constexpr int kIntermediate = {INTER};",
        f"inline constexpr int kConvDim = {CONV_DIM};",
        f"inline constexpr int kProjDim = {PROJ_DIM};",
        f"inline constexpr float kEps = {float(np.float32(EPS)).hex()}f;",
        "inline constexpr float kDtMin = 0.0f;",
        "inline constexpr float kDtMax = std::numeric_limits<float>::infinity();",
        "",
    ]

    def to_np(t):
        return t.detach().cpu().numpy()

    chunks += [
        emit_array("kInProj", w_in_proj),
        emit_array("kConvWeight", w_conv),
        emit_array("kConvBias", b_conv),
        emit_array("kDtBias", dt_bias),
        emit_array("kALog", a_log),
        emit_array("kD", d_skip),
        emit_array("kNormWeight", w_norm),
        emit_array("kOutProj", w_out_proj),
        emit_array("kHiddenInput", hidden),
        emit_array("kProjected", to_np(projected)),
        emit_array("kHfOutDecode", dp),
        emit_array("kHfOutNormDecode", to_np(decode_norm)),
        emit_array("kHfOutFixedPrompt", fp),
        emit_array("kHfOutNormFixedPrompt", to_np(fixed_prompt_norm)),
        emit_array("kHfOutOrigPrompt", op),
        emit_array("kHfOutNormOrigPrompt", to_np(orig_prompt_norm)),
        emit_array("kHfConvState", to_np(fixed_conv_state)),
        emit_array("kHfSsmState", to_np(fixed_ssm_state)),
        "}  // namespace hf_golden",
        "",
    ]
    out_path = Path(args.out)
    out_path.write_text("\n".join(chunks), encoding="utf-8")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    shutil.rmtree(tmp, ignore_errors=True)
    # leave nothing heavy behind; torch caches live outside the repo
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
