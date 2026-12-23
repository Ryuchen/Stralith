"""Focused tests for the nemotron_h pack converter: tools/convert/checkpoint_nemotron_h.py, tools/convert/arch/
nemotron_h.py and the `nemotron_h` pre-tokenizer in tools/tokenizer.py.

Builds a synthetic 5-layer `MEME*` mini checkpoint (2 Mamba2 layers, 2 ReLU² MoE layers, 1 attention layer; BF16
weights, an F32 routing bias), runs `convert.py --checkpoint DIR --out PACK`, and checks the whole contract:
sections, tensor names/types/shapes/offsets, bit-exact BF16 copies, F32 widening and ssm_a = -exp(A_log), the
conv1d row order, the NVFP4 expert blobs against an independent `nvfp4_quantize`/`nvfp4_rows` calculation, the
`s_up, s_up, s_down, 0` tail, the `experts.layout` header and lines, the geometry/tokenizer/chat metadata, and
loud failures on malformed inputs. `_real_*` tests run only when the real 63 GB checkpoint is present.
"""
from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import arch.nemotron_h as N  # noqa: E402
import checkpoint as C  # noqa: E402
import checkpoint_experts as X  # noqa: E402
import checkpoint_nemotron_h as NH  # noqa: E402
import model_sections as S  # noqa: E402
import tokenizer as TK  # noqa: E402
from model_file import ModelFile  # noqa: E402

REAL = pathlib.Path(r"E:\迅雷下载\Nemotron-Labs-Cascade-3-30B-A3B")

# the mini geometry (every width a multiple of the NVFP4 row block of 64)
H, V, L, PATTERN = 128, 64, 5, "MEME*"
HEADS, KV_HEADS, HEAD_DIM = 2, 1, 128   # the real head_dim (the engine's gqa_window_attn_segs supports 128/256)
SSM_STATE, SSM_HEADS, SSM_HEAD_DIM, SSM_GROUPS, CONV_KERNEL = 8, 4, 16, 2, 4
N_EXP, USED, FF_EXP, FF_SHARED, GROUPS, GROUPS_USED = 4, 2, 64, 64, 1, 1
SSM_INNER = SSM_HEADS * SSM_HEAD_DIM                 # 64
SSM_CONV_CH = SSM_INNER + 2 * SSM_GROUPS * SSM_STATE  # 96
SSM_IN = SSM_INNER + SSM_CONV_CH + SSM_HEADS          # 164
EXPERT_UP_BYTES = FF_EXP * (H // 64 * 36)             # 4608
EXPERT_DOWN_BYTES = H * (FF_EXP // 64 * 36)           # 4608
EXPERT_RAW = EXPERT_UP_BYTES + EXPERT_DOWN_BYTES + N.NVFP4_TAIL   # 9240
EXPERT_BLOB = -(-EXPERT_RAW // N.BLOB_ALIGN) * N.BLOB_ALIGN       # 9360
EXPERT_PAD = EXPERT_BLOB - EXPERT_RAW                              # 120
MOE_LAYERS = (1, 3)

# E2M1 (the 16 code values) and the UE4M3 table for decoding NVFP4 blocks back to values
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
UE4M3 = S.fp8_e4m3_table()[:127].astype(np.float32)


def write_safetensors(path: pathlib.Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write one safetensors shard from {name: (dtype, raw ndarray)}."""
    header, body = {}, bytearray()
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        off = len(body)
        body.extend(raw)
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


def bf16_bits(x: np.ndarray) -> np.ndarray:
    """float32 -> BF16 bits (truncation; the synthetic values are chosen representable / the test reads the bits)."""
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


def config() -> dict:
    return {
        "architectures": ["NemotronHForCausalLM"], "model_type": "nemotron_h",
        "vocab_size": V, "hidden_size": H, "intermediate_size": FF_EXP, "num_hidden_layers": L,
        "hybrid_override_pattern": PATTERN, "num_attention_heads": HEADS, "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM, "max_position_embeddings": 256, "layer_norm_epsilon": 1e-5,
        "attention_bias": False, "mlp_bias": False, "use_bias": False, "mamba_proj_bias": False,
        "use_conv_bias": True, "mamba_hidden_act": "silu", "mlp_hidden_act": "relu2",
        "rescale_prenorm_residual": True, "residual_in_fp32": False, "tie_word_embeddings": False,
        "sliding_window": None, "n_groups": SSM_GROUPS, "mamba_num_heads": SSM_HEADS, "mamba_head_dim": SSM_HEAD_DIM,
        "ssm_state_size": SSM_STATE, "conv_kernel": CONV_KERNEL,
        "n_routed_experts": N_EXP, "num_experts_per_tok": USED, "n_shared_experts": 1,
        "moe_intermediate_size": FF_EXP, "moe_shared_expert_intermediate_size": FF_SHARED,
        "n_group": GROUPS, "topk_group": GROUPS_USED, "norm_topk_prob": True, "routed_scaling_factor": 2.5,
        "time_step_min": 0.001, "time_step_max": 0.1, "time_step_floor": 0.0001,
        "rope_theta": 10000, "partial_rotary_factor": 1.0,   # present in config.json; unused (NoPE attention)
        "bos_token_id": 1, "eos_token_id": 63, "pad_token_id": 0,
    }


TOKENS = [chr(ord("a") + i) for i in range(16)] + [f"<|sp{i}|>" for i in range(16, 64)]


def write_tokenizer(root: pathlib.Path) -> None:
    vocab = {t: i for i, t in enumerate(TOKENS[:16])}
    added = [{"id": i, "content": TOKENS[i], "special": True} for i in range(16, 64)] + [{"id": 12, "content": "<think>", "special": False}]
    (root / "tokenizer.json").write_text(json.dumps({
        "version": "1.0", "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab, "merges": [], "ignore_merges": True,
                  "byte_fallback": False},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": TK.NEMOTRON_H_SPLIT}}, {"type": "ByteLevel"}]},
    }, ensure_ascii=False), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps({
        "bos_token": "<|sp62|>", "eos_token": "<|sp63|>", "pad_token": "<|sp61|>", "add_bos_token": False,
    }), encoding="utf-8")
    (root / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")


def make_mini(root: pathlib.Path, seed: int = 3) -> tuple[dict[str, np.ndarray], dict[str, tuple[str, np.ndarray]]]:
    """Write a synthetic checkpoint; returns the source values (by HF name) and the shard tensors written."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config()), encoding="utf-8")
    (root / "generation_config.json").write_text(json.dumps({
        "temperature": 0.7, "top_p": 0.8, "top_k": 40, "bos_token_id": 1, "eos_token_id": [16, 63],
    }), encoding="utf-8")
    (root / "README.md").write_text(
        "---\nlicense: other\nlicense_name: openmdw-1.1\nlicense_link: https://openmdw.ai/license/1-1/\n"
        "base_model: nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16\n---\n# mini\n", encoding="utf-8")
    write_tokenizer(root)

    src: dict[str, np.ndarray] = {}
    tens: dict[str, tuple[str, np.ndarray]] = {}

    def bf(name, shape, scale=0.25):
        x = (rng.standard_normal(shape) * scale).astype(np.float32)
        u = bf16_bits(x)
        src[name] = S._bf16_to_f32(u)
        tens[name] = ("BF16", u)
        return x

    def f32(name, shape, scale=0.25):
        x = (rng.standard_normal(shape) * scale).astype(np.float32)
        src[name] = x
        tens[name] = ("F32", x)
        return x

    bf("backbone.embeddings.weight", (V, H))
    bf("lm_head.weight", (V, H))
    bf("backbone.norm_f.weight", (H,))
    for l in range(L):
        p = f"backbone.layers.{l}."
        bf(p + "norm.weight", (H,))
        kind = PATTERN[l]
        if kind == "M":
            bf(p + "mixer.in_proj.weight", (SSM_IN, H))
            bf(p + "mixer.out_proj.weight", (H, SSM_INNER))
            bf(p + "mixer.conv1d.weight", (SSM_CONV_CH, 1, CONV_KERNEL))
            bf(p + "mixer.conv1d.bias", (SSM_CONV_CH,))
            bf(p + "mixer.A_log", (SSM_HEADS,))
            bf(p + "mixer.dt_bias", (SSM_HEADS,))
            bf(p + "mixer.D", (SSM_HEADS,))
            bf(p + "mixer.norm.weight", (SSM_INNER,))
        elif kind == "*":
            bf(p + "mixer.q_proj.weight", (HEADS * HEAD_DIM, H))
            bf(p + "mixer.k_proj.weight", (KV_HEADS * HEAD_DIM, H))
            bf(p + "mixer.v_proj.weight", (KV_HEADS * HEAD_DIM, H))
            bf(p + "mixer.o_proj.weight", (H, HEADS * HEAD_DIM))
        else:   # moe
            bf(p + "mixer.gate.weight", (N_EXP, H))
            f32(p + "mixer.gate.e_score_correction_bias", (N_EXP,))
            bf(p + "mixer.shared_experts.up_proj.weight", (FF_SHARED, H))
            bf(p + "mixer.shared_experts.down_proj.weight", (H, FF_SHARED))
            for e in range(N_EXP):
                bf(p + f"mixer.experts.{e}.up_proj.weight", (FF_EXP, H))
                bf(p + f"mixer.experts.{e}.down_proj.weight", (H, FF_EXP))

    # two shards, so the shard-order visit and per-shard offsets are exercised
    names = list(tens)
    half = len(names) // 2
    write_safetensors(root / "model-00001-of-00002.safetensors", {n: tens[n] for n in names[:half]})
    write_safetensors(root / "model-00002-of-00002.safetensors", {n: tens[n] for n in names[half:]})
    return src, tens


def nvfp4_block_values(raw: bytes, rows: int, cols: int, gs: float) -> np.ndarray:
    """Decode a Stralith NVFP4 block stream back to values: per 64 values 4 UE4M3 scales of 16, then 32 code bytes
    (low nibbles of bytes 0..7 are values 0..7, high nibbles values 8..15)."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(rows, cols // 64, 36)
    sc = UE4M3[b[..., :4].astype(np.int64)]
    q = b[..., 4:].reshape(rows, cols // 64, 4, 8)
    vals = np.empty((rows, cols // 64, 4, 16), np.float32)
    vals[..., :8] = E2M1[q & 0x0F]
    vals[..., 8:] = E2M1[q >> 4]
    return (vals * sc[..., None] * np.float32(gs)).reshape(rows, cols)


class MiniConversion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        td = pathlib.Path(cls._td.name)
        cls.root = td / "ckpt"
        cls.out = td / "mini.nemotron_h.basalt"
        cls.src, cls.tens = make_mini(cls.root)
        cls.proc = subprocess.run(
            [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(cls.root), "--out", str(cls.out),
             "--workers", "2", "--name", "Mini Nemotron"],
            capture_output=True, text=True, check=False)
        cls.ok = cls.proc.returncode == 0
        if cls.ok:
            cls.mf = ModelFile(str(cls.out))
            cls.meta = json.loads(cls.mf.read("meta").decode("utf-8"))
            cls.kv = cls.meta["gguf_kv"]
            cls.tens_meta = cls.meta["tensors"]
            cls.gguf_off = cls.mf.sections["gguf"][0]
            cls.g = N.Geometry.from_config(config())

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def setUp(self):
        self.assertTrue(self.ok, f"conversion failed:\n{self.proc.stdout}\n{self.proc.stderr}")

    def raw(self, name: str) -> bytes:
        info = self.tens_meta[name]
        with open(self.out, "rb") as f:
            f.seek(self.gguf_off + info["offset"])
            return f.read(info["bytes"])

    # ---------------------------------------------------------------- sections / metadata
    def test_sections_and_arch(self):
        names = self.mf.names()
        self.assertEqual(set(names), {"tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/token_type.json",
                                      "tokenizer/tokenizer.json", "tokenizer/chat_template.jinja",
                                      "gguf", "experts", "experts.layout", "meta"})
        self.assertNotIn("dense", names)
        self.assertNotIn("hc8", names)
        self.assertEqual(self.meta["arch"], "nemotron_h")
        self.assertEqual(self.meta["name"], "Mini Nemotron")
        self.assertEqual(self.meta["converter"]["tool"], "tools/convert/convert.py")
        self.assertEqual(self.meta["format"], "stralith")
        self.assertEqual(self.meta["version"], 2)
        self.assertEqual(self.meta["gguf_kv"]["general.architecture"], "nemotron_h")
        self.assertEqual(len(self.meta["sources"]), 2)
        self.assertEqual(self.meta["license"]["id"], "openmdw-1.1")
        self.assertEqual(self.meta["license"]["url"], "https://openmdw.ai/license/1-1/")
        for name in names:
            self.assertTrue(self.mf.verify(name), f"section {name}: sha256 mismatch")

    def test_geometry_metadata(self):
        kv, g = self.kv, self.g
        self.assertEqual(kv[N.P + "block_count"], 5)
        self.assertEqual(kv[N.P + "embedding_length"], H)
        self.assertEqual(kv[N.P + "vocab_size"], V)
        self.assertEqual(kv[N.P + "hybrid_override_pattern"], PATTERN)
        self.assertEqual(kv[N.P + "layer.kind"], ["mamba", "moe", "mamba", "moe", "attention"])
        self.assertEqual(kv[N.P + "attention.head_count"], HEADS)
        self.assertEqual(kv[N.P + "attention.head_count_kv"], KV_HEADS)
        self.assertEqual(kv[N.P + "attention.key_length"], HEAD_DIM)
        self.assertEqual(kv[N.P + "attention.value_length"], HEAD_DIM)
        self.assertEqual(kv[N.P + "attention.position_encoding"], "none")
        self.assertEqual(kv[N.P + "attention.sliding_window"], 0)
        self.assertAlmostEqual(kv[N.P + "attention.layer_norm_rms_epsilon"], 1e-5, places=9)
        self.assertEqual(kv[N.P + "ssm.conv_kernel"], CONV_KERNEL)
        self.assertEqual(kv[N.P + "ssm.state_size"], SSM_STATE)
        self.assertEqual(kv[N.P + "ssm.head_count"], SSM_HEADS)
        self.assertEqual(kv[N.P + "ssm.head_dim"], SSM_HEAD_DIM)
        self.assertEqual(kv[N.P + "ssm.group_count"], SSM_GROUPS)
        self.assertEqual(kv[N.P + "ssm.time_step_rank"], SSM_HEADS)
        self.assertEqual(kv[N.P + "ssm.inner_size"], SSM_INNER)
        self.assertEqual(kv[N.P + "ssm.conv_channels"], SSM_CONV_CH)
        self.assertEqual(kv[N.P + "ssm.in_proj_width"], SSM_IN)
        self.assertEqual(kv[N.P + "ssm.norm_group_size"], SSM_INNER // SSM_GROUPS)
        self.assertEqual(kv[N.P + "ssm.hidden_act"], "silu")
        self.assertIs(kv[N.P + "ssm.norm_before_gate"], False)
        self.assertEqual(kv[N.P + "expert_count"], N_EXP)
        self.assertEqual(kv[N.P + "expert_used_count"], USED)
        self.assertEqual(kv[N.P + "expert_feed_forward_length"], FF_EXP)
        self.assertEqual(kv[N.P + "expert_shared_feed_forward_length"], FF_SHARED)
        self.assertEqual(kv[N.P + "expert_shared_count"], 1)
        self.assertIs(kv[N.P + "expert_weights_norm"], True)
        self.assertAlmostEqual(kv[N.P + "expert_weights_scale"], 2.5)
        self.assertEqual(kv[N.P + "expert_group_count"], GROUPS)
        self.assertEqual(kv[N.P + "expert_group_used_count"], GROUPS_USED)
        self.assertEqual(kv[N.P + "expert_activation"], "relu2")
        self.assertFalse(any(k.startswith(N.P + "rope.") for k in kv), "NoPE pack must not carry RoPE keys")
        self.assertEqual(self.meta["geometry"], {k[len(N.P):]: v for k, v in kv.items() if k.startswith(N.P)})
        self.assertEqual(N.Geometry.from_kv(kv), g)
        # sampling: generation_config overrides the card defaults
        self.assertAlmostEqual(kv["general.sampling.temp"], 0.7, places=6)
        self.assertAlmostEqual(kv["general.sampling.top_p"], 0.8, places=6)
        self.assertEqual(kv["general.sampling.top_k"], 40)

    def test_tokenizer_and_chat_metadata(self):
        kv, tkv = self.kv, json.loads(self.mf.read("tokenizer/tokenizer.json").decode("utf-8"))
        self.assertEqual(kv["tokenizer.ggml.model"], "gpt2")
        self.assertEqual(kv["tokenizer.ggml.pre"], "nemotron_h")
        self.assertEqual(tkv["pre"], "nemotron_h")
        self.assertEqual(tkv["pre_patterns"], [TK.NEMOTRON_H_SPLIT])
        self.assertEqual(kv["tokenizer.ggml.tokens"], TOKENS[:12] + ["<think>"] + TOKENS[13:])
        self.assertEqual(kv["tokenizer.ggml.merges"], [])
        types = kv["tokenizer.ggml.token_type"]
        self.assertEqual(types[12], 4)          # <think>: user-defined (added, not special, not <|...|>)
        self.assertEqual(types[16], 3)          # <|sp16|>: control
        self.assertEqual(types[0], 1)           # an ordinary BPE token
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 63)
        self.assertEqual(kv["tokenizer.ggml.eos_token_ids"], [16, 63])
        self.assertEqual(kv["tokenizer.ggml.bos_token_id"], 62)
        self.assertEqual(kv["tokenizer.ggml.padding_token_id"], 61)
        self.assertIs(kv["tokenizer.ggml.add_bos_token"], False)
        self.assertEqual(kv["tokenizer.chat_protocol"], "nemotron")
        self.assertEqual(kv["tokenizer.chat_template"], "{{ messages }}")
        self.assertEqual(self.mf.read("tokenizer/chat_template.jinja").decode("utf-8"), "{{ messages }}")
        vocab = json.loads(self.mf.read("tokenizer/vocab.json").decode("utf-8"))
        self.assertEqual(len(vocab), 64)
        self.assertEqual(vocab["<think>"], 12)
        self.assertEqual(vocab["<|sp63|>"], 63)
        self.assertEqual(self.mf.read("tokenizer/merges.txt").decode("utf-8"), "")
        self.assertEqual(tkv["n_merges"], 0)

    def test_metadata_keys_the_engine_reads(self):
        for k, v in self.tens_meta.items():
            self.assertEqual(set(v), {"type", "type_id", "shape", "bytes", "offset"}, k)
            self.assertIn(v["type"], ("BF16", "F32"))
            self.assertEqual(v["type_id"], {"F32": 0, "BF16": 30}[v["type"]])
            self.assertEqual(v["bytes"], (2 if v["type"] == "BF16" else 4) * int(np.prod(v["shape"])), k)
            self.assertEqual(v["offset"] % 4096, 0, k)
            self.assertLessEqual(v["offset"] + v["bytes"], self.mf.sections["gguf"][1], k)

    # ---------------------------------------------------------------- gguf tensors
    def test_gguf_tensor_set_and_shapes(self):
        want = {s.name: s for s in N.expected_tensors(self.g)}
        self.assertEqual(set(self.tens_meta), set(want))
        for name, spec in want.items():
            info = self.tens_meta[name]
            self.assertEqual(info["type"], spec.form, name)
            self.assertEqual(tuple(info["shape"]), spec.ne, name)
            self.assertEqual(info["bytes"], spec.expected_bytes(), name)
        # all 5 layers accounted for: 3 globals + 2 mamba + 2 moe + 1 attention layer
        self.assertEqual(len(want), 3 + 2 * 9 + 2 * 5 + 5)

    def test_bf16_matrices_copied_bit_for_bit(self):
        for spec in N.expected_tensors(self.g):
            if spec.how == "copy":
                self.assertEqual(self.raw(spec.name), self.tens[spec.source][1].tobytes(), spec.name)

    def test_f32_widening_and_routing_bias(self):
        for spec in N.expected_tensors(self.g):
            if spec.how == "widen":
                got = np.frombuffer(self.raw(spec.name), dtype="<f4")
                np.testing.assert_array_equal(got, self.src[spec.source].reshape(-1), err_msg=spec.name)
            elif spec.how == "f32":
                self.assertEqual(self.raw(spec.name), self.tens[spec.source][1].tobytes(), spec.name)
        self.assertEqual(self.tens_meta["blk.1.exp_probs_b.bias"]["type"], "F32")

    def test_ssm_a_is_negative_exp_a_log(self):
        for l in (0, 2):
            got = np.frombuffer(self.raw(f"blk.{l}.ssm_a"), dtype="<f4")
            a_log = self.src[f"backbone.layers.{l}.mixer.A_log"]
            with np.errstate(over="ignore"):
                want = (-np.exp(a_log.astype(np.float32))).astype(np.float32)
            np.testing.assert_array_equal(got, want)
            self.assertTrue((got < 0).all())

    def test_conv1d_weight_rows_are_channel_then_tap(self):
        for l in (0, 2):
            got = np.frombuffer(self.raw(f"blk.{l}.ssm_conv1d.weight"), dtype="<f4")
            src = self.src[f"backbone.layers.{l}.mixer.conv1d.weight"]   # [C, 1, K]
            np.testing.assert_array_equal(got.reshape(SSM_CONV_CH, CONV_KERNEL), src.reshape(SSM_CONV_CH, CONV_KERNEL))
            self.assertEqual(self.tens_meta[f"blk.{l}.ssm_conv1d.weight"]["shape"], [CONV_KERNEL, SSM_CONV_CH])
            bias = np.frombuffer(self.raw(f"blk.{l}.ssm_conv1d.bias"), dtype="<f4")
            np.testing.assert_array_equal(bias, self.src[f"backbone.layers.{l}.mixer.conv1d.bias"])

    def test_attention_tensor_shapes_and_gqa(self):
        l = 4
        self.assertEqual(self.tens_meta[f"blk.{l}.attn_q.weight"]["shape"], [H, HEADS * HEAD_DIM])
        self.assertEqual(self.tens_meta[f"blk.{l}.attn_k.weight"]["shape"], [H, KV_HEADS * HEAD_DIM])
        self.assertEqual(self.tens_meta[f"blk.{l}.attn_v.weight"]["shape"], [H, KV_HEADS * HEAD_DIM])
        self.assertEqual(self.tens_meta[f"blk.{l}.attn_output.weight"]["shape"], [HEADS * HEAD_DIM, H])
        for banned in ("attn_q_norm.weight", "attn_k_norm.weight", "attn_bias.weight"):
            self.assertNotIn(f"blk.{l}.{banned}", self.tens_meta)
        self.assertEqual(self.raw(f"blk.{l}.attn_q.weight"),
                         self.tens[f"backbone.layers.{l}.mixer.q_proj.weight"][1].tobytes())

    def test_moe_shared_and_router_tensors(self):
        for l in MOE_LAYERS:
            self.assertEqual(self.tens_meta[f"blk.{l}.ffn_gate_inp.weight"]["type"], "BF16")
            self.assertEqual(self.tens_meta[f"blk.{l}.ffn_gate_inp.weight"]["shape"], [H, N_EXP])
            self.assertEqual(self.tens_meta[f"blk.{l}.ffn_up_shexp.weight"]["shape"], [H, FF_SHARED])
            self.assertEqual(self.tens_meta[f"blk.{l}.ffn_down_shexp.weight"]["shape"], [FF_SHARED, H])
            for absent in ("ffn_gate_shexp.weight", "ffn_gate_inp_shexp.weight", "ffn_up_exps.weight"):
                self.assertNotIn(f"blk.{l}.{absent}", self.tens_meta, "ReLU² MoE has no gate projection")
        # no attn/ssm tensors on a MoE layer and vice versa
        self.assertNotIn("blk.1.attn_q.weight", self.tens_meta)
        self.assertNotIn("blk.4.ssm_in.weight", self.tens_meta)

    # ---------------------------------------------------------------- experts
    def test_experts_layout_header_and_lines(self):
        text = self.mf.read("experts.layout").decode("utf-8")
        lines = text.splitlines()
        self.assertEqual(
            lines[0],
            f"# experts nemotron_h v1: layer up_type down_type offset blob_bytes (n_expert {N_EXP}, total {len(MOE_LAYERS) * N_EXP * EXPERT_BLOB}); "
            f"a blob is [up | down] then FP32 {{s_up, s_up, s_down, 0}}")
        self.assertEqual(lines[1:], [f"{MOE_LAYERS[0]} 40 40 0 {EXPERT_BLOB}", f"{MOE_LAYERS[1]} 40 40 {N_EXP * EXPERT_BLOB} {EXPERT_BLOB}"])
        self.assertEqual(self.mf.sections["experts"][1], len(MOE_LAYERS) * N_EXP * EXPERT_BLOB)
        self.assertEqual(self.tens_meta["blk.1.ffn_gate_inp.weight"]["type"], "BF16")

    def test_nvfp4_expert_blobs_match_independent_quantization(self):
        raw = self.mf.read("experts")
        self.assertEqual(len(raw), len(MOE_LAYERS) * N_EXP * EXPERT_BLOB)
        for li, l in enumerate(MOE_LAYERS):
            for e in range(N_EXP):
                at = (li * N_EXP + e) * EXPERT_BLOB
                up = raw[at:at + EXPERT_UP_BYTES]
                down = raw[at + EXPERT_UP_BYTES:at + EXPERT_UP_BYTES + EXPERT_DOWN_BYTES]
                tail = np.frombuffer(raw[at + EXPERT_UP_BYTES + EXPERT_DOWN_BYTES:at + EXPERT_RAW], dtype="<f4")
                self.assertEqual(raw[at + EXPERT_RAW:at + EXPERT_BLOB], bytes(EXPERT_PAD))
                w_up = self.src[f"backbone.layers.{l}.mixer.experts.{e}.up_proj.weight"]
                w_dn = self.src[f"backbone.layers.{l}.mixer.experts.{e}.down_proj.weight"]
                cu, su, gu = X.nvfp4_quantize(w_up)
                cd, sd, gd = X.nvfp4_quantize(w_dn)
                self.assertEqual(up, X.nvfp4_rows(cu, su).tobytes(), f"layer {l} expert {e} up")
                self.assertEqual(down, X.nvfp4_rows(cd, sd).tobytes(), f"layer {l} expert {e} down")
                # tail: {s_up, s_up, s_down, 0} -- both up halves share s_up (native Relu2 splits the rows)
                np.testing.assert_array_equal(tail, np.array([gu, gu, gd, 0.0], dtype=np.float32))
                self.assertGreater(gu, 0)
                self.assertGreater(gd, 0)
                # decoded values are close to the source (a sanity check on the block layout)
                dec_up = nvfp4_block_values(up, FF_EXP, H, float(gu))
                rel = np.linalg.norm(dec_up - w_up) / np.linalg.norm(w_up)
                self.assertLess(rel, 0.25, f"layer {l} expert {e} up relative error {rel}")

    def test_experts_are_the_only_nvfp4_section(self):
        names = self.mf.names()
        self.assertEqual([n for n in names if "expert" in n], ["experts", "experts.layout"])
        self.assertEqual(set(self.meta["experts"]),
                         {"format", "count", "used", "ff", "hidden", "layers", "blob_bytes", "total_bytes", "roles",
                          "layout", "tail"})
        self.assertEqual(self.meta["experts"]["format"], "nvfp4")
        self.assertEqual(self.meta["experts"]["roles"], ["up", "down"])
        self.assertEqual(self.meta["experts"]["blob_bytes"], EXPERT_BLOB)
        self.assertEqual(self.meta["experts"]["total_bytes"], len(MOE_LAYERS) * N_EXP * EXPERT_BLOB)
        self.assertEqual(self.meta["experts"]["layers"], len(MOE_LAYERS))

    def test_checkpoint_and_conversion_records(self):
        cp = self.meta["checkpoint"]
        self.assertEqual(cp["dir"], "ckpt")
        self.assertEqual(cp["experts"]["format"], "nvfp4")
        self.assertEqual(cp["experts"]["count"], N_EXP)
        self.assertEqual(cp["experts"]["ff"], FF_EXP)
        self.assertEqual(cp["experts"]["tail"], "FP32 {s_up, s_up, s_down, 0}")
        self.assertEqual(cp["dense"]["stored <- source"], {"conv": 2, "copy": 16, "f32": 2, "ssm_a": 2, "widen": 14})
        convs = self.meta["conversions"]["tensors"]
        self.assertEqual({c["name"] for c in convs},
                         {s.name for s in N.expected_tensors(self.g) if s.how in ("widen", "ssm_a", "conv")})
        self.assertTrue(all("source_sha256" in c and c["src_type"] == "BF16" for c in convs))
        self.assertFalse(self.meta["conversions"]["compat_bf16"])

    def test_single_file_safetensors_checkpoint(self):
        """A reference-built checkpoint may be one `model.safetensors`; the converter reads it like the shards."""
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td) / "ckpt"
            root.mkdir()
            (root / "config.json").write_text(json.dumps(config()), encoding="utf-8")
            (root / "generation_config.json").write_text(json.dumps({"temperature": 0.7, "eos_token_id": [16, 63]}), encoding="utf-8")
            (root / "README.md").write_text("---\nlicense: other\nlicense_name: openmdw-1.1\nlicense_link: https://openmdw.ai/license/1-1/\n---\n", encoding="utf-8")
            write_tokenizer(root)
            write_safetensors(root / "model.safetensors", self.tens)
            out = pathlib.Path(td) / "single.basalt"
            proc = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out),
                                   "--workers", "1"], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"{proc.stdout}\n{proc.stderr}")
            mf = ModelFile(str(out))
            meta = json.loads(mf.read("meta"))
            self.assertEqual(meta["arch"], "nemotron_h")
            self.assertEqual([s["path"] for s in meta["sources"]], ["model.safetensors"])
            self.assertEqual(len(meta["tensors"]), 36)
            self.assertEqual(len(mf.read("experts")), len(MOE_LAYERS) * N_EXP * EXPERT_BLOB)


class Contract(unittest.TestCase):
    """Pure unit checks of the arch module (no conversion)."""

    def test_geometry_derived_widths(self):
        g = N.Geometry.from_config(config())
        self.assertEqual(g.kinds, ("mamba", "moe", "mamba", "moe", "attention"))
        self.assertEqual(g.mamba_layers, (0, 2))
        self.assertEqual(g.moe_layers, MOE_LAYERS)
        self.assertEqual(g.attention_layers, (4,))
        self.assertEqual(g.expert_blob, EXPERT_BLOB)
        self.assertEqual(g.expert_pad, EXPERT_PAD)
        self.assertEqual(g.experts_total, len(MOE_LAYERS) * N_EXP * EXPERT_BLOB)
        self.assertEqual(g.geometry_kv()[N.P + "layer.kind"], list(g.kinds))

    def test_expected_tensors_cover_contract(self):
        g = N.Geometry.from_config(config())
        specs = N.expected_tensors(g)
        self.assertEqual(len({s.name for s in specs}), len(specs))
        self.assertEqual(len({s.source for s in specs}), len(specs))
        self.assertEqual(len(specs), 36)            # 3 + 3*9 + 2*5 + 1*5
        self.assertEqual(len(N.expert_sources(g)), len(MOE_LAYERS) * N_EXP * 2)
        self.assertEqual(len(specs) + len(N.expert_sources(g)), 52)

    def test_geometry_from_kv_rejects_wrong_position_encoding(self):
        g = N.Geometry.from_config(config())
        kv = dict(g.geometry_kv())
        kv[N.P + "attention.position_encoding"] = "rope"
        with self.assertRaises(S.ConvertError) as ctx:
            N.Geometry.from_kv(kv)
        self.assertIn("NoPE", str(ctx.exception))

    def test_config_rejections(self):
        for patch, needle in (
            ({"hybrid_override_pattern": "MEME-"}, "dense '-' MLP"),
            ({"hidden_size": 100}, "multiples of 64"),
            ({"moe_intermediate_size": 33}, "multiples of 64"),
            ({"tie_word_embeddings": True}, "tie_word_embeddings"),
            ({"mlp_hidden_act": "silu"}, "mlp_hidden_act"),
            ({"attention_bias": True}, "attention_bias"),
            ({"time_step_limit": [0.0, 1.0]}, "time_step_limit"),
            ({"sliding_window": 128}, "sliding_window"),
        ):
            bad = dict(config(), **patch)
            with self.assertRaises(S.ConvertError, msg=str(patch)) as ctx:
                N.Geometry.from_config(bad)
            self.assertIn(needle, str(ctx.exception))

    def test_missing_config_key_fails(self):
        bad = config()
        del bad["ssm_state_size"]
        with self.assertRaises(S.ConvertError) as ctx:
            N.Geometry.from_config(bad)
        self.assertIn("ssm_state_size", str(ctx.exception))

    def test_check_source_rejections(self):
        g = N.Geometry.from_config(config())
        spec = next(s for s in N.expected_tensors(g) if s.name == "blk.0.ssm_in.weight")
        info = (pathlib.Path("x"), 0, "BF16", [SSM_IN, H], H * SSM_IN * 2)
        self.assertEqual(NH._check_source(spec, info), "copy")
        with self.assertRaises(S.ConvertError) as ctx:
            NH._check_source(spec, (pathlib.Path("x"), 0, "BF16", [H, SSM_IN], H * SSM_IN * 2))
        self.assertIn("shape", str(ctx.exception))
        with self.assertRaises(S.ConvertError) as ctx:
            NH._check_source(spec, (pathlib.Path("x"), 0, "F32", [SSM_IN, H], H * SSM_IN * 4))
        self.assertIn("BF16", str(ctx.exception))
        conv = next(s for s in N.expected_tensors(g) if s.how == "conv")
        self.assertEqual(NH._check_source(conv, (pathlib.Path("x"), 0, "BF16", [SSM_CONV_CH, 1, CONV_KERNEL], SSM_CONV_CH * CONV_KERNEL * 2)), "conv")
        a = next(s for s in N.expected_tensors(g) if s.how == "ssm_a")
        self.assertEqual(NH._check_source(a, (pathlib.Path("x"), 0, "BF16", [SSM_HEADS], SSM_HEADS * 2)), "ssm_a")

    def test_layout_text_is_five_columns(self):
        g = N.Geometry.from_config(config())
        text = N.expert_layout_text(g).decode("utf-8").splitlines()
        self.assertTrue(text[0].startswith("# experts nemotron_h v1:"))
        for line in text[1:]:
            self.assertEqual(len(line.split()), 5)


class PreTokenizer(unittest.TestCase):
    def test_registered(self):
        self.assertEqual(TK.PRE_PATTERNS["nemotron_h"], [TK.NEMOTRON_H_SPLIT])
        self.assertIn("nemotron_h", TK.IGNORE_MERGES)
        self.assertEqual(TK.PRE_SOURCES["nemotron_h"], "NEMOTRON_H")
        self.assertTrue(TK.regex.compile(TK.NEMOTRON_H_SPLIT))

    def test_extract_marks_pre_tokenizer_and_ignore_merges(self):
        self.assertEqual(TK.extract_metadata({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "nemotron_h",
                                              "tokenizer.ggml.tokens": list("abcdef"), "tokenizer.ggml.merges": []},
                                             tempfile.mkdtemp())["pre"], "nemotron_h")
        tk = TK.Tokenizer.from_metadata({"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "nemotron_h",
                                         "tokenizer.ggml.tokens": list("abcdef"), "tokenizer.ggml.merges": []})
        self.assertTrue(tk.ignore_merges)

    def test_split_prefers_case_boundaries(self):
        pat = TK.regex.compile(TK.NEMOTRON_H_SPLIT)
        pieces = [m.group(0) for m in pat.finditer("Hello World 1234 don't 你好\n\n")]
        self.assertEqual("".join(pieces), "Hello World 1234 don't 你好\n\n")
        self.assertEqual(pieces[:2], ["Hello", " World"])
        # this checkpoint's regex has no contraction rule and splits digits one by one: " don", "'t"; "1","2","3","4"
        self.assertIn(" don", pieces)
        self.assertIn("'t", pieces)
        self.assertNotIn("don't", pieces)
        self.assertEqual([p for p in pieces if p in "1234"], ["1", "2", "3", "4"])


@unittest.skipUnless((REAL / "tokenizer.json").is_file() and (REAL / "config.json").is_file(),
                     "the real Nemotron-Labs-Cascade-3-30B-A3B checkpoint is not present")
class RealCheckpoint(unittest.TestCase):
    """Read-only checks against the real checkpoint's config/tokenizer (no weights are read)."""

    def test_real_config_geometry_matches_contract(self):
        tc = json.loads((REAL / "config.json").read_text(encoding="utf-8"))
        g = N.Geometry.from_config(tc)
        self.assertEqual(len(g.kinds), 52)
        self.assertEqual(len(g.mamba_layers), 23)
        self.assertEqual(len(g.moe_layers), 23)
        self.assertEqual(len(g.attention_layers), 6)
        self.assertEqual(g.attention_layers, (5, 12, 19, 26, 33, 42))
        self.assertEqual((g.hidden, g.vocab, g.ssm_inner, g.ssm_in_proj, g.ssm_conv_channels, g.ssm_norm_group),
                         (2688, 131072, 4096, 10304, 6144, 512))
        self.assertEqual((g.expert_count, g.expert_used, g.expert_ff, g.shared_ff), (128, 6, 1856, 3712))
        self.assertEqual(g.expert_blob, 5_612_688)
        self.assertEqual(g.experts_total, 16_523_753_472)
        self.assertEqual(len(N.expected_tensors(g)), 355)
        self.assertEqual(len(N.expert_sources(g)), 23 * 128 * 2)
        self.assertTrue(g.geometry_kv()[N.P + "attention.position_encoding"] == "none")

    def test_real_tokenizer_split_is_the_registered_pattern(self):
        tj = json.loads((REAL / "tokenizer.json").read_text(encoding="utf-8"))
        splits = [p["pattern"]["Regex"] for p in tj["pre_tokenizer"]["pretokenizers"] if p["type"] == "Split"]
        self.assertEqual(splits, [TK.NEMOTRON_H_SPLIT])
        self.assertEqual([[p["type"], p.get("use_regex")] for p in tj["pre_tokenizer"]["pretokenizers"]],
                         [["Split", None], ["ByteLevel", False]])
        self.assertTrue(tj["model"].get("ignore_merges"))

    def test_real_metadata_and_tokenizer_extraction(self):
        ck = C.Checkpoint(REAL)
        g = N.Geometry.from_config(ck.config)
        kv = NH.model_kv(ck, "Nemotron-Labs Cascade-3-30B-A3B NVFP4", g)
        self.assertEqual(kv["tokenizer.ggml.pre"], "nemotron_h")
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), 131072)
        self.assertEqual(len(kv["tokenizer.ggml.merges"]), 269443)
        self.assertEqual(kv["tokenizer.ggml.eos_token_id"], 11)
        self.assertEqual(kv["tokenizer.ggml.eos_token_ids"], [2, 11])
        self.assertEqual(kv["tokenizer.chat_protocol"], "nemotron")
        self.assertGreater(len(kv["tokenizer.chat_template"]), 1000)
        with tempfile.TemporaryDirectory() as td:
            cfg = TK.extract_metadata(kv, pathlib.Path(td))
            self.assertEqual(cfg["pre"], "nemotron_h")
            names = sorted(p.name for p in (pathlib.Path(td) / "tokenizer").iterdir())
            self.assertEqual(names, ["chat_template.jinja", "merges.txt", "token_type.json", "tokenizer.json", "vocab.json"])
            tk = TK.Tokenizer.from_metadata(kv)
            self.assertTrue(tk.ignore_merges)
            # a few round trips through the real 131k vocabulary
            for s in ("Hello, world!", "  leading and trailing  ", "def f(x):\n\treturn x  # comment\n",
                      "\u4f60\u597d\uff0c\u4e16\u754c", "don't I'll we're 123456", "<|im_start|>user\nhi<|im_end|>"):
                ids = tk.encode(s)
                self.assertEqual(tk.decode(ids), s)

    def test_real_plan_covers_every_tensor(self):
        ck = C.Checkpoint(REAL)
        plan = NH.Plan(ck)
        self.assertEqual(len(plan.order), 355)
        self.assertEqual(len(plan.tensors) + 23 * 128 * 2, len(ck.t))
        self.assertEqual(set(ck.t), {s.source for s in N.expected_tensors(plan.g)} | set(plan.experts.sources))

    def test_tokenizer_files_match_nemotron_tokenizer_builder(self):
        """The converter's tokenizer/ files are byte-identical to tools/nemotron_tokenizer.py's builder."""
        try:
            import nemotron_tokenizer as NT
        except ImportError:
            self.skipTest("tools/nemotron_tokenizer.py is not present")
        ck = C.Checkpoint(REAL)
        kv = NH.model_kv(ck, "x", N.Geometry.from_config(ck.config))
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            TK.extract_metadata(kv, pathlib.Path(a))
            NT.write_pack_tokenizer(REAL, pathlib.Path(b))
            fa = sorted(p.name for p in (pathlib.Path(a) / "tokenizer").iterdir())
            fb = sorted(p.name for p in (pathlib.Path(b) / "tokenizer").iterdir())
            self.assertEqual(fa, fb)
            for name in fa:
                self.assertEqual((pathlib.Path(a) / "tokenizer" / name).read_bytes(),
                                 (pathlib.Path(b) / "tokenizer" / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
