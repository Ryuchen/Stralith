"""PEFT to Stralith's immutable, per-process QSA residuals."""
import hashlib
import json
import math
import os
import re
import struct
import tempfile

import numpy as np
from safetensors import deserialize, SafetensorError

TARGET = re.compile(r"(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?"
                    r"layers\.(\d+)\.self_attn\.([qkvo])_proj\.lora_([AB])\.weight")
SHAPES = {"q": (2048, 8192), "k": (2048, 512), "v": (2048, 512), "o": (4096, 2048)}


def matrix(tensor, shape):
    kind = tensor["dtype"]
    if tuple(tensor["shape"]) != shape or kind not in ("F32", "F16", "BF16"):
        raise ValueError(f"Expected FP32/FP16/BF16 {shape}, got {kind} {tensor['shape']}")
    if kind == "BF16":
        x = (np.frombuffer(tensor["data"], "<u2").astype("<u4") << 16).view("<f4")
    else:
        x = np.frombuffer(tensor["data"], "<f4" if kind == "F32" else "<f2").astype("<f4")
    if not np.isfinite(x).all():
        raise ValueError("Non-finite LoRA weight")
    return x.reshape(shape)


def pack(directory, scale, *, zh=None):
    from .zhstyle import SHA
    config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("Expected bias-free PEFT LORA")
    for key in ("use_dora", "fan_in_fan_out", "modules_to_save",
                "layer_replication", "lora_bias", "alora_invocation_tokens", "use_qalora", "target_parameters"):
        if config.get(key):
            raise ValueError(f"Unsupported LoRA option: {key}")
    path = directory / "adapter_model.safetensors"
    if path.stat().st_size > 80 << 20:
        raise ValueError("Adapter exceeds the rank-64 size limit")
    raw = path.read_bytes()
    is_zh = hashlib.sha256(raw).hexdigest() == SHA
    if is_zh:
        if zh is None or hashlib.sha256((directory / "adapter_config.json").read_bytes()).hexdigest() != "01f1408323c95de51dd46483431e52a6bc4ebb83a5c561bad25d3f5adf84133e":
            raise ValueError("Expected verified ZhStyle configuration")
    elif config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("Custom rank/alpha patterns require the verified ZhStyle adapter")
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if type(rank) is not int or not 1 <= rank <= 64:
        raise ValueError("Expected rank 1..64")
    if type(alpha) not in (float, int) or not math.isfinite(alpha) or not math.isfinite(scale):
        raise ValueError("Expected finite LoRA alpha and scale")
    factor = scale * alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
    try:
        tensors = deserialize(raw)
    except SafetensorError as exc:
        raise ValueError(f"Invalid adapter: {exc}") from exc
    if is_zh:
        zh.update(tensors)
        tensors = [(name, t) for name, t in tensors if ".self_attn." in name]
    pairs = {}
    for name, tensor in tensors:
        match = TARGET.fullmatch(name)
        if not match or int(match[1]) not in range(3, 40, 4):
            raise ValueError(f"Unsupported QSA target: {name}")
        layer, proj, side = int(match[1]), match[2], match[3]
        pair = pairs.setdefault((layer, proj), {})
        if side in pair:
            raise ValueError(f"Duplicate target: {name}")
        inputs, outputs = SHAPES[proj]
        pair[side] = matrix(tensor, (rank, inputs) if side == "A" else (outputs, rank))
    if not pairs:
        raise ValueError("Empty LoRA")
    data = bytearray(struct.pack("<4sI", b"LRA1", len(pairs)))
    for (layer, proj), pair in sorted(pairs.items()):
        if pair.keys() != {"A", "B"}:
            raise ValueError(f"Incomplete LoRA pair: layer {layer} {proj}")
        data.extend(struct.pack("<III", layer, "qkvo".index(proj), rank))
        data.extend(pair["A"].tobytes())
        with np.errstate(over="ignore", invalid="ignore"):
            bt = pair["B"].T * np.float32(factor)
        if not np.isfinite(bt).all():
            raise ValueError("LoRA scaling overflow")
        data.extend(bt.tobytes())
    return data, len(pairs)


def activate(state, directory, scale, drafter):
    from .zhstyle import SHA, overlay
    zh = {}
    data, count = pack(directory, scale, zh=zh)
    digest = hashlib.sha256((SHA.encode() if zh else b"") + struct.pack("<d", scale) + data).hexdigest()
    home = state / f"lora-{drafter}-{digest}"
    home.mkdir(parents=True, exist_ok=True)
    if zh:
        print("ZhStyle | preparing 190 GDN, shared expert and router projections", flush=True)
        overlay(home, zh, scale)
    path = home / "weights.bin"
    with tempfile.NamedTemporaryFile(dir=home, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)
    os.environ.update(HOME=str(home), USERPROFILE=str(home), STRALITH_LORA=str(path))
    print(f"LoRA {digest[:12]} | {count} projections | scale {scale}", flush=True)
    return {"zhstyle": bool(zh), "digest": digest, "count": count, "scale": scale}
