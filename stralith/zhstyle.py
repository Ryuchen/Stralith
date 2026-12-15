"""Build the 190 non-QSA projections from local official BF16 slices."""
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np
from tools.model_file import ModelFile

DIST = Path("G:/Basalt/dist")
ADAPTER = DIST / "zhstyle-merge-850b985-0cc522d"
SOURCE = DIST / "zhstyle-official-e45bb952-0cc522d"
BASE = SOURCE / "Qwen4-35B-A3B-Official-header-repaired.basalt"
SHA = "6f3ed54abfe8e05bd7c446a982c5a405585a7e76b5ed7c308306603cd924e3cc"
MODULES = {"linear_attn.out_proj": ("ssm_out", 32, 16),
           "mlp.gate": ("ffn_gate_inp", 16, 32),
           "mlp.shared_expert.gate_proj": ("ffn_gate_shexp", 64, 64),
           "mlp.shared_expert.up_proj": ("ffn_up_shexp", 64, 64),
           "mlp.shared_expert.down_proj": ("ffn_down_shexp", 64, 64)}


def base_tensor(name, index, ranges, shape):
    shard = index[name]
    if shard not in ranges:
        files = []
        for path in SOURCE.glob(shard + ".*.bin"):
            lo, hi = map(int, path.suffixes[-2][1:].split("-"))
            files.append((lo, hi + 1, path))
        header = (SOURCE / (shard + ".0-262143.bin")).read_bytes()
        start = 8 + struct.unpack_from("<Q", header)[0]
        ranges[shard] = start, json.loads(header[8:start]), files
    start, header, files = ranges[shard]
    item = header[name]
    if item["dtype"] != "BF16" or tuple(item["shape"]) != shape:
        raise ValueError(f"BF16 shape mismatch for {name}")
    a, b = (start + i for i in item["data_offsets"])
    for lo, hi, path in files:
        if lo <= a < b <= hi:
            with path.open("rb") as f:
                f.seek(a - lo)
                bits = np.fromfile(f, "<u2", (b - a) // 2)
            return (bits.astype("<u4") << 16).view("<f4").reshape(shape)
    raise ValueError(f"Missing cached BF16 range for {name}")


def encode(x, router):
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite ZhStyle projection")
    if router:
        u = x.view("<u4")
        return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes(), b""
    scales = np.max(np.abs(x), axis=1) / np.float32(127)
    codes = np.clip(np.rint(x / np.where(scales > 0, scales, 1)[:, None]), -127, 127)
    return codes.astype("i1").tobytes(), scales.tobytes()


def overlay(home, tensors, scale):
    from .lora import matrix
    model = ModelFile(str(BASE))
    if model.sections["meta"][2].hex() != "2b6e2668d86e1b56a2283db246a4cba0a39f7df1cd8d3c0419476c11cb08e51e":
        raise ValueError("Expected unmerged official Qwen4 base")
    destination = home / "overlay-v1"
    if not destination.exists():
        index = json.loads((SOURCE / "model.safetensors.index.json").read_bytes())["weight_map"]
        ranges = {}
        records = json.loads(model.read("meta"))["dense_i8"]["tensors"]
        routers = {s[0]: int(s[5]) for line in model.read("dense.index").decode().splitlines()
                   if (s := line.split()) and s[0].endswith(".ffn_gate_inp.weight")}
        heads = np.arange(32)
        order = (((heads % 16) * 2 + heads // 16)[:, None] * 128 + np.arange(128)).ravel()
        with tempfile.TemporaryDirectory(dir=home) as tmp:
            out = Path(tmp) / "sections"
            out.mkdir()
            count = 0
            for section in ("dense", "dense_i8"):
                router = section == "dense"
                data = bytearray(model.read(section))
                for l in range(40):
                    for kind, (key, rank, alpha) in MODULES.items():
                        if (kind == "mlp.gate") != router or (key == "ssm_out" and l % 4 == 3):
                            continue
                        name = f"model.language_model.layers.{l}.{kind}"
                        prefix = "base_model.model." + name + ".lora_"
                        target = f"blk.{l}.{key}.weight"
                        rec = {} if router else records[target]
                        rows, cols = (256, 2048) if router else (rec["out"], rec["in"])
                        a = matrix(tensors[prefix + "A.weight"], (rank, cols))
                        b = matrix(tensors[prefix + "B.weight"], (rows, rank))
                        x = base_tensor(name + ".weight", index, ranges, (rows, cols))
                        offset = routers[target] if router else rec["offset"]
                        # The GDN pack groups value heads by key head.
                        def packed(values):
                            return encode(values[:, order] if key == "ssm_out" else values, router)
                        codes, scales = packed(x)
                        so = rec.get("scales_offset", 0)
                        if data[offset:offset+len(codes)] != codes or data[so:so+len(scales)] != scales:
                            raise ValueError(f"Official weight mismatch for {target}")
                        codes, scales = packed(x + (b @ a) * np.float32(scale * alpha / rank))
                        data[offset:offset+len(codes)] = codes
                        data[so:so+len(scales)] = scales
                        count += 1
                (out / section).write_bytes(data)
                del data
            if count != 190:
                raise ValueError("Incomplete ZhStyle overlay")
            out.rename(destination)
    os.environ.update(STRALITH_BASE=str(BASE), STRALITH_OVERLAY=str(destination))
