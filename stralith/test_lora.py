import json
import os
import struct

import numpy as np
import pytest
from safetensors.numpy import save_file

from stralith.lora import activate, matrix, pack


def fixture(path, *, layer=3, complete=True, **options):
    cfg = dict(peft_type="LORA", r=2, lora_alpha=4)
    cfg.update(options)
    (path / "adapter_config.json").write_text(json.dumps(cfg))
    key = f"base_model.model.model.language_model.layers.{layer}.self_attn.k_proj.lora_"
    tensors = {key + "A.weight": np.ones((2, 2048), np.float16)}
    if complete:
        tensors[key + "B.weight"] = np.arange(1024, dtype=np.float32).reshape(512, 2)
    save_file(tensors, path / "adapter_model.safetensors")


def test_scaling_and_layout(tmp_path):
    fixture(tmp_path)
    data, count = pack(tmp_path, 0.25)
    assert count == 1
    assert struct.unpack_from("<4sIIII", data) == (b"LRA1", 1, 3, 1, 2)
    x = np.frombuffer(data, "<f4", offset=20)
    assert np.all(x[:4096] == 1)
    np.testing.assert_array_equal(x[4096:].reshape(2, 512), np.arange(1024).reshape(512, 2).T / 2)


@pytest.mark.parametrize("bad", [{"layer": 2}, {"complete": False}, {"use_dora": True},
                                  {"r": 65}, {"r": 4}, {"lora_alpha": float("nan")}])
def test_reject_invalid(tmp_path, bad):
    fixture(tmp_path, **bad)
    with pytest.raises(ValueError):
        pack(tmp_path, 1)


def test_bf16():
    value = matrix({"dtype": "BF16", "shape": [1, 2], "data": struct.pack("<HH", 0x3f80, 0xc000)}, (1, 2))
    np.testing.assert_array_equal(value, [[1, -2]])


def test_cache_isolation(tmp_path, monkeypatch):
    for key in ("HOME", "USERPROFILE", "STRALITH_LORA"):
        monkeypatch.setenv(key, "")
    fixture(tmp_path)
    def home(scale, drafter="mtp"):
        activate(tmp_path, tmp_path, scale, drafter)
        return os.environ["HOME"]
    first = home(1)
    assert home(1) == first
    assert len({first, home(0), home(1, "dflash2")}) == 3
    fixture(tmp_path, layer=7)
    assert home(1) != first
