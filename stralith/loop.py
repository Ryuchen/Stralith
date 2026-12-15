"""Pinned Qwen4 recurrent-depth backend. Never silently switch to the stock engine."""
from hashlib import file_digest
import os
from pathlib import Path

ADAPTER = Path("G:/Basalt/models/adapters/qwen4-loop-7b08957d/ckpt_best_alesha_v3.safetensors")
DIGESTS = {
    ".json": "c5c8f6f8e7a11d5189907bad32c18eab99f6aa59c918f5f86c9235837a5f1d1f",
    ".safetensors": "cd1328a223cf9e8b30da5f44c8b051d909de5a1e7e6abf6f1cc3fb963c968494",
}


def options(state, passes, drafter, adapter=ADAPTER):
    if passes not in (1, 2) or drafter not in ("mtp", "dflash2"):
        raise ValueError("Use one or two passes with mtp or dflash2")
    for suffix, digest in DIGESTS.items():
        path = adapter.with_suffix(suffix)
        with path.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Adapter checksum mismatch: {path}")
    home = state / f"loop-{passes}-{drafter}"
    home.mkdir(parents=True, exist_ok=True)
    os.environ.update(HOME=str(home), USERPROFILE=str(home))
    return ["--loop-adapter", str(adapter), "--loop-passes", str(passes), "--drafter", drafter]


def validate(binary, config, extra):
    from serve.config import build_parser, check_engine_flags, engine_flags_of, model_settings
    from serve.engine.vision import model_plan
    flags = engine_flags_of(str(binary))
    if not flags:
        raise RuntimeError(f"Could not query flags of {binary}")
    argv = ["--config", str(config), "--engine-bin", str(binary), *extra]
    a, _, file_args, cli_args = model_settings(build_parser(), argv)[0]
    words = file_args + cli_args
    check_engine_flags(words, flags, "Loop")
    model_plan(str(binary), a.model, a.gpu, words, a.gpu_mode, a.gpu_share)
