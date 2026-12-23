"""Generate the tiny synthetic `nemotron_h` .basalt pack for engine/adapter tests and dev.

    python3 tools/convert/nemotron_h_tiny_pack.py [out.basalt] [--checkpoint DIR] [--workers N] [--name NAME]

By default the pack is built from the reference fixture `logs/tiny-nemotron-hf` (written by
`python tools/nemotron_reference.py generate-tiny`, seed 20261223: 5 layers `MEME*` — 2 Mamba2, 2 ReLU² MoE, 1 NoPE
attention — hidden 128, vocab 64, attention heads 2 / kv 1 / head_dim 128, Mamba 4 heads × 16 / state 8 / groups 2 /
conv 4, 4 routed experts of width 64 (top 2) + 1 shared expert of width 64), so the pack and the reference's
`oracle_nvfp4.json` describe the same weights. `--checkpoint DIR` picks another directory of the same shape.

Without `--checkpoint` and without `logs/tiny-nemotron-hf`, it falls back to the built-in `test_nemotron_h.make_mini`
fixture (same geometry, its own seed 3 weights; no reference oracle for those). `--keep-checkpoint DIR` writes that
built-in fixture to DIR for parity tests.

The fixture is a geometry/section fixture, not a quality model: the 64-token tokenizer is not byte-complete and the
weights are random. Every section of a real pack is present (tokenizer/*, gguf, experts, experts.layout, meta) and is
produced by the same converter (`convert.py --checkpoint`). Default out: `logs/nemotron_h_tiny.basalt` under the
repository root.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DEFAULT_REFERENCE = ROOT / "logs" / "tiny-nemotron-hf"
for _p in (str(HERE), str(HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import test_nemotron_h as T  # noqa: E402  (the fixture lives beside the converter so the two cannot drift)
from model_file import ModelFile  # noqa: E402


def build(out: str, checkpoint: str | None = None, keep_checkpoint: str | None = None, workers: int = 2,
          name: str = "Nemotron-Tiny") -> pathlib.Path:
    """Write the tiny checkpoint (reference fixture or built-in) and convert it to `out`; returns the pack path."""
    out = pathlib.Path(out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    if checkpoint is None and DEFAULT_REFERENCE.is_dir() and not keep_checkpoint:
        checkpoint = str(DEFAULT_REFERENCE)
    if checkpoint is not None:
        ckpt = pathlib.Path(checkpoint).resolve()
        if not (ckpt / "config.json").is_file():
            raise SystemExit(f"{ckpt}: not a checkpoint directory (no config.json)")
    else:
        if keep_checkpoint:
            ckpt = pathlib.Path(keep_checkpoint).resolve()
            ckpt.mkdir(parents=True, exist_ok=True)
        else:
            tmp = tempfile.TemporaryDirectory()
            ckpt = pathlib.Path(tmp.name) / "ckpt"
        T.make_mini(ckpt)
    try:
        proc = subprocess.run(
            [sys.executable, str(HERE / "convert.py"), "--checkpoint", str(ckpt), "--out", str(out),
             "--workers", str(workers), "--name", name, "--force"],
            capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise SystemExit(f"conversion failed:\n{proc.stdout}\n{proc.stderr}")
    finally:
        if tmp is not None:
            tmp.cleanup()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out", nargs="?", default=str(ROOT / "logs" / "nemotron_h_tiny.basalt"),
                    help="the pack to write (default logs/nemotron_h_tiny.basalt)")
    ap.add_argument("--checkpoint", metavar="DIR",
                    help="the tiny HF checkpoint to convert (default logs/tiny-nemotron-hf when present, else the "
                         "built-in test_nemotron_h fixture)")
    ap.add_argument("--keep-checkpoint", metavar="DIR",
                    help="write the built-in test_nemotron_h fixture here instead of using the reference directory")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--name", default="Nemotron-Tiny")
    a = ap.parse_args(argv)
    if a.checkpoint and a.keep_checkpoint:
        ap.error("--checkpoint and --keep-checkpoint are alternatives")
    using_reference = a.checkpoint is None and a.keep_checkpoint is None and DEFAULT_REFERENCE.is_dir()
    out = build(a.out, a.checkpoint, a.keep_checkpoint, a.workers, a.name)
    m = ModelFile(str(out))
    meta = json.loads(m.read("meta"))
    g = meta["geometry"]
    print(f"tiny nemotron_h pack -> {out} ({out.stat().st_size} bytes)")
    print("checkpoint:", meta["checkpoint"]["dir"])
    print("sections:", ", ".join(m.names()))
    print("geometry: arch=%s block_count=%s embedding_length=%s pattern=%s expert_count=%s expert_used=%s "
          "head_dim=%s layer.kind=%s" % (meta["arch"], g["block_count"], g["embedding_length"],
                                         g["hybrid_override_pattern"], g["expert_count"], g["expert_used_count"],
                                         g["attention.key_length"], g["layer.kind"]))
    print("experts.layout:\n" + m.read("experts.layout").decode("utf-8").rstrip())
    if a.checkpoint:
        print(f"source checkpoint: {pathlib.Path(a.checkpoint).resolve()}")
    elif a.keep_checkpoint:
        print(f"built-in source checkpoint kept at {pathlib.Path(a.keep_checkpoint).resolve()}")
    elif using_reference:
        print(f"source checkpoint: {DEFAULT_REFERENCE} (reference fixture, seed 20261223; no checkpoint copied)")
    else:
        print("source checkpoint: built-in test_nemotron_h fixture (pass --keep-checkpoint DIR to keep it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
