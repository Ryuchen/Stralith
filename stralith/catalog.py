"""Inspect local model packs without loading their tensors or importing model code."""
import json
from pathlib import Path
import struct
import sys

from tools.model_file import ModelFile


def scan(directory: Path, drafter: str, vision: bool):
    required = {"meta", "gguf", "dense", "experts"}
    if drafter == "mtp":
        required.update(("mtp/dense", "mtp/experts"))
    if drafter == "dflash2":
        required.add("dflash2")
    if vision:
        required.add("vision/mmproj")
    for path in sorted(directory.iterdir(), key=lambda p: p.name.casefold()):
        if path.suffix.lower() != ".basalt" or not path.is_file():
            continue
        try:
            pack = ModelFile(str(path))
            if not required.issubset(pack.names()) or pack.section("meta")[1] > 64 << 20:
                continue
            if any(not pack.section(section)[1] for section in required):
                continue
            meta = json.loads(pack.read("meta"))
            if meta.get("gguf_kv", {}).get("general.architecture") != "qwen4exp":
                continue
            yield {"path": str(path), "bytes": sum(pack.part_bytes)}
        except (OSError, ValueError, struct.error, AttributeError, IndexError, KeyError, TypeError, RecursionError):
            continue


if __name__ == "__main__":
    print(json.dumps(list(scan(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == "vision"))))
