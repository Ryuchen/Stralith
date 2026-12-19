import json

from stralith.catalog import scan
from tools.model_file import ModelWriter


def test_scan_checks_headers_architecture_and_required_sections(tmp_path):
    def pack(name, arch, extra=()):
        writer = ModelWriter(str(tmp_path / name))
        writer.add_bytes("meta", json.dumps({"gguf_kv": {"general.architecture": arch}}).encode())
        for part in ("gguf", "dense", "experts", *extra):
            writer.add_bytes(part, b"fixture")
        writer.close()

    complete = ("mtp/dense", "mtp/experts", "vision/mmproj")
    pack("valid.basalt", "qwen4exp", complete)
    pack("wrong.basalt", "other", complete)
    pack("no-draft.basalt", "qwen4exp")
    (tmp_path / "partial.basalt").write_bytes(b"BASALTMF")
    (tmp_path / "ignored.txt").touch()
    found = list(scan(tmp_path, "mtp", True))
    assert found == [{"path": str(tmp_path / "valid.basalt"), "bytes": (tmp_path / "valid.basalt").stat().st_size}]
    assert not list(scan(tmp_path, "dflash2", False))
    assert len(list(scan(tmp_path, "none", False))) == 2
