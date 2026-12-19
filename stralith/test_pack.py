"""A converted NVIDIA pack contains MTP sections but no DFlash 2 weights."""
from unittest.mock import Mock

import pytest

from serve import config_check
from tools import model_file


@pytest.fixture
def pack(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from stralith import __main__ as launcher
    binary = tmp_path / "stralith.exe"
    monkeypatch.setattr(launcher, "BIN", binary)
    weights = tmp_path / "model.basalt"
    for path in (binary, binary.with_name("stralith-vision.exe"), weights):
        path.touch()
    sections = {"vision/mmproj", "experts", "dense", "mtp/dense", "mtp/experts"}
    monkeypatch.setattr(launcher, "check_runtime", lambda _: None)
    monkeypatch.setattr(model_file, "ModelFile", lambda _: Mock(names=lambda: sections))
    monkeypatch.setattr(config_check, "problems", lambda *_: [])
    model = {"model": str(weights), "vision": "cpu", "drafter": "mtp"}
    return launcher, model, binary, sections


def test_mtp_pack_needs_no_dflash2(pack):
    launcher, model, binary, _ = pack
    launcher.check(model, binary)
    with pytest.raises(ValueError, match="dflash2"):
        launcher.check(model, binary, drafter="dflash2")


def test_override_checks_only_the_selected_drafter(pack):
    launcher, model, binary, sections = pack
    sections.remove("mtp/experts")
    sections.add("dflash2")
    with pytest.raises(ValueError, match="mtp/experts"):
        launcher.check(model, binary)
    launcher.check(model, binary, drafter="dflash2")
