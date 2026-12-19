from pathlib import Path

import pytest

from stralith.loop import options
from stralith.verify import confirm_backend


@pytest.mark.parametrize("depth,drafter", [(0, "mtp"), (3, "mtp"), (2, "dmtp")])
def test_bad_mode_is_refused(tmp_path, depth, drafter):
    with pytest.raises(ValueError):
        options(tmp_path, depth, drafter)


def test_wrong_checkpoint_is_refused_before_launch(tmp_path):
    path = tmp_path / "wrong.safetensors"
    path.with_suffix(".json").write_text("{}")
    with pytest.raises(ValueError, match="checksum mismatch"):
        options(tmp_path, 2, "mtp", path)


def test_modes_have_separate_cache_roots(tmp_path, monkeypatch):
    import os
    from hashlib import sha256
    from stralith import loop

    path = tmp_path / "test.safetensors"
    for suffix in loop.DIGESTS:
        path.with_suffix(suffix).write_bytes(b"test")
        monkeypatch.setitem(loop.DIGESTS, suffix, sha256(b"test").hexdigest())
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, "original")
    roots = set()
    for depth in (1, 2):
        for drafter in ("mtp", "dflash2"):
            flags = options(tmp_path, depth, drafter, path)
            assert flags == ["--loop-adapter", str(path), "--loop-passes", str(depth), "--drafter", drafter]
            assert os.environ["HOME"] == os.environ["USERPROFILE"]
            roots.add(Path.home())
    assert len(roots) == 4


def test_mismatched_native_execution_fails():
    profile = {"loop": 2, "drafter": "mtp"}
    log = ("loop adapter v3, T=2 of 3 trained\nstralith mtp: draft layer loaded\n"
           + "128 generated in 800 ms, drafts accepted 65 of 80\n" * 3)
    assert confirm_backend(log, profile)["accepted"] == 195
    for wrong in ("", log.replace("T=2", "T=1"), log.replace("mtp", "dflash2"),
                  log.replace("65 of", "0 of")):
        with pytest.raises(RuntimeError):
            confirm_backend(wrong, profile)
