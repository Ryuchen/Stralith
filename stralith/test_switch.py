import json
from threading import Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from stralith.switch import OFF, control, replace_worker, settings


def service():
    engine = SimpleNamespace(ctl=Lock(), batch=8, alive=lambda: True, asleep=False,
                             unload=Mock(), spawn=("engine", [], None, "log", {}))
    return SimpleNamespace(engine=engine, loading=False, external_sleep=False, status={}, live_reqs={},
                           fifo=Lock(), status_lock=Lock(), ensure_loaded=Mock(), loaded=lambda: True)


@pytest.mark.parametrize("busy", ["queued", "busy", "live", "ctl", "fifo", "loading"])
def test_busy_rejected_before_disruption(busy):
    svc = service()
    if busy == "live":
        svc.live_reqs[1] = True
    elif busy == "ctl":
        svc.engine.ctl.acquire()
    elif busy == "fifo":
        svc.fifo.acquire()
    elif busy == "loading":
        svc.loading = True
    else:
        svc.status[busy] = 1
    assert replace_worker(svc, (), OFF)[0] == 409
    svc.engine.unload.assert_not_called()


def test_failed_switch_restores_original_spawn():
    svc = service()
    old = svc.engine.spawn
    svc.ensure_loaded.side_effect = [RuntimeError("failed"), None]
    assert replace_worker(svc, (), OFF)[0] == 503
    assert svc.engine.spawn == old
    assert svc.ensure_loaded.call_count == 2
    assert not svc.fifo.locked() and not svc.engine.ctl.locked()
    assert not hasattr(svc, "stralith_profile")


def test_stale_and_repeated_requests(monkeypatch):
    svc = service()
    monkeypatch.setenv("STRALITH_PROFILE", json.dumps(OFF))
    monkeypatch.setenv("STRALITH_DRAFTER", "mtp")
    assert control(svc, {"profile": OFF, "previous": "wrong"})[0] == 409
    assert control(svc, {"profile": OFF, "previous": "off"})[1]["status"] == "unchanged"
    svc.engine.unload.assert_not_called()


def test_invalid_cache_never_loaded(tmp_path):
    profile = dict(OFF, digest="../outside", count=1)
    with pytest.raises(ValueError):
        settings(tmp_path, "mtp", profile)
    profile["digest"] = "a" * 64
    home = tmp_path / ("lora-mtp-" + profile["digest"])
    home.mkdir()
    (home / "weights.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="mismatch"):
        settings(tmp_path, "mtp", profile)
