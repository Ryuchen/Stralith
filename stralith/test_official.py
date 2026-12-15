import json
from pathlib import Path

import pytest

from stralith import official


def test_native_protocol():
    args = official.perf.native_args(Path("bench"), {"model": "fixture"})
    for key, value in (("--seed", "42"), ("--spec", "8"), ("--expert-cache", "5600"),
                       ("--prefill-cpu-share", "0.45"), ("-p", "2048,16384")):
        assert args[args.index(key) + 1] == value
    assert official.engine("stock1") == official.STOCK / "bin/basalt.exe"
    assert not official.options("stock2") and not official.options("default1")
    assert official.options("combined1") == ["--exp", official.perf.COMBINED]


def test_api_comparison_skips_changed_output(monkeypatch, tmp_path):
    monkeypatch.setattr(official, "digest", lambda _: "test")
    for name in official.API_ORDER:
        folder = tmp_path / ("api-" + name)
        folder.mkdir()
        request = dict(sha256="same", tokens=100, prompt_tokens=20, seconds=2, ttft_ms=120)
        groups = []
        for key in ("solo0", "solo1", "solo2", "solo3", "parallel4", "records80", "records640"):
            rows = [request.copy() for _ in range(4 if key == "parallel4" else 1)]
            if key == "parallel4" and name == "stock2":
                rows[-1]["sha256"] = "different"
            groups.append(dict(name=key, requests=rows, aggregate_tps=125 if name.startswith("combined") else 100))
        report = dict(groups=groups, engine=["5600 in the GPU cache"], profile=dict(sha256="test"))
        (folder/"api.json").write_text(json.dumps(report))
        (folder/"fixed.json").write_text(json.dumps(dict(copy=request, sequence=request)))
    metrics = official.api_metrics(tmp_path)
    assert metrics["solo"]["speedup_pct"] == pytest.approx(25)
    assert metrics["parallel4"]["matched"] == 3
    assert metrics["parallel4"]["speedup_pct"] is None
    assert metrics["copy"]["stock"]["tok_s"] == 50
