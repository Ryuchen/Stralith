import json
from pathlib import Path

from stralith import perf


def test_abba(monkeypatch, tmp_path):
    commands = []

    def run(args, stdout, **kwargs):
        if "--hardware" in args:
            return
        commands.append(args)
        stdout.write(json.dumps(dict(engine_info={"expert_slots": "5600"},
                                     results=[dict(test="tg conv", tok_s=123),
                                              dict(test="pp2048", engine_tok_s=456)])).encode())
        (Path(args[-1]) / "engine.log").write_text("stralith GPU stages\ndm_wait over 200 windows")

    monkeypatch.setattr(perf.subprocess, "run", run)
    perf.native(Path("bin/basalt.exe"), {"model": "fixture"}, tmp_path)
    assert [a[a.index("--prefill-cpu-share")+1] for a in commands] == ["0.45", "0", "0", "0.45", "0.45"]
    assert all(a[a.index("--expert-cache")+1] == "5600" for a in commands)
    assert all("--profile" not in a for a in commands[:-1])
    assert "--profile" in commands[-1] and "-p" not in commands[-1]
    assert json.loads((tmp_path / "rates.json").read_text())["a1"] == {"tg conv": 123, "pp2048": 456}


def test_summary_excludes_warmup_and_prefill():
    row = dict(first=2, end=3, ttft_ms=12)
    data = dict(groups=[dict(name="warmup", requests=[row], aggregate_tps=900),
                        dict(name="solo0", requests=[row], aggregate_tps=100),
                        dict(name="parallel4", requests=[row]*4, aggregate_tps=300)],
                columns=["time", "busy", "missing"], samples=[[1, 11, None], [2.5, 99, None], [4, 4, None]])
    result = perf.api_summary(data)
    assert result["device_means"] == {"busy": 99}
    assert result["solo_e2e_tps"] == 100 and result["parallel4_e2e_tps"] == 300
