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


def test_mtp_comparison_rejects_changed_text_even_at_same_length():
    runs = {}
    for name in ("a1", "b1", "b2", "a2"):
        rows = [dict(test="tg " + test, tokens=100, token_ids_sha256="a", ms_per_window=10,
                     tokens_per_window=2, decode_ms=500, tok_s=200) for test in ("conv", "struct", "prose")]
        if name.startswith("b"):
            rows[0].update(token_ids_sha256="b", tok_s=400, decode_ms=250)
            rows[1].update(tok_s=250, decode_ms=400)
        runs[name] = dict(power_limit="300 W", model="qwen4", results=rows, lossy=[], engine_info={"expert_slots": "5600"})
    result = perf.compare(runs)
    assert result["tg conv"]["speedup_pct"] is None
    assert result["tg struct"]["speedup_pct"] == 25
    assert result["tg struct"]["adaptive"]["ms_per_token"] == 4
    assert result["tg prose"]["speedup_pct"] == 0
