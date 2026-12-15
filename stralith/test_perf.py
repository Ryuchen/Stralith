import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from stralith import perf


RESIDENT = dict(expert_slots="5600", spill_experts="0", pool_workers="6", spec="8",
                expert_cache_mib="9451", ram_experts_mib="9214")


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


@pytest.mark.parametrize("experiment,flag,key", [
    ("compare_moe", "stralith_rows=1", "selective_rows"),
    ("compare_nvfp4", "stralith_nvfp4=1", "nvfp4_tiles"),
    ("compare_proj", "stralith_proj=1", "fused_proj"),
    ("compare_mtp", "stralith_mtp=1", "adaptive"),
])
def test_experiment_abba(monkeypatch, tmp_path, experiment, flag, key):
    commands = []
    (tmp_path / "basalt-v05.exe").touch()
    digest = Mock()
    digest.hexdigest.return_value = "ce8c2b8314e71232918b0c1d2789fa567667181c06933ccb3b9da85222ee5697"
    monkeypatch.setattr(perf, "file_digest", lambda *_: digest)

    def run(args, stdout, **kwargs):
        if "--hardware" in args:
            return
        commands.append(args)
        rows = [dict(test="tg " + t, tokens=50, token_ids_sha256="abc", ms_per_window=8,
                     tokens_per_window=2, decode_ms=200, tok_s=250) for t in ("conv", "struct", "prose")]
        stdout.write(json.dumps(dict(power_limit="300 W", model="qwen4", lossy=[],
                                     engine_info=RESIDENT, results=rows)).encode())
        log = "5600 in the GPU cache, file (SSD) 0.0 GiB"
        if "stralith_rows=1" in args:
            log += "\nstralith: selective CPU rows enabled"
        if "stralith_nvfp4=1" in args:
            log += "\nstralith: NVFP4 short tiles enabled"
        if "stralith_proj=1" in args:
            log += "\nstralith: GDN fused output enabled\nstralith: paired KV enabled\nstralith: QSA direct Q8 enabled"
        if "stralith_mtp=1" in args:
            log += "\nstralith: adaptive MTP enabled (solo)"
        (args[-1] / "engine.log").write_text(log)

    monkeypatch.setattr(perf.subprocess, "run", run)
    binary = tmp_path / "basalt.exe"
    perf.native(binary, {"model": "fixture"}, tmp_path, **{experiment: True})
    assert [flag in a for a in commands] == [False, True, True, False]
    assert all(a[a.index("--prefill-cpu-share")+1] == "0.45" for a in commands)
    assert [a.count("--exp") for a in commands] == [0, 1, 1, 0]
    report = json.loads((tmp_path / "comparison.json").read_text())
    assert report["tg conv"][key]["tok_s"] == 250
    with pytest.raises(RuntimeError, match="Choose one experiment"):
        perf.native(binary, {}, tmp_path, compare_moe=True, compare_mtp=True)


def test_projection_comparison_requires_all_stages():
    log = "stralith: GDN fused output enabled\nstralith: paired KV enabled"
    with pytest.raises(RuntimeError, match="NVFP4 short tiles"):
        perf.check_experiments("", {"nvfp4_tiles": True})
    with pytest.raises(RuntimeError, match="QSA direct Q8"):
        perf.check_experiments(log, {"fused_proj": True})
    with pytest.raises(RuntimeError, match="GDN fused output"):
        perf.check_experiments(log, {})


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
        runs[name] = dict(power_limit="300 W", model="qwen4", results=rows, lossy=[], engine_info=RESIDENT.copy())
    result = perf.compare(runs)
    assert result["tg conv"]["speedup_pct"] is None
    assert result["tg struct"]["speedup_pct"] == 25
    assert result["tg struct"]["adaptive"]["ms_per_token"] == 4
    assert result["tg prose"]["speedup_pct"] == 0
    runs["b1"]["engine_info"]["spill_experts"] = "1"
    with pytest.raises(RuntimeError, match="Expert placement"):
        perf.compare(runs)
