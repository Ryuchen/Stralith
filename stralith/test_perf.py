import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from stralith import perf


RESIDENT = dict(expert_slots="5600", spill_experts="0", pool_workers="6", spec="8",
                expert_cache_mib="9451", ram_experts_mib="9214")


@pytest.mark.parametrize("flags", [["--combined"], ["--fused-proj", "--nvfp4-tiles"], ["--hc-router"]])
def test_combined_launch(monkeypatch, tmp_path, flags):
    from stralith import __main__ as cli, verify

    monkeypatch.setattr(cli.sys, "argv", ["stralith", "test", *flags])
    monkeypatch.setattr(cli.os, "environ", cli.os.environ.copy())
    monkeypatch.setattr(cli, "prepare", lambda: (dict(alias="fixture", drafter="mtp"), 0))
    monkeypatch.setattr(cli, "check", Mock())
    monkeypatch.setattr(cli, "KEY", tmp_path / "key")
    monkeypatch.setattr(cli.subprocess, "call", Mock(return_value=0))
    run = Mock(return_value=0)
    monkeypatch.setattr(verify, "isolated_test", run)
    assert cli.main() == 0
    extra, profile = run.call_args.args[5:7]
    hc = "--hc-router" in flags
    assert extra == ["--exp", "stralith_proj=1,stralith_nvfp4=1" + (",stralith_hc=1" if hc else "")]
    assert bool(profile.get("hc_router")) == hc
    assert profile["nvfp4_tiles"] and profile["fused_proj"]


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
    perf.native(Path("bin/stralith.exe"), {"model": "fixture"}, tmp_path)
    assert [a[a.index("--prefill-cpu-share")+1] for a in commands] == ["0.45", "0", "0", "0.45", "0.45"]
    assert all(a[a.index("--expert-cache")+1] == "5600" for a in commands)
    assert all("--profile" not in a for a in commands[:-1])
    assert "--profile" in commands[-1] and "-p" not in commands[-1]
    assert json.loads((tmp_path / "rates.json").read_text())["a1"] == {"tg conv": 123, "pp2048": 456}


@pytest.mark.parametrize("experiment,flag,key", [
    ("profile_combined", "stralith_proj=1,stralith_nvfp4=1", "both"),
    ("compare_hc", "stralith_proj=1,stralith_nvfp4=1,stralith_hc=1", "hc"),
    ("compare_combined", "stralith_proj=1,stralith_nvfp4=1", "both"),
    ("compare_moe", "stralith_rows=1", "selective_rows"),
    ("compare_nvfp4", "stralith_nvfp4=1", "nvfp4_tiles"),
    ("compare_proj", "stralith_proj=1", "fused_proj"),
    ("compare_mtp", "stralith_mtp=1", "adaptive"),
])
def test_experiment_abba(monkeypatch, tmp_path, experiment, flag, key):
    commands = []
    (tmp_path / "stralith-v05.exe").touch()
    digest = Mock()
    digest.hexdigest.return_value = "ce8c2b8314e71232918b0c1d2789fa567667181c06933ccb3b9da85222ee5697"
    monkeypatch.setattr(perf, "file_digest", lambda *_: digest)

    def run(args, stdout, **kwargs):
        if "--hardware" in args:
            return
        commands.append(args)
        rows = [dict(test="tg " + t, tokens=50, token_ids_sha256="abc", ms_per_window=8,
                     tokens_per_window=2, decode_ms=200, tok_s=250) for t in ("conv", "struct", "prose")]
        if experiment in ("profile_combined", "compare_hc"):
            archive = json.loads(Path(__file__).with_name("baseline-v0.5.json").read_bytes())
            run_data = archive["native"]["final"]
            windows = []
            for row, original in zip(rows, run_data["results"]["results"]):
                row.update(windows=original["windows"], acceptance_pct=50)
                windows.append("R temp=0\n" + "W 2 1 0 0 0.1 0\n" * row["windows"])
            (args[-1] / "draft.log").write_text("".join(windows))
        stdout.write(json.dumps(dict(power_limit="300 W", model="qwen4", lossy=[],
                                     engine_info=RESIDENT, results=rows)).encode())
        log = "5600 in the GPU cache, file (SSD) 0.0 GiB"
        if "--profile" in args:
            log += "\n" + "\n".join(run_data["engine"])
            if "--exp" in args:
                log = log.replace("q8+qkv/q-idx gemv", "GDN-chain")
        if "stralith_rows=1" in args:
            log += "\nstralith: selective CPU rows enabled"
        flags = args[args.index("--exp")+1].split(",") if "--exp" in args else []
        if "stralith_nvfp4=1" in flags:
            log += "\nstralith: NVFP4 short tiles enabled"
        if "stralith_hc=1" in flags:
            log += "\nstralith: HC router Q8 enabled"
        if "stralith_proj=1" in flags:
            log += "\nstralith: GDN fused output enabled\nstralith: paired KV enabled\nstralith: QSA direct Q8 enabled"
        if "stralith_mtp=1" in args:
            log += "\nstralith: adaptive MTP enabled (solo)"
        (args[-1] / "engine.log").write_text(log)

    monkeypatch.setattr(perf.subprocess, "run", run)
    binary = tmp_path / "stralith.exe"
    perf.native(binary, {"model": "fixture"}, tmp_path, **{experiment: True})
    assert all(a[a.index("--prefill-cpu-share")+1] == "0.45" for a in commands)
    if experiment == "profile_combined":
        assert [("--profile" in a and "--wait-stats" in a) for a in commands] == [False]*4 + [True]*4
        assert all("-p" not in a for a in commands)
        expected = ["", flag, flag, ""] * 2
    elif experiment == "compare_hc":
        assert [("--profile" in a and "--wait-stats" in a) for a in commands] == [True]*2 + [False]*6
        expected = [flag, perf.COMBINED, "", perf.COMBINED, flag, flag, perf.COMBINED, ""]
    elif experiment == "compare_combined":
        first = ["", flag, "", "stralith_proj=1", "stralith_nvfp4=1"]
        expected = first + first[::-1]
    else:
        expected = ["", flag, flag, ""]
    assert [a[a.index("--exp")+1] if "--exp" in a else "" for a in commands] == expected
    engines = [a[a.index("--engine")+1].name for a in commands]
    if experiment == "profile_combined":
        assert engines == ["stralith-v05.exe", "stralith.exe", "stralith.exe", "stralith-v05.exe"] * 2
    elif experiment == "compare_hc":
        assert [i for i, e in enumerate(engines) if e == "stralith-v05.exe"] == [2, 7]
    else:
        assert engines == (
            ["stralith-v05.exe"] + ["stralith.exe"] * (len(expected)-2) + ["stralith-v05.exe"])
    report = json.loads((tmp_path / "comparison.json").read_text())
    if experiment == "profile_combined":
        report = report["comparison"]
        assert report["tg conv"][key]["gpu_ms"]["cpu_late"] == .773
    if experiment == "compare_hc":
        assert report["tg conv"]["vs_both_pct"] == report["tg prose"]["vs_v05_pct"] == 0
        assert report["tg conv"]["hc"]["gpu_ms"]["cpu_late"] == .773
        with pytest.raises(RuntimeError, match="HC router"):
            perf.check_experiments("stralith: HC router Q8 enabled", {})
        runs = {path.parent.name: json.loads(path.read_bytes()) for path in tmp_path.glob("*/results.json")}
        runs["hc_profile"]["results"][0]["token_ids_sha256"] = "wrong"
        with pytest.raises(RuntimeError, match="Profile output mismatch"):
            perf.hc_comparison(tmp_path, runs)
        runs["hc_1"]["results"][2]["token_ids_sha256"] = "wrong"
        with pytest.raises(RuntimeError, match="Output mismatch"):
            perf.hc_comparison(tmp_path, runs)
    assert report["tg conv"][key]["tok_s"] == 250
    with pytest.raises(RuntimeError, match="Choose one experiment"):
        perf.native(binary, {}, tmp_path, compare_moe=True, compare_mtp=True)


def test_joint_margins_use_current_controls_and_require_all_hashes():
    runs = {}
    for variant, ms in dict(v05=11, default=10, proj=8, nvfp4=9, both=7.5).items():
        for i in (1, 2):
            rows = [dict(test="tg " + t, tokens=100, token_ids_sha256="abc", ms_per_window=2*ms,
                         tokens_per_window=2, decode_ms=100*ms, tok_s=1000/ms) for t in ("conv", "struct", "prose")]
            runs[f"{variant}_{i}"] = dict(power_limit="300 W", model="qwen4", lossy=[],
                                         engine_info=RESIDENT, results=rows)
    runs["nvfp4_2"]["results"][2]["token_ids_sha256"] = "other"
    stats = perf.joint_comparison(runs)
    assert stats["tg conv"]["both_gain_pct"]["proj"] == pytest.approx(100*(8/7.5-1))
    assert stats["tg conv"]["both_gain_pct"]["nvfp4"] == pytest.approx(20)
    assert stats["tg conv"]["extra_saved_ms_per_token"] == pytest.approx(-0.5)
    assert stats["tg prose"]["extra_saved_ms_per_token"] is None
    assert all(v is None for v in stats["tg prose"]["both_gain_pct"].values())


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
    data["columns"][1] = "gpu_busy_pct"
    assert perf.api_summary(data)["solo_device_idle_ms_estimate"] == pytest.approx(10)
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
