import json
from pathlib import Path

import pytest

from stralith import research as r


def test_short_lookup_windows_have_a_separate_cap():
    log = "R temp=0 S=6\nW 4 3 0 1 5 1\nW 6 5 1 0 8.1 0\n"
    rows = [dict(test="structured", windows=2)]
    stats = r.width_costs(log, rows, 6, 4)["structured"]
    assert stats["4"]["suffix"] == 0
    assert stats["6"] == dict(count=1, accepted=5, suffix=1, verify_ms=8.1)
    with pytest.raises(RuntimeError, match="MTP exceeded cap"):
        r.width_costs(log.replace("6 5 1", "6 5 0"), rows, 6, 4)
    with pytest.raises(RuntimeError, match="Incomplete window"):
        r.width_costs(log, [dict(test="structured", windows=3)], 6, 4)


@pytest.mark.parametrize("line", ["W 2 2 0 0 1 0", "W 3 1 1 0 nan 0", "W 7 1 1 0 1 0", "W 4"])
def test_invalid_timing_rejected(line):
    with pytest.raises(RuntimeError):
        r.width_costs("R t=0\n" + line, [dict(test="conv", windows=1)], 6, 4)


def test_parallel_rate_uses_batch_span():
    rows = [dict(start=start, end=start+2, tokens=120, ttft_ms=10, seconds=2,
                 prompt_tokens=12, sha256="a"*64) for start in [0, 1]]
    report = r.batch(rows)
    assert report["seconds"] == 3
    assert report["tok_s"] == 80
    assert "start" not in report["requests"][0]


@pytest.mark.parametrize("case", r.NATIVE)
def test_interventions(case):
    args, flags = r.native_args(case, {"model": "fixture.basalt"}, Path("fixture"), False)
    assert args[args.index("--spec")+1] == ("4" if case == "spec4" else "8")
    assert args[args.index("--pool-workers")+1] == ("5" if case == "cpu5" else "6")
    assert args[args.index("--expert-cache")+1] == "5600"
    assert flags["fused_proj"]
    assert ("stralith_nvfp4=1" in args[-1]) == (case != "proj")
    assert ("stralith_hc=1" in args[-1]) == (case == "hc")
    assert "--profile" not in args


def test_switch_detects_stale_reply(monkeypatch):
    monkeypatch.setattr(r.switch, "request", lambda *args: {"profile": r.switch.OFF})
    with pytest.raises(RuntimeError, match="Adapter mismatch"):
        r.change("local", None, r.switch.OFF, {"digest": "changed"})

def test_archive_preserves_each_comparison():
    trials = json.loads(Path(__file__).with_name("baseline-v0.7.json").read_bytes())
    baseline = trials["both_1"]
    for case in r.NATIVE:
        for suffix in ("1", "2", "profile"):
            if case == "spec4" and suffix == "profile":
                continue
            trial = trials[f"{case}_{suffix}"]
            assert trial["engine"] == baseline["engine"]
            assert trial["power"] == "300 W"
            assert len(trial["rows"]) == 3
            for row, ref in zip(trial["rows"], baseline["rows"]):
                assert row["test"] == ref["test"]
                if case != "spec4" or row["test"] == "tg struct":
                    assert row["token_ids_sha256"] == ref["token_ids_sha256"]
                if suffix == "profile":
                    assert trial["indices"][row["test"]]
                else:
                    widths = trial["widths"][row["test"]]
                    host = trial["host"][row["test"]]
                    assert sum(x["count"] for x in widths.values()) == host["windows"]
                    assert sum(x["verify_ms"] for x in widths.values()) == pytest.approx(
                        host["verify_ms"] * host["windows"], abs=0.001)


def test_archive_api_workloads():
    trials = json.loads(Path(__file__).with_name("baseline-v0.7.json").read_bytes())
    for case in r.API:
        assert trials[case + "_1"]["arithmetic"]
    for k in ("short64_1", "short0_1", "short0_2", "short64_2"):
        assert len(trials[k]["groups"]) == 3
        for g in trials[k]["groups"]:
            assert len(g["requests"]) == 4
            assert sum(row["tokens"] for row in g["requests"]) == 1024
            assert g["tok_s"] == pytest.approx(1024/g["seconds"])
    assert [t["status"] for t in trials["lora_1"]["transitions"]] == ["loaded", "unchanged", "loaded"]
    assert len({trials[k]["groups"][0]["requests"][0]["sha256"]
                for k in ("base_1", "loop1_1", "loop2_1")}) == 1
