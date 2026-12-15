import json
from pathlib import Path

import pytest

from stralith import stages


def test_archived_stage_counters():
    archive = json.loads(Path(__file__).with_name("baseline-v0.5.json").read_bytes())
    run = archive["native"]["final"]
    log = "\n".join(run["engine"])
    blocks = stages.stage_blocks(log)
    assert stages.map_blocks(blocks, run["results"]["results"]) == {
        "tg conv": [0], "tg struct": [2, 3, 4, 5], "tg prose": [7]}
    assert blocks[0]["gdn_middle"] == pytest.approx(1.93)
    assert blocks[0]["qsa_projection"] == pytest.approx(.53)
    assert blocks[0]["cpu_late"] == .773
    assert blocks[0]["layer0_late"] == pytest.approx(.1917)
    assert blocks[0]["gap_estimate"] == pytest.approx(.258 + .293 - .006)
    with pytest.raises(RuntimeError, match="Incomplete counters"):
        stages.stage_blocks(log.replace("per layer CPU-late us:", "", 1))


def test_whole_request_includes_all_windows():
    log = "R temp=0\nW 1 0 0 0.1 4 2\nW 3 1 1 0 6 3\n"
    row = dict(test="fixture", windows=2, decode_ms=16, tokens=3,
               acceptance_pct=50, tokens_per_window=1.5)
    stats = stages.host_times(log, [row])["fixture"]
    assert stats["verify_ms"] == 5
    assert stats["verify_pct"] == 62.5
    assert stats["verify_ms_per_token"] == pytest.approx(10 / 3)
    with pytest.raises(RuntimeError, match="Window count"):
        stages.host_times(log, [dict(row, windows=1)])


def test_exact_boundary_and_partial_tail():
    rows = [dict(test="a", windows=400), dict(test="b", windows=351)]
    assert stages.map_blocks([{}, {}, {}], rows) == {"a": [0, 1], "b": [2]}
    with pytest.raises(RuntimeError, match="No complete"):
        stages.map_blocks([{}, {}], rows)
