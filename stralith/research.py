"""Run a single isolated Qwen4 research trial. See results-v0.7.md for run order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import socket
import subprocess
from time import perf_counter
from urllib.request import Request

from . import __main__ as cli, loop, perf, stages, switch
from .verify import LOCAL, check_experiments, isolated_test, require

NATIVE = ("both", "spec4", "cpu5", "proj", "hc")
API = ("short64", "short0", "base", "loop1", "loop2", "lora", "mx", "nv")


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def native_args(case, model, out, profile):
    option, expected = (perf.HC_VARIANTS["hc"] if case == "hc"
                        else perf.VARIANTS["proj" if case == "proj" else "both"])
    args = perf.native_args(cli.BIN.with_name("stralith-bench.exe"), model, prefill=False)
    args += ["--engine", cli.BIN, "--logs", out, "--exp", option]
    if case == "spec4":
        args[args.index("--spec") + 1] = "4"
    if case == "cpu5":
        args[args.index("--pool-workers") + 1] = "5"
    if profile:
        args += ["--profile", "--wait-stats"]
    return args, expected


def width_costs(log, rows, limit, mtp_limit):
    """Bucket host verification times by actual window width, including suffix drafts."""
    groups = []
    for line in log.splitlines():
        if line.startswith("R "):
            groups.append({})
        elif line.startswith("W "):
            fields = line.split()
            require(groups and len(fields) >= 7, "Missing request or truncated window")
            width, accepted, suffix = map(int, fields[1:4])
            ms = float(fields[5])
            require(1 <= width <= limit and 0 <= accepted < width and suffix in (0, 1)
                    and 0 <= ms < float("inf"), "Invalid window")
            require(suffix or width <= mtp_limit, "MTP exceeded cap")
            bucket = groups[-1].setdefault(str(width), dict(count=0, accepted=0, suffix=0, verify_ms=0))
            bucket["count"] += 1
            bucket["accepted"] += accepted
            bucket["suffix"] += suffix
            bucket["verify_ms"] += ms
    require(len(groups) == len(rows), "Request count mismatch")
    for group, row in zip(groups, rows):
        require(sum(b["count"] for b in group.values()) == row["windows"], "Incomplete window data")
        for bucket in group.values():
            bucket["verify_ms"] = round(bucket["verify_ms"], 3)
    return {row["test"]: group for row, group in zip(rows, groups)}


def native_result(case, out, profile):
    data = json.loads((out / "results.json").read_bytes())
    info = data["engine_info"]
    expected = dict(spec="6" if case == "spec4" else "8", mtp_max="4" if case == "spec4" else "8",
                    pool_workers="5" if case == "cpu5" else "6",
                    expert_slots="5600", spill_experts="0", kv="nvfp4", quant="NVFP4")
    require(all(info[k] == v for k, v in expected.items()), "Unexpected engine configuration")
    log = (out / "engine.log").read_text(encoding="utf8", errors="replace")
    _, flags = native_args(case, {"model": data["model"]}, out, profile)
    check_experiments(log, flags)
    rows = data["results"]
    require([r["test"] for r in rows] == ["tg conv", "tg struct", "tg prose"], "Incomplete workloads")
    result = dict(case=case, profile=profile, power=data["power_limit"], model=Path(data["model"]).name,
                  build=info["commit"], settings=expected, rows=[])
    if profile:
        blocks = stages.stage_blocks(log)
        result.update(blocks=blocks, indices=stages.map_blocks(blocks, rows))
    else:
        draft = (out / "draft.log").read_text(encoding="utf8")
        result["widths"] = width_costs(draft, rows, int(info["spec"]), int(info["mtp_max"]))
        result["host"] = stages.host_times(draft, rows)
    for row in rows:
        require(re.fullmatch("[a-f0-9]{64}", row["token_ids_sha256"]), "Missing output fingerprint")
        result["rows"].append({k: row[k] for k in ("test", "tokens", "tok_s", "decode_ms", "token_ids_sha256")})
    return result


def run_native(case, out, profile):
    model, _ = cli.prepare()
    args, _ = native_args(case, model, out, profile)
    with (out / "results.json").open("wb") as f, (out / "bench.log").open("wb") as log:
        subprocess.run(args, stdout=f, stderr=log, check=True)
    result = native_result(case, out, profile)
    result.update(engine=digest(cli.BIN), bench=digest(cli.BIN.with_name("stralith-bench.exe")))
    return result


def batch(rows):
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    require(elapsed > 0, "Invalid batch timing")
    return dict(seconds=elapsed, tok_s=sum(r["tokens"] for r in rows) / elapsed,
                requests=[{k: r[k] for k in ("ttft_ms", "seconds", "tokens", "prompt_tokens", "sha256")}
                          for r in rows])


def change(url, key, old, new):
    start = perf_counter()
    reply = switch.request(url, key, {"profile": new, "previous": old["digest"]})
    elapsed = perf_counter() - start
    require(reply["profile"] == new, "Adapter mismatch")
    return dict(status=reply["status"], seconds=elapsed)


def probe(case, adapter, trials, url, alias, key, profile, snapshot):
    secret = key.read_text("ascii").strip()
    result = dict(case=case, engine=profile["sha256"], groups=[])
    prompt = "从1开始连续写到1000，输出一个 JSON 整数数组，数字间只用英文逗号分隔，不加空格，不要解释。"

    def send(text, limit):
        return perf.stream(url, secret, alias, text, limit)

    body = dict(model=alias, temperature=0, enable_thinking=False, max_tokens=16,
                messages=[dict(role="user", content="只输出 19 加 23 的结果。")])
    req = Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Authorization": "Bearer " + secret, "Content-Type": "application/json"})
    with LOCAL.open(req, timeout=300) as response:
        answer = json.load(response)["choices"][0]["message"]["content"].strip()
    require(answer == "42", "Arithmetic failed")
    result["arithmetic"] = True
    if case.startswith("short"):
        for audience in ("大学生", "初学者", "中学生"):
            prompts = [f"请向{audience}解释{t}的原理和使用场景，写一篇约一千字的中文教程。"
                       for t in ("二分查找", "归并排序", "哈希冲突", "深度优先搜索")]
            with ThreadPoolExecutor(max_workers=4) as pool:
                rows = list(pool.map(lambda p: send(p, 256), prompts))
            result["groups"].append(batch(rows))
    elif case == "lora":
        zh, result["prepare_s"] = adapter
        result["transitions"] = []
        for old, new in ((switch.OFF, zh), (zh, zh), (zh, switch.OFF)):
            result["transitions"].append(change(url, key, old, new))
            result["groups"].append(batch([send(prompt, 64)]))
    else:
        result["groups"].append(batch([send(prompt, 64 if case in ("mx", "nv") else 256)]))
    path, offset = snapshot
    with path.open("rb") as f:
        f.seek(offset)
        log = f.read().decode("utf8", "replace")
    if case.startswith("short"):
        check_experiments(log, perf.VARIANTS["both"][1])
        require("5600 in the GPU cache" in log, "Unexpected cache size")
    if case.startswith("loop"):
        require(any("loop adapter " in line and f"T={case[-1]}" in line for line in log.splitlines()),
                "Missing Loop marker")
    if case == "lora":
        require(log.count("LoRA loaded: 40") == 1, "Unexpected adapter load count")
    result["placement"] = [s.split("experts live in VRAM ")[1] for s in log.splitlines()
                           if "experts live in VRAM " in s]
    result["reused"] = re.findall(r"prompt (\d+) tokens = (\d+) reused", log)
    trials.append(result)


def run_api(case, out):
    _, port = cli.prepare()
    adapter, trials = None, []
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    for name in ("LORA", "BASE", "OVERLAY", "PROFILE", "DRAFTER"):
        os.environ.pop("STRALITH_" + name, None)
    cfg = json.loads(cli.CONFIG.read_bytes())
    model = cfg["models"][0]
    cfg["server"]["totals-file"] = str(out / "totals.json")
    binary, extra = cli.BIN, []
    if case.startswith("short"):
        model.update({"expert-cache": "5600", "short-read": int(case[5:])})
        extra = ["--exp", perf.COMBINED]
    elif case.startswith("loop"):
        binary = cli.BIN.with_name("stralith-loop.exe")
        extra = loop.options(cli.STATE, int(case[-1]), "mtp")
    elif case == "lora":
        start = perf_counter()
        zh = cli.prepare_adapter(Path("zhstyle"), None, "mtp")
        require(zh["zhstyle"] and zh["count"] == 40, "Unexpected adapter")
        adapter = zh, perf_counter() - start
        for name in ("LORA", "BASE", "OVERLAY"):
            os.environ.pop("STRALITH_" + name, None)
        clean = cli.prepare_adapter(Path("off"), None, "mtp")
        os.environ.update(STRALITH_PROFILE=json.dumps(clean), STRALITH_DRAFTER="mtp")
        model["model"] = str(switch.BASE)
    elif case in ("mx", "nv"):
        quant = "MXFP8" if case == "mx" else "NVFP4"
        model["model"] = str(Path(model["model"]).with_name(f"Qwen4-35B-A3B-{quant}.basalt"))
    config = out / "qwen4.json"
    config.write_text(json.dumps(cfg), encoding="utf8")
    if case.startswith("loop"):
        loop.validate(binary, config, extra)
    rc = isolated_test(f"http://127.0.0.1:{port}", model["alias"], cli.KEY, binary, config, extra, {},
                       partial(probe, case, adapter, trials))
    require(not rc, "API probe failed")
    return dict(trials[0], model=Path(model["model"]).name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=NATIVE + API)
    parser.add_argument("out", type=Path)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.profile and args.case in API:
        parser.error("--profile requires a native workload")
    out = args.out.resolve()
    out.mkdir(parents=True)
    trial = run_native(args.case, out, args.profile) if args.case in NATIVE else run_api(args.case, out)
    (out / "trial.json").write_text(json.dumps(trial, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
