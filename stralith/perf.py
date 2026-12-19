"""Stralith fixed API workloads and the local native benchmark protocol."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import ctypes as c
from hashlib import file_digest, sha256
import json
import re
from statistics import mean, median
import subprocess
import threading
from time import perf_counter
from urllib.request import Request

from .verify import LOCAL, check_experiments, require


def rates(data):
    return {r["test"]: r["tok_s"] if "tok_s" in r else r["engine_tok_s"] for r in data["results"]}


def api_summary(data):
    solo = [g for g in data["groups"] if g["name"].startswith("solo")]
    rows = [g["requests"][0] for g in solo]
    parallel = next(g for g in data["groups"] if g["name"] == "parallel4")
    samples = [s for s in data["samples"] if any(r["first"] <= s[0] < r["end"] for r in rows)]
    require(bool(samples), "No GPU samples during generation")
    idle = {}
    if "gpu_busy_pct" in data["columns"]:
        # Integrate each generation separately. NVML uses a rolling, device-wide
        # window, so this estimate does not isolate gaps in the engine stream.
        idx = data["columns"].index("gpu_busy_pct")
        seconds = 0
        for row in rows:
            busy = [s[idx] for s in samples if row["first"] <= s[0] < row["end"] and s[idx] is not None]
            if not busy:
                break
            seconds += (row["end"] - row["first"]) * (1 - mean(busy)/100)
        else:
            idle["solo_device_idle_ms_estimate"] = 1000 * seconds
    return dict(**idle, solo_ttft_ms=median(r["ttft_ms"] for r in rows),
                solo_e2e_tps=median(g["aggregate_tps"] for g in solo),
                parallel4_e2e_tps=parallel["aggregate_tps"],
                parallel4_ttft_ms=median(r["ttft_ms"] for r in parallel["requests"]),
                decode_samples=len(samples),
                device_means={label: mean(v for v in values if v is not None)
                              for label, values in zip(data["columns"][1:], list(zip(*samples))[1:])
                              if any(v is not None for v in values)})


def compare(runs, candidate_key="adaptive"):
    """Report each fixture separately. Different token streams preclude a matched speedup."""
    groups = {}
    for name in ("a1", "b1", "b2", "a2"):
        report = runs[name]
        require(report["power_limit"] == runs["a1"]["power_limit"], "Power limit changed")
        require(report["model"] == runs["a1"]["model"], "Model changed")
        info = report["engine_info"]
        require(info["expert_slots"] == "5600" and info["spill_experts"] == "0", "Expert placement changed")
        require(info["pool_workers"] == "6" and info["spec"] == "8", "Worker count or draft limit changed")
        for field in ("expert_cache_mib", "ram_experts_mib"):
            require(info[field] == runs["a1"]["engine_info"][field], "Expert memory budget changed")
        require(not report["lossy"], "Lossy mode enabled")
        require([r["test"] for r in report["results"] if r["test"].startswith("tg ")] ==
                ["tg conv", "tg struct", "tg prose"], "Unexpected fixture order")
        for r in report["results"]:
            if not r["test"].startswith("tg "):
                continue
            require(r.get("token_ids_sha256") and r["tokens"] > 0, "Rebuild stralith-bench for token hashes")
            groups.setdefault(r["test"], []).append(r)
    require(set(groups) == {"tg conv", "tg struct", "tg prose"}, "Missing decode fixture")
    result = {}
    for test, rows in groups.items():
        require(len(rows) == 4, "Expected four runs")
        same = len({(r["tokens"], r["token_ids_sha256"]) for r in rows}) == 1
        a, b = (rows[0], rows[3]), (rows[1], rows[2])

        def stats(pair):
            return dict(tok_s=mean(r["tok_s"] for r in pair),
                        ms_per_token=mean(r["decode_ms"]/r["tokens"] for r in pair),
                        ms_per_window=mean(r["ms_per_window"] for r in pair),
                        tokens_per_window=mean(r["tokens_per_window"] for r in pair))

        base, candidate = stats(a), stats(b)
        result[test] = dict(base=base, **{candidate_key: candidate}, identical_tokens=same,
                            speedup_pct=100*(candidate["tok_s"]/base["tok_s"]-1) if same else None)
    return result


COMBINED = "stralith_proj=1,stralith_nvfp4=1"
HC = COMBINED + ",stralith_hc=1"
VARIANTS = {
    "v05": ("", {}),
    "both": (COMBINED, {"fused_proj": True, "nvfp4_tiles": True}),
    "default": ("", {}),
    "proj": ("stralith_proj=1", {"fused_proj": True}),
    "nvfp4": ("stralith_nvfp4=1", {"nvfp4_tiles": True}),
}


HC_VARIANTS = {k: VARIANTS[k] for k in ("v05", "both")}
HC_VARIANTS["hc"] = (HC, dict(VARIANTS["both"][1], hc_router=True))


def hc_comparison(out, reports):
    from .stages import averages, map_blocks, stage_blocks

    pairs = {}
    for control in ("v05", "both"):
        pairs[control] = compare(dict(a1=reports[control+"_1"], a2=reports[control+"_2"],
                                      b1=reports["hc_1"], b2=reports["hc_2"]), "hc")
    metrics = {}
    for test, row in pairs["v05"].items():
        other = pairs["both"][test]
        require(row["identical_tokens"] and other["identical_tokens"], "Output mismatch: " + test)
        metrics[test] = dict(v05=row["base"], both=other["base"], hc=row["hc"],
                             vs_v05_pct=row["speedup_pct"], vs_both_pct=other["speedup_pct"])
    # Validate the diagnostic runs against each other and the unprofiled controls.
    # Their throughput is never included in the paired speed comparisons.
    profiles = compare(dict(a1=reports["both_1"], a2=reports["hc_1"],
                            b1=reports["both_profile"], b2=reports["hc_profile"]), "profile")
    for test, profile in profiles.items():
        require(profile["identical_tokens"], "Profile output mismatch: " + test)
    for variant in ("both", "hc"):
        name = variant + "_profile"
        log = (out / name / "engine.log").read_text(encoding="utf8", errors="replace")
        blocks = stage_blocks(log)
        require(all(b["gdn_chain"] > 0 for b in blocks), "Missing GDN chain")
        rows = reports[name]["results"]
        indices = map_blocks(blocks, rows)
        require([r["windows"] for r in rows] == [r["windows"] for r in reports[variant + "_1"]["results"]],
                "Profile window count changed")
        for test, idx in indices.items():
            metrics[test][variant]["gpu_ms"] = averages([blocks[i] for i in idx])
    return metrics


def joint_comparison(reports):
    """Compare every variant to v0.5 and report marginal gains on the same v0.6 build."""
    metrics = {}
    for variant in ("both", "default", "proj", "nvfp4"):
        comparisons = compare(dict(a1=reports["v05_1"], b1=reports[variant+"_1"],
                                   b2=reports[variant+"_2"], a2=reports["v05_2"]), variant)
        for test, row in comparisons.items():
            entry = metrics.setdefault(test, dict(v05=row["base"], identical_tokens=True))
            entry[variant] = row[variant]
            entry["identical_tokens"] &= row["identical_tokens"]
    for entry in metrics.values():
        entry["both_gain_pct"] = {
            k: 100 * (entry["both"]["tok_s"] / entry[k]["tok_s"] - 1) if entry["identical_tokens"] else None
            for k in ("v05", "default", "proj", "nvfp4")
        }
        # Negative when some of the two individual time savings overlap.
        entry["extra_saved_ms_per_token"] = (
            entry["proj"]["ms_per_token"] + entry["nvfp4"]["ms_per_token"]
            - entry["default"]["ms_per_token"] - entry["both"]["ms_per_token"]
            if entry["identical_tokens"] else None)
    return metrics


def native_args(bench, model, *, prefill=True, cpu_share="0.45"):
    args = [bench, "--model", model["model"], "-t", "conv,struct,prose"]
    if prefill:
        args += ["-p", "2048,16384"]
    args += ["--seed", "42", "-o", "json", "--max-context", "262144", "--max-running", "8",
             "--kv", "nvfp4", "--kv-pool", "on", "--drafter", "mtp", "--spec", "8",
             "--expert-cache", "5600", "--prefill", "auto:8192", "--prefill-cpu-share",
             cpu_share, "--short-read", "64", "--prompt-cache", "3",
             "--prompt-cache-every", "16384", "--prompt-cache-root", "2048", "--checkpoint-pool-mib", "640",
             "--pool-workers", "6", "--vram-reserve-mib", "1024", "--ram-reserve-mib", "3072",
             "--resident-budget-gib", "9", "--grammar", "on"]
    return args


def native(binary, model, out, *, compare_mtp=False, compare_moe=False, compare_proj=False, compare_nvfp4=False,
           compare_combined=False, profile_combined=False, compare_hc=False):
    experiments = [(flag, key) for active, flag, key in (
        (compare_mtp, "stralith_mtp=1", "adaptive_mtp"),
        (compare_moe, "stralith_rows=1", "selective_rows"),
        (compare_proj, "stralith_proj=1", "fused_proj"),
        (compare_nvfp4, "stralith_nvfp4=1", "nvfp4_tiles"),
    ) if active]
    require(len(experiments) + compare_combined + profile_combined + compare_hc <= 1, "Choose one experiment")
    comparison = bool(experiments) or compare_combined or profile_combined or compare_hc
    if experiments:
        flag, key = experiments[0]
    bench = binary.with_name("stralith-bench.exe")
    with (out / "hardware.txt").open("wb") as f:
        subprocess.run([bench, "--hardware"], stdout=f, check=True)
    runs, reports = {}, {}
    original = binary.with_name("stralith-v05.exe")
    if comparison:
        with original.open("rb") as f:
            require(file_digest(f, "sha256").hexdigest() ==
                    "ce8c2b8314e71232918b0c1d2789fa567667181c06933ccb3b9da85222ee5697",
                    "Expected the archived v0.5 baseline executable")
    order = ("a1", "b1", "b2", "a2")
    if compare_combined or compare_hc:
        variants = HC_VARIANTS if compare_hc else VARIANTS
        order = tuple(k+"_1" for k in variants) + tuple(k+"_2" for k in reversed(variants))
        if compare_hc:
            order = ("hc_profile", "both_profile") + order
    if profile_combined:
        flag, key = COMBINED, "both"
        order += tuple(name + "_profile" for name in reversed(order))
    if not comparison:
        order += ("profile",)
    for name in order:
        folder = out / name
        folder.mkdir()
        profiling = name.endswith("profile")
        args = native_args(bench, model, prefill=not (profiling or profile_combined or compare_hc),
                           cpu_share="0" if not comparison and name.startswith("b") else "0.45")
        if comparison:
            if compare_combined or compare_hc:
                variant = name.split("_")[0]
                option, expected = variants[variant]
                engine = original if variant == "v05" else binary
            else:
                candidate = name.startswith("b")
                option, expected = (flag, {key: True}) if candidate else ("", {})
                if profile_combined and candidate:
                    expected = VARIANTS["both"][1]
                engine = binary if candidate else original
            args.extend(["--engine", engine])
            if option:
                args.extend(["--exp", option])
        if profiling:
            args.extend(["--profile", "--wait-stats"])
        args.extend(["--logs", folder])
        print("Running", name, flush=True)
        with (folder / "results.json").open("wb") as f, (folder / "bench.log").open("wb") as log:
            subprocess.run(args, stdout=f, stderr=log, check=True)
        data = json.loads((folder / "results.json").read_bytes())
        require(data["engine_info"]["expert_slots"] == "5600", "Expert placement changed")
        if comparison:
            log = (folder / "engine.log").read_text(encoding="utf8", errors="replace")
            check_experiments(log, expected)
            reports[name] = data
        runs[name] = rates(data)
        print(name, runs[name], flush=True)
    if comparison:
        if compare_hc:
            result = hc_comparison(out, reports)
        elif compare_combined:
            result = joint_comparison(reports)
        else:
            result = compare(reports, "adaptive" if compare_mtp else key)
        if profile_combined:
            from .stages import analyze
            result = analyze(out, reports, result)
        summary = json.dumps(result, indent=2)
        (out / "comparison.json").write_text(summary, encoding="utf8")
        print(summary)
        return
    stages = (out / "profile/engine.log").read_text(encoding="utf8", errors="replace")
    require("stralith GPU stages" in stages and "dm_wait over" in stages, "Missing stage timing, rebuild Stralith")
    (out / "rates.json").write_text(json.dumps(runs, indent=2), encoding="utf8")


@contextmanager
def telemetry(samples):
    """NVML reports device-wide rolling utilization. Memory busy is not bandwidth."""
    lib = c.CDLL("nvml.dll")
    device = c.c_void_p()
    require(lib.nvmlInit_v2() == 0, "NVML unavailable")
    stop = threading.Event()

    def read(fn, *args):
        val = c.c_uint()
        return val.value if fn(device, *args, c.byref(val)) == 0 else None

    def collect():
        while not stop.is_set():
            rates = (c.c_uint * 2)()
            if lib.nvmlDeviceGetUtilizationRates(device, c.byref(rates)) == 0:
                samples.append([perf_counter(), *rates, read(lib.nvmlDeviceGetPowerUsage),
                                read(lib.nvmlDeviceGetPcieThroughput, 1), read(lib.nvmlDeviceGetClockInfo, 1)])
            stop.wait(0.05)

    try:
        require(lib.nvmlDeviceGetHandleByIndex_v2(0, c.byref(device)) == 0, "GPU 0 unavailable")
        thread = threading.Thread(target=collect, daemon=True)
        thread.start()
        try:
            yield read(lib.nvmlDeviceGetEnforcedPowerLimit)
        finally:
            stop.set()
            thread.join()
    finally:
        lib.nvmlShutdown()


def stream(url, key, alias, prompt, limit):
    body = dict(model=alias, messages=[dict(role="user", content=prompt)], max_tokens=limit,
                temperature=0, enable_thinking=False, stream=True, stream_options={"include_usage": True})
    req = Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                  {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    start = perf_counter()
    first = last = usage = None
    digest = sha256()
    with LOCAL.open(req, timeout=300) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            item = json.loads(line[5:])
            usage = item.get("usage") or usage
            for choice in item.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if content:
                    last = perf_counter()
                    first = first or last
                    digest.update(content.encode())
        else:
            raise RuntimeError("Missing SSE terminator")
    end = perf_counter()
    require(first and usage and last > first, "Incomplete stream")
    return dict(start=start, first=first, end=end, ttft_ms=1000*(first-start),
                seconds=end-start, prompt_tokens=usage["prompt_tokens"], tokens=usage["completion_tokens"],
                sha256=digest.hexdigest())


def api(out, url, alias, key, profile, snapshot):
    secret = key.read_text("ascii").strip()
    samples, groups = [], []
    path, offset = snapshot

    def group(name, prompts, limit):
        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
            rows = list(pool.map(lambda p: stream(url, secret, alias, p, limit), prompts))
        elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
        rate = sum(r["tokens"] for r in rows) / elapsed
        groups.append(dict(name=name, requests=rows, aggregate_tps=rate))
        print(name, "TTFT ms", [round(r["ttft_ms"]) for r in rows], "end-to-end tok/s", round(rate, 1), flush=True)

    prompts = [f"请向初学者解释{t}的原理和使用场景，写一篇约一千字的中文教程。"
               for t in ("二分查找", "归并排序", "哈希冲突", "深度优先搜索")]
    with telemetry(samples) as power:
        group("warmup", ["写一篇介绍中国古代建筑的长文。"], 128)
        for i, p in enumerate(prompts):
            group(f"solo{i}", [p], 512)
        group("parallel4", [p.replace("初学者", "大学生") for p in prompts], 512)
        for n in (80, 640):
            data = "".join(f"仓库{i}今天收到{i*17%997}箱苹果，发出{i*11%211}箱梨。\n" for i in range(n))
            group(f"records{n}", [f"这批数据共有{n}条。\n{data}请根据数据写一篇详细的分析报告。"], 256)
    with path.open("rb") as f:
        f.seek(offset)
        lines = f.read().decode("utf8", "replace").splitlines()
    check_experiments("\n".join(lines), profile)
    evidence = [l for l in lines if re.search(r"stralith: .* enabled|adaptive MTP enabled|experts live in VRAM|resident RAM mode|prompt \d+ tokens =|decode expert cache hit rate", l)]
    result = dict(profile=profile, power_limit_mw=power, groups=groups, engine=evidence,
                  columns=["time", "gpu_busy_pct", "memory_busy_pct", "power_mw", "rx_kib_s", "sm_mhz"], samples=samples)
    result["summary"] = api_summary(result)
    print(result["summary"], flush=True)
    (out / "api.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(out / "api.json", flush=True)
