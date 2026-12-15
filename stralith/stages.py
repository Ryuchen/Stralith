"""Separate full-request host timings from sampled 200-window GPU counters."""
import re
from statistics import mean

from .verify import require


def number(text, pattern):
    match = re.search(pattern, text)
    require(match is not None, f"Missing timing: {pattern}")
    return float(match[1])


def stage_blocks(log):
    stages = re.findall(r"stralith GPU stages \(ms/window\):(.+)", log)
    waits = re.findall(r"dm_wait over 200 windows \(avg T ([\d.]+)\)", log)
    totals = re.findall(r"total: ([\d.]+) ms/window waited .*?the CPU pool ([\d.]+)\)", log)
    layers = re.findall(r"per layer CPU-late us: (.+)", log)
    require(bool(stages) and len(stages) == len(waits) == len(totals) == len(layers), "Incomplete counters")
    blocks = []
    for text, t, (wait, cpu), late in zip(stages, waits, totals, layers):
        def stage(label, source=text, optional=False):
            values = re.findall(r"(?:^| )" + re.escape(label) + r" ([\d.]+)", source)
            require(values or optional, f"Missing stage: {label}")
            return sum(map(float, values))

        gdn, qsa = text.split(" | QSA layers:")
        # A fused middle includes convolution and recurrence. Sum the equivalent
        # split stages on the old path, also handling mixed window lengths.
        chain = stage("GDN-chain", gdn, optional=True)
        split = sum(stage(label, gdn, optional=True) for label in
                    ("q8+qkv/q-idx gemv", "conv", "ab", "z", "rec", "out-proj"))
        require(chain + split > 0, "Missing GDN middle")
        verify = number(text, r"\| total ([\d.]+) ms/window over 200 windows")
        v2d = stage("GPU idle verify->draft")
        d2v = stage("idle draft->verify")
        tail = stage("commit>draft")
        # The commit runs on a separate stream. Deduct its measured tail only.
        blocks.append(dict(mean_t=float(t), verify=verify, draft=stage("draft GPU"),
                           verify_to_draft=v2d, draft_to_verify=d2v, commit_tail=tail,
                           gap_estimate=v2d + d2v - tail, profile_read=stage("profile read"),
                           draft_profile_read=stage("draft prof read"), wait_cpu=stage("waitCPU"),
                           wait_all=float(wait), cpu_late=float(cpu), layer0_late=float(late.split()[0])/1000,
                           gdn_middle=chain + split, gdn_chain=chain,
                           qsa_projection=stage("q8+kv-idx", qsa) + stage("q+q-idx", qsa) + stage("out-proj", qsa),
                           vram=stage("VRAM hits"), router=stage("hc-read1+router") + stage("hc-read0"),
                           shared_quant=stage("shared+quant"), attention=stage("attention")))
    return blocks


def map_blocks(blocks, results):
    """Do not attribute a block crossing two requests to either request."""
    offset = 0
    mapped = {}
    for row in results:
        end = offset + row["windows"]
        indices = list(range((offset + 199) // 200, end // 200))
        require(indices and len(blocks) > indices[-1], "No complete stage block for " + row["test"])
        mapped[row["test"]] = indices
        offset = end
    require(len(blocks) == offset // 200, "Unexpected stage count")
    return mapped


def host_times(log, results):
    groups = []
    for line in log.splitlines():
        if line.startswith("R "):
            groups.append([])
        elif line.startswith("W "):
            groups[-1].append(float(line.split()[5]))
    require([len(g) for g in groups] == [r["windows"] for r in results], "Window count mismatch")
    return {r["test"]: dict(verify_ms=mean(g), verify_pct=100*sum(g)/r["decode_ms"],
                            verify_ms_per_token=sum(g)/r["tokens"], acceptance_pct=r["acceptance_pct"],
                            windows=len(g), tokens_per_window=r["tokens_per_window"])
            for g, r in zip(groups, results)}


def averages(rows):
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def analyze(out, reports, speed):
    runs = {}
    for name, report in reports.items():
        rows = report["results"]
        folder = out / name
        if name.endswith("_profile"):
            blocks = stage_blocks((folder / "engine.log").read_text(encoding="utf8", errors="replace"))
            if name.startswith("b"):
                require(all(b["gdn_chain"] > 0 for b in blocks), "GDN fusion missing from profile")
            runs[name] = dict(blocks=blocks, indices=map_blocks(blocks, rows))
        else:
            runs[name] = host_times((folder / "draft.log").read_text(encoding="utf8"), rows)

    reference = reports["a1"]
    for report in reports.values():
        for key in ("power_limit", "model", "lossy"):
            require(report[key] == reference[key], f"Different {key}")
        for key in ("expert_slots", "spill_experts", "pool_workers", "spec", "expert_cache_mib", "ram_experts_mib"):
            require(report["engine_info"][key] == reference["engine_info"][key], f"Different {key}")
        for row, ref in zip(report["results"], reference["results"], strict=True):
            for key in ("test", "tokens", "token_ids_sha256", "windows"):
                require(row[key] == ref[key], f"{ref['test']}: different {key}")

    for test, data in speed.items():
        for variant, prefix in (("base", "a"), ("both", "b")):
            names = [prefix + i for i in "12"]
            data[variant]["host"] = averages([runs[n][test] for n in names])
            samples = [runs[n + "_profile"] for n in names]
            data[variant]["gpu_ms"] = averages([s["blocks"][i] for s in samples for i in s["indices"][test]])
    return dict(comparison=speed, runs=runs)
