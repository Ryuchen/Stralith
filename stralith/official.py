"""Side-by-side native and HTTP runs against the stock Basalt v0.7.3 Windows release."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import strftime
from zipfile import ZipFile

from . import __main__ as cli, perf
from .verify import check_experiments, require

RELEASE = "basalt-v0.7.3-windows-x64"
REFERENCE = cli.ROOT / "build-independent/reference"
ZIP = REFERENCE / (RELEASE + ".zip")
STOCK = REFERENCE / RELEASE
SHA = "7da2e73c36262bec8d7d320eea5ac13eb8257989ff031332bd4975535ab11fbb"
ORDER = ("stock1", "combined1", "default1", "default2", "combined2", "stock2")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_release():
    require(digest(ZIP) == SHA, "Official release archive mismatch")
    with ZipFile(ZIP) as archive:
        if not STOCK.exists():
            archive.extractall(REFERENCE)
        for name in archive.namelist():
            if name.endswith("/") or not name.startswith(RELEASE + "/"):
                continue
            path = STOCK / name.removeprefix(RELEASE + "/")
            with archive.open(name) as f:
                require(hashlib.file_digest(f, "sha256").hexdigest() == digest(path), f"Changed release file: {name}")


def engine(name):
    return STOCK / "bin/basalt.exe" if name.startswith("stock") else cli.BIN


def options(name):
    return ["--exp", perf.COMBINED] if name.startswith("combined") else []


def native(out, model):
    results = {}
    for name in ORDER:
        folder = out / name
        folder.mkdir()
        args = perf.native_args(cli.BIN.with_name("stralith-bench.exe"), model)
        args += ["--engine", engine(name), *options(name), "--logs", folder]
        print(name, flush=True)
        with (folder/"results.json").open("wb") as f, (folder/"bench.log").open("wb") as log:
            subprocess.run(args, stdout=f, stderr=log, check=True)
        z = json.loads((folder/"results.json").read_bytes())
        results[name] = z
        log = (folder/"engine.log").read_text(encoding="utf8", errors="replace")
        check_experiments(log, perf.VARIANTS["both"][1] if options(name) else {})
        print(z["engine_info"]["commit"], perf.rates(z), flush=True)
    summary = {}
    for variant in ("combined", "default"):
        pair = dict(a1=results["stock1"], a2=results["stock2"],
                    b1=results[variant+"1"], b2=results[variant+"2"])
        summary[variant] = perf.compare(pair, variant)
    (out/"comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf8")



API_ORDER = ("stock1", "combined1", "combined2", "stock2")


def api_worker(out, name):
    from .verify import isolated_test
    import socket
    model, port = cli.prepare()
    folder = out / ("api-" + name)
    folder.mkdir()
    if name.startswith("stock"):
        sys.path.insert(0, str(STOCK))
    from serve import server
    require(Path(server.__file__).resolve().is_relative_to(engine(name).parents[1]), "Wrong server package")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
    profile = dict(loop=None, drafter="mtp", engine=str(engine(name)), server=server.__file__)
    if options(name):
        profile.update(perf.VARIANTS["both"][1])

    def run(url, alias, key, profile, snapshot):
        perf.api(folder, url, alias, key, profile, snapshot)
        prompts = {
            "sequence": "从1开始连续写到1000，输出一个 JSON 整数数组，数字间只用英文逗号分隔，不加空格，不要解释。",
            "copy": "请原样抄录以下内容，从第一行开始，不添加说明或代码框。\n" +
                    "".join(f"订单{j:03d}：收到{j*17%211}箱苹果，发出{j*7%89}箱梨。\n" for j in range(1, 55))
        }
        secret = key.read_text("ascii").strip()
        checks = {k: perf.stream(url, secret, alias, text, 512) for k, text in prompts.items()}
        (folder/"fixed.json").write_text(json.dumps(checks, indent=2), encoding="utf8")

    return isolated_test(f"http://127.0.0.1:{port}", model["alias"], cli.KEY, engine(name),
                         out/"qwen4.json", options(name), profile, run)


def run_api(out):
    cfg = json.loads(cli.CONFIG.read_bytes())
    cfg["models"][0]["expert-cache"] = "5600"
    cfg["server"]["totals-file"] = str(out / "totals.json")
    (out/"qwen4.json").write_text(json.dumps(cfg), encoding="utf8")
    for name in API_ORDER:
        print("API", name, flush=True)
        with (out/f"api-{name}.log").open("wb") as log:
            subprocess.run([sys.executable, "-X", "utf8", "-m", "stralith.official", "--worker", str(out), name],
                           stdout=log, stderr=subprocess.STDOUT, check=True)



def api_metrics(out):
    from statistics import mean, median
    runs = {}
    for name in API_ORDER:
        folder = out / ("api-" + name)
        report = json.loads((folder/"api.json").read_bytes())
        require(report["profile"]["sha256"] == digest(engine(name)), "Engine changed")
        require(any("5600 in the GPU cache" in line for line in report["engine"]), "Wrong residency")
        fixed = json.loads((folder/"fixed.json").read_bytes())
        groups = {g["name"]: g for g in report["groups"]}
        groups.update({k: dict(requests=[v], aggregate_tps=v["tokens"]/v["seconds"]) for k, v in fixed.items()})
        runs[name] = groups

    def measure(name, keys):
        batches = [runs[name][k] for k in keys]
        rows = [row for b in batches for row in b["requests"]]
        identity = [(r["prompt_tokens"], r["tokens"], r["sha256"]) for r in rows]
        return dict(identity=identity, ttft_ms=median(r["ttft_ms"] for r in rows),
                    tok_s=median(b["aggregate_tps"] for b in batches))

    summary = {}
    for task in ("solo", "parallel4", "records80", "records640", "sequence", "copy"):
        keys = [f"solo{i}" for i in range(4)] if task == "solo" else [task]
        measurements = {}
        for name in API_ORDER:
            measurements[name] = measure(name, keys)
        signatures = [m["identity"] for m in measurements.values()]
        require(len({len(sig) for sig in signatures}) == 1, "Request counts differ")
        matched = sum(len(set(column)) == 1 for column in zip(*signatures))
        row = dict(matched=matched, total=len(signatures[0]))
        for variant in ("stock", "combined"):
            row[variant] = {k: mean(measurements[variant+i][k] for i in "12") for k in ("ttft_ms", "tok_s")}
        row["speedup_pct"] = (100*(row["combined"]["tok_s"]/row["stock"]["tok_s"] - 1)
                              if matched == row["total"] else None)
        summary[task] = row
    return summary


def main():
    model, _ = cli.prepare()
    verify_release()
    if not cli.KEY.exists():
        import secrets
        with cli.KEY.open("x", encoding="ascii") as target:
            target.write(secrets.token_urlsafe(32) + "\n")
    out = cli.ROOT / "logs" / strftime("official-%Y%m%d-%H%M%S")
    out.mkdir()
    print(out, flush=True)
    native(out, model)
    run_api(out)
    (out/"api-comparison.json").write_text(json.dumps(api_metrics(out), indent=2), encoding="utf8")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker" and sys.argv[3] in API_ORDER:
        raise SystemExit(api_worker(Path(sys.argv[2]), sys.argv[3]))
    main()
