"""Local entry point. The HTTP implementation and engine protocol stay upstream."""
import argparse
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "stralith/qwen4.json"
BIN = ROOT / "bin/stralith.exe"
STATE = Path(os.environ["LOCALAPPDATA"]) / "Stralith"
KEY = STATE / "api-key.txt"
VERSION = "0.6.0"


def prepare():
    os.chdir(ROOT)
    STATE.mkdir(exist_ok=True, parents=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    os.environ.update(HOME=str(STATE), USERPROFILE=str(STATE), PYTHONUTF8="1")
    os.environ["PATH"] = str(BIN.parent) + os.pathsep + os.environ["PATH"]
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    server = cfg.get("server", {})
    host = server.get("host", "127.0.0.1")
    port = server.get("port", 8080)
    if host not in ("127.0.0.1", "0.0.0.0"):
        raise ValueError("server.host must be 127.0.0.1 or 0.0.0.0")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid port in server config")
    return cfg["models"][0], host, port


def check_runtime(directory):
    for name in ("cublas64_13.dll", "cublasLt64_13.dll"):
        if not (directory / name).is_file():
            raise FileNotFoundError(f"Missing local runtime {directory / name}. Run stralith/compile.ps1")


def check(model, binary, key_file=KEY, drafter=None):
    from tools.model_file import ModelFile
    from serve.config_check import problems
    check_runtime(binary.parent)
    for path in (binary, BIN.with_name("stralith-vision.exe"), Path(model["model"])):
        if not path.is_file():
            raise FileNotFoundError(path)
    pack = ModelFile(model["model"])
    required = {"vision/mmproj", "experts", "dense"}
    if (drafter or model["drafter"]) == "dflash2":
        required.add("dflash2")
    else:
        required.update(("mtp/dense", "mtp/experts"))
    missing = required.difference(pack.names())
    if missing:
        raise ValueError(f"Missing model sections: {sorted(missing)}")
    errors = problems(str(CONFIG), str(binary))
    if errors:
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    print("Qwen4 • NVFP4 •", drafter or model["drafter"], "• vision", model["vision"])
    print("FFmpeg", shutil.which("ffmpeg") or "check shared libraries")
    print("API key file", key_file, flush=True)


def prepare_adapter(directory, scale, drafter):
    from .switch import OFF, settings
    if directory == Path("off"):
        home, _ = settings(STATE, drafter, OFF)
        os.environ.update(HOME=str(home), USERPROFILE=str(home))
        return OFF
    from .lora import activate
    from .zhstyle import ADAPTER
    if str(directory).lower() == "zhstyle":
        directory = ADAPTER
    return activate(STATE, directory, 1.0 if scale is None else scale, drafter)


def main(*, test_runner=None):
    parser = argparse.ArgumentParser(prog="stralith")
    parser.add_argument("action", nargs="?", default="serve",
                        choices=("serve", "doctor", "status", "bench", "test", "switch", "baseline"))
    parser.add_argument("--api-only", action="store_true", help="baseline: skip native ABBA and stage profiling")
    parser.add_argument("--adaptive-mtp", action="store_true", help="experimental solo MTP tail verification")
    parser.add_argument("--compare-hc", action="store_true", help="baseline: compare v0.5, combined and HC router")
    parser.add_argument("--hc-router", action="store_true", help="combined plus experimental HC prefetch and router Q8")
    parser.add_argument("--profile-combined", action="store_true", help="baseline: paired v0.5 and combined stage profiles")
    parser.add_argument("--compare-combined", action="store_true", help="benchmark v0.5 and all four projection/NVFP4 combinations")
    parser.add_argument("--combined", action="store_true", help="enable both fused projections and short NVFP4 tiles")
    parser.add_argument("--compare-nvfp4", action="store_true", help="baseline: compare short NVFP4 tiles against v0.5")
    parser.add_argument("--nvfp4-tiles", action="store_true", help="experimental short-window NVFP4 expert kernels")
    parser.add_argument("--compare-proj", action="store_true", help="baseline: compare fused projections against v0.5")
    parser.add_argument("--fused-proj", action="store_true", help="experimental A3B INT8 projections and Q8-only merge")
    parser.add_argument("--compare-moe", action="store_true", help="baseline: compare selective MoE transfers against v0.5")
    parser.add_argument("--selective-rows", action="store_true", help="send only CPU-routed activations to host memory")
    parser.add_argument("--compare-mtp", action="store_true", help="baseline: run an MTP ABBA against v0.5")
    parser.add_argument("--version", action="version", version=f"Stralith {VERSION}")
    parser.add_argument("--lan", action="store_true", help="bind authenticated serve to 0.0.0.0")
    parser.add_argument("--loop", type=int, choices=(1, 2), help="use Loop backend: 1 for control, 2 for recurrent depth")
    parser.add_argument("--drafter", choices=("mtp", "dflash2"), help="override the configured drafter at startup")
    parser.add_argument("--lora", type=Path, help="PEFT Qwen4 QSA adapter directory")
    parser.add_argument("--lora-scale", type=float, help="multiply adapter strength (default 1)")
    args = parser.parse_args()
    for key in ("STRALITH_LORA", "STRALITH_BASE", "STRALITH_OVERLAY", "STRALITH_PROFILE", "STRALITH_DRAFTER"):
        os.environ.pop(key, None)
    config = CONFIG
    if args.combined or args.hc_router:
        args.fused_proj = args.nvfp4_tiles = True
    comparison = (args.compare_mtp or args.compare_moe or args.compare_proj or args.compare_nvfp4
                  or args.compare_combined or args.profile_combined or args.compare_hc)
    if sum((args.compare_mtp, args.compare_moe, args.compare_proj, args.selective_rows, args.adaptive_mtp,
            args.fused_proj or args.nvfp4_tiles, args.compare_nvfp4, args.compare_combined, args.profile_combined, args.compare_hc)) > 1:
        parser.error("choose one experiment or comparison")
    if comparison and (args.action != "baseline" or args.api_only):
        parser.error("use baseline with one comparison")
    if args.selective_rows or args.adaptive_mtp or args.fused_proj or args.nvfp4_tiles:
        if (args.action not in ("serve", "test", "baseline") or args.loop
                or (args.action == "baseline" and not args.api_only)):
            parser.error("use the standard backend on serve, test or baseline --api-only")
        if (args.adaptive_mtp or args.fused_proj or args.nvfp4_tiles) and args.drafter == "dflash2":
            parser.error("this experiment requires MTP")
    if args.api_only and args.action != "baseline":
        parser.error("--api-only requires baseline")
    if args.action == "baseline" and (args.lora or args.drafter or args.loop):
        parser.error("baseline uses the default local model and MTP")
    if args.action == "switch" and (args.drafter or args.loop):
        parser.error("switch keeps the active drafter and backend")
    if args.lora_scale is not None and args.lora == Path("off"):
        parser.error("off takes no scale")
    if args.lora_scale is not None and not args.lora:
        parser.error("--lora-scale requires --lora")
    if args.lora and args.loop:
        parser.error("--lora cannot be combined with --loop")
    if args.action in ("bench", "status") and (args.loop or args.drafter or args.lora):
        parser.error("Select the backend on serve or test, not on a running server")
    if args.lan and args.action != "serve":
        parser.error("--lan requires serve")
    model, host, port = prepare()
    key_file = KEY
    bind_host = "0.0.0.0" if args.lan else host
    net_args = ["--host", bind_host, "--port", str(port)]
    auth = ["--api-key-file", str(key_file)]
    url = f"http://127.0.0.1:{port}"
    print(f"Stralith {VERSION}  |  {url}/v1", flush=True)
    if args.action == "switch":
        from .switch import request
        current = request(url, key_file, {})
        if not args.lora:
            print(json.dumps(current, indent=2))
            return 0
        profile = prepare_adapter(args.lora, args.lora_scale, current["drafter"])
        result = request(url, key_file, {"previous": current["profile"]["digest"], "profile": profile})
        print(json.dumps(result, indent=2))
        return 0
    if args.action == "status":
        local = build_opener(ProxyHandler({}))
        with local.open(url + "/health", timeout=3) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
        return 0
    if args.action == "bench":
        from .verify import verify
        verify(url, model["alias"], key_file)
        return 0
    drafter = args.drafter or model["drafter"]
    binary = BIN if not args.loop else BIN.with_name("stralith-loop.exe")
    check(model, binary, key_file, drafter)
    profile = {"loop": args.loop, "drafter": drafter, "engine": binary.name}
    config = CONFIG
    temp_config = None
    if not KEY.exists():
        with KEY.open("x", encoding="ascii") as target:
            target.write(secrets.token_urlsafe(32) + "\n")
    try:
        if args.lora:
            from .zhstyle import BASE
            profile["lora"] = prepare_adapter(args.lora, args.lora_scale, drafter)
            os.environ.update(STRALITH_PROFILE=json.dumps(profile["lora"]), STRALITH_DRAFTER=drafter)
            cfg = json.loads(CONFIG.read_bytes())
            for entry in cfg["models"]:
                p = Path(entry["model"])
                entry["model"] = str(p if p.is_absolute() else (CONFIG.parent / p).resolve())
            cfg["models"][0]["model"] = str(BASE)
            fd, name = tempfile.mkstemp(prefix="stralith-lora-", suffix=".json")
            os.close(fd)
            temp_config = Path(name)
            temp_config.write_text(json.dumps(cfg), encoding="utf-8")
            config = temp_config
        extra = ["--drafter", drafter] if args.drafter else []
        if args.nvfp4_tiles and args.fused_proj:
            from .perf import COMBINED, HC
            if drafter != "mtp":
                parser.error("--combined requires MTP")
            extra.extend(["--exp", HC if args.hc_router else COMBINED])
            if args.hc_router:
                profile["hc_router"] = True
            profile.update(nvfp4_tiles=True, fused_proj=True)
        elif args.nvfp4_tiles:
            if drafter != "mtp":
                parser.error("--nvfp4-tiles requires MTP")
            extra.extend(["--exp", "stralith_nvfp4=1"])
            profile["nvfp4_tiles"] = True
        elif args.fused_proj:
            if drafter != "mtp":
                parser.error("--fused-proj requires MTP")
            extra.extend(["--exp", "stralith_proj=1"])
            profile["fused_proj"] = True
        if args.selective_rows:
            extra.extend(["--exp", "stralith_rows=1"])
            profile["selective_rows"] = True
        if args.adaptive_mtp:
            if drafter != "mtp":
                parser.error("--adaptive-mtp requires MTP")
            extra.extend(["--exp", "stralith_mtp=1"])
            profile["adaptive_mtp"] = True
            print("Experimental solo MTP tail verification enabled", flush=True)
        if args.loop:
            from .loop import options, validate
            extra = options(STATE, args.loop, drafter)
            validate(binary, config, extra)
        print(f"Backend {binary.name} | passes {args.loop or 1} | {drafter}", flush=True)
        engine_args = ["--config", str(config), "--python", sys.executable]
        if args.action == "doctor":
            return subprocess.call([BIN, "doctor", *engine_args, *auth, *net_args])
        with socket.socket() as probe:
            try:
                probe.bind((bind_host, port))
            except OSError as exc:
                raise RuntimeError(f"Port {port} unavailable. Existing processes left running.") from exc
        if bind_host == "0.0.0.0":
            print(f"LAN enabled on port {port}, API key required", flush=True)
        if args.action == "baseline":
            from functools import partial
            from time import strftime
            from . import perf
            from .verify import isolated_test
            rc = subprocess.call([BIN, "doctor", *engine_args, *auth])
            if rc:
                return rc
            out = ROOT / "logs" / strftime("baseline-%Y%m%d-%H%M%S")
            out.mkdir()
            shutil.copyfile(CONFIG, out / CONFIG.name)
            print(out, flush=True)
            if comparison:
                perf.native(binary, model, out, compare_mtp=args.compare_mtp, compare_moe=args.compare_moe,
                            compare_proj=args.compare_proj, compare_nvfp4=args.compare_nvfp4, compare_combined=args.compare_combined,
                            profile_combined=args.profile_combined, compare_hc=args.compare_hc)
                return 0
            if not args.api_only:
                perf.native(binary, model, out)
            return isolated_test(url, model["alias"], key_file, binary, config, [*extra, *net_args], profile, partial(perf.api, out))
        if args.action == "test":
            from .verify import isolated_test, verify
            rc = subprocess.call([BIN, "doctor", *engine_args, *auth])
            return rc or isolated_test(url, model["alias"], key_file, binary, config, [*extra, *net_args], profile, test_runner or verify)
        if args.loop:
            # The stock launcher selects itself as engine-bin. Keep its machine checks
            # but explicitly bind the current Python API to the recurrent executable.
            rc = subprocess.call([BIN, "doctor", *engine_args, *auth])
            return rc or subprocess.call([sys.executable, "-m", "serve.server", "--engine-bin",
                                          binary, "--config", config, *auth, *extra, *net_args])
        return subprocess.call([BIN, "serve", *engine_args, *auth, *extra, *net_args])
    finally:
        if temp_config is not None:
            temp_config.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"Stralith: {exc}")
