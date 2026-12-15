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
from urllib.request import build_opener, ProxyHandler

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "stralith/qwen4.json"
BIN = ROOT / "bin/basalt.exe"
STATE = Path(os.environ["LOCALAPPDATA"]) / "Stralith"
KEY = STATE / "api-key.txt"
VERSION = "0.1.0"


def prepare():
    os.chdir(ROOT)
    STATE.mkdir(exist_ok=True, parents=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    os.environ.update(HOME=str(STATE), USERPROFILE=str(STATE), PYTHONUTF8="1")
    os.environ["PATH"] = str(BIN.parent) + os.pathsep + os.environ["PATH"]
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    host = cfg["server"]["host"]
    if host != "127.0.0.1":
        raise ValueError("Stralith local profile requires 127.0.0.1")
    return cfg["models"][0], cfg["server"]["port"]


def check(model):
    from tools.model_file import ModelFile
    from serve.config_check import problems
    for path in (BIN, BIN.with_name("basalt-vision.exe"), Path(model["model"])):
        if not path.is_file():
            raise FileNotFoundError(path)
    pack = ModelFile(model["model"])
    required = {"vision/mmproj", "mtp/dense", "experts", "dense", "dflash2"}
    missing = required.difference(pack.names())
    if missing:
        raise ValueError(f"Missing model sections: {sorted(missing)}")
    errors = problems(str(CONFIG), str(BIN))
    if errors:
        raise ValueError(json.dumps(errors, ensure_ascii=False))
    print("Qwen4 • NVFP4 • MTP / DFlash 2 • vision", model["vision"])
    print("FFmpeg", shutil.which("ffmpeg") or "check shared libraries")
    print("API key file", KEY, flush=True)


def main():
    parser = argparse.ArgumentParser(prog="stralith")
    parser.add_argument("action", nargs="?", default="serve",
                        choices=("serve", "doctor", "status", "bench", "test"))
    parser.add_argument("--version", action="version", version=f"Stralith {VERSION}")
    parser.add_argument("--lan", action="store_true", help="bind authenticated serve to 0.0.0.0")
    args = parser.parse_args()
    if args.lan and args.action != "serve":
        parser.error("--lan requires serve")
    model, port = prepare()
    url = f"http://127.0.0.1:{port}"
    print(f"Stralith {VERSION}  |  {url}/v1", flush=True)
    if args.action == "status":
        local = build_opener(ProxyHandler({}))
        with local.open(url + "/health", timeout=3) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
        return 0
    check(model)
    engine_args = ["--config", str(CONFIG), "--python", sys.executable]
    if args.action == "doctor":
        return subprocess.call([BIN, "doctor", *engine_args])
    if args.action == "bench":
        from .verify import verify
        verify(url, model["alias"], KEY)
        return 0
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} unavailable. Existing processes left running.") from exc
    if not KEY.exists():
        with KEY.open("x", encoding="ascii") as target:
            target.write(secrets.token_urlsafe(32) + "\n")
    auth = ["--api-key-file", str(KEY)]
    if args.action == "test":
        from .verify import isolated_test
        rc = subprocess.call([BIN, "doctor", *engine_args, *auth])
        return rc or isolated_test(url, model["alias"], KEY, BIN, CONFIG)
    if args.lan:
        engine_args.extend(["--host", "0.0.0.0"])
        print(f"LAN enabled on port {port}, API key required", flush=True)
    return subprocess.call([BIN, "serve", *engine_args, *auth])


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (ValueError, OSError, RuntimeError) as exc:
        sys.exit(f"Stralith: {exc}")
