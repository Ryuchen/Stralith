"""Switch a single local worker between prepared profiles, under the server's admission locks."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
from urllib.error import HTTPError
from urllib.request import Request, ProxyHandler, build_opener

from .zhstyle import BASE, SHA

OFF = {"digest": "off", "scale": 0, "zhstyle": False, "count": 0}


def request(url, key, payload):
    headers = {"Authorization": "Bearer " + key.read_text("ascii").strip(), "Content-Type": "application/json"}
    req = Request(url + "/stralith/lora", json.dumps(payload).encode(), headers)
    try:
        with build_opener(ProxyHandler({})).open(req, timeout=300) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            raise RuntimeError("Start the server with serve --lora zhstyle or serve --lora off") from exc
        raise RuntimeError(f"LoRA HTTP {exc.code}: {exc.read(1024).decode('utf-8', 'replace')}") from exc


def settings(state, drafter, profile):
    """Resolve a content ID locally. A client cannot supply a path or process arguments."""
    if not isinstance(profile, dict) or profile.keys() != OFF.keys():
        raise ValueError("Invalid LoRA profile")
    digest, scale = profile["digest"], profile["scale"]
    zh, count = profile["zhstyle"], profile["count"]
    if (type(scale) not in (int, float) or not math.isfinite(scale) or type(zh) is not bool
            or type(count) is not int or not isinstance(digest, str)):
        raise ValueError("Invalid LoRA fields")
    if profile == OFF:
        home = state / f"lora-{drafter}-off"
        home.mkdir(exist_ok=True)
        return home, {}
    if not re.fullmatch("[0-9a-f]{64}", digest) or not 1 <= count <= 40:
        raise ValueError("Invalid LoRA digest or count")
    home = state / f"lora-{drafter}-{digest}"
    weights = home / "weights.bin"
    raw = weights.read_bytes()
    actual = sha256((SHA.encode() if zh else b"") + struct.pack("<d", scale) + raw).hexdigest()
    if actual != digest or raw[:8] != struct.pack("<4sI", b"LRA1", count):
        raise ValueError("LoRA cache mismatch")
    env = {"STRALITH_LORA": str(weights)}
    if zh:
        folder = home / "overlay-v1"
        for section, size in (("dense", 130175488), ("dense_i8", 1420887040)):
            if (folder / section).stat().st_size != size:
                raise ValueError(f"Invalid {section} overlay")
        env.update(STRALITH_BASE=str(BASE), STRALITH_OVERLAY=str(folder))
    return home, env


def replace_worker(svc, spawn, profile):
    engine = svc.engine
    if not svc.fifo.acquire(blocking=False):
        return 409, {"error": "busy"}
    try:
        ctl = engine.ctl if engine.batch else None
        if ctl is not None and not ctl.acquire(blocking=False):
            return 409, {"error": "busy"}
        try:
            with svc.status_lock:
                if (svc.live_reqs or svc.status.get("busy") or svc.status.get("queued")
                        or svc.loading or svc.external_sleep or not engine.alive() or engine.asleep):
                    return 409, {"error": "busy or not loaded"}
            old = engine.spawn
            engine.unload()
            engine.spawn = spawn
        finally:
            if ctl is not None:
                ctl.release()
        try:
            svc.ensure_loaded()
        except Exception as exc:
            engine.spawn = old
            try:
                if engine.alive():
                    engine.unload()
                svc.ensure_loaded()
            except Exception as rollback:
                raise RuntimeError(f"Load failed ({exc}), restore failed ({rollback})") from rollback
            return 503, {"error": f"Load failed, previous profile restored: {exc}"}
        svc.stralith_profile = profile
        return 200, {"status": "loaded", "profile": profile}
    finally:
        svc.fifo.release()


def control(svc, body):
    drafter = os.environ["STRALITH_DRAFTER"]
    current = getattr(svc, "stralith_profile", json.loads(os.environ["STRALITH_PROFILE"]))
    if not body:
        return 200, {"profile": current, "drafter": drafter, "loaded": svc.loaded()}
    if set(body) != {"profile", "previous"}:
        raise ValueError("Expected profile and previous")
    if body["previous"] != current["digest"]:
        return 409, {"error": "profile changed"}
    profile = body["profile"]
    if profile == current and svc.loaded():
        return 200, {"status": "unchanged", "profile": current}
    home, patch = settings(Path(os.environ["LOCALAPPDATA"]) / "Stralith", drafter, profile)
    binary, args, cwd, log, env = svc.engine.spawn
    env = dict(env or os.environ)
    for k in ("STRALITH_LORA", "STRALITH_BASE", "STRALITH_OVERLAY"):
        env.pop(k, None)
    env.update(patch, HOME=str(home), USERPROFILE=str(home))
    # Keep the running server's log stream, but isolate any on-disk conversation state.
    args = list(args)
    if "--conversation-cache-dir" in args:
        args[args.index("--conversation-cache-dir") + 1] = str(home / "conversations")
    return replace_worker(svc, (binary, args, cwd, log, env), profile)
