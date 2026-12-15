"""Loopback-only acceptance checks for the personal Qwen4 profile."""
import _thread
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, build_opener, ProxyHandler

LOCAL = build_opener(ProxyHandler({}))


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fixtures():
    # Simple solid-color signals with known labels, independent of external media.
    with tempfile.TemporaryDirectory() as tmp:
        image = Path(tmp) / "green.png"
        video = Path(tmp) / "red-blue.mp4"
        ff = ["ffmpeg", "-loglevel", "error", "-nostdin", "-f", "lavfi", "-i"]
        subprocess.run([*ff, "color=lime:s=256x256", "-frames:v", "1", image], check=True)
        subprocess.run([*ff, "color=red:s=256x256:r=4:d=2", "-f", "lavfi", "-i",
                        "color=blue:s=256x256:r=4:d=2", "-filter_complex",
                        "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "libx264", video], check=True)
        for path, mime in [(image, "image/png"), (video, "video/mp4")]:
            yield f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def verify(url, alias, key, profile=None, log_snapshot=None):
    secret = key.read_text(encoding="ascii").strip()
    headers = {"Authorization": "Bearer " + secret, "Content-Type": "application/json"}
    results = {"profile": profile or "running server"}

    def call(route, payload=None):
        data = None if payload is None else json.dumps(payload).encode()
        request = Request(url + route, data, headers)
        try:
            return LOCAL.open(request, timeout=180)
        except HTTPError as exc:
            raise RuntimeError(f"{route} HTTP {exc.code}: {exc.read(500)!r}") from exc

    def api(route, payload=None):
        with call(route, payload) as response:
            return json.load(response)

    try:
        with LOCAL.open(url + "/v1/models", timeout=5):
            raise RuntimeError("Expected authenticated service")
    except HTTPError as e:
        require(e.code in (401, 403), f"Unexpected auth status {e.code}")
    with call("/") as page:
        require("text/html" in page.headers.get("Content-Type", ""), "Management page unavailable")
    require("paths" in api("/openapi.json"), "Missing API documentation")
    ids = [m["id"] for m in api("/v1/models")["data"]]
    require(alias in ids, f"Unexpected models {ids}")
    results["model"] = alias
    print("PASS authentication and model list", flush=True)
    chat = "/v1/chat/completions"
    base = dict(model=alias, temperature=0, max_tokens=32, enable_thinking=False)

    def answer(content):
        data = api(chat, dict(base, messages=[dict(role="user", content=content)]))
        return data["choices"][0]["message"]["content"].strip()

    require("42" in answer("只输出 19 加 23 的结果。"), "chat failed")
    print("PASS chat", flush=True)
    for route, params, field in [
        ("/v1/responses", dict(input="Reply with OK only.", max_output_tokens=64), "output"),
        ("/v1/messages", dict(messages=[dict(role="user", content="Reply with OK only.")],
                              max_tokens=64, thinking={"type": "disabled"}), "content"),
    ]:
        result = api(route, dict(model=alias, **params))
        require(bool(result.get(field)), f"{route} returned no {field}")
        results[route] = True
        print("PASS", route, flush=True)

    fn = {"name": "lookup", "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "enum": ["Shanghai"]}}, "required": ["city"]}}
    data = api(chat, dict(base, max_tokens=96,
                         messages=[dict(role="user", content="Call lookup for Shanghai.")],
                         tools=[dict(type="function", function=fn)],
                         tool_choice={"type": "function", "function": {"name": "lookup"}}))
    tool = data["choices"][0]["message"]["tool_calls"][0]["function"]
    require(tool["name"] == "lookup" and json.loads(tool["arguments"])["city"] == "Shanghai",
            "Tool-call payload mismatch")
    results["tool_call"] = True
    print("PASS tool-call JSON (no tool executed)", flush=True)

    green, clip = fixtures()
    for kind, media, prompt, expected in [
        ("image_url", green, "What color fills the picture? Answer one English word.", ["green"]),
        ("video_url", clip, "Name the two colors shown in chronological order. Use only English color names.", ["red", "blue"]),
    ]:
        start = time.perf_counter()
        reply = answer([{"type": kind, kind: {"url": media}}, {"type": "text", "text": prompt}])
        lower = reply.lower()
        indices = [lower.find(name) for name in expected]
        require(min(indices) >= 0 and indices == sorted(indices), f"{kind}: {reply}")
        results[kind] = {"answer": reply, "seconds": round(time.perf_counter() - start, 3)}
        print("PASS", kind, results[kind], flush=True)

    rows = []
    for topic in ["二分查找", "归并排序", "哈希冲突"]:
        prompt = f"请向初学者解释{topic}的原理和使用场景，写一篇约五百字的中文教程。"
        body = dict(base, messages=[dict(role="user", content=prompt)], max_tokens=128,
                    stream=True, stream_options={"include_usage": True})
        first = last = count = None
        digest = hashlib.sha256()
        done = False
        start = time.perf_counter()
        with call(chat, body) as stream:
            for line in stream:
                if not line.startswith(b"data:"):
                    continue
                if line[5:].strip() == b"[DONE]":
                    done = True
                    break
                item = json.loads(line[5:])
                if item.get("usage"):
                    count = item["usage"]["completion_tokens"]
                for choice in item.get("choices", []):
                    if choice.get("delta", {}).get("content"):
                        digest.update(choice["delta"]["content"].encode("utf-8"))
                        last = time.perf_counter()
                        first = first or last
        require(done and first and last > first and count and count > 1, "Incomplete SSE stream")
        row = dict(topic=topic, sha256=digest.hexdigest(), completion_tokens=count, first_text_s=round(first-start, 3),
                   elapsed_s=round(time.perf_counter()-start, 3),
                   approx_tokens_s=round((count-1)/(last-first), 2))
        rows.append(row)
        print("PASS SSE", row, flush=True)
    results["warm_chat"] = rows
    prompts = [f"Only output the number resulting from 50 plus {i}." for i in range(8)]
    with ThreadPoolExecutor(max_workers=8) as pool:
        answers = list(pool.map(answer, prompts))
    require(all(str(50 + i) in text for i, text in enumerate(answers)), f"Batch replies: {answers}")
    results["concurrent_requests"] = len(answers)
    print("PASS 8 concurrent clients", flush=True)
    history = [dict(role="user", content="Remember this identifier: KITE-739. Only reply OK.")]
    ack = api(chat, dict(base, messages=history))["choices"][0]["message"]["content"]
    history.extend([dict(role="assistant", content=ack),
                    dict(role="user", content="Only return the identifier I asked you to remember.")])
    recall = api(chat, dict(base, messages=history))["choices"][0]["message"]["content"]
    require("KITE-739" in recall, f"Multi-turn recall failed: {recall}")
    results["multi_turn"] = True
    print("PASS multi-turn recall", flush=True)
    if log_snapshot is not None:
        path, start = log_snapshot
        with path.open("rb") as stream:
            stream.seek(start)
            log = stream.read().decode("utf-8", errors="replace")
        results["native"] = confirm_backend(log, profile)
    target = Path("logs") / time.strftime("acceptance-%Y%m%d-%H%M%S.json")
    target.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(target, flush=True)


def check_projections(log, enabled):
    for stage in ("GDN fused output", "paired KV", "QSA direct Q8"):
        require((f"stralith: {stage} enabled" in log) == enabled, f"Unexpected projection path for {stage}")


def check_experiments(log, profile):
    check_projections(log, bool(profile.get("fused_proj")))
    require(("stralith: HC router Q8 enabled" in log) == bool(profile.get("hc_router")), "Unexpected HC router Q8 path")
    for key, marker in (("nvfp4_tiles", "NVFP4 short tiles"), ("selective_rows", "selective CPU rows"),
                        ("adaptive_mtp", "adaptive MTP")):
        require((f"stralith: {marker} enabled" in log) == bool(profile.get(key)), f"Unexpected {marker} path")


def confirm_backend(log, profile):
    """Check this process's native log rather than trusting the requested flags."""
    check_experiments(log, profile)
    counts = re.findall(r"LoRA loaded: (\d+) projections", log)
    expected = [str(profile["lora"]["count"])] if profile.get("lora", {}).get("count") else []
    require(counts == expected, f"LoRA load mismatch: {counts} vs {expected}")
    if profile.get("lora", {}).get("zhstyle"):
        for section in ("dense", "dense_i8"):
            require(f"mapped {section} overlay" in log, f"Missing overlay: {section}")
    passes = profile["loop"]
    header = next((line for line in log.splitlines() if "loop adapter " in line), "")
    if passes:
        require(re.search(rf"T={passes}\b", header), f"Loop pass count not confirmed: {header}")
    else:
        require(not header, f"Unexpected adapter loaded: {header}")
    marker = {"mtp": "basalt mtp: draft layer loaded", "dflash2": "basalt dflash2: lane 0:"}
    require(marker[profile["drafter"]] in log, "Drafter was not loaded")
    samples = re.findall(r"128 generated in .*?drafts accepted (\d+) of (\d+)", log)
    require(len(samples) == 3, f"Expected 3 draft counters: {samples}")
    accepted, proposed = (sum(map(int, xs)) for xs in zip(*samples))
    require(0 < accepted <= proposed, "No accepted drafts")
    print(f"PASS native {profile} accepted {accepted}/{proposed}", flush=True)
    return dict(adapter=header.partition("loop adapter ")[2], accepted=accepted, proposed=proposed)


def isolated_test(url, alias, key, binary, config, extra, profile, run=verify):
    """Run the unmodified server in this console and use its normal Ctrl+C cleanup."""
    from serve import server
    from serve.engine.modelfile import cache_dir
    from tools.model_file import ModelFile
    model = json.loads(config.read_text("utf-8"))["models"][0]["model"]
    path = cache_dir(ModelFile(model)) / "engine.log"
    snapshot = (path, path.stat().st_size if path.exists() else 0)
    with binary.open("rb") as f:
        profile["sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    passed = threading.Event()

    def client():
        try:
            for _ in range(180):
                time.sleep(1)
                try:
                    with LOCAL.open(url + "/health", timeout=2) as resp:
                        if json.load(resp).get("loaded"):
                            break
                except OSError:
                    continue
            else:
                raise RuntimeError("Timeout waiting for Qwen4")
            run(url, alias, key, profile, snapshot)
            passed.set()
        finally:
            _thread.interrupt_main()

    sys.argv = ["serve.server", "--engine-bin", str(binary), "--config", str(config),
                "--api-key-file", str(key), *extra]
    threading.Thread(target=client, daemon=True).start()
    rc = server.main()
    return rc or int(not passed.is_set())
