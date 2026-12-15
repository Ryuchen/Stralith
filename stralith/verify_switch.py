"""Run with python -m stralith.verify_switch on the dedicated test server."""
import json
import subprocess
import sys
from urllib.request import Request

from . import verify
from .__main__ import main
from .switch import request, OFF


def exercise(url, alias, key, profile, snapshot):
    def switch(*args):
        subprocess.run([sys.executable, "-X", "utf8", "-m", "stralith", "switch", "--lora", *args],
                       check=True, timeout=300)
        return request(url, key, {})["profile"]

    def log_tail():
        with snapshot[0].open("rb") as f:
            f.seek(snapshot[1])
            return f.read().decode("utf-8", "replace")

    verify.require(request(url, key, {})["profile"] == OFF, "Expected clean base")
    verify.require("LoRA loaded" not in log_tail(), "Base started with adapter")
    zh = switch("zhstyle")
    verify.require(zh["zhstyle"] and zh["count"] == 40, "Wrong ZhStyle profile")
    verify.require("mapped dense_i8 overlay" in log_tail() and "LoRA loaded: 40" in log_tail(), "Missing native load")
    verify.require(switch("zhstyle") == zh and log_tail().count("LoRA loaded: 40") == 1, "Repeated load")
    payload = dict(model=alias, temperature=0, enable_thinking=False, stream=True, max_tokens=512,
                   messages=[dict(role="user", content="从一开始逐个列举到一千，用逗号分隔。")])
    req = Request(url + "/v1/chat/completions", json.dumps(payload).encode(),
                  {"Authorization": "Bearer " + key.read_text("ascii").strip(), "Content-Type": "application/json"})
    with verify.LOCAL.open(req, timeout=60) as stream:
        for line in stream:
            if line.startswith(b"data:") and b"content" in line:
                break
        try:
            request(url, key, {"profile": OFF, "previous": zh["digest"]})
        except RuntimeError as exc:
            verify.require("409" in str(exc), str(exc))
        else:
            raise RuntimeError("Switched while generating")
        verify.require(b"[DONE]" in stream.read(), "Stream interrupted")
    print("PASS busy switch preserved SSE", flush=True)
    reduced = switch("zhstyle", "--lora-scale", "0.8")
    verify.require(reduced["scale"] == 0.8 and reduced["digest"] != zh["digest"], "Scale not changed")
    verify.require(log_tail().count("LoRA loaded: 40") == 2, "Missing reloaded adapter")
    verify.require(switch("off") == OFF, "Could not return to base")
    verify.require(log_tail().count("LoRA loaded: 40") == 2, "Unexpected LoRA on clean base")
    print("PASS off -> ZhStyle 1 -> 0.8 -> off", flush=True)
    verify.verify(url, alias, key)


if __name__ == "__main__":
    sys.argv = ["stralith", "test", "--lora", "off"]
    sys.exit(main(test_runner=exercise))
