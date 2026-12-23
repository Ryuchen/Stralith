"""CLI checks on the tiny synthetic Muse-Glimmer pack: prompt token ids are range-checked against the vocabulary before
the weights load, and --vision/--vision-external are refused by the text-only first-light adapter.

Builds the tiny pack from tools/convert's mini release fixture into a temporary directory, then runs the engine binary.
Usage: prompt_ids_test.py <stralith.exe> <repo root>. Exits 77 when the fixture or the converter is unavailable.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: prompt_ids_test.py <stralith.exe> <repo root>")
        return 2
    exe = pathlib.Path(argv[1]).resolve()
    root = pathlib.Path(argv[2]).resolve()
    if not exe.is_file():
        print("skip: no engine binary at", exe)
        return 77
    sys.path.insert(0, str(root / "tools" / "convert"))
    sys.path.insert(0, str(root / "tools"))
    try:
        import test_checkpoint_museglimmer as fixture   # the converter's mini NVFP4 release (V = 300)
    except Exception as e:   # numpy or a converter module missing
        print("skip: converter fixture unavailable:", e)
        return 77
    tmp = tempfile.TemporaryDirectory()
    d = pathlib.Path(tmp.name)
    (d / "hf").mkdir()
    fixture.Release(d / "hf")
    pack = d / "muse_tiny.basalt"
    conv = subprocess.run([sys.executable, str(root / "tools" / "convert" / "convert.py"), "--checkpoint", str(d / "hf"),
                           "--out", str(pack)], capture_output=True, text=True, cwd=str(root))
    if conv.returncode != 0:
        print("FAIL: converting the tiny release:\n" + conv.stdout[-2000:] + conv.stderr[-2000:])
        return 1
    n_vocab = int(fixture.V)
    failures = 0

    def check(ok: bool, what: str, detail: str = "") -> None:
        nonlocal failures
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            failures += 1
            if detail:
                print("  " + detail.replace("\n", "\n  ")[-1500:])

    def run(tokens: str | None, *extra: str) -> subprocess.CompletedProcess[str]:
        args = [str(exe), "--model", str(pack), "--max-new", "1", "--max-context", "2048", *extra]
        if tokens is not None:
            args += ["--tokens", tokens]
        return subprocess.run(args, capture_output=True, text=True, timeout=180, cwd=str(root))

    # Out-of-vocabulary prompt ids: a clean refusal (exit 2) naming the id and the range, before any model load and with no
    # CUDA fault. 999 is the reviewer's repro; n_vocab is the first id past the table.
    for bad in ("999", str(n_vocab)):
        r = run(f"1,2,{bad}")
        text = r.stdout + r.stderr
        check(r.returncode == 2 and f"token 3 is {bad}, outside the vocabulary 0..{n_vocab - 1}" in text,
              f"--tokens 1,2,{bad} is refused before the weights load (exit 2)", text)
        check("illegal memory access" not in text.lower() and "CUDA" not in text, f"--tokens 1,2,{bad}: no CUDA fault", text)
    # The last valid id and a plain prompt still run.
    r = run(f"1,2,{n_vocab - 1}")
    check(r.returncode == 0 and "\nT " in ("\n" + r.stdout), f"--tokens 1,2,{n_vocab - 1} (n_vocab-1) generates", r.stdout + r.stderr)
    r = run("1,2,3,4")
    check(r.returncode == 0 and "\nT " in ("\n" + r.stdout), "valid --tokens 1,2,3,4 still generates", r.stdout + r.stderr)
    # --vision and --vision-external: refused as text-only first light (exit 2), not silently accepted.
    for flag in ("--vision", "--vision-external"):
        r = run("1,2,3,4", flag)
        text = r.stdout + r.stderr
        check(r.returncode == 2 and "text-only first-light" in text, f"{flag} is refused as text-only first-light", text)
        check("\nT " not in ("\n" + r.stdout), f"{flag}: no tokens generated", r.stdout + r.stderr)
    # --image (the one-shot picture flag) is refused the same way, before the model loads.
    r = run("1,2,3,4", "--image", str(pack), "--image-at", "1")
    text = r.stdout + r.stderr
    check(r.returncode == 2 and "text-only first-light" in text and "--image" in text, "--image is refused as text-only first-light", text)
    tmp.cleanup()
    print("FAILED" if failures else "all ok")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
