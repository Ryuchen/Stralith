"""`stralith serve` hands the Python server its arguments, with MODEL.basalt and the --config/--model paths made absolute.

    STRALITH_BIN=bin/stralith python3 -m unittest tools.test_serve_launcher
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENGINE = Path(os.environ.get("STRALITH_BIN",
                             ROOT / "bin" / ("stralith.exe" if sys.platform == "win32" else "stralith"))).resolve()


def recording_stub(d: Path, out: Path) -> Path:
    """A program that writes its own arguments, one per line, to `out` and exits 0."""
    if sys.platform != "win32":
        stub = d / "python"
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{out}"\n')
        stub.chmod(0o755)
        return stub
    # The engine starts the interpreter through CreateProcessW, which runs a batch file, and moves the child's
    # directory to the repository root first: every path in the body has to be absolute. `%~1` drops the quotes the
    # spawn adds around an argument holding a space, and writing the redirect before the command keeps echo from
    # appending a space to the line.
    stub = d / "python.cmd"
    body = ["@echo off",
            f'type nul > "{out}"',
            ":loop",
            'if "%~1"=="" goto end',
            f'>>"{out}" echo %~1',
            "shift",
            "goto loop",
            ":end",
            "exit /b 0"]
    stub.write_text("\r\n".join(body) + "\r\n", encoding="ascii")
    return stub


@unittest.skipUnless(ENGINE.is_file(), f"build {ENGINE.name} first")
class ServeLauncher(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name).resolve()
        self.dir = d
        (d / "m.basalt").write_text("")
        (d / "c.json").write_text("{}")
        self.out = d / "argv.txt"
        self.stub = recording_stub(d, self.out)

    def tearDown(self):
        self.tmp.cleanup()

    def served(self, *args: str) -> list[str]:
        r = subprocess.run([str(ENGINE), "serve", *args, "--python", str(self.stub)], capture_output=True, text=True, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        argv = self.out.read_text().splitlines()
        self.assertEqual(argv[:2], ["-m", "serve.server"])
        self.assertEqual(argv[2], "--engine-bin")
        return argv[4:]

    def test_option_values_pass_through(self):
        self.assertEqual(self.served("--config", "c.json", "--parallel", "4"), ["--config", str(self.dir / "c.json"), "--parallel", "4"])

    @unittest.skipUnless(os.name == "posix", "symlinks")
    def test_a_symlinked_config_keeps_its_name(self):
        # the server resolves the config's relative paths against the directory of this path: the link's, not its target's
        real = self.dir / "real"
        real.mkdir()
        (real / "c.json").write_text("{}")
        (self.dir / "link.json").symlink_to(real / "c.json")
        self.assertEqual(self.served("--config", "link.json"), ["--config", str(self.dir / "link.json")])

    def test_joined_paths_are_made_absolute(self):
        self.assertEqual(self.served("--config=c.json", "--model=m.basalt", "--parallel", "4"),
                         ["--config", str(self.dir / "c.json"), "--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_first_bare_argument_is_the_model(self):
        self.assertEqual(self.served("m.basalt", "--parallel", "4"), ["--model", str(self.dir / "m.basalt"), "--parallel", "4"])

    def test_later_bare_word_is_not_a_model(self):
        self.assertEqual(self.served("--max-context", "4096", "--parallel", "4", "--config", "c.json"),
                         ["--max-context", "4096", "--parallel", "4", "--config", str(self.dir / "c.json")])


if __name__ == "__main__":
    unittest.main()
