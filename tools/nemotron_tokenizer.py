"""Build the pack's tokenizer/ files from a Nemotron-Labs-Cascade-3-30B-A3B Hugging Face directory.

Read-only on the HF directory: `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` and the root
`chat_template.jinja` (this checkpoint's tokenizer_config.json carries no chat_template) give the tokenizer metadata in
the shape tools/tokenizer.py's `extract_metadata` takes. The output is the same five `tokenizer/` sections the converter
writes (`vocab.json`, `merges.txt`, `token_type.json`, `tokenizer.json`, `chat_template.jinja`):

    python tools/nemotron_tokenizer.py --hf-dir <HF dir> --out <pack dir> [--check]

The vocabulary is byte-level BPE with `ignore_merges=true` and the checkpoint's own Split pre-tokenizer:

    [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+
    |[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*
    |\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+

tools/tokenizer.py names that pre-tokenizer `nemotron_h` (llama.cpp's NEMOTRON_3_5_EMBD/TEKKEN rule) and sets
`ignore_merges` for it; this builder refuses to write a pack if that registration is missing or differs, so a pack can
never name a rule the server would silently tokenize as another model's. All 131072 ids are in the BPE vocabulary:
0-2 are `<unk>`, `<s>`, `</s>`; 3-17 are the template's other special and markup tokens; 18-999 are special placeholders
(`<SPECIAL_n>`). Ids of tokens in `added_tokens` are CONTROL (3) when marked special or spelled `<|...|>`, USER_DEFINED
(4) otherwise (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`), and NORMAL (1)
for the rest. The tokenizer's eos is `<|im_end|>` (11); generation_config.json's eos ids are `</s>` (2) and
`<|im_end|>` (11). `add_bos_token` is false and the template writes no `<s>`.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import tokenizer as T  # noqa: E402

PRE_NAME = "nemotron_h"
# The checkpoint's tokenizer.json pre_tokenizer. Split regex, byte-for-byte.
HF_SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
            r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
VOCAB_SIZE = 131072
N_MERGES = 269443
# the six added tokens that are matched as markup, not controls (tokenizer.json added_tokens special=false)
USER_DEFINED = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")
CONTROL, NORMAL, USER = 3, 1, 4


def _load_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_pre_tokenizer(tj: dict) -> None:
    """The checkpoint's pre-tokenizer is the Split regex above followed by ByteLevel's byte map (no second regex)."""
    pre = tj.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") or []
    parts = [(s.get("type"), s) for s in steps]
    if [kind for kind, _ in parts] != ["Split", "ByteLevel"]:
        raise ValueError(f"tokenizer.json: expected Split + ByteLevel pre-tokenizers, got {[k for k, _ in parts]}")
    split, byte_level = parts[0][1], parts[1][1]
    if split.get("pattern", {}).get("Regex") != HF_SPLIT or split.get("behavior", "Isolated") != "Isolated" \
            or split.get("invert", False):
        raise ValueError("tokenizer.json: the pre-tokenizer is not the Nemotron-H Split regex (Isolated, not inverted)")
    if byte_level.get("add_prefix_space", False) or byte_level.get("use_regex", False):
        raise ValueError("tokenizer.json: ByteLevel must map bytes only (no prefix space, use_regex false)")
    model = tj.get("model") or {}
    if model.get("type") != "BPE" or model.get("ignore_merges") is not True:
        raise ValueError("tokenizer.json: expected BPE with ignore_merges=true")
    if not (tj.get("normalizer") is None):
        raise ValueError("tokenizer.json: expected no normalizer")


def hf_metadata(hf_dir) -> dict:
    """GGUF-shaped tokenizer metadata (`tokenizer.ggml.*` + `tokenizer.chat_template`) for `tools.tokenizer.extract_metadata`.
    Mirrors what the converter's `checkpoint.tokenizer_kv(ck, "nemotron_h", HF_SPLIT)` gives."""
    hf_dir = pathlib.Path(hf_dir)
    tj = _load_json(hf_dir / "tokenizer.json")
    tcfg = _load_json(hf_dir / "tokenizer_config.json")
    gen = _load_json(hf_dir / "generation_config.json") if (hf_dir / "generation_config.json").is_file() else {}
    check_pre_tokenizer(tj)
    model = tj["model"]
    vocab = model["vocab"]
    if len(vocab) != VOCAB_SIZE:
        raise ValueError(f"tokenizer.json: vocab is {len(vocab)} entries, expected {VOCAB_SIZE}")
    rev = {int(i): t for t, i in vocab.items()}
    if sorted(rev) != list(range(VOCAB_SIZE)):
        raise ValueError("tokenizer.json: vocabulary ids are not 0..vocab_size-1")
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    if len(added) != 1000 or sorted(added) != list(range(1000)):
        raise ValueError("tokenizer.json: expected 1000 added tokens at ids 0..999")
    for i, a in added.items():
        if rev.get(i) != a["content"]:
            raise ValueError(f"tokenizer.json: added token {i} {a['content']!r} differs from the vocabulary's {rev.get(i)!r}")
    tokens, types = [], []
    for i in range(VOCAB_SIZE):
        tokens.append(rev[i])
        if i in added:
            t = added[i]
            control = bool(t.get("special")) or (t["content"].startswith("<|") and t["content"].endswith("|>"))
            types.append(CONTROL if control else USER)
        else:
            types.append(NORMAL)
    for i, tag in enumerate(USER_DEFINED):
        if types[12 + i] != USER or tokens[12 + i] != tag:
            raise ValueError(f"tokenizer.json: id {12 + i} is not the user-defined {tag!r}")
    if types.count(CONTROL) != 994 or types.count(USER) != 6:
        raise ValueError(f"tokenizer.json: expected 994 control + 6 user-defined added tokens, got "
                         f"{types.count(CONTROL)} + {types.count(USER)}")
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    if len(merges) != N_MERGES:
        raise ValueError(f"tokenizer.json: {len(merges)} merges, expected {N_MERGES}")
    if any(len(m.split(" ")) != 2 for m in merges):
        raise ValueError("tokenizer.json: a merge is not a pair")

    rev_inv = {t: i for i, t in enumerate(tokens)}

    def token_id(key):
        v = tcfg.get(key)
        v = v.get("content") if isinstance(v, dict) else v
        return rev_inv.get(v) if v else None

    eos, pad, bos = token_id("eos_token"), token_id("pad_token"), token_id("bos_token")
    if bos is None:
        bos = gen.get("bos_token_id")
    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": PRE_NAME, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    for k, v in (("eos", eos), ("padding", pad), ("bos", bos)):
        if v is not None:
            kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    tpl = hf_dir / "chat_template.jinja"
    template = tpl.read_text(encoding="utf-8") if tpl.is_file() else tcfg.get("chat_template")
    if not template:
        raise ValueError(f"{hf_dir}: no chat template (root chat_template.jinja or tokenizer_config.json chat_template)")
    kv["tokenizer.chat_template"] = template
    return kv


def _check_registration() -> None:
    """tools/tokenizer.py must name this pre-tokenizer `nemotron_h`, with the checkpoint's regex and ignore_merges."""
    have = T.PRE_PATTERNS.get(PRE_NAME)
    if have is None:
        raise RuntimeError(f"tools/tokenizer.py has no {PRE_NAME!r} pre-tokenizer: add it before building a pack")
    if list(have) != [HF_SPLIT]:
        raise RuntimeError(f"tools/tokenizer.py's {PRE_NAME!r} pattern differs from the checkpoint's Split regex")
    if PRE_NAME not in T.IGNORE_MERGES:
        raise RuntimeError(f"tools/tokenizer.py has {PRE_NAME!r} without ignore_merges")


def write_pack_tokenizer(hf_dir, out_dir) -> dict:
    """Write `<out_dir>/tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json,chat_template.jinja}` from
    `hf_dir`; returns the tokenizer.json config it wrote."""
    _check_registration()
    return T.extract_metadata(hf_metadata(hf_dir), out_dir)


CORPUS = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "XMLHttpRequest and snake_case_name",
          "def f(x):\n\treturn x  # comment\n", "你好，世界", "مرحبا", "\U0001f600\U0001f680", "e\u0301\u0301 combining",
          "!\u0301a", "\x00\x01\x7f control", "1234567890", "a/b/\r\n", "it's we're I'll they'd",
          "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>",
          "<|im_start|>assistant\n<think>plan</think>done<|im_end|>\n"
          "<|im_start|>tool\n<tool_response>\n42\n</tool_response>\n<|im_end|>\n"]


def check(hf_dir) -> int:
    """Split with the checkpoint's regex and the pack's pre-tokenizer, and round-trip a corpus through the vocabulary."""
    _check_registration()
    import regex
    rx = regex.compile(HF_SPLIT)
    tk = T.Tokenizer.from_metadata(hf_metadata(hf_dir))
    bad = 0
    for s in CORPUS:
        if tk._split(s) != rx.findall(s):
            print(f"  *** split differs from the checkpoint's regex *** {s[:50]!r}")
            bad += 1
        ids = tk.encode(s, parse_special=True)
        if tk.decode(ids) != s:
            print(f"  *** ROUND TRIP FAILED *** {s[:40]!r} -> {len(ids)} ids")
            bad += 1
    print(f"pre-tokenizer {PRE_NAME}: {len(CORPUS)} strings split and round-tripped, {bad} failed")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hf-dir", required=True, help="the Hugging Face checkpoint directory")
    ap.add_argument("--out", default=None, help="write <out>/tokenizer/ (absent: only check)")
    ap.add_argument("--check", action="store_true", help="also print the pre-tokenizer check")
    a = ap.parse_args()
    if a.check:
        if check(a.hf_dir):
            return 1
    if a.out is None:
        return 0
    cfg = write_pack_tokenizer(a.hf_dir, a.out)
    print("tokenizer/: vocab %d, merges %d, pre %s, specials %s"
          % (cfg["vocab_size"], cfg["n_merges"], cfg["pre"], cfg["special_ids"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
