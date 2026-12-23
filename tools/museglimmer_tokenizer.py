"""Build the pack's tokenizer/ files from a Muse-Glimmer-1.5-30B-Cyber-NVFP4 Hugging Face directory.

Read-only on the HF directory: `tokenizer.json`, `tokenizer_config.json`, `generation_config.json` and the root
`chat_template.jinja` give the tokenizer metadata in the shape tools/tokenizer.py's `extract_metadata` takes. The
output is the same five `tokenizer/` sections the converter writes (`vocab.json`, `merges.txt`, `token_type.json`,
`tokenizer.json`, `chat_template.jinja`):

    python tools/museglimmer_tokenizer.py --hf-dir <HF dir> --out <pack dir> [--check]

The vocabulary is byte-level BPE with `ignore_merges=true` and the release's own Split pre-tokenizer (OpenAI's o200k
expression, the one llama.cpp gives LLAMA_VOCAB_PRE_TYPE_GPT4O):

    [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    |[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    |\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+

tools/tokenizer.py names that pre-tokenizer `museglimmer` and sets `ignore_merges` for it; this builder refuses to write
a pack if that registration is missing or differs, so a pack can never name a rule the server would silently tokenize
as another model's. The BPE vocabulary is 200000 entries (ids 0..199999, NORMAL); 2048 added tokens follow at ids
200000..202047, all special `<|...|>` control tokens (CONTROL). The template's framing tokens are `<|begin_of_text|>` 200000,
`<|end_of_text|>` 200001, `<|eom|>` 200007, `<|eot|>` 200008, `<|finetune_right_pad|>` 200018, `<|start|>` 200022,
`<|message|>` 200023; media tokens are `<|image_start|>` 200080, `<|image_end|>` 200081, `<|vid_start|>` 200082,
`<|vid_end|>` 200083, `<|vid_frame_separator|>` 200087, `<|image|>` 200090, `<|video|>` 200091, `<|patch|>` 200092.
`add_bos_token` is false; generation_config.json's eos ids are [200001, 200008] (`<|end_of_text|>`, `<|eot|>`).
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

PRE_NAME = "museglimmer"
# The release's tokenizer.json pre_tokenizer Split regex, byte-for-byte (tools/tokenizer.py's INKLING2_PATTERNS[0]).
HF_SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
            r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
VOCAB_SIZE = 202048
BASE_VOCAB = 200000
N_ADDED = 2048
N_MERGES = 439802
CONTROL, NORMAL, USER = 3, 1, 4
# The release's added tokens are all special controls (`special=true` and `<|...|>` spelled); none are user-defined.
USER_DEFINED: tuple[str, ...] = ()


def _load_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_pre_tokenizer(tj: dict) -> None:
    """The release's pre-tokenizer is the Split regex above followed by ByteLevel's byte map (no second regex)."""
    pre = tj.get("pre_tokenizer") or {}
    steps = pre.get("pretokenizers") or []
    parts = [(s.get("type"), s) for s in steps]
    if [kind for kind, _ in parts] != ["Split", "ByteLevel"]:
        raise ValueError(f"tokenizer.json: expected Split + ByteLevel pre-tokenizers, got {[k for k, _ in parts]}")
    split, byte_level = parts[0][1], parts[1][1]
    if split.get("pattern", {}).get("Regex") != HF_SPLIT or split.get("behavior", "Isolated") != "Isolated" \
            or split.get("invert", False):
        raise ValueError("tokenizer.json: the pre-tokenizer is not the Muse Glimmer (o200k) Split regex")
    if byte_level.get("add_prefix_space", False) or byte_level.get("use_regex", False):
        raise ValueError("tokenizer.json: ByteLevel must map bytes only (no prefix space, use_regex false)")
    model = tj.get("model") or {}
    if model.get("type") != "BPE" or model.get("ignore_merges") is not True:
        raise ValueError("tokenizer.json: expected BPE with ignore_merges=true")
    if tj.get("normalizer") is not None:
        raise ValueError("tokenizer.json: expected no normalizer")


def hf_metadata(hf_dir) -> dict:
    """GGUF-shaped tokenizer metadata (`tokenizer.ggml.*` + `tokenizer.chat_template`) for `tools.tokenizer.extract_metadata`.
    Mirrors what the converter's `checkpoint.tokenizer_kv(ck, "museglimmer", HF_SPLIT)` gives (the converter also puts
    `tokenizer.chat_protocol = "museglimmer"` in the model's gguf_kv, not in tokenizer.json)."""
    hf_dir = pathlib.Path(hf_dir)
    tj = _load_json(hf_dir / "tokenizer.json")
    tcfg = _load_json(hf_dir / "tokenizer_config.json")
    check_pre_tokenizer(tj)
    model = tj["model"]
    vocab = model["vocab"]
    if len(vocab) != BASE_VOCAB:
        raise ValueError(f"tokenizer.json: base vocab is {len(vocab)} entries, expected {BASE_VOCAB}")
    if sorted(int(i) for i in vocab.values()) != list(range(BASE_VOCAB)):
        raise ValueError("tokenizer.json: base vocabulary ids are not 0..199999")
    added = {int(a["id"]): a for a in tj.get("added_tokens", [])}
    if len(added) != N_ADDED or sorted(added) != list(range(BASE_VOCAB, VOCAB_SIZE)):
        raise ValueError(f"tokenizer.json: expected {N_ADDED} added tokens at ids {BASE_VOCAB}..{VOCAB_SIZE - 1}")
    for i, a in added.items():
        if not (a.get("special") is True and a["content"].startswith("<|") and a["content"].endswith("|>")):
            raise ValueError(f"tokenizer.json: added token {i} {a['content']!r} is not a special <|...|> control")
    rev = {int(i): t for t, i in vocab.items()}
    for i, a in added.items():
        if i in rev:
            raise ValueError(f"tokenizer.json: added token {i} overlaps the base vocabulary")
        rev[i] = a["content"]
    tokens, types = [], []
    for i in range(VOCAB_SIZE):
        tokens.append(rev[i])
        types.append(NORMAL if i < BASE_VOCAB else CONTROL)
    if types.count(CONTROL) != N_ADDED or types.count(NORMAL) != BASE_VOCAB or types.count(USER) != len(USER_DEFINED):
        raise ValueError("tokenizer.json: unexpected token type counts")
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
    if eos is None or pad is None or bos is None:
        raise ValueError(f"tokenizer_config.json: missing a bos/eos/pad token ({bos}, {eos}, {pad})")
    kv = {"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": PRE_NAME, "tokenizer.ggml.tokens": tokens,
          "tokenizer.ggml.token_type": types, "tokenizer.ggml.merges": merges}
    for k, v in (("eos", eos), ("padding", pad), ("bos", bos)):
        kv[f"tokenizer.ggml.{k}_token_id"] = int(v)
    kv["tokenizer.ggml.add_bos_token"] = bool(tcfg.get("add_bos_token", False))
    tpl = hf_dir / "chat_template.jinja"
    template = tpl.read_text(encoding="utf-8") if tpl.is_file() else tcfg.get("chat_template")
    if not template:
        raise ValueError(f"{hf_dir}: no chat template (root chat_template.jinja or tokenizer_config.json chat_template)")
    kv["tokenizer.chat_template"] = template
    return kv


def _check_registration() -> None:
    """tools/tokenizer.py must name this pre-tokenizer `museglimmer`, with the release's regex and ignore_merges."""
    have = T.PRE_PATTERNS.get(PRE_NAME)
    if have is None:
        raise RuntimeError(f"tools/tokenizer.py has no {PRE_NAME!r} pre-tokenizer: add it before building a pack")
    if list(have) != [HF_SPLIT]:
        raise RuntimeError(f"tools/tokenizer.py's {PRE_NAME!r} pattern differs from the release's Split regex")
    if PRE_NAME not in T.IGNORE_MERGES:
        raise RuntimeError(f"tools/tokenizer.py has {PRE_NAME!r} without ignore_merges")


def write_pack_tokenizer(hf_dir, out_dir) -> dict:
    """Write `<out_dir>/tokenizer/{vocab.json,merges.txt,token_type.json,tokenizer.json,chat_template.jinja}` from
    `hf_dir`; returns the tokenizer.json config it wrote."""
    _check_registration()
    return T.extract_metadata(hf_metadata(hf_dir), out_dir)


CORPUS = ["", "Hello, world!", "  leading and trailing  ", "a\n\n\nb", "XMLHttpRequest and snake_case_name",
          "def f(x):\n\treturn x  # comment\n", "你好，世界", "مرحبا", "\U0001f600\U0001f680", "e\u0301\u0301 combining",
          "!\u0301a", "\x00\x01\x7f control", "1234567890", "12\u06634567.12345", "a/b/\r\n",
          "it's we're I'll they'd YOU'RE 'll 'VE 'D", " `--set-upstream to=origin` ",
          "<|begin_of_text|><|start|>system<|message|>hi<|eot|><|start|>user<|message|>hello<|eot|><|start|>assistant",
          "<|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant to=get_weather<|message|>"
          "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n"
          "</atem:invoke>\n</atem:function_calls><|eot|>",
          "<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>The answer is 42."
          "<|eot|>", "</atem:parameter>\n<|message|><|patch|><|video|>",
          "plain <|not_a_special|> text and `<|eot|>` quoted"]


def check(hf_dir) -> int:
    """Split with the release's regex and the pack's pre-tokenizer, and round-trip a corpus through the vocabulary."""
    _check_registration()
    import regex
    rx = regex.compile(HF_SPLIT)
    tk = T.Tokenizer.from_metadata(hf_metadata(hf_dir))
    bad = 0
    for s in CORPUS:
        if tk._split(s) != rx.findall(s):
            print(f"  *** split differs from the release's regex *** {s[:50]!r}")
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
