"""The Nemotron-Labs Cascade-3-30B-A3B tokenizer pack: the checkpoint's real vocabulary, its five `tokenizer/` sections,
the `nemotron_h` pre-tokenizer with ignore_merges, the added-token types and the turn-ending ids.

Real-tokenizer tests need the Hugging Face checkpoint directory (only its config/tokenizer files are read; the
weight shards are never opened):

    STRALITH_NEMOTRON_H_DIR=E:\\迅雷下载\\Nemotron-Labs-Cascade-3-30B-A3B python -m pytest serve/tests/test_nemotron_tokenizer.py

The golden ids in `fixtures/nemotron_golden.json` were made from that directory's tokenizer.json with Hugging Face's
`tokenizers` 0.23.3 and `add_special_tokens=False` (what `apply_chat_template(tokenize=True)` encodes, no `<s>`).
They cover the real 131072-token vocabulary, the 269443 merges, and the Split regex's differences from Qwen35's.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import tokenizer as T  # noqa: E402
import nemotron_tokenizer as NT  # noqa: E402
from serve.engine.modelfile import TOKENIZER_SECTIONS  # noqa: E402
from serve.models import dialect_for  # noqa: E402
from serve.models.nemotron import Nemotron  # noqa: E402
from serve.server import merge_lines, tokenizer_of  # noqa: E402

FIXTURES = ROOT / "serve/tests/fixtures"
GOLDEN = json.loads((FIXTURES / "nemotron_golden.json").read_text(encoding="utf-8"))
HF = Path(os.environ.get("STRALITH_NEMOTRON_H_DIR", "")) if os.environ.get("STRALITH_NEMOTRON_H_DIR") else None
USER_DEFINED = {"<think>": 12, "</think>": 13, "<tool_call>": 14, "</tool_call>": 15,
                "<tool_response>": 16, "</tool_response>": 17}


@unittest.skipUnless(HF is not None and HF.is_dir(),
                     "set STRALITH_NEMOTRON_H_DIR to the Nemotron-Labs-Cascade-3-30B-A3B checkpoint directory")
class RealVocabulary(unittest.TestCase):
    """The pack built from the real checkpoint, encoded through the server's own tokenizer loader."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.cfg = NT.write_pack_tokenizer(HF, cls.out)
        tdir = cls.out / "tokenizer"
        files = {n: (tdir / n).read_bytes() for n in TOKENIZER_SECTIONS if (tdir / n).is_file()}
        cls.tk = tokenizer_of(files)
        cls.types = json.loads((tdir / "token_type.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_the_pack_carries_five_tokenizer_sections(self):
        tdir = self.out / "tokenizer"
        self.assertEqual(sorted(p.name for p in tdir.iterdir()),
                         sorted(("vocab.json", "merges.txt", "token_type.json", "tokenizer.json", "chat_template.jinja")))
        raw = json.loads((tdir / "tokenizer.json").read_text(encoding="utf-8"))
        self.assertEqual(raw["model"], "gpt2")
        self.assertEqual(raw["pre"], "nemotron_h")
        self.assertEqual(raw["vocab_size"], 131072)
        self.assertEqual(raw["n_merges"], 269443)
        self.assertFalse(raw["add_bos_token"])
        self.assertEqual(raw["pre_patterns"], [T.NEMOTRON_H_SPLIT])
        self.assertEqual(raw["special_ids"], {"tokenizer.ggml.eos_token_id": 11, "tokenizer.ggml.padding_token_id": 11,
                                              "tokenizer.ggml.bos_token_id": 1})
        self.assertEqual((tdir / "chat_template.jinja").read_bytes(),
                         (FIXTURES / "nemotron_chat_template.jinja").read_bytes())

    def test_the_loaded_tokenizer_is_the_nemotron_h_rule(self):
        self.assertEqual(self.tk.pre, "nemotron_h")
        self.assertTrue(self.tk.ignore_merges)
        self.assertEqual(len(self.tk.tokens), 131072)
        self.assertEqual(len(self.tk.ranks), 269443)
        # the real split: camelCase and a mark in a punctuation run break where qwen35's all-letter run does not
        self.assertEqual(self.tk._split("XMLHttpRequest"), ["XMLHttp", "Request"])
        self.assertEqual(self.tk._split("!`\u0301a"), ["!`\u0301", "a"])
        merges = ["%s %s" % pair for pair in sorted(self.tk.ranks, key=self.tk.ranks.get)]
        qwen = T.Tokenizer(self.tk.tokens, merges, self.types, pre="qwen35")
        self.assertEqual(qwen._split("XMLHttpRequest"), ["XMLHttpRequest"])
        self.assertEqual(qwen._split("!`\u0301a"), ["!`", "\u0301a"])
        # the split changes real ids: Nemotron reads O'Reilly as O + 'Reilly; qwen35's letter run starts inside it
        self.assertEqual(self.tk._split("O'Reilly"), ["O", "'Reilly"])
        self.assertEqual(qwen._split("O'Reilly"), ["O", "'Re", "illy"])
        self.assertNotEqual(self.tk.encode("O'Reilly", parse_special=True), qwen.encode("O'Reilly", parse_special=True))

    def test_added_token_types(self):
        self.assertEqual(len(self.types), 131072)
        self.assertEqual(self.types[:12], [3] * 12)                 # <unk>, <s>, </s>, [INST]..., <|im_start|>, <|im_end|>
        self.assertEqual(self.types[12:18], [4] * 6)                # <think>, <tool_call>, <tool_response>...
        self.assertEqual(self.types[18:1000], [3] * 982)            # <SPECIAL_18>..<SPECIAL_999>
        self.assertEqual(set(self.types[1000:]), {1})

    def test_user_defined_markup_always_matches_and_controls_only_with_parse_special(self):
        for tag, i in USER_DEFINED.items():
            with self.subTest(tag=tag):
                self.assertEqual(self.tk.encode(tag, parse_special=True), [i])
                self.assertEqual(self.tk.encode(tag, parse_special=False), [i])
        for tag, i in (("<|im_start|>", 10), ("<|im_end|>", 11), ("<s>", 1), ("</s>", 2), ("<SPECIAL_18>", 18)):
            with self.subTest(tag=tag):
                self.assertEqual(self.tk.encode(tag, parse_special=True), [i])
                self.assertNotEqual(self.tk.encode(tag, parse_special=False), [i])
        self.assertEqual(self.tk.encode("<SPECIAL_999>", parse_special=True), [999])

    def test_golden_token_ids_match_the_hugging_face_tokenizer(self):
        for case in GOLDEN["cases"]:
            text = case["text"]
            with self.subTest(text=text[:40]):
                self.assertEqual(self.tk.encode(text, parse_special=True), case["ids"])
                self.assertEqual(self.tk.decode(case["ids"]), text)

    def test_golden_rendered_prompt_ids(self):
        # the prompts come from the server's template rendering (fixtures/nemotron_chat_template.jinja); they include a
        # leading empty system turn, XML tools, history reasoning, tool calls/results, parallel calls, and compact
        # thinking on/off endings
        for item in GOLDEN["prompts"]:
            with self.subTest(prompt=item["name"]):
                prompt = item["prompt"]
                self.assertEqual(self.tk.encode(prompt, parse_special=True), item["ids"])
                self.assertEqual(self.tk.decode(item["ids"]), prompt)
        by_name = {item["name"]: item["prompt"] for item in GOLDEN["prompts"]}
        self.assertTrue(by_name["thinking_on"].endswith("<|im_start|>assistant\n<think>"))
        self.assertTrue(by_name["thinking_off"].endswith("<|im_start|>assistant\n<think></think>"))
        self.assertIn("<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>", by_name["tool_history"])
        self.assertNotIn("THOUGHT-ONE", by_name["history_reasoning_truncated"])
        self.assertIn("THOUGHT-ONE", by_name["history_reasoning"])

    def test_turn_end_ids_and_no_bos(self):
        stop = set()
        for text in Nemotron.stop_texts:
            ids = self.tk.encode(text, parse_special=True)
            self.assertEqual(len(ids), 1, text)
            stop.add(ids[0])
        self.assertEqual(stop, {2, 11})                 # </s> and <|im_end|>: generation_config eos_token_id [2, 11]
        self.assertNotIn(1, self.tk.encode("<|im_start|>user\nhello<|im_end|>\n", parse_special=True))
        self.assertTrue(self.tk.encode("<|im_start|>user\nhello<|im_end|>\n", parse_special=True)[0] == 10)

    def test_dialect_for_the_pack_architecture(self):
        self.assertIsInstance(dialect_for("nemotron_h", (FIXTURES / "nemotron_chat_template.jinja").read_text(
            encoding="utf-8")), Nemotron)
        # the pack's own config: the template render's prompt ends with the token the tokenizer reads as id 12
        prompt = GOLDEN["prompts"][0]["prompt"]
        self.assertEqual(prompt[-len("<think>"):], "<think>")
        self.assertEqual(self.tk.encode("<think>", parse_special=True), [12])
        self.assertEqual(self.tk.encode("</think>", parse_special=True), [13])


class BuilderChecks(unittest.TestCase):
    """Checks that need no checkpoint: the builder refuses a pre-tokenizer registration that does not match."""

    def test_the_pre_tokenizer_registration_is_the_checkpoints_split(self):
        self.assertIn("nemotron_h", T.PRE_PATTERNS)
        self.assertEqual(list(T.PRE_PATTERNS["nemotron_h"]), [NT.HF_SPLIT])
        self.assertIn("nemotron_h", T.IGNORE_MERGES)

    def test_the_checkpoints_split_is_not_qwen35_or_mistral5(self):
        pattern = T.PRE_PATTERNS["nemotron_h"][0]
        self.assertNotEqual(pattern, T.QWEN35_PATTERN)
        self.assertNotEqual(pattern, T.MISTRAL5_PATTERNS[0])

    def test_a_pack_with_an_empty_merges_table_loads(self):
        """A zero-byte merges.txt (a BPE vocabulary with no merges) is a table, not a missing section: blank lines are
        not merge pairs. The tiny Nemotron-H fixtures use this."""
        self.assertEqual(merge_lines(b""), [])
        self.assertEqual(merge_lines(b"\n"), [])
        self.assertEqual(merge_lines(b"a b\n"), ["a b"])
        self.assertEqual(merge_lines(b"a b\r\nc d"), ["a b", "c d"])
        tokens = list("abcdefghijklmnop")
        files = {"vocab.json": json.dumps({t: i for i, t in enumerate(tokens)}).encode(),
                 "merges.txt": b"", "token_type.json": json.dumps([1] * len(tokens)).encode(),
                 "tokenizer.json": b'{"pre": "qwen35"}'}
        tk = tokenizer_of(files)
        self.assertEqual(tk.encode("ehho"), [4, 7, 7, 14])
        self.assertEqual(tk.decode(tk.encode("ehho")), "ehho")


if __name__ == "__main__":
    unittest.main()
