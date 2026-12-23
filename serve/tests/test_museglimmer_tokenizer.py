"""The Muse-Glimmer-1.5-30B-Cyber-NVFP4 tokenizer pack: the release's real vocabulary, its five `tokenizer/` sections,
the `museglimmer` pre-tokenizer (OpenAI's o200k Split) with ignore_merges, the added-token types and the turn-ending ids.

Real-tokenizer tests need the Hugging Face checkpoint directory (only its config/tokenizer files are read; the weight
shards are never opened):

    STRALITH_MUSEGLIMMER_DIR=E:\\迅雷下载\\Muse-Glimmer-1.5-30B-Cyber-NVFP4 python -m pytest serve/tests/test_museglimmer_tokenizer.py

The golden ids in `fixtures/museglimmer_golden.json` were made from that directory's tokenizer.json with Hugging Face's
`tokenizers` 0.23.3 and `add_special_tokens=False` (what `apply_chat_template(tokenize=True)` encodes, no BOS). They
cover the real 202048-token vocabulary, the 439802 merges, the Split regex's contractions and left-aligned digit
groups, and the rendered chat prompts (tools, reasoning, JSON schema, pictures, late system turns).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import tokenizer as T  # noqa: E402
import museglimmer_tokenizer as MT  # noqa: E402
from serve.engine.modelfile import TOKENIZER_SECTIONS  # noqa: E402
from serve.models import chat_protocol, dialect_for  # noqa: E402
from serve.models.museglimmer import EOT, MuseGlimmer  # noqa: E402
from serve.server import tokenizer_of  # noqa: E402
from serve.service import Service  # noqa: E402

FIXTURES = ROOT / "serve/tests/fixtures"
GOLDEN = json.loads((FIXTURES / "museglimmer_golden.json").read_text(encoding="utf-8"))
HF = Path(os.environ.get("STRALITH_MUSEGLIMMER_DIR", "")) if os.environ.get("STRALITH_MUSEGLIMMER_DIR") else None
SPECIAL_IDS = GOLDEN["specials"]
SPECIAL_TAGS = {"BOS": "<|begin_of_text|>", "END_TEXT": "<|end_of_text|>", "EOM": "<|eom|>", "EOT": "<|eot|>",
                "PAD": "<|finetune_right_pad|>", "START": "<|start|>", "MESSAGE": "<|message|>",
                "IMAGE_START": "<|image_start|>", "IMAGE_END": "<|image_end|>", "VID_START": "<|vid_start|>",
                "VID_END": "<|vid_end|>", "VID_SEP": "<|vid_frame_separator|>", "IMAGE": "<|image|>",
                "VIDEO": "<|video|>", "PATCH": "<|patch|>"}


@unittest.skipUnless(HF is not None and HF.is_dir(),
                     "set STRALITH_MUSEGLIMMER_DIR to the Muse-Glimmer-1.5-30B-Cyber-NVFP4 checkpoint directory")
class RealVocabulary(unittest.TestCase):
    """The pack built from the real checkpoint, encoded through the server's own tokenizer loader."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name)
        cls.cfg = MT.write_pack_tokenizer(HF, cls.out)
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
        self.assertEqual(raw["pre"], "museglimmer")
        self.assertEqual(raw["vocab_size"], 202048)
        self.assertEqual(raw["n_merges"], 439802)
        self.assertFalse(raw["add_bos_token"])
        self.assertEqual(raw["pre_patterns"], [T.INKLING2_PATTERNS[0]])
        self.assertEqual(raw["special_ids"], {"tokenizer.ggml.eos_token_id": 200001,
                                              "tokenizer.ggml.padding_token_id": 200018,
                                              "tokenizer.ggml.bos_token_id": 200000})
        self.assertEqual((tdir / "chat_template.jinja").read_bytes(),
                         (FIXTURES / "museglimmer_chat_template.jinja").read_bytes())

    def test_the_loaded_tokenizer_is_the_museglimmer_rule(self):
        self.assertEqual(self.tk.pre, "museglimmer")
        self.assertTrue(self.tk.ignore_merges)
        self.assertEqual(len(self.tk.tokens), 202048)
        self.assertEqual(len(self.tk.ranks), 439802)
        # the real split: contractions stay whole, digits are grouped in threes from the left, camelCase breaks
        self.assertEqual(self.tk._split("it's we're I'll they'd"), ["it's", " we're", " I'll", " they'd"])
        self.assertEqual(self.tk._split("1234567890"), ["123", "456", "789", "0"])
        self.assertEqual(self.tk._split("XMLHttpRequest"), ["XMLHttp", "Request"])
        self.assertEqual(self.tk._split("a/b/\r\n"), ["a", "/b", "/\r\n"])
        # qwen35's all-letters run and single digits differ: the pre-tokenizer is load-bearing for real ids
        qwen = T.Tokenizer(self.tk.tokens, [f"{a} {b}" for a, b in sorted(self.tk.ranks, key=self.tk.ranks.get)],
                          self.types, pre="qwen35")
        self.assertEqual(qwen._split("XMLHttpRequest"), ["XMLHttpRequest"])
        self.assertEqual(qwen._split("1234567890"), list("1234567890"))
        self.assertNotEqual(self.tk.encode("1234567890", parse_special=True),
                            qwen.encode("1234567890", parse_special=True))

    def test_added_token_types(self):
        self.assertEqual(len(self.types), 202048)
        self.assertEqual(self.types[:200000], [1] * 200000)     # byte-level BPE entries
        self.assertEqual(self.types[200000:], [3] * 2048)       # 2048 special <|...|> control tokens

    def test_control_tokens_match_only_with_parse_special(self):
        for name, tag in SPECIAL_TAGS.items():
            with self.subTest(name=name, tag=tag):
                i = SPECIAL_IDS[name]
                self.assertEqual(self.tk.encode(tag, parse_special=True), [i])
                self.assertNotEqual(self.tk.encode(tag, parse_special=False), [i])

    def test_golden_token_ids_match_the_hugging_face_tokenizer(self):
        for case in GOLDEN["cases"]:
            text = case["text"]
            with self.subTest(name=case["name"]):
                self.assertEqual(self.tk.encode(text, parse_special=True), case["ids"])
                self.assertEqual(self.tk.decode(case["ids"]), text)

    def test_golden_rendered_prompt_ids(self):
        # prompts come from the server's template rendering of the release's chat_template.jinja
        for item in GOLDEN["prompts"]:
            prompt = item["text"]
            with self.subTest(prompt=item["name"]):
                self.assertEqual(self.tk.encode(prompt, parse_special=True), item["ids"])
                self.assertEqual(self.tk.decode(item["ids"]), prompt)
        by_name = {item["name"]: item["text"] for item in GOLDEN["prompts"]}
        self.assertTrue(by_name["simple_default_effort"].endswith("<|start|>assistant"))
        self.assertIn("Reasoning strength: 512.", by_name["simple_default_effort"])
        self.assertIn("Reasoning strength: 8.", by_name["low_effort"])
        self.assertIn("Reasoning strength: 8.", by_name["thinking_off_is_low"])
        self.assertIn("Reasoning strength: 256.", by_name["reasoning_strength_high"])
        self.assertIn("<|start|>assistant to=self<|message|>Check the weather tool.<|eom|>"
                      "<|start|>assistant to=get_weather<|message|><atem:function_calls>\n"
                      "<atem:invoke name=\"get_weather\">", by_name["tool_round"])
        self.assertIn('<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny\n</tool_output>',
                      by_name["tool_round"])
        self.assertIn("In your final response to the user's latest message the output must adhere to the following json "
                      "schema:", by_name["json_schema"])
        self.assertIn("<|start|>user<|message|>What is this?<|patch|><|eot|>", by_name["one_picture"])
        self.assertIn("<|eot|><|start|>system<|message|>Start every answer with OK.<|eot|><|start|>user<|message|>3+3?",
                      by_name["late_system"])

    def test_turn_end_ids_and_no_bos(self):
        stop = {self.tk.encode(s, parse_special=True)[0] for s in MuseGlimmer.stop_texts}
        self.assertEqual(stop, {SPECIAL_IDS["EOT"], SPECIAL_IDS["END_TEXT"]})     # [200008, 200001]
        self.assertTrue(all(len(self.tk.encode(s, parse_special=True)) == 1 for s in MuseGlimmer.stop_texts))
        self.assertNotIn(SPECIAL_IDS["EOM"], stop)                # <|eom|> only ends one message of a reply
        prompt = GOLDEN["prompts"][0]["text"]
        self.assertTrue(prompt.startswith("<|begin_of_text|><|start|>system<|message|>"))
        self.assertEqual(self.tk.encode("<|begin_of_text|>", parse_special=True), [SPECIAL_IDS["BOS"]])
        self.assertNotIn(SPECIAL_IDS["BOS"], self.tk.encode("<|start|>user<|message|>hello<|eot|>", parse_special=True)[1:])

    def test_dialect_selection_by_architecture_and_protocol(self):
        template = (FIXTURES / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
        self.assertIsInstance(dialect_for("museglimmer", template), MuseGlimmer)
        self.assertIsInstance(dialect_for("museglimmer"), MuseGlimmer)
        self.assertIsInstance(dialect_for("qwen4exp", template, "museglimmer"), MuseGlimmer)
        self.assertEqual(chat_protocol({"tokenizer.ggml.pre": "museglimmer"}), "museglimmer")
        self.assertEqual(chat_protocol({"tokenizer.chat_protocol": "museglimmer"}), "museglimmer")
        self.assertIsInstance(dialect_for("museglimmer", GOLDEN["prompts"][0]["text"]), MuseGlimmer)

    def test_service_encodes_the_golden_prompt_with_the_real_vocabulary(self):
        """The server's own path (literal marks, template render, pack tokenizer) gives the golden prompt ids."""
        template = (FIXTURES / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
        tk, dialect = self.tk, MuseGlimmer()

        class Engine:
            max_context = 8192
            last = None

            def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
                for t in tk.encode(" to=user<|message|>Hello!<|eot|>", parse_special=True)[:max_new]:
                    if cancel.is_set():
                        return
                    yield t

        svc = Service(Engine(), tk, dialect.template(template), dialect=dialect)
        messages, tools, kw = dialect.openai_to_messages({
            "messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"current_date": "2026-01-02"}})
        ids, thinking, max_new = svc.prepare(messages, tools, kw, 80)
        self.assertEqual(ids, GOLDEN["prompts"][0]["ids"])
        events, done = [], None
        for kind, item in svc.run(ids, thinking, tools, max_new, {}, threading.Event()):
            if kind == "event":
                events.append(item)
            elif kind == "done":
                done = item
        self.assertEqual(done["finish"], "stop")
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "Hello!")
        self.assertFalse([e for e in events if e.kind in ("reasoning", "tool_call")])


class BuilderChecks(unittest.TestCase):
    """Checks that need no checkpoint: the builder's registration and the golden fixture's shape."""

    def test_the_pre_tokenizer_registration_is_the_release_split(self):
        self.assertIn("museglimmer", T.PRE_PATTERNS)
        self.assertEqual(list(T.PRE_PATTERNS["museglimmer"]), [MT.HF_SPLIT])
        self.assertEqual(list(T.PRE_PATTERNS["museglimmer"]), T.INKLING2_PATTERNS)
        self.assertEqual(T.PRE_SOURCES["museglimmer"], "GPT4O")
        self.assertIn("museglimmer", T.IGNORE_MERGES)

    def test_the_release_split_is_not_qwen35(self):
        self.assertNotEqual(MT.HF_SPLIT, T.QWEN35_PATTERN)
        self.assertIn("\\p{N}{1,3}", MT.HF_SPLIT)
        self.assertIn("(?i:'s|'t|'re|'ve|'m|'ll|'d)?", MT.HF_SPLIT)

    def test_golden_fixture_shape(self):
        self.assertEqual(GOLDEN["pre"], "museglimmer")
        self.assertEqual(GOLDEN["add_special_tokens"], False)
        self.assertEqual(GOLDEN["specials"]["BOS"], 200000)
        self.assertEqual(GOLDEN["specials"]["END_TEXT"], 200001)
        self.assertEqual(GOLDEN["specials"]["EOM"], 200007)
        self.assertEqual(GOLDEN["specials"]["EOT"], 200008)
        self.assertEqual(GOLDEN["specials"]["START"], 200022)
        self.assertEqual(GOLDEN["specials"]["MESSAGE"], 200023)
        self.assertEqual(GOLDEN["specials"]["PATCH"], 200092)
        self.assertEqual(len(GOLDEN["cases"]), 12)
        self.assertEqual(len(GOLDEN["prompts"]), 8)
        self.assertGreater(len(GOLDEN["prompts"][0]["ids"]), 0)


if __name__ == "__main__":
    unittest.main()
