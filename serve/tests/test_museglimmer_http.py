"""Muse Glimmer through the HTTP server: the template's per-request date and JSON-schema line, late system turns, and the
reply's recipient messages. Text only: a byte tokenizer and a scripted engine, no pack."""
from __future__ import annotations

import json
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve.handler import serve
from serve.models.museglimmer import (BOS, END_TEXT, EOM, EOT, IMAGE_PAD, MESSAGE, MuseGlimmer, OWN_TOKENS, START,
                                      VIDEO_PAD)
from serve.service import Service
from serve.util.text import ByteTokenizer

TEMPLATE = (Path(__file__).resolve().parent / "fixtures" / "museglimmer_chat_template.jinja").read_text(encoding="utf-8")
WEATHER = {"name": "get_weather", "description": "Get the current weather.", "parameters": {
    "type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]}}
SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}


class Tok(ByteTokenizer):
    SPECIALS = list(ByteTokenizer.SPECIALS) + [BOS, START, MESSAGE, EOM, EOT, END_TEXT, IMAGE_PAD, VIDEO_PAD]


class ScriptEngine:
    """Yields one scripted reply as the tokenizer encodes it; records each prompt the server generated from."""

    def __init__(self, tok, reply):
        self.tok, self.reply = tok, reply
        self.max_context = 8192
        self.last = None
        self.prompts = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None):
        self.prompts.append(list(ids))
        for t in self.tok.encode(self.reply, parse_special=True)[:max_new]:
            if cancel.is_set():
                return
            yield t


class Chat(unittest.TestCase):
    def setUp(self):
        tok = Tok()
        self.tok = tok
        self.engine = ScriptEngine(tok, ' to=user' + MESSAGE + '{"n": 4}' + EOT)
        self.dialect = MuseGlimmer()
        self.svc = Service(self.engine, tok, self.dialect.template(TEMPLATE), model_name="mg", dialect=self.dialect)
        self.svc.answer_room = 0            # no thinking budget: the scripted reply is one pass
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, headers={"Content-Type": "application/json"},
                                     data=json.dumps(body).encode())
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.loads(r.read().decode())

    def test_apply_template_reads_the_date_and_states_the_json_schema(self):
        out = self.post("/apply-template", {
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"current_date": "2026-01-02"},
            "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": SCHEMA}},
            "tools": [{"type": "function", "function": WEATHER}],
        })
        prompt = out["prompt"]
        self.assertIn("Current date: 2026-01-02.", prompt)
        self.assertIn("In your final response to the user's latest message the output must adhere to the following json "
                      "schema:", prompt)
        self.assertIn('"properties": {"n": {"type": "integer"}}', prompt)
        self.assertIn('<atem:function_calls>', prompt)      # the deferred/documented tool definitions rendered
        self.assertTrue(prompt.endswith("<|start|>assistant"))

    def test_apply_template_refuses_a_non_date_current_date(self):
        for bad in ("2026-02-29", "20260102", "2026-01-02\nother"):
            with self.subTest(bad=bad):
                with self.assertRaises(urllib.error.HTTPError) as cm:
                    self.post("/apply-template", {"messages": [{"role": "user", "content": "hi"}],
                                                  "chat_template_kwargs": {"current_date": bad}})
                self.assertEqual(cm.exception.code, 400)
                body = cm.exception.read().decode()
                self.assertIn("current_date", body)

    def test_chat_keeps_late_system_turns_and_uses_the_date_and_schema(self):
        r = self.post("/v1/chat/completions", {
            "model": "mg", "max_tokens": 60,
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
                         {"role": "assistant", "content": "4"}, {"role": "developer", "content": "Start every answer with OK."},
                         {"role": "user", "content": "What is 2+2?"}],
            "chat_template_kwargs": {"current_date": "2026-01-02"},
            "response_format": {"type": "json_schema", "json_schema": {"name": "n", "schema": SCHEMA}},
        })
        self.assertEqual(r["choices"][0]["message"]["content"], '{"n": 4}')
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")
        prompt = self.tok.decode(self.engine.prompts[-1])
        self.assertIn("Current date: 2026-01-02.", prompt)
        self.assertIn("In your final response to the user's latest message the output must adhere to the following json "
                      "schema:", prompt)
        self.assertIn("<|eot|><|start|>system<|message|>Start every answer with OK.<|eot|><|start|>user<|message|>"
                      "What is 2+2?", prompt)

    def test_invalid_current_date_is_a_400_on_chat(self):
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.post("/v1/chat/completions", {
                "model": "mg", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}],
                "chat_template_kwargs": {"current_date": "not-a-date"}})
        self.assertEqual(cm.exception.code, 400)
        self.assertIn("current_date", cm.exception.read().decode())

    def test_chat_returns_an_atem_tool_call(self):
        self.engine.reply = (' to=get_weather' + MESSAGE + '<atem:function_calls>\n<atem:invoke name="get_weather">\n'
                             '<atem:parameter name="city">Paris</atem:parameter>\n</atem:invoke>\n'
                             '</atem:function_calls>' + EOT)
        r = self.post("/v1/chat/completions", {
            "model": "mg", "max_tokens": 400, "messages": [{"role": "user", "content": "Weather in Paris?"}],
            "tools": [{"type": "function", "function": WEATHER}],
            "chat_template_kwargs": {"current_date": "2026-01-02"},
        })
        choice = r["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        call = choice["message"]["tool_calls"][0]
        self.assertEqual(call["function"]["name"], "get_weather")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Paris"})
        prompt = self.tok.decode(self.engine.prompts[-1])
        self.assertIn('<atem:function_calls>', prompt)     # tool definitions in the system turn
        self.assertTrue(prompt.endswith("<|start|>assistant"))


if __name__ == "__main__":
    unittest.main()
