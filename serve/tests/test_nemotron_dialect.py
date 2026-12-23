"""The Nemotron-H dialect (Nemotron-Labs Cascade-3-30B-A3B): the checkpoint's own Jinja chat template, ChatML with
`<think>...</think>` reasoning, Qwen3.5's `<tool_call><function=...>` calls, and the template's switches
(`enable_thinking`, `truncate_history_thinking`, `render_tool_as_user`). Text only: no engine, no pack.

The real template is fixtures/nemotron_chat_template.jinja (the checkpoint's root chat_template.jinja); the golden
token ids for its renderings are in fixtures/nemotron_golden.json and are checked with the real vocabulary in
test_nemotron_tokenizer.py.
"""
from __future__ import annotations

import http.client
import json
import unittest
from pathlib import Path

from serve import frontend
from serve.engine.mock import MockEngine
from serve.handler import serve
from serve.models import chat_protocol, dialect_for
from serve.models.nemotron import Nemotron
from serve.service import Service
from serve.util.text import ByteTokenizer

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "serve/tests/fixtures/nemotron_chat_template.jinja").read_text(encoding="utf-8")
WEATHER_FN = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string", "description": "City name"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}
SEARCH_FN = {"name": "search", "description": "Search the web.",
             "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}
CALL = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")


class TagTokenizer(ByteTokenizer):
    """The byte tokenizer with the Nemotron-H markup as tokens: `<think>`, its calls and results are user-defined
    (matched always), `<|im_start|>`, `<|im_end|>` and `</s>` control tokens (matched with parse_special)."""
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>",
                                          "</tool_response>", "</s>"]
    ALWAYS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def events(text, thinking=True, tools=None, cuts=()):
    """The parser's events for `text`, fed whole and in `cuts` pieces."""
    p = Nemotron().parser(thinking, tools)
    out, last = [], 0
    for c in list(cuts) + [len(text)]:
        out += p.feed(text[last:c])
        last = c
    return out + p.finish()


def split(evs):
    return ("".join(e.text for e in evs if e.kind == "reasoning"), "".join(e.text for e in evs if e.kind == "content"),
            [(e.call.name, e.call.arguments) for e in evs if e.kind == "tool_call"])


def service(script="ok", tokenizer=None):
    tok = tokenizer or TagTokenizer()
    return Service(MockEngine(tok, script, max_context=4096), tok, Nemotron().template(SOURCE), model_name="nemotron",
                   dialect=Nemotron())


class SelectionTest(unittest.TestCase):
    def test_the_architecture_picks_the_dialect(self):
        self.assertIsInstance(dialect_for("nemotron_h", SOURCE), Nemotron)
        self.assertIsInstance(dialect_for("nemotron-h", SOURCE), Nemotron)
        self.assertIsInstance(dialect_for("nemotron_h"), Nemotron)
        self.assertIsInstance(dialect_for("nemotron_h", SOURCE, "nemotron"), Nemotron)
        self.assertIsInstance(dialect_for("qwen4exp", SOURCE, "nemotron"), Nemotron)
        self.assertEqual(chat_protocol({"tokenizer.ggml.pre": "nemotron_h"}), "nemotron")     # no explicit protocol key
        self.assertNotIsInstance(dialect_for("qwen4exp", SOURCE), Nemotron)
        with self.assertRaises(ValueError):
            dialect_for("nope")

    def test_caps_are_what_the_template_has(self):
        for needle in ("enable_thinking", "truncate_history_thinking", "render_tool_as_user", "<tools>", "<tool_call>",
                       'message.role == "system"'):
            self.assertIn(needle, SOURCE)
        self.assertNotIn("reasoning_effort", SOURCE)        # a binary thinking switch, not effort levels
        self.assertEqual(Nemotron.caps, {
            "supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True})
        self.assertTrue(all(isinstance(v, bool) for v in Nemotron.caps.values()))

    def test_only_the_thinking_switch_no_effort_levels(self):
        svc = service()
        self.assertEqual(svc.supported_efforts(), ["none"])
        self.assertIsNone(svc.default_effort())
        self.assertEqual(svc.thinking_kwargs({}), {})       # no effort named: the template's default is thinking on
        self.assertEqual(svc.thinking_kwargs(frontend.effort_kwargs("none")), {"enable_thinking": False})
        self.assertEqual(svc.render_text([{"role": "user", "content": "hi"}], None, {})[0][-len("<think>"):], "<think>")
        self.assertEqual(svc.render_text([{"role": "user", "content": "hi"}], None,
                                         {"enable_thinking": False})[0][-len("<think></think>"):], "<think></think>")
        # a non-default effort adds no Qwen3.5-style effort turn: every level renders the template's thinking-on prompt
        self.assertEqual(Nemotron().effort_turn, "")
        svc.effort_end = True
        for effort in ("low", "medium", "high"):
            prompt = svc.render_text([{"role": "user", "content": "hi"}], None, {"reasoning_effort": effort})[0]
            self.assertNotIn("Reasoning effort", prompt)
            self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"))

    def test_stops_and_closing(self):
        d = Nemotron()
        self.assertEqual(d.stop_texts, ("<|im_end|>", "</s>"))
        self.assertEqual(d.reasoning_close, "</think>")
        self.assertTrue(d.reasoning_wrap_up.endswith("</think>"))
        self.assertEqual(d.answer_lead, "")
        self.assertEqual(d.nothink_lead, "")                # thinking off ends `<think></think>`; a forced call follows
        self.assertEqual(d.call_newlines, 1)                # the template writes `</think>\n<tool_call>`
        self.assertEqual((d.image_pad, d.image_start, d.video_pad, d.video_marker), ("", "", "", ""))
        self.assertTrue(d.grammar_bans_thinking)
        self.assertFalse(d.thinks_in_blocks)
        self.assertNotIn("</think>", d.stop_texts)          # </think> is a thinking marker (id 13), not a turn end

    def test_forced_opening_is_qwen3_coders(self):
        d = Nemotron()
        self.assertEqual(d.forced_opening(None), "<tool_call>\n")
        self.assertEqual(d.forced_opening("get_weather"), "<tool_call>\n<function=get_weather>\n")


class RenderTest(unittest.TestCase):
    def setUp(self):
        self.d = Nemotron()
        self.t = self.d.template(SOURCE)

    def render(self, req, **kw):
        msgs, tools, kwargs = frontend.openai_to_messages(req)
        return self.t.render(msgs, tools=tools, add_generation_prompt=True, **self.d.template_kwargs({**kwargs, **kw}))

    def test_default_prompt_is_an_empty_system_turn_then_the_user_then_open_thinking(self):
        self.assertEqual(self.render({"messages": [{"role": "user", "content": "hi"}]}),
                         "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                         "<|im_start|>assistant\n<think>")

    def test_thinking_off_ends_with_the_empty_think_pair(self):
        for req in ({"enable_thinking": False}, {"reasoning_effort": "none"}, {"reasoning": {"enabled": False}},
                    {"chat_template_kwargs": {"enable_thinking": False}}):
            with self.subTest(req=req):
                prompt = self.render({"messages": [{"role": "user", "content": "hi"}], **req})
                self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think></think>"), prompt[-60:])
                self.assertEqual(prompt.count("<think>"), 1)
                self.assertEqual(prompt.count("</think>"), 1)

    def test_system_turn_and_xml_tools(self):
        prompt = self.render({"messages": [{"role": "system", "content": "You are helpful."},
                                           {"role": "user", "content": "Weather in Tokyo?"}],
                              "tools": [WEATHER_FN]})
        self.assertTrue(prompt.startswith("<|im_start|>system\nYou are helpful.\n\n# Tools\n"))
        self.assertIn("<tools>\n<function>\n<name>get_weather</name>\n", prompt)
        self.assertIn("<description>Get the current weather for a city.</description>", prompt)
        self.assertIn("<parameter>\n<name>city</name>\n<type>string</type>\n<description>City name</description>\n</parameter>",
                      prompt)
        self.assertIn("<required>[\"city\"]</required>", prompt)
        self.assertIn("<tool_call>\n<function=example_function_name>\n", prompt)
        self.assertNotIn('{"type": "function"', prompt)          # XML declarations, not Qwen3.5's JSON lines
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"))

    def test_tools_without_a_system_message_use_the_empty_system_turn(self):
        prompt = self.render({"messages": [{"role": "user", "content": "Weather?"}], "tools": [WEATHER_FN]})
        self.assertTrue(prompt.startswith("<|im_start|>system\n# Tools\n"), prompt[:80])
        self.assertIn("<|im_end|>\n<|im_start|>user\nWeather?<|im_end|>\n", prompt)

    def test_no_tools_inputs_render_no_tools_block(self):
        for tools in (None, []):
            with self.subTest(tools=tools):
                self.assertNotIn("<tools>", self.render({"messages": [{"role": "user", "content": "hi"}], "tools": tools}))

    def test_assistant_history_keeps_or_wraps_its_thinking(self):
        reasoned = self.render({"messages": [{"role": "user", "content": "q"},
                                             {"role": "assistant", "content": "answer", "reasoning_content": "THOUGHT"},
                                             {"role": "user", "content": "q2"}]})
        self.assertIn("<|im_start|>assistant\n<think>THOUGHT</think>answer<|im_end|>\n", reasoned)
        plain = self.render({"messages": [{"role": "user", "content": "q"},
                                          {"role": "assistant", "content": "plain"},
                                          {"role": "user", "content": "q2"}]})
        self.assertIn("<|im_start|>assistant\n<think></think>plain<|im_end|>\n", plain)
        supplied = self.render({"messages": [{"role": "user", "content": "q"},
                                             {"role": "assistant", "content": "<think>r</think>a"},
                                             {"role": "user", "content": "q2"}]})
        self.assertIn("<|im_start|>assistant\n<think>r</think>a<|im_end|>\n", supplied)
        self.assertNotIn("<think></think><think>r</think>", supplied)

    def test_preserve_reasoning_is_the_templates_truncate_history_thinking(self):
        d = Nemotron()
        self.assertEqual(d.template_kwargs({"preserve_reasoning": False}), {"truncate_history_thinking": True})
        self.assertEqual(d.template_kwargs({"preserve_reasoning": True}), {"truncate_history_thinking": False})
        kw = {"preserve_reasoning": False}
        self.assertEqual(d.template_kwargs(kw), {"truncate_history_thinking": True})
        self.assertEqual(kw, {"preserve_reasoning": False})            # the request's kwargs are not mutated
        self.assertEqual(d.template_kwargs({"enable_thinking": False}), {"enable_thinking": False})
        history = {"messages": [{"role": "user", "content": "first"},
                                {"role": "assistant", "content": "first answer", "reasoning_content": "THOUGHT-ONE"},
                                {"role": "user", "content": "second"}]}
        kept = self.render(history)
        self.assertIn("<think>THOUGHT-ONE</think>first answer<|im_end|>", kept)
        cut = self.render({**history, "chat_template_kwargs": {"preserve_reasoning": False}})
        self.assertNotIn("THOUGHT-ONE", cut)
        self.assertIn("<|im_start|>assistant\n<think></think>first answer<|im_end|>\n", cut)
        # directly, as the template names it
        msgs = frontend.openai_to_messages(history)[0]
        self.assertNotIn("THOUGHT-ONE", self.t.render(msgs, add_generation_prompt=False,
                                                      truncate_history_thinking=True))
        self.assertIn("THOUGHT-ONE", self.t.render(msgs, add_generation_prompt=False))

    def test_tool_call_history_renders_the_models_xml(self):
        prompt = self.render({
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "reasoning_content": "I should call get_weather.",
                 "tool_calls": [{"id": "c1", "type": "function", "function": {
                     "name": "get_weather", "arguments": '{"city": "Tokyo", "days": 2, "units": ["c", "f"], "opts": {"a": 1}}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": '{"temp_c": 21}'}],
            "tools": [WEATHER_FN]})
        assistant = ("<|im_start|>assistant\n<think>I should call get_weather.</think>\n<tool_call>\n"
                     "<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=days>\n2\n</parameter>\n"
                     "<parameter=units>\n[\"c\", \"f\"]\n</parameter>\n<parameter=opts>\n{\"a\": 1}\n</parameter>\n"
                     "</function>\n</tool_call>\n<|im_end|>\n")
        self.assertIn(assistant, prompt)
        self.assertIn('<|im_start|>tool\n<tool_response>\n{"temp_c": 21}\n</tool_response>\n<|im_end|>\n', prompt)

    def test_parallel_calls_render_and_the_tool_role_keeps_message_order(self):
        prompt = self.render({
            "messages": [
                {"role": "user", "content": "two cities"},
                {"role": "assistant", "content": "", "reasoning_content": "Two calls.", "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Tokyo"}}},
                    {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
                {"role": "tool", "tool_call_id": "b", "content": "Paris: cloudy"},
                {"role": "tool", "tool_call_id": "a", "content": "Tokyo: sunny"}],
            "tools": [WEATHER_FN]})
        self.assertEqual(prompt.count("<function=get_weather>"), 2)
        self.assertIn("<parameter=city>\nTokyo\n</parameter>", prompt)
        self.assertIn("<parameter=city>\nParis\n</parameter>", prompt)
        # the frontend orders tool results by the assistant turn's call order: a (Tokyo) then b (Paris)
        self.assertLess(prompt.index("<tool_response>\nTokyo: sunny\n</tool_response>"),
                        prompt.index("<tool_response>\nParis: cloudy\n</tool_response>"))

    def test_render_tool_as_user_switch(self):
        msgs = [{"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather",
                                                                                   "arguments": {"city": "Tokyo"}}}]},
                {"role": "tool", "content": "sunny"}]
        as_tool = self.t.render(msgs, add_generation_prompt=False)
        as_user = self.t.render(msgs, add_generation_prompt=False, render_tool_as_user=True)
        self.assertIn("<|im_start|>tool\n<tool_response>\nsunny\n</tool_response>\n<|im_end|>\n", as_tool)
        self.assertIn("<|im_start|>user\n<tool_response>\nsunny\n</tool_response>\n<|im_end|>\n", as_user)
        self.assertNotIn("<|im_start|>tool\n", as_user)


class ParserTest(unittest.TestCase):
    TOOLS = [WEATHER_FN]

    def test_compact_thinking_then_the_answer(self):
        for cuts in ((), (5, 9), tuple(range(1, 40, 3))):
            r, c, calls = split(events("let me see</think>The answer is 4.", cuts=cuts))
            self.assertEqual((r, c, calls), ("let me see", "The answer is 4.", []), cuts)

    def test_thinking_off_is_all_content(self):
        self.assertEqual(split(events("Hello.", thinking=False))[:2], ("", "Hello."))

    def test_a_call_straight_after_thinking_parses_with_every_parameter_type(self):
        call = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n"
                "<parameter=days>\n3\n</parameter>\n<parameter=units>\n[\"c\", \"f\"]\n</parameter>\n"
                "</function>\n</tool_call>")
        for cuts in ((), (20, 60), tuple(range(2, len(call), 7))):
            r, c, calls = split(events("need the weather</think>" + call, tools=self.TOOLS, cuts=cuts))
            self.assertEqual((r, c.strip()), ("need the weather", ""), cuts)
            self.assertEqual(calls, [("get_weather", {"city": "Tokyo", "days": 3, "units": ["c", "f"]})], cuts)

    def test_possible_blank_lines_after_the_close_are_not_answer_text(self):
        r, c, calls = split(events("hm</think>\n\n" + CALL, tools=self.TOOLS))
        self.assertEqual((r, c, calls), ("hm", "", [("get_weather", {"city": "Tokyo", "days": 3})]))

    def test_two_parallel_calls_after_thinking(self):
        calls = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>\n"
                 "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
        r, c, got = split(events("two cities</think>\n" + calls, tools=self.TOOLS))
        self.assertEqual((r, c), ("two cities", ""))
        self.assertEqual(got, [("get_weather", {"city": "Tokyo"}), ("get_weather", {"city": "Paris"})])

    def test_content_then_a_call(self):
        text = "I'll look.\n" + CALL
        r, c, calls = split(events(text, thinking=False, tools=self.TOOLS))
        self.assertEqual((c, calls), ("I'll look.", [("get_weather", {"city": "Tokyo", "days": 3})]))

    def test_the_tool_call_the_template_writes_parses_back(self):
        msgs = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "ok", "reasoning_content": "hm",
                 "tool_calls": [{"id": "1", "type": "function",
                                 "function": {"name": "get_weather", "arguments": {"city": "Tokyo", "days": 3}}}]}]
        prompt = frontend.ChatTemplate(SOURCE).render(msgs, tools=self.TOOLS, add_generation_prompt=False)
        turn = prompt.split("<|im_start|>assistant\n<think>")[1].split("<|im_end|>")[0]
        r, c, calls = split(events(turn, tools=self.TOOLS))
        self.assertEqual((r, c), ("hm", "ok"))
        self.assertEqual(calls, [("get_weather", {"city": "Tokyo", "days": 3})])

    def test_a_history_call_without_reasoning_has_the_empty_think_pair(self):
        msgs = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather",
                                                                                   "arguments": {"city": "Tokyo"}}}]}]
        prompt = frontend.ChatTemplate(SOURCE).render(msgs, tools=self.TOOLS, add_generation_prompt=False)
        # the prompt ended `<think>` when the model generated this turn, so the generated text is what follows that
        # template-written opening: `</think>\n<tool_call>...`
        generated = prompt.split("<|im_start|>assistant\n<think>")[1].split("<|im_end|>")[0]
        self.assertTrue(generated.startswith("</think>\n<tool_call>\n"))
        r, c, calls = split(events(generated, tools=self.TOOLS))
        self.assertEqual((r, c, calls), ("", "", [("get_weather", {"city": "Tokyo"})]))

    def test_thinking_off_with_a_forced_call_opens_the_call_directly(self):
        # the server appends `nothink_lead + forced_opening`, and the parser is fed the same text as the model's reply
        d = Nemotron()
        text = d.nothink_lead + d.forced_opening("get_weather")
        self.assertEqual(text, "<tool_call>\n<function=get_weather>\n")
        p = d.parser(False, self.TOOLS)
        evs = p.feed(text)
        evs += p.feed("<parameter=city>\nTokyo\n</parameter>\n</function>\n</tool_call>") + p.finish()
        self.assertEqual(split(evs)[2], [("get_weather", {"city": "Tokyo"})])


class LiteralMarkupTest(unittest.TestCase):
    """Markup in a user's text is plain text for the tokenizer, while the template's own `<think>` stays a token."""

    def test_literal_think_tags_in_user_text_are_not_tokens(self):
        tok = TagTokenizer()
        svc = service(tokenizer=tok)

        def ids(text):
            return svc.prepare([{"role": "user", "content": text}], None, {})[0]

        plain = ids("mention nothing")
        literal = ids("use <think> and </think> and <tool_call> literally")
        think_id = tok.encode("<think>", parse_special=True)[0]
        call_id = tok.encode("<tool_call>", parse_special=True)[0]
        self.assertEqual(plain.count(think_id), 1)             # only the generation prompt's own `<think>`
        self.assertEqual(literal.count(think_id), 1)           # the user's `<think>` was encoded as text
        self.assertEqual(plain.count(call_id), 0)              # no tools: the generation prompt writes no call
        self.assertEqual(literal.count(call_id), 0)            # the user's `<tool_call>` too
        self.assertIn("use <think> and </think> and <tool_call> literally", svc.tok.decode(list(literal)))


class HttpBoundaryTest(unittest.TestCase):
    """The dialect at the OpenAI/Anthropic boundaries, over the mock engine (tag tokenizer, no pack)."""

    @classmethod
    def setUpClass(cls):
        cls.tok = TagTokenizer()
        cls.script = ("I should check the weather.</think>\n\n<tool_call>\n<function=get_weather>\n"
                      "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>")
        cls.engine = MockEngine(cls.tok, cls.script, max_context=8192)
        cls.dialect = Nemotron()
        cls.svc = Service(cls.engine, cls.tok, cls.dialect.template(SOURCE), model_name="nemotron",
                          dialect=cls.dialect, grammar=True)
        cls.httpd = serve(cls.svc, port=0)

    @classmethod
    def tearDownClass(cls):
        cls.svc.stop()
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.httpd.server_address[1], timeout=30)
        try:
            c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = c.getresponse()
            return r.status, json.loads(r.read())
        finally:
            c.close()

    def test_chat_completion_streams_thinking_then_a_parsed_tool_call(self):
        body = {"model": "nemotron", "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": [{"type": "function", "function": WEATHER_FN}]}
        status, out = self.post("/v1/chat/completions", body)
        self.assertEqual(status, 200, out)
        choice = out["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        message = choice["message"]
        self.assertEqual(message["content"], None)
        self.assertEqual(message["reasoning_content"], "I should check the weather.")
        self.assertEqual(message["tool_calls"][0]["function"]["name"], "get_weather")
        self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), {"city": "Paris"})
        prompt = self.tok.decode(self.engine.requests[-1][0])
        self.assertIn("<tools>\n<function>\n<name>get_weather</name>", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"))
        self.assertEqual(self.engine.requests[-1][0][-1], self.tok.encode("<think>", parse_special=True)[0])
        self.assertEqual(self.engine.requests[-1][1]["_grammar"]["kind"], "tools")

    def test_apply_template_renders_the_checkpoints_prompt(self):
        msgs = [{"role": "user", "content": "hi"}]
        self.assertEqual(self.post("/apply-template", {"messages": msgs}),
                         (200, {"prompt": "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n"
                                         "<|im_start|>assistant\n<think>"}))
        status, off = self.post("/apply-template", {"messages": msgs, "enable_thinking": False})
        self.assertEqual(status, 200)
        self.assertTrue(off["prompt"].endswith("<|im_start|>assistant\n<think></think>"))
        history = [{"role": "user", "content": "first"},
                   {"role": "assistant", "content": "first answer", "reasoning_content": "THOUGHT-ONE"},
                   {"role": "user", "content": "second"}]
        kept = self.post("/apply-template", {"messages": history})[1]["prompt"]
        cut = self.post("/apply-template", {"messages": history,
                                            "chat_template_kwargs": {"preserve_reasoning": False}})[1]["prompt"]
        self.assertIn("THOUGHT-ONE", kept)
        self.assertNotIn("THOUGHT-ONE", cut)
        self.assertIn("<|im_start|>assistant\n<think></think>first answer<|im_end|>\n", cut)

    def test_anthropic_messages_use_the_same_template(self):
        status, out = self.post("/v1/messages", {"model": "nemotron", "max_tokens": 16,
                                                  "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200, out)
        prompt = self.tok.decode(self.engine.requests[-1][0])
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>"))
        self.assertNotIn("<tools>", prompt)


if __name__ == "__main__":
    unittest.main()
