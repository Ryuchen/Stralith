"""The Nemotron-H dialect (Nemotron-Labs Cascade-3-30B-A3B): the model's own Jinja chat template and its ChatML turns
with `<think>...</think>` reasoning and Qwen3.5's `<tool_call><function=...>` calls.

The template is the checkpoint's root `chat_template.jinja` (tokenizer_config.json carries none). Its switches are
`enable_thinking` (default true; the generation prompt ends `<think>`, false writes `<think></think>`),
`truncate_history_thinking` (drop earlier turns' reasoning before the most recent user turn; default false, the template
keeps it) and `render_tool_as_user`. It has no effort levels: every client effort tier renders the same thinking-on
prompt, and thinking is either on or off. The model card runs vLLM's `nano_v3` reasoning parser (DeepSeek-R1's
`</think>` split) and `qwen3_coder` tool-call parser.
"""
from __future__ import annotations

from serve import frontend
from serve.models.qwen import Qwen
from serve.util.text import IM_END


class Nemotron(Qwen):
    name = "nemotron"
    # `<|im_end|>` is the tokenizer's eos (id 11) and `</s>` the other eos of generation_config.json's [2, 11]
    stop_texts = (IM_END, "</s>")
    # ChatML history writes `<think>reasoning</think>content` with nothing between; the close and the answer are compact
    reasoning_close = "</think>"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.</think>"
    answer_lead = ""
    effort_turn = ""                    # no effort levels: the template has no trailing effort statement to append
    # thinking off already ends the prompt `<think></think>` (compact, as Qwen4's switch does): no lead text
    nothink_lead = ""
    # a history assistant turn writes `<think>reasoning</think>`, a newline, then `<tool_call>`; with no reasoning the
    # empty `<think></think>` pair is followed by the same newline
    call_newlines = 1
    # text only: the template writes no image or video marker, and the vocabulary has no pad token
    image_pad = ""
    image_start = ""
    video_pad = ""
    video_marker = ""
    grammar_bans_thinking = True        # a prompt with thinking off already holds its `<think></think>`
    # chat_template.jinja: tools with several calls per turn, a binary thinking switch (no effort levels), a leading
    # system turn (written even when empty), and prior reasoning kept unless `truncate_history_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": False,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template(self, source):
        # The template reads bare tool functions (and OpenAI-wrapped ones) itself.
        return frontend.ChatTemplate(source)

    def template_kwargs(self, kwargs: dict) -> dict:
        """The frontend's `preserve_reasoning` (keep earlier turns' thinking in the prompt) as the template's own switch:
        its `truncate_history_thinking` drops reasoning before the most recent user turn unless false."""
        if "preserve_reasoning" not in kwargs:
            return kwargs
        out = dict(kwargs)
        out["truncate_history_thinking"] = not out.pop("preserve_reasoning")
        return out
