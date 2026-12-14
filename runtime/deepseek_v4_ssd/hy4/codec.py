"""Hy4-flash chat template and its key/value tool-call wire format.

The pinned template renders a call as
<tool_calls:opensource><tool_call:opensource>NAME<arg_key:opensource>KEY</arg_key:opensource>
<arg_value:opensource>VALUE</arg_value:opensource>...</tool_call:opensource></tool_calls:opensource>
(without line breaks). String values are raw text; other values are JSON.
The template supplies the opening think tag, so model output starts inside
the reasoning when thinking is on.
"""
from __future__ import annotations

import copy
import json
import re
from typing import Any

from ..tool_codec import (AssistantTurn, ToolCall, ToolChoice, ToolCodec, ToolStreamDelta,
                          ToolStreamParser)

THINK_END = "</think:opensource>"
CALLS_START = "<tool_calls:opensource>"
CALLS_END = "</tool_calls:opensource>"
CALL_START = "<tool_call:opensource>"
CALL_END = "</tool_call:opensource>"
KEY_START, KEY_END = "<arg_key:opensource>", "</arg_key:opensource>"
VALUE_START, VALUE_END = "<arg_value:opensource>", "</arg_value:opensource>"
# Literal markers in user text would tokenize as control tokens.
RESERVED_MARKERS = (
    "<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>",
    "<｜hy_pad:opensource｜>", "<｜hy_EOT｜>", "<｜reasoning_mode:opensource｜>",
    "<｜hy_image▁start:opensource｜>", "<｜hy_image▁end:opensource｜>",
    "<｜hy_image▁pad:opensource｜>", "<｜hy_image▁newline:opensource｜>",
    "<｜hy_video▁start:opensource｜>", "<｜hy_video▁end:opensource｜>",
    "<｜hy_video▁pad:opensource｜>",
    "<think:opensource>", THINK_END, CALLS_START, CALLS_END, CALL_START, CALL_END,
    KEY_START, KEY_END, VALUE_START, VALUE_END,
    "<tool_response:opensource>", "</tool_response:opensource>",
)
ESCAPE_INSTRUCTION = (
    "Inside tool argument values, write &lt; instead of the opening angle bracket of "
    "control markers. Write &amp;lt; when the intended value already contains &lt;."
)
_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def escape_text(text: str) -> str:
    if not any(marker in text or f"&lt;{marker[1:]}" in text for marker in RESERVED_MARKERS):
        return text
    text = text.replace("&", "&amp;")
    for marker in RESERVED_MARKERS:
        text = text.replace(marker, f"&lt;{marker[1:]}")
    return text


def unescape_text(text: str) -> str:
    if not any(f"&lt;{marker[1:]}" in text or f"&amp;lt;{marker[1:]}" in text
               for marker in RESERVED_MARKERS):
        return text
    for marker in RESERVED_MARKERS:
        text = text.replace(f"&lt;{marker[1:]}", marker)
    return text.replace("&amp;", "&")


def _escape(value: Any) -> Any:
    if isinstance(value, str):
        return escape_text(value)
    if isinstance(value, list):
        return [_escape(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_escape(item) for item in value)
    if isinstance(value, dict):
        return {key: _escape(item) for key, item in value.items()}
    return value


def _unescape(value: Any) -> Any:
    if isinstance(value, str):
        return unescape_text(value)
    if isinstance(value, list):
        return [_unescape(item) for item in value]
    if isinstance(value, dict):
        return {key: _unescape(item) for key, item in value.items()}
    return value


def argument_value(text: str) -> Any:
    """A rendered value: JSON for non-strings, else the raw string."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return unescape_text(text)
    return unescape_text(text) if isinstance(value, str) else _unescape(value)


def parse_call(body: str) -> ToolCall:
    """NAME<arg_key>K</arg_key><arg_value>V</arg_value>... (inside one tool_call)."""
    start = body.find(KEY_START)
    name = (body if start < 0 else body[:start]).strip()
    if _NAME.fullmatch(name) is None:
        raise ValueError("invalid Hy4 tool name")
    arguments: dict[str, Any] = {}
    rest = "" if start < 0 else body[start:]
    pattern = re.compile(re.escape(KEY_START) + r"(.*?)" + re.escape(KEY_END) + r"\s*"
                         + re.escape(VALUE_START) + r"(.*?)" + re.escape(VALUE_END) + r"\s*", re.DOTALL)
    position = 0
    while position < len(rest):
        match = pattern.match(rest, position)
        if match is None:
            raise ValueError("invalid Hy4 tool argument markup")
        key = unescape_text(match.group(1).strip())
        if not key or key in arguments:
            raise ValueError("empty or duplicate Hy4 tool argument")
        arguments[key] = argument_value(match.group(2))
        position = match.end()
    return ToolCall(name, json.dumps(arguments, ensure_ascii=False, separators=(",", ":")))


def split_output(text: str, thinking_mode: str) -> AssistantTurn:
    reasoning, rest = "", text
    if thinking_mode == "thinking":
        if THINK_END not in text:
            raise ValueError("Hy4 thinking output has no closing tag")
        reasoning, rest = text.split(THINK_END, 1)
        reasoning = reasoning.strip()
    start = rest.find(CALLS_START)
    if start < 0:
        if any(marker in rest for marker in (CALL_START, CALL_END, CALLS_END)):
            raise ValueError("invalid Hy4 tool call markup")
        return AssistantTurn(rest.lstrip("\n") if thinking_mode == "thinking" else rest, reasoning, ())
    content = rest[:start].strip()
    block = rest[start + len(CALLS_START):]
    end = block.find(CALLS_END)
    if end < 0:
        raise ValueError("Hy4 tool calls are incomplete")
    if block[end + len(CALLS_END):].strip():
        raise ValueError("unexpected text after Hy4 tool calls")
    block = block[:end]
    calls = []
    while block.strip():
        block = block.lstrip()
        if not block.startswith(CALL_START):
            raise ValueError("invalid Hy4 tool call markup")
        close = block.find(CALL_END)
        if close < 0:
            raise ValueError("Hy4 tool call is incomplete")
        calls.append(parse_call(block[len(CALL_START):close]))
        block = block[close + len(CALL_END):]
    return AssistantTurn(content, reasoning, tuple(calls))


class Hy4Codec(ToolCodec):
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def encode(self, messages, thinking_mode, tools=None, tool_choice=ToolChoice(),
               reasoning_effort="high"):
        # Hy4Support.reasoning_settings maps every effort to the thinking mode.
        del reasoning_effort
        prepared = []
        for original in copy.deepcopy(list(messages)):
            message = dict(original)
            if message.get("role") == "developer":
                message["role"] = "system"
            if not isinstance(message.get("content", ""), (str, type(None))):
                raise ValueError("Hy4 messages must contain text after media preparation")
            calls = []
            for call in message.get("tool_calls") or []:
                call = dict(call)
                function = dict(call.get("function", call))
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments) if arguments.strip() else {}
                if not isinstance(arguments, dict):
                    raise ValueError("Hy4 tool arguments must contain a JSON object")
                function["arguments"] = arguments
                if "function" in call:
                    call["function"] = function
                else:
                    call = function
                calls.append(call)
            if calls:
                message["tool_calls"] = calls
            prepared.append(message)
        prepared = _escape(prepared)
        active_tools = [] if tool_choice.mode == "none" else _escape(list(tools or []))
        if active_tools:
            instruction = "\n\n".join(filter(None, (self._choice_instruction(tool_choice),
                                                    ESCAPE_INSTRUCTION)))
            if prepared and prepared[0].get("role") == "system":
                content = prepared[0].get("content") or ""
                prepared[0]["content"] = f"{content}\n\n{instruction}".strip()
            else:
                prepared.insert(0, {"role": "system", "content": instruction})
        # The template accepts no_think, high and max; Whallm never sends max.
        effort = "high" if thinking_mode == "thinking" else "no_think"
        return self.tokenizer.apply_chat_template(
            prepared, tools=active_tools or None, tokenize=False, add_generation_prompt=True,
            reasoning_effort=effort)

    def parse(self, text, thinking_mode):
        return split_output(text, thinking_mode)


class Hy4ToolStreamParser:
    """Incrementally separate Hy4 reasoning, content and complete tool calls."""

    def __init__(self, thinking_mode: str):
        self._state = "reasoning" if thinking_mode == "thinking" else "content"
        self._buffer = ""
        self._names: list[str] = []
        self._arguments: list[str] = []
        self.failed = False

    def feed(self, text: str) -> tuple[ToolStreamDelta, ...]:
        if self.failed:
            return ()
        self._buffer += text
        deltas: list[ToolStreamDelta] = []
        while not self.failed:
            before = (self._state, self._buffer)
            if self._state == "reasoning":
                self._read_text(THINK_END, "content", deltas, reasoning=True)
                if self._state == "content":
                    self._buffer = self._buffer.lstrip("\n")
            elif self._state == "content":
                self._read_text(CALLS_START, "calls", deltas)
            elif self._state == "calls":
                self._read_call(deltas)
            if before == (self._state, self._buffer) or self._state == "done":
                break
        return tuple(deltas)

    def _read_call(self, deltas):
        self._buffer = self._buffer.lstrip()
        if not self._buffer:
            return
        if self._buffer.startswith(CALLS_END):
            self._buffer = self._buffer[len(CALLS_END):]
            self._state = "done"
            return
        if CALLS_END.startswith(self._buffer) or CALL_START.startswith(self._buffer):
            return
        if not self._buffer.startswith(CALL_START):
            self.failed = True
            return
        close = self._buffer.find(CALL_END)
        if close < 0:
            return
        try:
            call = parse_call(self._buffer[len(CALL_START):close])
        except ValueError:
            self.failed = True
            return
        index = len(self._names)
        self._names.append(call.name)
        self._arguments.append(call.arguments)
        deltas.append(ToolStreamDelta(tool_index=index, tool_name=call.name))
        deltas.append(ToolStreamDelta(tool_index=index, arguments=call.arguments))
        self._buffer = self._buffer[close + len(CALL_END):]

    def _read_text(self, marker, next_state, deltas, *, reasoning=False):
        position = self._buffer.find(marker)
        if position >= 0:
            self._emit(self._buffer[:position], deltas, reasoning)
            self._buffer = self._buffer[position + len(marker):]
            self._state = next_state
            return
        keep = ToolStreamParser._marker_suffix_length(self._buffer, marker)
        ready = self._buffer[:-keep] if keep else self._buffer
        self._buffer = self._buffer[-keep:] if keep else ""
        self._emit(ready, deltas, reasoning)

    @staticmethod
    def _emit(value, deltas, reasoning):
        if value:
            deltas.append(ToolStreamDelta(reasoning_content=value if reasoning else "",
                                          content="" if reasoning else value))

    def finish(self, *, truncated: bool = False) -> tuple[ToolStreamDelta, ...]:
        if self.failed:
            return ()
        if truncated and self._state == "reasoning" and self._buffer:
            value, self._buffer = self._buffer, ""
            return (ToolStreamDelta(reasoning_content=value),)
        if self._state == "content" and self._buffer and not truncated:
            value, self._buffer = self._buffer, ""
            return (ToolStreamDelta(content=value),)
        if self._state == "calls" or (self._state == "done" and self._buffer.strip()):
            self.failed = True
        return ()

    def matches(self, calls: tuple[ToolCall, ...]) -> bool:
        if self.failed or len(calls) != len(self._names) or (calls and self._state != "done"):
            return False
        return all(call.name == self._names[index]
                   and json.loads(call.arguments) == json.loads(self._arguments[index])
                   for index, call in enumerate(calls))

    @property
    def streamed_tool_count(self) -> int:
        return len(self._names)
