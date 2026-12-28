"""One Muse Glimmer 1.5 assistant turn: messages addressed to ``self`` (private reasoning),
``commentary`` (progress), ``user`` (final answer) or a tool, as the checkpoint's
chat_template.jinja writes them. Sampled control tokens delimit the messages; the same
spelling in ordinary text is content."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .function_call_parser import ToolCallItem, coerce_tools
from .tools import JSON_TYPES

_TEXT_RECIPIENTS = ("self", "commentary", "user")

_OPEN = re.compile(r'\s*<atem:function_calls>\s*<atem:invoke name="([^"]*)">\s*')
# Values are not escaped, so a closing tag inside one counts only where the block goes on after it.
_PARAMETER = re.compile(
    r'<atem:parameter name="([^"]*)">(.*?)</atem:parameter>\s*(?=<atem:parameter name="|</atem:invoke>)',
    re.DOTALL)
_CLOSE = re.compile(r"</atem:invoke>\s*</atem:function_calls>\s*")
_ENTITIES = (("&gt;", ">"), ("&lt;", "<"), ("&#39;", "'"), ("&quot;", '"'), ("&amp;", "&"))


def _name(attribute: str) -> str:
    """Undo the template's esc_attr, last replacement first. Values never pass through it."""
    for entity, char in _ENTITIES:
        attribute = attribute.replace(entity, char)
    return attribute


def _types(schema) -> set[str]:
    """The JSON types a parameter's schema admits; empty when it does not say."""
    if not isinstance(schema, dict):
        return set()
    kind = schema.get("type")
    if kind:
        return {kind} if isinstance(kind, str) else set(kind)
    choices = [_types(choice) for choice in schema.get("anyOf") or schema.get("oneOf") or ()]
    if choices:
        return set().union(*choices) if all(choices) else set()
    return {JSON_TYPES[type(value)] for value in schema.get("enum") or ()}


def _value(raw: str, schema):
    """Strings are written as they are and everything else as JSON, so text that is no JSON
    value of an admitted type stays the string it was."""
    types = _types(schema)
    try:
        value = json.loads(raw, parse_constant=str)  # NaN and Infinity are no JSON either
    except ValueError:
        return raw
    kind = JSON_TYPES[type(value)]
    if kind == "number" and "number" not in types and "integer" in types and value.is_integer():
        return int(value)
    admitted = not types or kind in types or (kind == "integer" and "number" in types)
    return value if admitted and kind != "string" else raw


def parse_atem(body: str, *, recipient: str, tools) -> tuple[str, str] | None:
    """The (name, JSON arguments) of a whole tool message, or None unless it is exactly one
    call of the offered tool it is addressed to."""
    opening = _OPEN.match(body)
    # The model sometimes doubles a name in the block, as in bash.bash for a message to bash.
    if not opening or _name(opening[1]) not in (recipient, f"{recipient}.{recipient}"):
        return None
    tool = next((tool.function for tool in tools if tool.function.name == recipient), None)
    if tool is None:
        return None
    properties = (tool.parameters or {}).get("properties") or {}
    arguments, position = {}, opening.end()
    while parameter := _PARAMETER.match(body, position):
        key = _name(parameter[1])
        if key in arguments:  # a value quotes parameter tags, so where it ends is unknown
            return None
        arguments[key] = _value(parameter[2], properties.get(key))
        position = parameter.end()
    if not _CLOSE.fullmatch(body, position):
        return None
    return recipient, json.dumps(arguments, ensure_ascii=False)


@dataclass
class TextSegment:
    text: str
    recipient: str  # "self" | "commentary" | "user"


class MuseReply:
    """Decode one turn piece by piece. The prompt ends with ``<|start|>assistant``, so the
    turn starts inside a header."""

    def __init__(self, *, tools, parse_tools: bool):
        self.tools = coerce_tools(tools) if parse_tools else []
        self.recipient: str | None = None  # None while reading a header
        self.held: list[str] = []  # the header or message read so far
        self.calls = 0
        self.ended = False

    def feed(self, text: str, is_control: bool) -> list[TextSegment | ToolCallItem]:
        if self.ended or not text:
            return []
        if is_control:
            if text == "<|start|>":
                return self._close(whole=False)
            if text == "<|message|>":
                return self._address("".join(self.held))
            if text in ("<|eom|>", "<|eot|>", "<|end_of_text|>"):
                self.ended = text != "<|eom|>"
                return self._close()
        self.held.append(text)
        return [TextSegment(text, self.recipient)] if self.recipient in _TEXT_RECIPIENTS else []

    def finish(self, reason: str, matched_stop: str | None) -> list[TextSegment | ToolCallItem]:
        """The model's own stop token is not in the text; a stop string or a cut ends nothing."""
        return self._close() if reason == "stop" and matched_stop is None else []

    def _address(self, before: str) -> list[TextSegment | ToolCallItem]:
        if self.recipient is None:
            self.recipient, self.held = before.partition("to=")[2].strip() or "user", []
            return []
        # Inside a message: the model spelled the header as text, then sampled its real end.
        spelled = before.rpartition("to=")[2]
        if spelled in _TEXT_RECIPIENTS:
            parts = self._close()
            self.recipient = spelled
            return parts
        if self.recipient not in _TEXT_RECIPIENTS:
            self.recipient = ""  # broken arguments are a call to no tool
        return []

    def _close(self, *, whole: bool = True) -> list[TextSegment | ToolCallItem]:
        """A tool message was held to its end: a whole and valid one is a call, any other is text."""
        recipient, body = self.recipient, "".join(self.held)
        self.recipient, self.held = None, []
        if not body or recipient is None or recipient in _TEXT_RECIPIENTS:
            return []
        call = parse_atem(body, recipient=recipient, tools=self.tools) if whole else None
        if call is None:
            return [TextSegment(body, "commentary")]
        self.calls += 1
        return [ToolCallItem(tool_index=self.calls - 1, name=call[0], parameters=call[1])]
