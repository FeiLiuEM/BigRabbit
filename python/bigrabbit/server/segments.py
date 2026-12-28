"""Rules the chat APIs share for a protocol whose turn holds several addressed segments:
private reasoning, progress, tool calls and the final answer, in any order."""

from __future__ import annotations

from typing import Any

from bigrabbit.protocol.function_call_parser import ToolCallItem

from .generation import ContentDelta, GenResult, ReasoningDelta


def is_segmented(encoder: Any) -> bool:
    return getattr(encoder, "response_decoder", None) is not None


def check_tool(kind: str | None, *deferred: bool | None) -> None:
    """Refuse a tool feature that conversion to a plain function would silently drop."""
    if kind == "namespace":
        raise ValueError("namespace tools are not supported; declare each function as its own tool")
    if any(deferred):
        raise ValueError("defer_loading is not supported; send every tool with its full schema")


def keep_effort(encoder: Any, effort: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
    """An encoder with its own effort vocabulary cannot stop reasoning, so a thinking switch
    beside an effort must not drop it: the template would fall back to its highest. A valid
    effort already among the kwargs wins."""
    if effort is None or not hasattr(encoder, "validate_effort"):
        return kwargs
    encoder.validate_effort(effort)
    return kwargs if kwargs.get("reasoning_effort") is not None else {**kwargs, "reasoning_effort": effort}


def mark_progress(messages: list[dict[str, Any]]) -> None:
    """The answer ends a turn, so assistant text with a tool call or reasoning after it in
    the same turn was progress. A recipient the client returned stays."""
    continues = False
    for message in reversed(messages):
        if message["role"] != "assistant":
            continues = False
        elif message.get("tool_calls") or message.get("reasoning_content"):
            continues = True
        elif continues:
            message.setdefault("recipient", "commentary")


def reply_segments(result: GenResult) -> list[ReasoningDelta | ContentDelta | ToolCallItem]:
    """The reply in model order; reasoning, text, then calls when its order is unknown."""
    if result.output is not None:
        return result.output
    reasoning = [ReasoningDelta(result.reasoning)] if result.reasoning else []
    return [*reasoning, ContentDelta(result.content), *result.tool_calls]
