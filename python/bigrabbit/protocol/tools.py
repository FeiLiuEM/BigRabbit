"""Tool definitions as requests declare them, shared by the API types and the parsers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

JSON_TYPES = {
    str: "string", bool: "boolean", int: "integer", float: "number",
    list: "array", dict: "object", type(None): "null",
}


class Function(BaseModel):
    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None
    strict: bool | None = None
    # Read only to refuse it where unsupported; never part of the dumped definition.
    defer_loading: bool | None = Field(default=None, exclude=True)


class Tool(BaseModel):
    type: Literal["function"] = "function"
    function: Function
    defer_loading: bool | None = Field(default=None, exclude=True)
