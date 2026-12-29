"""Prompt-only consumers of the target model's final DMI logits."""
from __future__ import annotations

from functools import cache
from importlib.metadata import entry_points
from typing import ClassVar

import torch
from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema


class LogitsReadout(BaseModel):
    """One installed readout defines its HTTP fields and its GPU operation.

    Extra fields declared by a subclass become keyword arguments to compute.
    The worker lends a single vocabulary row on its current stream.
    """

    path: ClassVar[str | None] = None
    error_param: ClassVar[str | None] = None
    result_schema: ClassVar[type] = dict  # OpenAPI shape of one result, including its index
    model: str | None = None
    cache_group: str = Field(default="", description="Reuse prefixes from generation in this cache group.")
    # Keep the explicit HTTP 400 for tokenized prompts without advertising them as valid.
    prompt: str | list[str] | SkipJsonSchema[list[int]] | SkipJsonSchema[list[list[int]]] = Field(
        description="One nonempty text prompt or a list of 1–64 prompts. Render chat templates before sending.",
        examples=["Choose A or B. Answer:"],
    )

    def arguments(self, count: int, vocab_size: int) -> list[dict]:
        return [self.model_dump(mode="json", exclude={"model", "prompt", "cache_group"})] * count

    @staticmethod
    def compute(logits: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return a one-dimensional tensor of numbers without modifying logits."""
        raise NotImplementedError

    @staticmethod
    def result(values: list, /, **kwargs) -> dict:
        return {"values": values}


@cache
def readouts() -> dict[str, type[LogitsReadout]]:
    """The frontend and each spawned worker resolve the same installed names."""
    from .score import Score

    installed = {"score": Score}
    for entry in entry_points(group="bigrabbit.readouts"):
        if entry.name in installed:
            raise ValueError(f"duplicate logit readout: {entry.name}")
        installed[entry.name] = entry.load()
    return installed
