"""Score requested next-token IDs against the full vocabulary."""
import torch
from pydantic import BaseModel, Field, StrictInt

from .readouts import LogitsReadout


class TokenLogprob(BaseModel):
    token_id: int
    logprob: float = Field(description="Natural log probability over the full vocabulary before sampling.")


class ScoreResult(BaseModel):
    index: int
    logprobs: list[TokenLogprob]


class Score(LogitsReadout):
    """Score next-token candidates in input order, including duplicates. No tokens are generated."""

    path = "/v1/score"
    error_param = "token_ids"
    result_schema = ScoreResult
    token_ids: list[StrictInt] | list[list[StrictInt]] = Field(
        description="1–256 vocabulary IDs per prompt. For multiple prompts supply one list per prompt.",
        examples=[[32, 33]],
    )

    def arguments(self, count: int, vocab_size: int) -> list[dict]:
        ids = self.token_ids
        rows = [ids] if ids and isinstance(ids[0], int) else ids
        if len(rows) != count:
            raise ValueError("provide one list of token IDs per prompt")
        for row in rows:
            if not 1 <= len(row) <= 256:
                raise ValueError("provide 1 to 256 token IDs per prompt")
            for token_id in row:
                if not 0 <= token_id < vocab_size:
                    raise ValueError(f"token_id {token_id} is outside the vocabulary [0, {vocab_size})")
        return [{"token_ids": row} for row in rows]

    @staticmethod
    def compute(logits, *, token_ids):
        from .engine.sample import make_device_tensor

        ids = make_device_tensor(token_ids, torch.long, logits.device)
        return logits.log_softmax(-1, dtype=torch.float32).index_select(0, ids)

    @staticmethod
    def result(values, *, token_ids):
        return {"logprobs": [{"token_id": i, "logprob": v}
                             for i, v in zip(token_ids, values, strict=True)]}
