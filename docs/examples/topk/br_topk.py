"""An optional readout plugin. Install it in the environment that runs br."""

import torch
from pydantic import BaseModel, ConfigDict, Field

from bigrabbit.readouts import LogitsReadout


class Candidate(BaseModel):
    token_id: int
    logprob: float


class TopKRow(BaseModel):
    index: int
    topk: list[Candidate]


class TopK(LogitsReadout):
    """Return the k most likely next tokens, highest probability first."""

    model_config = ConfigDict(extra="forbid")
    result_schema = TopKRow
    k: int = Field(default=3, strict=True, ge=1, le=8)

    @staticmethod
    def compute(logits, *, k):
        scores, ids = logits.log_softmax(-1, dtype=torch.float32).topk(k)
        return torch.stack((ids.float(), scores), dim=1).flatten()

    @staticmethod
    def result(values, /, *, k):
        return {"topk": [
            {"token_id": int(values[i]), "logprob": values[i + 1]}
            for i in range(0, 2 * k, 2)
        ]}
