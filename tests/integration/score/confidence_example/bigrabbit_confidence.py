import torch

from bigrabbit.readouts import LogitsReadout


class Confidence(LogitsReadout):
    values: bool = False
    fail: bool = False
    oom: bool = False

    @staticmethod
    def compute(logits, *, fail=False, oom=False, **kwargs):
        if fail:
            raise ValueError("Requested confidence failure")
        if oom:
            raise torch.OutOfMemoryError("Simulated confidence allocation failure")
        probability, token_id = logits.float().softmax(dim=0).max(dim=0)
        return torch.stack((token_id.float(), probability))


class BadResult(Confidence):
    @staticmethod
    def result(values, /, **kwargs):
        raise ValueError("Requested result failure")
