"""Request-owned CPU state. Checkpoints never leave the worker process."""

from dataclasses import dataclass

import torch
from torch.utils._pytree import tree_flatten, tree_map


@dataclass(frozen=True)
class Checkpoint:
    step: int
    state: dict
    size: int

    @classmethod
    def capture(cls, step, state, limit):
        tensors = [x for x in tree_flatten(state)[0] if isinstance(x, torch.Tensor)]
        size = sum(x.nbytes for x in tensors)
        if size > limit:
            raise ValueError("Video checkpoint exceeds reserved space")

        def save(x):
            if isinstance(x, torch.Tensor):
                return x.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
            if x is not None and not isinstance(x, (float, int, bool)):
                raise TypeError(f"Unsupported checkpoint field {type(x)}")
            return x

        return cls(step, tree_map(save, state), size)

    def restore(self, device):
        return tree_map(lambda x: x.to(device, copy=True) if isinstance(x, torch.Tensor) else x, self.state)
