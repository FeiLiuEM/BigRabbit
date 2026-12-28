"""DFlash2 convolutions and conditional candidate selection.

Adapted from z-lab/dflash@07ebd93db9f472af339b644bb70221ad8428328a.

MIT License
Copyright (c) 2026 Z Lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

import torch
from torch import nn
from torch.nn import functional as F


class GroupedDynamicCausalConv(nn.Module):
    def __init__(self, hidden_size: int, kernel_size: int, group_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.base_kernel = nn.Parameter(torch.empty(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * (hidden_size // group_size), bias=False,
        )

    def _convolve(self, hidden, dynamic, base, request_starts, residual=None):
        if hidden.is_cuda:
            from bigrabbit.kernel.triton.dflash_conv import grouped_dynamic_causal_conv

            return grouped_dynamic_causal_conv(hidden, dynamic, base, request_starts, residual)
        rows, width = hidden.shape
        groups = width // self.group_size
        blocks = hidden.view(rows, groups, self.group_size)
        output = torch.zeros_like(blocks)
        row_ids = torch.arange(rows, device=hidden.device)
        starts = 0 if request_starts is None else request_starts
        for offset in range(self.kernel_size):
            values = blocks
            if offset:
                source = row_ids - offset
                values = blocks[source.clamp_min(0)]
                values = torch.where((source >= starts)[:, None, None], values, 0)
            kernel = base[offset].view(1, groups, self.group_size).to(hidden.dtype)
            output = output + kernel * values
            output = torch.addcmul(output, dynamic[:, offset, :, None], values)
        result = output.view_as(hidden)
        return result if residual is None else residual + result

    def prepare(self, hidden, request_starts):
        layer = self.kernel_projection
        if (hidden.is_cuda and hidden.shape == (8, 2048) and isinstance(layer, nn.Linear)
                and layer.weight.shape == (512, 2048) and hidden.dtype == layer.weight.dtype == torch.bfloat16
                and hidden.is_contiguous() and layer.weight.is_contiguous() and hidden.device == layer.weight.device
                and torch.version.cuda is not None and torch.cuda.get_device_capability(hidden.device) in ((8, 9), (12, 0))):
            from bigrabbit.kernel.triton.dflash_conv import project_dynamic

            dynamic = project_dynamic(hidden, layer.weight)
        else:
            dynamic = layer(hidden)
        dynamic = dynamic.view(
            hidden.shape[0], 2, self.kernel_size, hidden.shape[-1] // self.group_size,
        )
        return (
            self._convolve(hidden, dynamic[:, 0], self.base_kernel[0], request_starts),
            dynamic[:, 1],
        )

    def finish(self, hidden, dynamic, request_starts, residual=None):
        return self._convolve(hidden, dynamic, self.base_kernel[1], request_starts, residual)


class CandidateSelector(nn.Module):
    def __init__(self, config):
        super().__init__()
        rank = int(config.selector_rank)
        self.top_k = int(config.selector_top_k)
        self.predecessor_codebook = nn.Embedding(config.vocab_size, rank)
        self.successor_codebook = nn.Embedding(config.vocab_size, rank)
        self.hidden_projection = nn.Linear(config.hidden_size, rank, bias=False)

    def _greedy_path(self, hidden, unary, candidates, anchor_ids):
        # Prepare every possible predecessor in parallel. Keep each dot's original GEMV shape.
        first = self.predecessor_codebook(anchor_ids) * hidden[:, 0]
        previous = self.predecessor_codebook(candidates[0, :-1]) * hidden[0, 1:, None, :]
        successors = self.successor_codebook(candidates[0])
        indices, rows = [], []
        for step in range(hidden.shape[1]):
            source = first if step == 0 else previous[step - 1].index_select(0, indices[-1])
            scores = unary[:, step] + torch.einsum("br,bkr->bk", source, successors[step:step + 1])
            indices.append(scores.argmax(-1))
            rows.append(scores)
        path = candidates.gather(2, torch.stack(indices, 1).unsqueeze(-1)).squeeze(-1)
        confidence = torch.softmax(torch.stack(rows, 1).float(), dim=-1).max(-1).values
        return path, candidates, None, confidence

    def select_candidates(self, hidden, unary, candidates, anchor_ids):
        from bigrabbit.kernel.triton.dflash_greedy import greedy_path

        return greedy_path(self.hidden_projection(hidden), unary, candidates, anchor_ids,
                           self.predecessor_codebook.weight, self.successor_codebook.weight)

    def select(self, hidden, logits, anchor_ids, temperatures, generator=None):
        single = (temperatures is None and hidden.is_cuda and hidden.shape[0] == 1
                  and 2 <= hidden.shape[1] <= 7 and self.top_k == 16)
        vocab = logits.shape[-1]
        if (single and logits.dtype == torch.float32 and logits.is_contiguous()
                and 2048 <= vocab <= 262144 and vocab % 128 == 0):
            from bigrabbit.kernel.triton.dflash_topk import top16

            unary, candidates = top16(logits)
        else:
            unary, candidates = torch.topk(logits, self.top_k, dim=-1, sorted=False)
        if (single and self.predecessor_codebook.embedding_dim == 256 and hidden.dtype == torch.bfloat16
                and unary.dtype == torch.float32):
            return self.select_candidates(hidden, unary, candidates, anchor_ids)
        hidden = self.hidden_projection(hidden)
        if single:
            return self._greedy_path(hidden, unary, candidates, anchor_ids)
        predecessor = anchor_ids
        path, q_rows, confidence = [], [], []
        if temperatures is not None:
            greedy = temperatures == 0
            scale = torch.where(greedy, 1, temperatures)[:, None]
        for position in range(hidden.shape[1]):
            scores = unary[:, position] + torch.einsum(
                "br,bkr->bk",
                self.predecessor_codebook(predecessor) * hidden[:, position],
                self.successor_codebook(candidates[:, position]),
            )
            index = scores.argmax(-1)
            q = torch.softmax(scores.float() / (1 if temperatures is None else scale), dim=-1)
            confidence.append(q.max(-1).values)
            if temperatures is not None:
                q = torch.where(greedy[:, None], F.one_hot(index, self.top_k).float(), q)
                index = torch.multinomial(q, 1, generator=generator)[:, 0]
                q_rows.append(q)
            predecessor = candidates[:, position].gather(-1, index[:, None])[:, 0]
            path.append(predecessor)
        return (
            torch.stack(path, dim=1),
            candidates,
            torch.stack(q_rows, dim=1) if q_rows else None,
            torch.stack(confidence, dim=1),
        )
