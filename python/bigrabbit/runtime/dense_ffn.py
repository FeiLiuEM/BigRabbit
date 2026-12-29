"""Gated feed-forwards over packed GGUF rows whose last channels stay in pinned host memory.

While the GPU computes the resident channels, the next ones are copied to it and the CPU computes
the last ones in place; the GPU then computes the copied ones and adds the three results. A
forward of many rows copies the CPU's channels too.

``ElasticFeedForwards`` also have a place on the GPU for those channels, on blocks of the runtime
pool: a layer computes all its channels there until the pool needs the blocks for requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F
from bigrabbit.core import get_global_ctx
from bigrabbit.kvcache.runtime_pool import PhysicalBlocks, Region, Units, granularity
from bigrabbit.layers import BaseOP, silu_and_mul
from bigrabbit.layers.ggml_linear import GgmlLinear, swap_module
from bigrabbit.models.gguf.types import pad_rows, row_bytes
from bigrabbit.utils import align_ceil, align_down, div_ceil

from .dense import DenseStream

if TYPE_CHECKING:
    from bigrabbit.moe.cpu_executor import CpuMoeExecutor

    from .dense_split import DenseSplit

GROUP = 256  # channels; whole blocks of every ggml type


@dataclass(frozen=True)
class FeedForwards:
    """What a model tells about its feed-forwards whose channels may leave the GPU, for the start
    to decide how many must."""

    names: list[str]  # the module path of each in execution order
    hidden: int
    width: int
    types: list[tuple[int, int]]  # the ggml type of its gate and up rows and of its down rows
    graph_mib: tuple[int, int, int, int]  # what the model's graphs take, see graph_bytes

    @property
    def groups(self) -> int:
        return self.width // GROUP

    def prefill_bytes(self, tokens: int) -> int:
        """The peak of a ``tokens`` long prompt piece in one feed-forward. PyTorch keeps more, in
        whole segments."""
        return (8 * self.width + 2 * self.hidden) * tokens * 23 // 20 + (48 << 20)

    def freed(self, groups: int, block: int) -> int:
        """What giving up ``groups`` groups of every layer frees on the GPU: whole blocks of
        ``block`` bytes, less the two copy slots, each as large as the largest layer needs."""
        sizes = [2 * GROUP * row_bytes(gate_up, self.hidden) + self.hidden * row_bytes(down, GROUP)
                 for gate_up, down in self.types]
        places = _places(self, groups * GROUP, block)
        staying = places[-1].end // block - sum(len(place.leaving) for place in places)
        return self.groups * sum(sizes) - staying * block - 2 * groups * max(sizes)

    def returning(self, groups: int, block: int) -> int:
        """The whole blocks that ``groups`` groups of every layer take when they are back on the GPU."""
        return sum(len(place.leaving) for place in _places(self, groups * GROUP, block)) * block


@dataclass(frozen=True)
class _Place:
    """The byte offsets of one layer's matrices, and the blocks that hold only leaving channels."""

    head: int  # the down matrix's staying columns
    gate_up: int
    tail: int  # its leaving columns
    end: int
    leaving: np.ndarray


def _places(ffn: FeedForwards, held: int, block: int) -> list[_Place]:
    """Fixed addresses for every layer whose last ``held`` channels can leave. Gate and up stay one
    matrix, whose leaving rows lie at two places; the down matrix is cut between its columns.
    The first leaving row begins a block and the end of the layer ends one, to lose less at the
    edges, which stay."""
    places, top, stay, hidden = [], 0, ffn.width - held, ffn.hidden
    for gate_up, down in ffn.types:
        row, pad = row_bytes(gate_up, hidden), pad_rows(gate_up, hidden)
        cut = [(hidden + pad_rows(down, n)) * row_bytes(down, n) for n in (stay, held)]
        before = align_ceil(cut[0], 256) + (stay + pad) * row  # a product of the staying rows reads the padding
        head = top + align_down(-before % block, 256)
        rows = head + align_ceil(cut[0], 256)
        tail = align_ceil(rows + (2 * ffn.width + pad) * row, 256)
        end = align_ceil(tail + cut[1], block)
        leaving = [np.arange(div_ceil(rows + (part + stay + pad) * row, block), last // block)
                   for part, last in ((0, rows + ffn.width * row), (ffn.width, end))]
        places.append(_Place(head, rows, tail, end, np.concatenate(leaving)))
        top = end
    return places


class _Channels(BaseOP):
    """``width`` channels of one feed-forward."""

    def __init__(self, hidden: int, width: int, types: tuple[int, int]):
        self.width = width
        with torch.device("meta"):
            self.gate_up_proj = GgmlLinear(hidden, [width, width], [types[0], types[0]])
            self.down_proj = GgmlLinear(width, [hidden], [types[1]])

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(silu_and_mul(self.gate_up_proj.forward(x)))


class _Layer(_Channels):
    """The resident channels, in place of the model's own feed-forward, and the ``held`` ones."""

    def __init__(self, owner: SplitFeedForwards, index: int, hidden: int, widths: list[int],
                 types: tuple[int, int]):
        super().__init__(hidden, widths[0], types)
        self._owner, self._index, self._hidden, self._types = owner, index, hidden, types
        self.held = [_Channels(hidden, width, types) for width in widths[1:]]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._owner.run(self._index, x)

    def add_held(self, out: torch.Tensor, x: torch.Tensor, count: int) -> torch.Tensor:
        for part in self.held[:count]:
            out = out + part.compute(x)
        return out

    def cut(self, leaf: str, matrix: torch.Tensor) -> list[torch.Tensor]:
        """The rows of ``matrix`` for each part, with the zero rows its kernel reads past them."""
        parts = [self, *self.held]
        widths = [part.width for part in parts]
        if leaf == "gate_up_proj":  # a row per channel: all gate rows, then all up rows
            gate, up = matrix[: 2 * sum(widths)].chunk(2)
            pieces = [torch.cat(rows) for rows in zip(gate.split(widths), up.split(widths))]
        else:  # a run of blocks per channel group
            pieces = matrix[: self._hidden].split([row_bytes(self._types[1], n) for n in widths], dim=1)
        return [F.pad(piece, (0, 0, 0, len(getattr(part, leaf).weight) - len(piece)))
                for part, piece in zip(parts, pieces)]

    def load(self, leaf: str, piece: torch.Tensor, device: torch.device) -> torch.Tensor:
        return piece.to(device)


class _ElasticLayer(_Layer):
    """A layer whose matrices also have room for the held channels, at fixed addresses."""

    def place(self, region: Region, place: _Place, width: int) -> None:
        (gate_up, down), hidden, held = self._types, self._hidden, width - self.width
        matrix = lambda offset, kind, rows, k: region.tensor(
            (rows + pad_rows(kind, k), row_bytes(kind, k)), (row_bytes(kind, k), 1), torch.uint8, offset)
        self._full = width
        with torch.device("meta"):
            self.gate_up_proj = GgmlLinear(hidden, [width, width], [gate_up, gate_up])
        self.gate_up_proj.weight = matrix(place.gate_up, gate_up, 2 * width, hidden)
        self.down_proj.weight = matrix(place.head, down, hidden, self.width)
        self._tail = matrix(place.tail, down, hidden, held)

    def load(self, leaf: str, piece: torch.Tensor, device: torch.device) -> torch.Tensor:
        weight, n = getattr(self, leaf).weight, self.width
        if leaf == "down_proj":
            return weight.copy_(piece)
        weight[:n].copy_(piece[:n])
        weight[self._full: self._full + n].copy_(piece[n: 2 * n])
        return weight

    def refill(self, host: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Copy the held channels from host memory to their place."""
        gate_up, end, column = self.gate_up_proj.weight, self.width, 0
        for part, (rows, down) in zip(self.held, host):
            n, columns = part.width, down.shape[1]
            gate_up[end: end + n].copy_(rows[:n], non_blocking=True)
            # With the zero rows behind them, which the next part's rows replace.
            gate_up[self._full + end:][: len(rows) - n].copy_(rows[n:], non_blocking=True)
            self._tail[: self._hidden, column: column + columns].copy_(down[: self._hidden], non_blocking=True)
            end, column = end + n, column + columns
        self._tail[self._hidden:].zero_()

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        from bigrabbit.kernel import ggml

        kind, n = self._types[0], self.width
        y = x.new_empty(len(x), 2 * n)
        xq = ggml.quantize_q8_1(x) if ggml.uses_mmvq(kind, len(x)) else None
        for i, first in enumerate((0, self._full)):
            ggml.mul_mat(self.gate_up_proj.weight[first: first + n], kind, x, out=y[:, i * n: (i + 1) * n], xq=xq)
        out = self.down_proj.forward(silu_and_mul(y))
        self._owner.mark(2 * self._index)
        return out

    def add_held(self, out: torch.Tensor, x: torch.Tensor, count: int) -> torch.Tensor:
        self._owner.mark(2 * self._index + 2)  # the copy begun since then is the next layer's
        return super().add_held(out, x, count)

    def compute_all(self, x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """All channels on the GPU, where the held ones have been filled in."""
        from bigrabbit.kernel import ggml

        kind, head, tail = self._types[1], self.down_proj.weight[: self._hidden], self._tail[: self._hidden]
        h = silu_and_mul(self.gate_up_proj.forward(x))
        if ggml.reads_two_places(kind):
            return ggml.mul_mat(head, kind, h, out=out, tail=tail)
        out = ggml.mul_mat(head, kind, h[:, : self.width], out=out)
        return out.add_(ggml.mul_mat(tail, kind, h[:, self.width:]))


class SplitFeedForwards:
    layer_type = _Layer
    device_views = {}  # as DenseStream's: every weight here comes from the checkpoint through stage

    def __init__(self, model: BaseOP, ffn: FeedForwards, split: DenseSplit, device: torch.device):
        """Put feed-forwards that hold only their resident channels in place of the model's."""
        names, hidden = ffn.names, ffn.hidden
        held = [groups * GROUP for groups in (split.copy, split.cpu) if groups]
        self.layers = [self.layer_type(self, i, hidden, [ffn.width - sum(held), *held], pair)
                       for i, pair in enumerate(ffn.types)]
        for name, layer in zip(names, self.layers):
            swap_module(model, name, layer)
        self._matrices = {f"{name}.{leaf}.weight": (layer, name, leaf)
                          for name, layer in zip(names, self.layers) for leaf in ("gate_up_proj", "down_proj")}
        self._names, self._hidden, self._types = names, hidden, tuple(ffn.types)
        self.split, self._device = split, device
        self.stream = DenseStream(
            [{key: target for k, part in enumerate(layer.held)
              for key, target in part.state_dict(prefix=f"{name}.{k}").items()}
             for name, layer in zip(names, self.layers)], device)

    def stage(self, name: str, matrix: torch.Tensor) -> torch.Tensor | None:
        """Keep the held rows of a loaded matrix in host memory and return the resident ones on
        the GPU; None when ``name`` is not split."""
        if name not in self._matrices:
            return None
        layer, prefix, leaf = self._matrices[name]
        resident, *pieces = layer.cut(leaf, matrix)
        for k, (part, piece) in enumerate(zip(layer.held, pieces)):
            getattr(part, leaf).weight = self.stream.stage(f"{prefix}.{k}.{leaf}.weight", piece)
        return layer.load(leaf, resident, self._device)

    def start_cpu(self, num_threads: int) -> CpuMoeExecutor:
        """Let the CPU compute its channels: to its executor every layer is one GGUF expert."""
        from bigrabbit.moe.cpu_executor import CpuMoeExecutor
        from bigrabbit.moe.expert_format import ExpertLayout, ExpertMath, GgufExpertState, bind_expert_method

        math, sizes = ExpertMath(), (self._hidden, self.split.cpu * GROUP)
        method = bind_expert_method(math, ExpertLayout("gguf", *sizes, 1), GgufExpertState(self._types, *sizes),
                                    device=torch.device("cpu"), backend="cpu")
        last = len(self.layers[0].held) - 1
        sources = {bank: [self.stream.host[f"{name}.{last}.{bank}_proj.weight"].view(1, -1) for name in self._names]
                   for bank in ("gate_up", "down")}
        banks = SimpleNamespace(quant_format="gguf", num_layers=len(self.layers), num_experts=1,
                                bank_sources=sources, host_shared={})
        self._cpu = CpuMoeExecutor(banks, top_k=1, math=math, num_threads=num_threads,
                                   max_tokens=self.split.copy_rows - 1, device=self._device, expert_method=method)
        return self._cpu

    def run(self, i: int, x: torch.Tensor) -> torch.Tensor:
        return self._run_split(i, x, 0)

    def _run_split(self, i: int, x: torch.Tensor, first: int) -> torch.Tensor:
        layer = self.layers[i]
        if i == first:
            self._on_cpu = len(x) < self.split.copy_rows
            self._copied = len(layer.held) - self._on_cpu
            if self._copied:
                self.stream.start(2 * self._copied, i)
        if self._on_cpu:
            pending = self._cpu.submit_dense(i, x)
        out = layer.compute(x)
        if self._copied:
            out = self.stream.run(i, layer.add_held, out, x, self._copied)
        return self._cpu.decode_sync(pending, add_to=out) if self._on_cpu else out


class ElasticFeedForwards(SplitFeedForwards):
    """Feed-forwards whose held channels are on the GPU too while no request needs the memory.

    The first ``resident`` layers compute all their channels there, the others as a fixed split.
    The staying channels and the edge blocks have memory of their own; the leaving blocks are
    lent by the runtime pool (``lend``) and given back (``recall``), the last layer's first. The
    addresses never change, so a CUDA graph captured with both ways stays valid.
    """

    layer_type = _ElasticLayer

    def __init__(self, model: BaseOP, ffn: FeedForwards, split: DenseSplit, device: torch.device,
                 stream: torch.cuda.Stream):
        super().__init__(model, ffn, split, device)
        self._block = granularity(device)
        places = _places(ffn, (split.copy + split.cpu) * GROUP, self._block)
        self._leaving = [place.leaving for place in places]
        staying = np.setdiff1d(np.arange(places[-1].end // self._block), np.concatenate(self._leaving))
        blocks = PhysicalBlocks(len(staying) * self._block, device, stream)
        self._region = blocks.region("dense_weights", places[-1].end)
        self._units(self._region).acquire(staying)
        for layer, place in zip(self.layers, places):
            layer.place(self._region, place, ffn.width)
        self._mark = None

    def _units(self, region: Region) -> Units:
        return Units([(region, 0, self._block, self._block)])  # one per block

    def bind(self, runtime: PhysicalBlocks) -> None:
        """Lend from ``runtime`` from now on; every layer is away, as the last pool is closed."""
        self._loans = self._units(runtime.region("dense_weights", self._region.size, self._region.base))
        self.resident = 0

    def run(self, i: int, x: torch.Tensor) -> torch.Tensor:
        layer = self.layers[i]
        if self._mark is None:
            # Keep summation order fixed for prefill-only requests regardless of load.
            first = 0 if get_global_ctx().batch.prefill_only else self.resident
            return layer.compute_all(x) if i < first else self._run_split(i, x, first)
        out = torch.empty_like(x)
        self.mark(-1)
        layer.compute_all(x, out)
        self.mark(2 * i + 1)
        out.copy_(super().run(i, x))
        self.mark(2 * i)
        return out

    # ----- both ways in one captured graph (engine/graph.py) -----
    def record(self, mark) -> None:
        """Until ``record(None)``, run every layer both ways, all channels on the GPU (path 2i + 1
        of layer i) and split (path 2i), and call ``mark(path)`` behind the work of a path; -1 is
        the work outside. Only while every layer is away."""
        self._mark = mark

    def mark(self, path: int) -> None:
        if self._mark is not None:
            self._mark(path)

    def skips(self, resident: int) -> set[int]:
        """The path of each layer that is not taken with ``resident`` layers on the GPU."""
        return {2 * i + (i >= resident) for i in range(len(self.layers))}

    @property
    def skipped(self) -> set[int]:
        return self.skips(self.resident)

    # ----- the runtime pool's lender calls, as on the expert cache; a slot is a layer -----
    loan_kind = "weight"
    lend_at_idle = True  # a layer that is away slows the next request down
    owned_bytes = slot_bytes = 0  # nothing here is an expert

    @property
    def lent_slots(self) -> int:
        return self.resident

    @property
    def resident_bytes(self) -> int:
        return len(self._blocks(0, self.resident)) * self._block

    def loan_status(self) -> dict:
        return dict(weight_layers=len(self.layers), weight_lent_layers=self.resident,
                    weight_lent_bytes=self.resident_bytes)

    def _blocks(self, first: int, last: int) -> np.ndarray:
        return np.concatenate([np.empty(0, dtype=np.int64), *self._leaving[first:last]])

    def lent_units(self) -> dict:
        return {self._loans: self._blocks(0, self.resident)}

    def available_loan_slots(self, keep_bytes: int = 0, *, limit: int | None = None) -> int:
        """The layers that fit beside ``keep_bytes`` for the requests' near-term growth."""
        room = self._loans.blocks.spare - div_ceil(keep_bytes, self._block)
        sizes = np.cumsum([len(blocks) for blocks in self._leaving[self.resident:]])
        return min(int(np.searchsorted(sizes, room, side="right")), len(self.layers) if limit is None else limit)

    def lend(self, count: int, *, fill: bool = True) -> int:
        """Copy the held channels of the next ``count`` layers to the GPU, all or none; returns how
        many. Forwards launched from now on run behind the copies."""
        last = min(self.resident + count, len(self.layers))
        if last <= self.resident or not self._loans.acquire(self._blocks(self.resident, last)):
            return 0
        stream, first = self._loans.blocks.stream, self.resident
        stream.wait_stream(torch.cuda.current_stream(self._device))  # after the blocks' zeroing
        with torch.cuda.stream(stream):
            for name, layer in zip(self._names[first:last], self.layers[first:last]):
                layer.refill([tuple(self.stream.host[f"{name}.{k}.{leaf}.weight"]
                                    for leaf in ("gate_up_proj", "down_proj")) for k in range(len(layer.held))])
        self.resident = last
        return last - first

    def recall_blocks(self, deficit: int) -> int:
        """Give up the fewest layers that hold ``deficit`` blocks, or all."""
        sizes = np.cumsum([len(blocks) for blocks in self._leaving[:self.resident][::-1]])
        self.recall(int(np.searchsorted(sizes, deficit)) + 1)
        return 1

    def recall(self, count: int) -> int:
        """Give up the last ``count`` resident layers: forwards launched from now on split them, and
        the pool hands their blocks on when the work queued so far is done."""
        first, last = max(self.resident - count, 0), self.resident
        self.resident = first
        self._loans.release(self._blocks(first, last))
        return last - first
