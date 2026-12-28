"""How many of each dense layer's feed-forward groups leave the GPU, and who computes them."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from math import ceil
from typing import Callable


@dataclass(frozen=True)
class DenseSplit:
    copy: int  # groups per layer copied over PCIe
    cpu: int  # groups per layer computed by the CPU
    copy_rows: int  # from this many rows on, copy the CPU's groups too


def plan_split(short_bytes: int, freed: Callable[[int], int], groups: int, speeds: dict) -> DenseSplit:
    """The fewest of ``groups`` groups per layer off the GPU that free ``short_bytes``, split so
    that a step is shortest; ``freed(n)`` is what ``n`` groups of every layer free.

    Timing model: the CPU and the copies work at the same time and the step waits for the slower
    one, each at its speed beside the other (``speeds``, from ``benchbw.dense_speeds``). The time
    of the GPU's own work is left out: it is the same for every split. The split is balanced for
    one row, where the CPU is fastest; its time then grows with the rows, linear between the
    measured counts and in proportion after them, until copying every group alone is as fast.
    """
    moved = next((n for n in range(1, groups + 1) if freed(n) >= short_bytes), None)
    if moved is None:
        raise ValueError(f"{short_bytes / 2**30:.2f} GiB short, but {groups} feed-forward groups of "
                         f"every layer free only {freed(groups) / 2**30:.2f} GiB")
    cpu = min(range(moved + 1),
              key=lambda n: max(n / speeds["cpu_gbs"][0], (moved - n) / speeds["copy_gbs"][0]))
    return DenseSplit(moved - cpu, cpu, copy_rows(moved - cpu, cpu, speeds))


def copy_rows(copy: int, cpu: int, speeds: dict) -> int:
    """The first row count at which copying all ``copy + cpu`` groups is as fast as leaving the
    CPU its ``cpu`` groups; 1 when it has none."""
    if not cpu:
        return 1
    copy_all = (copy + cpu) / speeds["pcie_gbs"]
    points = [(0, 0.0), *((r, cpu / gbs) for r, gbs in zip(speeds["rows"], speeds["cpu_gbs"]))]
    for (r0, t0), (r1, t1) in pairwise(points):
        if t1 >= copy_all:
            return ceil(r0 + (r1 - r0) * (copy_all - t0) / (t1 - t0))
    return ceil(r1 * copy_all / t1)
