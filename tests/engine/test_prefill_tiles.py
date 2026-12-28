"""prefill_tiles cuts a wave of prompts into pieces; a cut off the grid loses that prompt's saved state."""

import random
from types import SimpleNamespace

import pytest

from bigrabbit.engine.forward import prefill_tiles

WAVE = [(0, 5000), (0, 10000)]  # (cached_len, device_len) of each prompt


def _tiles(wave, limit, grid):
    return list(prefill_tiles([SimpleNamespace(cached_len=c, device_len=d) for c, d in wave], limit, grid))


def _check(wave, limit, grid, pieces):
    assert all(0 < sum(end - start for _, start, end in piece) <= limit for piece in pieces)
    flat = [part for piece in pieces for part in piece]
    assert [index for index, _, _ in flat] == sorted(index for index, _, _ in flat)
    for index, (cached, length) in enumerate(wave):
        parts = [(start, end) for i, start, end in flat if i == index]
        cuts = [end for _, end in parts[:-1]]
        assert all(start < end for start, end in parts)
        assert [start for start, _ in parts] == [cached, *cuts] and parts[-1][1] == length
        assert all(cut % grid == 0 for cut in cuts), "cut off the grid"
        if index == 0 and cached % grid == 0 and limit % grid == 0:
            assert cuts == list(range(cached + limit, length, limit))


def test_second_prompt_is_cut_on_the_grid():
    # 3192 rows are left beside the first prompt; the last multiple of 64 in them is 3136.
    assert _tiles(WAVE, 8192, 64) == [[(0, 0, 5000), (1, 0, 3136)], [(1, 3136, 10000)]]


def test_grid_one_fills_every_piece():
    plain = [[(0, 0, 5000), (1, 0, 3192)], [(1, 3192, 10000)]]
    assert _tiles(WAVE, 8192, 1) == plain
    with pytest.raises(AssertionError, match="cut off the grid"):
        _check(WAVE, 8192, 64, plain)


@pytest.mark.parametrize("cached, cuts", [(128, [8320, 16512]), (100, [8256, 16448])])
def test_prompt_starting_from_a_cached_position(cached, cuts):
    bounds = [cached, *cuts, 17000]
    assert _tiles([(cached, 17000)], 8192, 64) == [[(0, a, b)] for a, b in zip(bounds, bounds[1:])]


def test_random_waves_follow_the_rules():
    rng = random.Random(0)
    for _ in range(400):
        grid = rng.choice((1, 4, 64))
        limit = grid * rng.randint(1, 8) + rng.choice((0, rng.randrange(grid)))
        starts = [grid * rng.randint(0, 6) + rng.choice((0, rng.randrange(grid))) for _ in range(rng.randint(1, 5))]
        wave = [(start, start + rng.randint(1, 20 * grid)) for start in starts]
        _check(wave, limit, grid, _tiles(wave, limit, grid))
