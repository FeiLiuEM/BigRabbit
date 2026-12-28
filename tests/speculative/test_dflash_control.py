import subprocess
import sys
from types import SimpleNamespace

import pytest

from bigrabbit.speculative.block_cost import BlockController


@pytest.mark.parametrize("persistent", [False, True], ids=["recovered", "still-full"])
def test_draft_reservation_retry(persistent):
    engine = SimpleNamespace(config=SimpleNamespace(speculative_num_steps=15))
    controller = BlockController(engine)
    request = SimpleNamespace(sampling_params=SimpleNamespace(is_greedy=True))
    batch = SimpleNamespace(
        reqs=[request], speculative_anchor_device=None, has_pending_ar=False
    )
    attempts = []

    def reserve(lengths):
        if lengths[0]:
            attempts.append((step, lengths[0]))
            if persistent or len(attempts) == 1:
                return [0]
        return list(lengths)

    plans = []
    for step in range(64):
        window = SimpleNamespace(in_wave=False, block_plan=None)
        plans.append(controller.plan(batch, [15], window=window, reserve=reserve)[0])

    assert attempts, "No draft reservation attempted"
    failed_step, failed_length = attempts[0]
    assert plans[failed_step] == 0
    assert any(size == failed_length for _, size in attempts[1:])
    if persistent:
        assert not any(plans)
        assert len(attempts) < len(plans) - failed_step
    else:
        assert failed_length in plans[failed_step + 1:]


def test_fixed_mode_help():
    help_text = subprocess.check_output(
        [sys.executable, "-m", "bigrabbit.cli", "serve", "--help"], text=True
    )
    fixed = " ".join(help_text.split()).rsplit("--dflash-control", 1)[1]
    assert "--speculative-method dflash" in fixed
    assert "--speculative-draft-model-path" in fixed
