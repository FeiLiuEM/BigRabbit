from collections import Counter

import torch

from bigrabbit.kvcache.prefix_policy import BaselinePolicy
from bigrabbit.kvcache.radix_cache import RadixCache


class HostCopy:
    def __init__(self, units):
        self.units = units
        self.refs = 1

    def release(self):
        self.refs -= 1


def state_history(end):
    cache = RadixCache(
        torch.device("cpu"),
        page_size=64,
        policy=BaselinePolicy(),
        stats=Counter(),
        window=None,
        has_state=True,
    )
    ids = torch.arange(end)
    kv = torch.arange(64, 64 + len(ids), dtype=torch.int32)
    states = []

    def match(length):
        return cache.match(ids[:length], reuse=True).cached_len

    def publish(end, purpose, update_after, prompt_len):
        _, _, taken, node = cache.insert(
            ids[:end],
            kv[:end],
            state=len(states) + 1,
            purpose=purpose,
            update_after=update_after,
            prompt_len=prompt_len,
        )
        if not taken:
            return False
        plan = cache.plan_backup(node)
        states.append(HostCopy(1))
        cache.finish_backup(
            plan,
            kv=[[HostCopy(units)] for _, units in plan.kv],
            window=[],
            state=[states[-1]],
        )
        return True

    def evict_and_restore(prefix):
        cache.offload_idle(keep_kv=True)
        cache.evict_host(
            enough=lambda: any(copy.refs == 0 for copy in states),
            reach=2,
            tiered=True,
            restore_targets=set(),
        )
        branch = torch.cat((ids[:prefix], torch.tensor([9000])))
        return [copy.refs for copy in states], cache.match(branch, reuse=True).restore_len

    return publish, match, evict_and_restore


def replay_and_evict(*, checkpoint, resume_len, prompt_len, end):
    publish, match, evict_and_restore = state_history(end)
    assert publish(4096, "input", 0, 4097)
    assert publish(checkpoint, "output", 4096, 4097)
    assert match(resume_len) == checkpoint
    assert publish(end, "output", checkpoint, prompt_len)
    return evict_and_restore(prompt_len)


def test_evict_one_host_state_keeps_previous_turn_reusable():
    # Eight new input tokens do not complete another page.
    refs, restored = replay_and_evict(checkpoint=8192, resume_len=8200, prompt_len=8200, end=8256)
    assert refs == [0, 1, 1]
    assert restored == 8192


def test_resuming_a_long_answer_keeps_the_original_prompt_state():
    refs, restored = replay_and_evict(checkpoint=6144, resume_len=6145, prompt_len=4097, end=8192)
    assert refs == [1, 0, 1]
    assert restored == 4096


def test_republishing_an_existing_output_keeps_the_new_input_state():
    publish, match, evict_and_restore = state_history(192)
    assert publish(64, "input", 0, 65)
    assert publish(192, "output", 64, 65)
    assert match(191) == 64
    assert publish(128, "input", 64, 192)
    publish(192, "output", 128, 192)

    refs, restored = evict_and_restore(128)
    assert refs[2] == 1
    assert restored == 128
