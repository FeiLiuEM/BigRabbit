from collections import Counter
from dataclasses import dataclass

import torch

from bigrabbit.kvcache.prefix_policy import BaselinePolicy
from bigrabbit.kvcache.radix_cache import RadixCache


@dataclass
class _Copy:
    units: int
    refs: int = 1

    def release(self):
        self.refs -= 1


def test_recomputed_branch_keeps_restored_shared_page():
    cache = RadixCache(
        device=torch.device("cpu"), page_size=64, policy=BaselinePolicy(),
        stats=Counter(), window=None, has_state=True,
    )
    ids = torch.arange(128)
    kv = torch.arange(64, 192, dtype=torch.int32)
    _, _, _, node = cache.insert(ids, kv, state=1)
    backup = cache.plan_backup(node)
    cache.finish_backup(
        backup, kv=[[_Copy(units)] for _, units in backup.kv],
        window=[], state=[_Copy(1)],
    )
    cache.drop_gpu()
    restored = kv + 128
    cache.finish_restore(cache.plan_restore(node), kv=[restored], state=2)

    # The shared page has no state of its own, so the branch recomputes both pages.
    branch = ids.clone()
    branch[64:] += 128
    recomputed = kv + 256
    _, freed, _, _ = cache.insert(branch, recomputed, state=3)

    assert torch.equal(freed.kv, recomputed[:64])
    assert torch.equal(cache.published(ids).get_matched_indices(), restored)
    assert torch.equal(
        cache.published(branch).get_matched_indices(),
        torch.cat((restored[:64], recomputed[64:])),
    )
    cache.check_integrity()
