from contextlib import ExitStack

import torch

from bigrabbit.dmi import DMI, Observation


def test_listen_out_of_order_exit():
    dmi = DMI(tp=None)
    event = Observation(batch=None, name="final_logits", layer=-1)
    logits = torch.zeros(1, 2)
    seen = []

    def listen(label):
        return dmi.listen("final_logits", -1, lambda event, tensor: seen.append(label))

    with ExitStack() as first, ExitStack() as second:
        first.enter_context(listen("a"))
        second.enter_context(listen("b"))
        first.close()
        with listen("c"):
            dmi.emit(event, logits)
        assert sorted(seen) == ["b", "c"]
        seen.clear()
        dmi.emit(event, logits)
        assert seen == ["b"]

    dmi.emit(event, logits)
    assert seen == ["b"]
