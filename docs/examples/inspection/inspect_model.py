import os
from contextlib import ExitStack

from bigrabbit.core import SamplingParams, get_global_ctx
from bigrabbit.llm import LLM


def inspect(event, tensor):
    layout = event.layout()
    for uid, offset, (lo, hi) in zip(
        layout.uids, layout.dim0_offsets, layout.token_ranges
    ):
        rows = tensor[offset:offset + hi - lo]
        print(event.name, event.layer, uid, (lo, hi), tuple(rows.shape))


if __name__ == "__main__":
    llm = LLM(model_path=os.environ["BR_MODEL"], safety_config="observe.json",
              max_seq_len_override=16384, max_running_req=8, moe_cache_auto=True,
              cuda_graph_max_bs=0, speculative_method="none")
    try:
        dmi = get_global_ctx().dmi
        with ExitStack() as hooks:
            for name, layer in [("resid_pre", 15), ("qsa_pages", 15), ("final_logits", -1)]:
                hooks.enter_context(dmi.listen(name, layer, inspect))
            llm.generate(["The capital of France is"], SamplingParams(max_tokens=4))
    finally:
        llm.shutdown()
