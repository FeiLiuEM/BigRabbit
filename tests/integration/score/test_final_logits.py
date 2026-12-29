import json
import os
from urllib.request import Request, urlopen

import pytest


def test_final_logits_match_score():
    model = os.getenv("BIGRABBIT_SCORE_MODEL")
    url = os.getenv("BIGRABBIT_URL")
    if not model or not url:
        pytest.skip("Set BIGRABBIT_SCORE_MODEL and BIGRABBIT_URL for the same model")

    from bigrabbit.core import SamplingParams, get_global_ctx
    from bigrabbit.dmi import observe_final_logits
    from bigrabbit.llm import LLM

    prompt = "The capital of France is"
    rows = []
    seen = []
    inner = []
    winners = []

    def capture_inner(layout, logits, *, verify):
        inner.append(verify)

    def fail(*args, **kwargs):
        raise ValueError("observer failed")

    def positions_for(layout, logits):
        assert logits.is_cuda and len(layout.uids) == 1
        assert layout.dim0_offsets[0] == 0
        begin, end = layout.token_ranges[0]
        assert 0 < end - begin == layout.real_rows <= logits.shape[0]
        first = layout.prompt_lengths[0] - 1
        return range(begin - first, end - first)

    def inspect(event, tensor):
        assert (event.name, event.layer) == ("final_logits", -1)
        assert list(positions_for(event.layout(), tensor)) == [0]
        winners.append(tensor[0].argmax().item())

    def capture(layout, logits, *, verify):
        seen.extend((pos, verify) for pos in positions_for(layout, logits))
        if not rows:
            rows.append(logits[0].float().log_softmax(-1).cpu())

    llm = LLM(
        model_path=model,
        distributed_port=23781,
        max_seq_len_override=16384,
        moe_backend="hybrid",
        moe_cache_auto=True,
        max_running_req=8,
        concurrency_control="off",
    )
    try:
        params = SamplingParams(temperature=0, max_tokens=1)
        with observe_final_logits(capture):
            with observe_final_logits(capture_inner):
                output = llm.generate([prompt], params)
            assert seen == [(0, False)]
            assert inner == [False]
            assert output[0]["token_ids"] == [rows[0].argmax().item()]
            seen.clear()
            output = llm.generate(
                ["Count from 1 to 20: 1, 2, 3,"], SamplingParams(temperature=0, max_tokens=6)
            )
        count = len(output[0]["token_ids"])
        assert 1 < count <= 6
        positions = [pos for pos, _ in seen]
        if any(verify for _, verify in seen):
            assert set(range(count)) <= set(positions)
        else:
            assert positions == list(range(count))
        seen.clear()
        with pytest.raises(ValueError, match="observer failed"):
            with observe_final_logits(fail):
                llm.generate(["The capital of Italy is"], params)
        output = llm.generate(["The capital of Japan is"], params)
        assert len(output[0]["token_ids"]) == 1
        dmi = get_global_ctx().dmi
        completed = None
        with pytest.raises(ValueError, match="observer failed"):
            with dmi.listen("final_logits", -1, fail):
                with dmi.listen("final_logits", -1, inspect):
                    output = llm.generate(["The capital of Spain is"], params)
                completed = output[0]["token_ids"]
        assert len(winners) == 1 and completed == winners
        output = llm.generate(["The capital of Canada is"], params)
        assert len(output[0]["token_ids"]) == 1 and len(winners) == 1
        assert not seen
        assert inner == [False]
    finally:
        llm.shutdown()

    ids = rows[0].topk(4).indices.tolist()
    request = Request(
        f"{url.rstrip('/')}/v1/score",
        data=json.dumps({"prompt": prompt, "token_ids": ids}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=120) as response:
        entries = json.load(response)["results"][0]["logprobs"]
    # Offload and batch shape can change low-precision model outputs slightly.
    assert [entry["logprob"] for entry in entries] == pytest.approx(
        rows[0][ids].tolist(), abs=0.15
    )
