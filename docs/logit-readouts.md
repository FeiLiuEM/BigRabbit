# Next-token scores and custom endpoints

**English** | [简体中文](zh-CN/logit-readouts.md) · [DMI guide](dmi.md) · [Coding agent guide](dmi-extensions.md)

[Scoring](#score-the-next-token) · [Verify repeatability](#verify-repeatability) · [AnyJev](#use-an-anyjev-backend) · [HTTP plugins](#write-a-plugin) · [Errors](#handle-errors) · [Live logits](#observe-generation)

## Score the next token

**Already serving a model?** Check for `/v1/score` in the server’s API reference at `/docs` and skip to the curl command. Otherwise, use an [installation](install.md#install-from-source) that includes `/v1/score`. For the Qwen4 example, run this in the directory containing both GGUF shards. Keep the terminal open.

```bash
export BR_MODEL="$PWD/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
br serve --model "$BR_MODEL" --max-seq-len-override 16384 --moe-backend hybrid
```

Once the server is ready, ask it to route a support ticket. On this checkpoint, IDs 32 and 33 stand for `A` and `B`.

```bash
curl -sS http://127.0.0.1:1919/v1/score \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A = billing. B = delivery.\nTicket: I was charged twice.\nAnswer with A or B.\n","token_ids":[32,33]}'
```

This example used Qwen4 with a 131,072-token context limit. Scores are rounded to six decimals. Compare repeated requests on your own server.

```json
{
  "model": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
  "results": [{
    "index": 0,
    "logprobs": [
      {"token_id": 32, "logprob": -1.334523},
      {"token_id": 33, "logprob": -3.022023}
    ]
  }],
  "usage": {"prompt_tokens": 24, "total_tokens": 24}
}
```

A scores higher than B, so the ticket goes to billing. Each `logprob` is a natural log probability over the **entire vocabulary**, computed in FP32 before sampling. Use `exp(logprob)` for the token probability. The two probabilities can sum to less than one. Usage counts input tokens only.

> **Working with a coding agent?** Give it the [integration guide](dmi-extensions.md). Check `/openapi.json` on the running server first. Known candidate IDs need only the built-in endpoint. Expect the scores to vary by model and configuration.

### Find the right token IDs

In the second shell, set `BR_MODEL` to the same absolute path and activate the server’s Python environment. Use the checkpoint’s own tokenizer. A leading space can change the ID.

```python
import os
from bigrabbit.utils import load_tokenizer

tokenizer = load_tokenizer(os.environ["BR_MODEL"])
prompt = "A = billing. B = delivery.\nTicket: I was charged twice.\nAnswer with A or B.\n"
labels = ["A", "B"]
prefix = tokenizer.encode(prompt, add_special_tokens=False)
ids = []
for label in labels:
    joined = tokenizer.encode(prompt + label, add_special_tokens=False)
    if len(joined) != len(prefix) + 1 or joined[:-1] != prefix:
        raise ValueError(f"Check the prompt boundary and label {label!r}")
    ids.append(joined[-1])
print(dict(zip(labels, ids)))
```

Each ID is an alternative for the **same next position**. To compare multi-token categories such as “billing dispute” and “delivery delay”, assign them single-token labels in the prompt. The endpoint accepts `prompt` and does not apply a chat template. Both scoring and plugins receive raw text. A custom Safety policy that requires [structured chat roles](safety.md#add-a-policy) will reject these requests with `monitoring_failed`, even if the text includes chat markers.

For chat, render the conversation once and check where the answer starts. This Qwen4 example disables thinking in the template so the label follows the answer prefix. On other models use their own template options. Send `text` unchanged as `prompt` and repeat the boundary check on that text.

```python
messages = [{"role": "user", "content": "Choose A for billing or B for delivery. I was charged twice."}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
```

### Send a batch

```json
{
  "prompt": ["First question", "Second question"],
  "token_ids": [[32, 33], [33, 32, 33]]
}
```

Send 1–64 nonempty prompts and 1–256 IDs per prompt. The server preserves prompt order, ID order and duplicates.

### Reuse a cached prefix

By default, `/v1/score` and registered plugins reuse prefixes cached by ordinary generation in the same `cache_group`. This optional string defaults to `""`. If you sent `"cache_group":"support"` to `/v1/chat/completions` or `/v1/completions`, include the same field in the scoring or plugin request.

The server matches leading token IDs. To reuse a chat prefix, send text rendered with the same chat template. The server prefills each remaining suffix separately, running experts on the GPU. It always computes at least the last prompt token to obtain the logits. Scoring and plugins never save new prefixes. Ordinary generation keeps its usual batching and caching behavior.

## Verify repeatability

Run the [check](examples/verify_score.py) against the idle Qwen4 hybrid server above. The script uses the Python standard library. It seeds a prefix with an ordinary generation request, then checks how much of it each score reuses. It also sends the same prompt in a separate cache group to check isolation.

```bash
python3 docs/examples/verify_score.py http://127.0.0.1:1919 --tokens 8192
```

For a load prompt of about 100K tokens, start the server with `--max-seq-len-override 131072 --moe-backend hybrid` and omit `--tokens 8192` from the check. Keep prefix caching and cache reporting enabled. Use the reported input count for the actual length.

Compare unrounded `logprob` values in candidate order, including repeated IDs. Expect **bitwise identical** scores for the same input, server configuration and cached prefix state, including where reuse ends. Keep the checkpoint, tokenizer, hardware and [effective chunk size](monitoring.md#scoring-and-plugins) fixed. Scores can differ between hits and misses, when a different prefix matches or after an evicted prefix is recomputed. Use a separate baseline for each case.

The check also verifies a prefix hit and requires at least one score to return before the long generation finishes.

In the [RTX 4090 run](data/score-repeatability.txt), each 397-token scoring request reused 320 tokens and computed 77. All four scores matched the serial result while another request processed 100,000 uncached tokens. They returned in 20.5–21.2 seconds, before generation finished. Allow for prefill queueing when setting timeouts.

## Use an AnyJev backend

[Copy the client](examples/anyjev_backend.py) into your application. It implements [AnyJev’s backend interface](https://github.com/nokia-applied-research/AnyJev/blob/main/anyjev/backends/base.py) and splits input into batches of up to 64 prompts. A remote client that already has the matching tokenizer needs only `httpx` and `numpy` to use the adapter.

To run the complete ticket example, set `BR_MODEL` as above. Run these commands from the repository root in a client environment with BigRabbit installed.

```bash
uv pip install "anyjev==0.3.0"
export BIGRABBIT_URL=http://127.0.0.1:1919
python docs/examples/anyjev_backend.py
```

Our example routed a duplicate charge to `billing`. AnyJev's `Decider` computes the category distribution from the scores. For the raw scores, call `BigRabbitBackend.next_token_logprobs(prompts, token_ids)` to get one NumPy FP32 vector per prompt. The adapter leaves AnyJev’s optional shared-prefix shortcut disabled. The server can still reuse cached prefixes.

## Write a plugin

When you do not know the candidate IDs in advance, you can ask for the most likely tokens. The [Top-K example](examples/topk/) shows how to validate a parameter, compute on the GPU and return named fields. This endpoint is available only after installing the plugin.

From the repository root on Linux, copy [the whole directory](examples/topk/), including the [Python module](examples/topk/br_topk.py) and [registration file](examples/topk/pyproject.toml). Customize the copy and install that copy in **the Python environment that runs the server**. Only install trusted plugins.

```bash
work=$(mktemp -d)
cp -R docs/examples/topk "$work/"
BR_PY="$(dirname "$(readlink -f "$(command -v br)")")/python"
uv pip install --python "$BR_PY" "$work/topk"
```

Restart `br serve` with the original arguments. Confirm the route appears in `/openapi.json` before sending a request.

```bash
curl -sS http://127.0.0.1:1919/v1/readouts/topk \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","k":2}'
```

Here is the recorded response with rounded scores.

```json
{
  "model": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
  "results": [{
    "index": 0,
    "topk": [
      {"token_id": 11751, "logprob": -0.974228},
      {"token_id": 3750, "logprob": -2.474228}
    ]
  }],
  "usage": {"prompt_tokens": 5, "total_tokens": 5}
}
```

`k` defaults to 3 and accepts integers from 1 to 8. Results appear in descending probability order. Decode a token with the matching tokenizer's `tokenizer.decode([token_id])`. To change the metric, use the [plugin contract](dmi-extensions.md#add-a-readout) to adapt `compute` and `result`, keeping the same registration mechanism.

## Handle errors

| HTTP | What to check |
| --- | --- |
| 400 | Check for empty prompts, mismatched batches, candidate counts and invalid vocabulary IDs. A `ValueError` in `arguments`, `compute` or `result` can also return 400. For `monitoring_failed`, check whether the Safety policy requires structured chat roles. |
| 404 | Check the server version and `/openapi.json`. For a plugin, confirm its installation environment and restart the server. |
| 422 | Inspect `detail` for missing fields, incorrect types or Pydantic validation failures. |
| 500 | `readout_failed` indicates a plugin error in `arguments`, `compute` or `result`. Check the plugin and any configured Safety report. |
| 503 | Check `/health` and the response body for startup, an unavailable backend or insufficient inference memory. |

Sending `{"prompt":"Choose A or B. Answer:","token_ids":[]}` to `/v1/score` returns HTTP 400.

```json
{
  "error": {
    "message": "provide one list of token IDs per prompt",
    "type": "invalid_request_error",
    "code": null,
    "param": "token_ids"
  }
}
```

## Observe generation

Use this in a **separate Python process** with a free GPU. It loads the model itself. If the server occupies your only GPU, stop it first. Run from the Qwen4 environment above with `BR_MODEL` still set.

```python
import os
from bigrabbit.core import SamplingParams
from bigrabbit.dmi import observe_final_logits
from bigrabbit.llm import LLM


def inspect_rows(layout, logits, *, verify):
    for uid, offset, (start, end) in zip(
        layout.uids, layout.dim0_offsets, layout.token_ranges
    ):
        rows = logits[offset:offset + end - start]
        print(uid, range(start + 1, end + 1), rows.argmax(-1).tolist(), verify)


llm = LLM(model_path=os.environ["BR_MODEL"], max_seq_len_override=16384,
          max_running_req=8, moe_cache_auto=True)
try:
    with observe_final_logits(inspect_rows):
        print(llm.generate(["The capital of France is"], SamplingParams(max_tokens=6)))
finally:
    llm.shutdown()
```

The callback prints the request ID, predicted positions, highest-scoring token IDs and a verification flag. `offset` is the first row for that request in the packed tensor, and `[start, end)` gives its zero-based input positions. If a prompt has 12 tokens, its last input position is 11 and that row predicts position 12. Graph padding is excluded. Rows with `verify=True` are tentative and can repeat or be rejected. Sampling can pick a different token from the highest-scoring one. Use the returned generation for the final text.

The tensor is borrowed on the current CUDA stream. Clone any values you keep. Calling `.tolist()` here synchronizes the GPU and is useful for debugging. If a callback raises, it stops receiving rows and the error surfaces when the context exits.
