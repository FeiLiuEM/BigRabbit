# DMI extension contract

Use this guide to build a custom inspection in BigRabbit. It is the starting
point for coding agents. For a guided example, see [Inspect model internals](dmi.md)
or the [Chinese walkthrough](zh-CN/dmi.md).

**Start with the observation.** A request such as “measure uncertainty” needs
a position and an output. Entropy at the end of the prompt fits a readout.
A trace of entropy during generation needs a listener. A warning based on
a hidden state can use a probe threshold. Add a policy to act on it.

## Choose the extension point

| Desired result | Entry point | Copy or follow |
| --- | --- | --- |
| A scalar per selected token or one aggregate per request | `Probe.on_slice` and optionally `finalize` | [Probe](examples/inspection/layer_probe.py) · [Plan](examples/inspection/observe.json) |
| Attention over input passages for generated tokens | `attention_layers` in the plan, then the report's `attention` | [Attention report](dmi.md#read-attention) |
| A GPU tensor or custom statistic during a local forward | `dmi.listen(name, layer, callback)` | [In-process listener](examples/inspection/inspect_model.py) |
| Next-token scores during generation, including verification | `observe_final_logits(callback)` | [Generation example](logit-readouts.md#observe-generation) |
| A new HTTP calculation on the last prompt row | `LogitsReadout.compute` | [Installable Top-K plugin](examples/topk/) |
| A decision based on probe scores and attention | `PolicyConfig` and a SafeServe policy | [Policy contract](safety.md#add-a-policy) |

Reuse an existing endpoint when it already returns the data. For example,
[Jev-style scoring](logit-readouts.md#use-an-anyjev-backend) needs just
`POST /v1/score` and a [client adapter](examples/anyjev_backend.py). Check
the running build's `/openapi.json` first. The v0.0.3 release lacks this route.
Generating a token cannot recover the scores of the other candidates.

## Specify the inspection

Give the coding agent this brief, filling in the choices that affect the result.

```text
Read AGENTS.md and docs/dmi-extensions.md. Implement the inspection in my application.
Question and metric:
Model, runtime and enabled Safety plan:
Signal, layer and token positions:
When to report (per position, per request, or live during the forward):
Output fields, units and destination:
Example input and the result I can check:
Use the documented extension point. If a required signal is missing, identify
it and explain the gap before changing BigRabbit. Verify on a real request.
```

For example, to measure the RMS of each prompt token entering layer 15,
use `resid_pre`, scope `prompt` and a streaming probe. In the example probe, return
`s.tensor.square().mean().sqrt().item()` from `on_slice`. Expect a finite,
nonnegative score per selected position. Leave the generated text unchanged.

## Signals and positions

Each model worker owns one DMI session. A listener borrows a GPU tensor.
An HTTP readout reduces the last row on the GPU. The monitoring path sends
selected rows or probe scores through the worker's native ring to MISO.
Reuse these paths. No separate DMI service is required.

| Signal | Position and shape | How to enable it |
| --- | --- | --- |
| `resid_pre` | Input to a zero-based layer. One hidden vector per observed input position. | Select layers in the probe's NPZ before loading the model. |
| `qsa_pages` | Pairs of group start and mass for four-key groups. A report aggregates these into 16-token pages. | Choose supported `attention_layers` at startup. A monitoring plan requires at least one probe. |
| `final_logits` | Layer `-1`. Raw vocabulary scores before forcing, penalties and sampling. Input position `i` predicts position `i + 1`. | Available independently of Safety. Use a listener, a registered readout or the built-in score endpoint. |

On multi-stream models, `resid_pre` is the mixed input to attention. It
does not expose the individual streams. For grouped attention, the query
at position `i` corresponds to the output at `i + 1`. A four-key group
starting at `s` contributes to page `s // 16` in the report. The report
averages over the selected layers and query heads.

A forward can contain multiple requests, padding, partial prompts and
speculative rows. Cache hits can skip positions. Only the request's retained
tokens belong in a final transcript. Use the [report](safety.md#reports)
for committed probe results and attention. Use the returned generation for
actual output tokens.

## Record hidden states and attention

Copy the [inspection directory](examples/inspection/) to a fresh application
directory. The commands below run from the BigRabbit checkout on Linux.
Set `BR_MODEL` to the absolute path of the first Qwen4 GGUF shard. This
example uses a **dedicated demo process** with a probe-only plan. In an
existing service, add the probe to its plan and keep the current policies,
mode, paths and required attention layers.

```bash
export BR_MODEL="/path/to/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
BR_PY="$(dirname "$(readlink -f "$(command -v br)")")/python"
work=$(mktemp -d)
cp -R docs/examples/inspection "$work/"
cd "$work/inspection"
"$BR_PY" -c 'import numpy as np; np.savez("channel.npz", layers=[15], channel=0)'
"$BR_PY" inspect_model.py
```

The Qwen4 example prints the shapes of hidden rows, attention groups and
logits. It writes scores and page weights to `observations.jsonl`. To use
the plan in a dedicated HTTP service instead, follow
[Run and inspect](dmi.md#3-run-and-inspect). Keep the NPZ and plan together.
Paths are relative to the plan. Make the probe module importable in the worker.

- `Probe(weights, hidden_size)` loads parameters once. Use the supplied
  `state` dictionary for per-request values. Never keep the current request
  on the shared probe instance.
- `on_slice(s, state)` receives a borrowed CPU FP32 row shaped
  `[1, hidden_size]`. Identify it by `s.req_id`, `s.layer_no` and `s.start`.
  Choose `prompt`, `last_prompt`, `tool`, `generated` or `all` for the scope.
- With `streaming = True`, return one finite scalar per selected position.
  When combining layers, return `None` until the last selected layer.
  With `streaming = False`, accumulate in `state` and return the request
  scalar from `finalize(req_id, state)`. An empty selection has a null score.
  Cancellation can skip finalization.
- The report stores scores and attention. To retain raw rows, use a listener.
  Wait for a complete JSONL line from the asynchronous writer. The report ID
  and the HTTP completion ID are different. Do not correlate concurrent calls
  by arrival order. Offline `LLM.generate` numbers requests from zero on
  each call. Keep calls separate. A score-only call has no generated attention entries.

## Observe live GPU rows

Use a single-GPU, in-process `LLM` and its `get_global_ctx().dmi`. An HTTP client
cannot attach a callback to another process. The [listener example](examples/inspection/inspect_model.py)
enables its layers before startup, then scopes subscriptions to a `with` block.

- `callback(event, tensor)` reads `event.name`, `event.layer` and
  `event.layout()`. Zip `uids`, `dim0_offsets` and `token_ranges`. For each
  `uid, offset, (lo, hi)`, slice `tensor[offset:offset + hi - lo]`. The interval
  `[lo, hi)` is absolute within that request. The offset is local to the tensor.
- In a tensor-parallel server, Safety binds its collectors on the primary
  rank. Only that rank publishes `qsa_pages` and `final_logits`. Attention
  has already been reduced. Do not run a multi-rank collective from a
  primary-only callback.
- Use the current CUDA stream. Leave borrowed tensors unchanged. Clone the
  small subset you must retain. Avoid blocking I/O and host conversions on
  every row. Exit the listener context before shutting down the model.
- The callback's return value is ignored. A failing temporary listener
  stops receiving events and surfaces its exception on context exit.
  Subscribing later cannot enable an inactive layer. The engine manages
  process-lifetime subscriptions and closes the session.
- CUDA graph replay skips Python callbacks inside model layers. The raw
  layer example uses eager execution. Keep normal graph settings for probes,
  HTTP readouts and the logits observer. The latter calls
  `callback(layout, logits, *, verify)`. Rows with `verify=True` are tentative.

## Add a readout

Copy [both plugin files](examples/topk/) into your application. Use the
[installation and request example](logit-readouts.md#write-a-plugin).
When renaming the plugin, change the distribution, module, class and
entry point together. Pick a unique name under `bigrabbit.readouts`.
The name `score` is reserved. Install trusted packages only in the Python
environment serving the model and restart it after each install or update.

| Plugin member | Contract |
| --- | --- |
| Typed fields | Pydantic validates the request. Shared plugin parameters including defaults reach `compute` as keyword arguments. The base class handles `model`, `prompt` and [`cache_group`](logit-readouts.md#reuse-a-cached-prefix). |
| `arguments(self, count, vocab_size)` | Override for per-prompt inputs or vocabulary checks. Return exactly one JSON-compatible dictionary per prompt, in order. Raise `ValueError` for invalid arguments. |
| `compute(logits, **kwargs)` | One borrowed GPU row shaped `[vocab_size]` on the current stream. Return a one-dimensional real tensor. Keep reductions on the GPU and return only what the caller needs. |
| `result(values, /, **kwargs)` | Receives a Python list and the same arguments. Return JSON fields for one row. The default returns `{"values": [...]}`. BigRabbit assigns `index` and ignores a plugin-provided value for it. |
| `result_schema` | Optional Pydantic model for one complete row including `index`. It documents the result in OpenAPI. The plugin still formats the actual response. |

Inspect the running server's `/openapi.json` for the registered route,
normally `/v1/readouts/<name>`. A readout plugin cannot read an arbitrary
layer or a live decode stream. Do not add a model branch, patch HTTP
handlers or create a second transport to implement a readout. For text
labels, [resolve the IDs at the prompt boundary](logit-readouts.md#find-the-right-token-ids)
in the client. The inputs to `compute` are logits and arguments. The client owns the tokenizer.

## Act on a signal

For a JSONL flag, set the probe threshold. Use a
[policy](safety.md#add-a-policy) when an observation should affect an action. Register a trusted `PolicyConfig` as `module:Class` under `policies`.
Configure supported `attention_layers` and the required output parsers.
Bind named per-token probes with compatible scopes. A policy needing
structured roles such as user and system requires a chat request. A rendered
string sent to a readout has no role boundaries. Build a fresh policy for
each request. Use the policy's allow, review and halt decisions. The
[client harness](safety.md#other-harnesses) handles human approval.
Keep probe collection separate from tool execution. Do not disable a
policy to get around a missing structured role.

## When no signal fits

A subscription cannot produce a tensor the model does not publish.
For example, none of these three points publishes expert routing IDs.
Document the producing operation, layer, tensor shape, device, row mapping,
lifetime, graph replay behavior and handling of rejected drafts. Propose a
separate engine change at the producer, with a way to check those semantics.
Do not silently substitute a different metric or rely on private scheduler state.

## Verify the integration

For next-token scoring, [compare repeated and concurrent scores](logit-readouts.md#verify-repeatability) before connecting the downstream application.

Run the checks for the chosen path. Record the checkpoint, settings, input,
observed output and any untested cases.

- **Probe or attention.** Check the first and last positions and two
  interleaved requests. Exercise an empty selection where possible, such as
  `tool` scope without a tool result. Cancel a request and check that its
  state does not leak into the next one. Check report status before using scores.
- **Live listener.** Verify offsets on a mixed-length batch. Distinguish
  verification from committed tokens. After leaving the listener block,
  ordinary generation should continue without invoking it.
- **HTTP.** Start with `GET /health` and `GET /v1/models`. Check the route in
  `GET /openapi.json`. Verify single and batched results, invalid input and
  a valid request afterwards. For Top-K, submit the returned IDs to
  `/v1/score` with the same prompt, `cache_group` and cached prefix state.
  Compare the scores in order.
  See [error handling](logit-readouts.md#handle-errors).
- **Policy.** Exercise a known allowed action and a flagged action with a
  non-executing client. Verify the decision and evidence before connecting
  a real tool. A user rejection must not run the original call.
