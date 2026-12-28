# Muse Glimmer 1.5

The suite starts one server after the other on one 24 GiB card, each for one test file.
Set `BR_MUSE_MODEL` for the managed servers and `BR_MUSE_DRAFT` for tests with an explicit DFlash2 draft.

```bash
BR_MUSE_MODEL=/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
BR_MUSE_DRAFT=/path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  python -m pytest tests/integration/muse_glimmer
```

The matching vision projector must lie next to the GGUF file. `BR_MUSE_ARGS` adds
options of `br serve`, for example `--gpu 1`. The servers run in the Python environment
of the tests, which needs FlashInfer for the draft.

| File | Server | What it checks |
| --- | --- | --- |
| `test_muse_budget.py` | Text only, 32K context | Short answers on all three APIs, streaming, explicit reasoning budgets and opt-out |
| `test_muse_server.py` | Defaults, 32K context | Status, official prompts, greedy references, reasoning and tools on three APIs, streaming, images, prefix reuse |
| `test_muse_small_pool.py` | Text only, BF16 KV cache, 1 GiB pool | Status, the same references, refused images, pause and restore |
| `test_muse_dense_split.py` | Text only, 32K context, `--dense-split 3+3` | Status, answers at 1 and 8 requests, a long prompt, refused options |
| `test_muse_dense_split_fp16.py` | 32K context, `--dense-split 3+3 --dtype float16` | Status, answers at 1 and 8 requests, images. Needs FlashInfer to notice a wrong type in the text layers |
| `test_muse_elastic.py` | Text only, 131,072 context, `--memory-ratio 0.64` on an empty 24 GiB card | Weights leave the GPU for a prompt of about 49,000 tokens and return, answers before, during and after |
| `test_muse_dflash.py` | DFlash2 draft, 32K context | Status, draft counters at 1, 4 and 12 requests, the answers of `test_muse_dense_split.py` at 1 and 8 requests, output limits, stop strings, long prompts, the same references, a tool call, images |
| `test_muse_dflash_small_pool.py` | Fixed draft length, text only, 1.25 GiB pool | Status, draft counters and answers at the same numbers of requests, output limits, stop strings, pause and restore |
| `test_muse_draft_limit.py` | DFlash2 draft for at most 4 requests, text only | Drafts with 4 requests, none with 5, exact streams across the change, graph sizes |
| `test_muse_dflash_errors.py` | None | Draft options that are refused at start |

The image cases come from [static_images](../static_images/README.md).
[references.json](references.json) was recorded once. The prompts come from the official chat
template with the date 2026-12-23 and the answers from llama.cpp with the official Q4_K file.

### Decode across the sliding window

Use a dedicated server for the live check. Two captured batch sizes and four request slots exercise both graph replay and eager decode. Repeat with `--kv-dtype bf16` to check both KV formats.

```bash
br serve --model "$BR_MUSE_MODEL" --text-model-only --safety-config off \
  --speculative-method none --max-seq-len-override 16384 --kv-dtype int8 \
  --max-running-requests 4 --cuda-graph-max-bs 2 --concurrency-control off
```

In a second terminal, run the following command once the server is ready.

```bash
BR_MUSE_DECODE_URL=http://127.0.0.1:1919 \
  python -m pytest -q tests/integration/muse_glimmer/test_decode_reuse.py
```
