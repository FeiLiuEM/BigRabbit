# Supported models

**English** | [简体中文](zh-CN/models.md)

| Model | Formats | Status |
|---|---|---|
| Qwen4-35B-A3B | BF16 · FP8 · NVFP4 · Unsloth GGUF | Supported |
| Qwen3.8-Flash-Next | bigrabbit-2bit · NVFP4 · [GGUF](gguf-memory.md#checkpoints) | Supported |
| GLM-5.3-Flash | NVFP4 · [GGUF](gguf-memory.md#checkpoints) | Supported |
| GLM-5.3-Flash | bigrabbit-2bit | Experimental |
| Muse Glimmer 1.5 30B | [BF16 · official Q4_K GGUF](#muse-glimmer-15-30b) | Supported |
| DeepSeek-V4-Flash-Vision-Exp and DeepSeek-V4.1-Flash-1017 | Native Hugging Face checkpoints | Experimental |
| [Wan2.1 T2V](#wan21-video) (1.3B and 14B, `br video`) | Native Diffusers snapshot | Experimental |
| [MiniMax-H3](#minimax-h3-video) (text to video with sound, `br video`) | Native Diffusers snapshot | Experimental |

See [hardware and checkpoint memory requirements](gguf-memory.md) for GPU families,
RAM estimates and VRAM accounting. `/v1/models` reports the effective context limit
for the loaded configuration.

GLM-5.3 always reasons: its chat template has no thinking-off switch, so
`enable_thinking: false` has no effect. To shorten its reasoning, set
`chat_template_kwargs.reasoning_effort` to `low` or `high` (default `max`), or use the
thinking budget (`thinking_budget`, see [quickstart](quickstart.md#send-a-request)).

Checkpoints with a [bundled Safety plan](safety.md#start) start with active review.
For other checkpoints, pass `--safety-config ./plan.json` or set `BIGRABBIT_SAFETY_CONFIG` to the path of a matching plan.
Use `--safety-config off` only if you want to disable Safety monitoring and review.

## Static images

`br serve` loads a compatible visual encoder when available. If GPU memory runs short, the server may still accept only text.
After startup, check `input_modalities` in `GET /v1/models`. Send images only if it lists `image`.
Use `--text-model-only` to skip loading the encoder and save GPU memory. `GET /v1/stats` reports resident `vision_weight_bytes` for each rank.

| Language model | Source of image weights |
|---|---|
| Qwen3.5 and Qwen3.6 dense or MoE | Vision tensors in a supported Hugging Face checkpoint |
| Qwen3.8-Flash-Next and Qwen4-35B-A3B | Hugging Face vision tensors or a matching Qwen `mmproj` for a supported GGUF |
| GLM-5.3-Flash | Vision tensors in a supported HF checkpoint or a matching `glm5v` GGUF projector |
| Muse Glimmer 1.5 30B | Vision tensors in the BF16 checkpoint or the `mmproj` file from the official GGUF repository |
| DeepSeek-V4-Flash-Vision-Exp and DeepSeek-V4.1-Flash-1017 | The vision tower, aligner and image-specific routing weights in the model release |

An image-capable HF checkpoint keeps its processor files alongside its weights. For GGUF, download the matching `mmproj-*.gguf` as well as the language shards. BigRabbit looks beside the first shard and in the parent of a publisher’s `UD-*` directory. You can also pass the projector path explicitly.

```bash
br serve --model /models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mmproj /models/mmproj-BF16.gguf
```

A GGUF without a matching companion can still serve text. An explicitly supplied incompatible projector produces a startup error. Image input with BRW requires encoder weights and processor metadata in the directory.

Pass PNG or JPEG images by HTTP(S) URL or base64. Keep the images and the question in the intended order in one content list. This example sends a local `photo.jpg`.

```python
import base64
from pathlib import Path
import requests

api = "http://127.0.0.1:1919/v1"
model = requests.get(f"{api}/models").json()["data"][0]["id"]
photo = base64.b64encode(Path("photo.jpg").read_bytes()).decode()
response = requests.post(f"{api}/chat/completions", json={
    "model": model,
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{photo}"}},
        {"type": "text", "text": "What do you see?"},
    ]}],
})
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Responses accepts `input_image` and `input_text`. Anthropic Messages and its `/v1/messages/count_tokens` endpoint accept `image` blocks with a `url` or `base64` source. Expanded image tokens count toward the model context. DeepSeek-V4 Vision-Exp can process one indivisible image span above the ordinary prefill tile size when its context and GPU execution capacity permit it.

`GET /v1/cache/status` reports the maximum tokens per image in `prefix_cache.runtime.image_token_limit`.
Less GPU memory can lower this limit, down to zero for text-only service. Oversized images get a 400 error with the accepted size.

Qwen4 encodes each picture individually so the same visual rows can be reused when a later turn adds another picture. When comparing greedy output with another engine, record the KV precision and the prefill tile size. Both can affect the answer even with BF16 language weights.

## Qwen4-35B-A3B

`br serve --model` accepts a Hugging Face repository ID, a local checkpoint directory, or the first shard of an Unsloth GGUF. The model supports chat, tool calls, native multi-token prediction (MTP) and [static images](#static-images).
On one GPU with BF16 activations and FlashInfer, adaptive [DFlash2](#dflash2) is the default. The first online start may download a 229 MiB drafter.

| Source | Download size | What to pass to `--model` |
|---|---:|---|
| [Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 106 GiB | `Qwen/Qwen4-35B-A3B` |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 56 GiB | `Qwen/Qwen4-35B-A3B-FP8` |
| [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 44 GiB | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) | 34 GiB | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
| [Unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) | 27 GiB | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` |

Keep both GGUF shards in the same directory. They include the tokenizer, n-gram embedding table and MTP layer for offline serving. For a Hugging Face checkpoint, keep the `tokenizer-compat/` subdirectory when copying it locally. Chat accepts the checkpoint's `reasoning_effort` values `off`, `low`, `high` and `xhigh`.

For the official BF16 weights, `--dense-quant bf16` also keeps the non-expert projections in BF16. The default dense precision for the three Hugging Face checkpoints is FP8.

The checkpoint advertises 1,048,576 tokens. For a smaller cache, set the intended context explicitly, for example `br serve --model Qwen/Qwen4-35B-A3B-FP8 --max-seq-len-override 32768`. The FP8 example uses a [bundled Safety plan](safety.md#start). For Qwen4 NVFP4, specify a matching plan with `--safety-config` or explicitly select `off`.

To read the n-gram table from the checkpoint on demand, use `--host-table-backend disk`.

## Muse Glimmer 1.5 30B

The model supports chat, tool calls and [static images](#static-images) on one or two GPUs. We tested the two official releases below and three GGUF files from other publishers: unsloth `UD-IQ2_XS` and `UD-Q5_K_XL`, and ISTA-DASLab `GSQ-RCO-IQ2_XS`. NVFP4 GGUF files are not supported.

| Source | Download size | What to pass to `--model` |
|---|---:|---|
| [BF16](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 55 GiB | `meta-models/Muse-Glimmer-1.5-30B` |
| [Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | 16 GiB with the image projector | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |

On one 24 GB card, use the GGUF. In our test its weights took 16.0 GiB of GPU memory, of which the image encoder is 1.5 GiB (`weights_bytes` and `vision_weight_bytes` in `GET /v1/stats` after startup). Keep the projector in the same directory for image input.

With BF16 activations and FlashInfer, the single-GPU command below enables [DFlash2](#dflash2) by default.
The first start may download an additional 1.75 GiB. Add `--speculative-method none` to skip the download and decode without drafts.

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --local-dir ./muse-glimmer
br serve --model ./muse-glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --max-seq-len-override 32768 --safety-config off
```

BF16 needs two 48 GB cards. In our test each card used up to 43.2 GiB.

```bash
br serve --model meta-models/Muse-Glimmer-1.5-30B --tp-size 2 --gpu 0,1 \
  --max-seq-len-override 32768 --safety-config off
```

There is no Safety plan for this model yet, so startup stops without `--safety-config off`.
The checkpoint advertises 1,048,576 tokens. Both commands set 32K. Raise the value if your GPU memory allows it.

#### Long context on 24 GB

Without `--max-seq-len-override`, the Q4_K GGUF keeps the full 1,048,576 tokens on one 24 GB card. The weights and
one request of that length do not fit together, so part of every feed-forward layer also has a copy in pinned host
memory. When requests need the memory, layers give up that part one by one, and they get it back when the memory is
free again. This needs `--dense-split auto` (default) and one GPU.

One request on an RTX 4090 took 18 ms per output token with all 52 layers on the GPU, 41 ms with 26 and 62 ms with
none. `GET /v1/cache/status` shows how many are there now
([`weight_lent_layers`](monitoring.md#shared-gpu-memory-accounting)).

With less GPU memory, some of these weights stay away even while the server is idle, and a smaller
`--max-seq-len-override` keeps more of them on the GPU: with 15 GiB free, one request took 29 ms per output token at
65,536 tokens and 77 ms without the option. With a small context on a small card, `--max-running-requests` asks for
more requests at once: more weights can then leave, and a single request gets slower.

Four GPUs, the official INT4 and NVFP4 safetensors releases, Muse Glimmer 1.0 and video input are not supported. Namespace tools and tools with `defer_loading` are rejected.

### Reasoning and tool calls

Reasoning cannot be turned off. Set the effort to `low`, `medium`, `high` or `xhigh` (default `xhigh`). Any other value, including `none`, returns HTTP 400. The field is `reasoning_effort` in Chat Completions, `reasoning.effort` in Responses and `output_config.effort` in Anthropic Messages.

`thinking: {"type": "disabled"}` and `enable_thinking: false` have no effect. `--reasoning-parser off` hides the reasoning and keeps the budget in effect.

By default the server checks whether the model is still reasoning at 75% of the output cap. At `max_tokens: 256` (Responses uses `max_output_tokens`), that is 192 output tokens, including the initial message header. If reasoning is still open, the server uses six of the remaining 64 tokens to close it and open the answer. For very short replies it switches earlier when needed to fit those six tokens and one answer token. Progress updates, tool calls and answers continue uninterrupted.

To override the [automatic limit](cli.md), set `thinking_budget` in Chat Completions or `thinking: {"type": "enabled", "budget_tokens": 64}` in Messages. The number counts output tokens from the start of the reply. Set it to 0 to disable the limit for this request.

Stop strings also match in the reasoning and in the message headers the client does not see, so avoid single words such as `user`.

Besides reasoning and the final answer, a reply can contain short progress updates, for example between tool calls. A tool call that is not valid, such as one to a tool the request does not offer, is returned as progress text.

| Part of the reply | Chat Completions | Responses | Anthropic Messages |
|---|---|---|---|
| Reasoning | `reasoning_content` | `reasoning` item | `thinking` block |
| Progress | `content` | `message` item with `phase: "commentary"` | `text` block |
| Final answer | `content` | `message` item with `phase: "final_answer"` | `text` block |
| Tool call | `tool_calls` | `function_call` item | `tool_use` block |

Only Responses labels progress and the final answer. Chat Completions joins them in `content`.

When you send tool results, return the whole assistant turn with them, including its reasoning. The server keeps no conversation history, so reasoning you leave out is missing from the next prompt.

## Complete Hugging Face checkpoints

Qwen3.8-Flash-Next is tested on one or two RTX 4090 GPUs
(`--tp-size 2 --gpu 0,1`). On one GPU with BF16 activations and FlashInfer, these checkpoints
default to adaptive [DFlash2](#dflash2). Native MTP uses NVFP4-quantized experts.
The server keeps the configured context and reports a capacity error
when the available KV storage cannot hold one full request.

| Checkpoint | Expert weights | Size |
|---|---|---|
| [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | 126 GiB |
| [Samfisheryu/Qwen3.8-flash-next-nowag-2bit](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit) | bigrabbit-2bit | 92 GiB |

Pass the repository ID or a local directory to `--model`. With the default FP8 dense layers, the 2-bit version uses [bundled Safety](safety.md#start).

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

Flash-Next NVFP4 has no bundled plan. Replace `./plan.json` with the path to a Safety plan for this checkpoint and precision.
Use `--safety-config off` only to run without monitoring or review.

```bash
br serve --model RadixArk/Qwen3.8-Flash-Next-NVFP4 --safety-config ./plan.json
```

Both serve their dense (non-expert) projections in FP8 and keep the input embedding table in
pinned host memory by default, leaving more VRAM for the expert cache; the bigrabbit-2bit
[quality results](quality.md) were measured with FP8 dense weights. `--dense-quant bf16` and
`--embedding-placement gpu` restore BF16 projections and a GPU embedding table. The first
FP8 start spends about 10 minutes selecting decode kernels and caches the choice.

The bigrabbit-2bit repository is complete: it contains the non-expert and MTP weights of
RadixArk revision `7b719225242aacd3dbd3f9407468c2ee9a9d2594` unchanged, the NoWAG 2-bit
expert weights, the tokenizer and the configuration. BigRabbit finds
`nowag/manifest.json` automatically, so no base checkpoint or `--nowag-expert-path` is
needed. It is a BigRabbit checkpoint, not a Transformers `AutoModel` format.

## GGUF

Download the [four-shard Flash-Next UD-IQ3_XXS checkpoint](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS).
Keep all four shards in one directory and pass the first to `br serve`.

```bash
br serve --model /path/to/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
```

The [bundled Safety plan](safety.md#start) matches this four-shard release.
The three-shard version in the [memory table](gguf-memory.md#checkpoints) has a different layout.

BigRabbit reads the tokenizer, chat template and generation defaults from GGUF.
It retains quantized experts and supported linear layers in their stored formats.
See [GGUF files](#gguf-files) for supported backends, MTP weights and conversion rules,
and [static images](#static-images) for projector files.

## Where the weights live

By default, Flash-Next's routed experts live in host memory behind a GPU expert
cache (`--moe-backend`):

- **offload**: the GPU caches the most recently used experts; misses are copied over
  PCIe.
- **hybrid**: each step copies part of the misses over PCIe and computes the rest on the
  CPU at the same time; the CPU's recurring misses are then copied into the cache off the
  critical path for the next step. `br bench bw` measures the costs that set the split;
  `/v1/stats` reports them (`execution.effective.moe_hybrid_fetch_costs_us`) and counts
  fetched and admitted experts per window (`speculative.windows`).
- **cpu**: every expert is computed on the CPU.
- **auto** (default): `hybrid` when the `br bench bw` profile recommends it, else
  `offload`. Without a profile, startup measures one and caches it.

Flash-Next's per-layer embedding tables stay in pinned host memory, or on disk with
`--host-table-backend disk`. Their size depends on the checkpoint: about 48 GB for
the Hugging Face checkpoints above, or 26.82 GiB for the listed GGUF variants.

## GGUF files

`br serve --model` also takes a llama.cpp GGUF file; for a split file pass the first part
(`*-00001-of-0000N.gguf`), the others are found beside it. The tokenizer, chat template,
stop tokens and sampling defaults come from the file.

| Architecture | Tested files |
|---|---|
| `qwen4exp` (Qwen4-35B-A3B) | Unsloth `UD-Q4_K_XL` and `UD-IQ3_XXS`, both with embedded MTP |
| `qwen4exp` (Qwen3.8-Flash-Next) | unsloth `UD-Q4_K_XL`, `UD-IQ3_XXS`; MTP `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` (served with its routed experts converted to Q2_0) |
| `glm5-next` (GLM-5.3-Flash) | unsloth `UD-Q4_K_XL` (one GPU needs 48 GB) |
| `muse-glimmer` ([Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)) | official `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |

- Every layer keeps the file's ggml types; `--dense-quant` is not available. Layers whose
  experts use different types share the expert cache in pools, one per type layout.
- `--moe-backend offload`, `hybrid` and `cpu` work; `fused` does not. hybrid and cpu run
  the experts with llama.cpp's CPU kernels (x86-64 only), which round activations in
  256-value blocks for K-quant and IQ gate/up types; low-bit files (2-3 bit) can therefore
  diverge from offload earlier under greedy decoding.
- `br bench bw` keys GGUF experts by their types, `gguf:<gate_up type>:<down type>`.
  `--dtype gguf` benches `gguf:Q4_K:Q5_1` (Qwen `UD-Q4_K_XL`); bench other files with
  their own key, e.g. `--dtype gguf:IQ2_S:IQ4_NL` (Qwen `UD-IQ3_XXS`) or
  `--dtype gguf:Q4_K:Q5_K` (GLM `UD-Q4_K_XL`), so `auto` and hybrid can use the profile.
- GLM and the listed Qwen4 GGUF include an MTP layer in the model file. GLM uses it by default.
  Qwen4-35B-A3B and Flash-Next try [DFlash2](#dflash2) first.
  Flash-Next also accepts a separate `mtp-*.gguf` in `MTP/` next to the model file or one directory up.
  Discovery picks one by name suffix, in this order: `-experts-Q2_0`, `-shared-Q8_0`, `-Q8_0`,
  `-shared-Q4_K_M`, `-Q4_K_M`, `-shared-BF16`, `-BF16`. A file with none of these suffixes is
  used only when nothing else matches. `--mtp-model` (with `--speculative-method mtp`) serves
  any file as given, skipping discovery.
- Flash-Next serves the standalone Q8_0 draft layer with its routed experts in Q2_0 (0.8 GB instead of 2.8 GB on the
  GPU). When the picked file has Q8_0 routed experts (unsloth's `shared-Q8_0`), BigRabbit
  converts it once:
  - It writes `<name without -Q8_0>-experts-Q2_0.gguf` beside it, or under
    `$XDG_CACHE_HOME/bigrabbit/mtp/` when that directory is read-only.
  - It reuses that file as long as the file records the same source (absolute path, size and
    modification time); otherwise it converts again.
  - A file with that derived name beside a Q8_0 file counts as its conversion, not as a pick,
    so one made by an earlier version is redone once on the first start.
  - A picked `-experts-Q2_0` file that is not the derived name of a Q8_0 file beside it is the
    user's and is used as is.
  This takes about a minute on the CPU and logs `MTP experts Q8_0 -> Q2_0`. Every other tensor and
  metadata entry is copied unchanged. Each 64-value block's scale is the one of 17 candidates
  (0.5–1.0 × the block's largest magnitude) with the least squared error, the search of Strata's
  `tools/mtp_pack.py` (MIT). `--mtp-model` serves a given file as stored, e.g. the Q8_0 one. When
  automatic MTP fallback finds no weights for a Qwen GGUF, the server logs where it looked and decodes autoregressively.
  `--speculative-method none` turns drafting off. The MTP layer's experts serve in the types
  the file stores (`--mtp-experts source`) and stay outside the expert pools: the status's type
  counts and pool `layers` cover the decoder's MoE layers only (42 for GLM-5.3-Flash).
- The input embedding table stays in pinned host memory by default (`--embedding-placement
  host`); `--embedding-placement gpu` keeps it on the GPU. Freed GPU memory is available
  to the common cache for request state and reclaimable expert slots. The configured
  context stays unchanged; if it does not fit, startup reports a supported length instead
  of silently reducing it.
  The lookup reads the same packed rows either way; the outputs can still differ because the
  two plans give hybrid a different set of cached experts.
- `br checkpoint` conversion from GGUF, per-tensor-scaled GGUFs and floating-point routed experts remain unsupported.

## DFlash2

DFlash2 uses an external model to propose tokens for the target model to verify.
It requires one GPU, BF16 activations and FlashInfer, included in the [`[accel]` installation](install.md).
The target keeps its own attention implementation. The drafter uses additional GPU memory for its weights, attention window and execution buffers.

**Qwen4-35B-A3B, Qwen3.8-Flash-Next and Muse Glimmer 1.5** default to adaptive DFlash2.
The server looks for the default GGUF file listed below beside the target model, then in the Hugging Face cache.
If neither has it, the first online start downloads only that file.
Either `--speculative-method none` or `--speculative-num-steps 0` disables drafting and skips lookup and download.

On both Qwen models, `--speculative-num-steps 3` alone retains native MTP. For adaptive DFlash2 with
the default maximum, omit the step count. To cap the number of simultaneous drafts, use
`--speculative-max-requests`.

If the file is unavailable, the download fails or DFlash2 cannot run, the two Qwen models use native MTP
when available and ordinary decoding otherwise. Glimmer uses ordinary decoding.
If GPU memory runs out while loading the default drafter, all three use ordinary decoding.

To select DFlash2 explicitly on any of these models,
pass both `--speculative-method dflash` and `--speculative-draft-model-path`. Startup fails if the requested drafter cannot run.

| Target | Drafter | Weights |
|---|---|---|
| Flash-Next, NVFP4, bigrabbit-2bit or GGUF | `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` from [incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF), default | 4 bit, 345 MiB |
| | [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) | BF16, 1.1 GiB |
| Qwen4-35B-A3B, BF16, FP8, NVFP4 or Unsloth GGUF | `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` from [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF), default | 4 bit, 229 MiB |
| | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | BF16, 754 MiB |
| Muse Glimmer 1.5 | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from the [official GGUF repository](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), default | 4 bit, 1.75 GiB |
| | [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | BF16, 5.2 GiB |

These examples use adaptive drafting on Flash-Next and fixed drafting with a local GGUF drafter on Glimmer.

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit \
  --speculative-method dflash \
  --speculative-draft-model-path incoai/Qwen3.8-Flash-Next-DFlash2 \
  --speculative-num-steps 3

hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --local-dir ./muse-glimmer
br serve --model ./muse-glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --max-seq-len-override 32768 --safety-config off \
  --speculative-method dflash \
  --speculative-draft-model-path ./muse-glimmer/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --dflash-control fixed
```

The draft path accepts a Hugging Face ID, a local directory containing `config.json` and its
Safetensors weights, or a DFlash GGUF file. A GGUF drafter keeps the quantization of its file.
The file does not record how many layers its target has, so a drafter made for another model of
the same width and vocabulary loads without an error, but its proposals rarely match. Nor does
any drafter record which hidden states of the target it was trained on. The service follows the
target's model family, so a drafter trained on other states than the ones listed above has the
same problem.

The drafter can propose up to 7 tokens per round for Flash-Next and Qwen4-35B-A3B,
or 15 for Muse Glimmer 1.5. The default `--speculative-num-steps` is this limit
or 4 when experts are offloaded. With more than 8 requests in a round, the available workspace
allows up to 8 draft tokens per request.

Adaptive DFlash2 has no separate request limit by default. The same applies to fixed mode on Glimmer.
In fixed mode the two Qwen models default to 16 requests with offloaded experts and 32 with resident experts.
Available memory determines how many
requests run together. The server can pause and resume requests as memory use changes. It fits CUDA
graphs separately, so a batch larger than the largest captured graph can still draft.
Set [`--speculative-max-requests`](cli.md#batching-and-speculative-decoding) to skip drafting for batches above a chosen size.

`/v1/stats` identifies this drafter as `dflash2`. Cache status reports its
additional memory. Throughput relative to MTP depends on the workload and GPU.

The default `--dflash-control adaptive` measures the cost of drafting and verification.
It can choose zero draft tokens for a round when ordinary decoding is cheaper.
`--dflash-control fixed` requires both `--speculative-method dflash` and an explicit
`--speculative-draft-model-path`, even on Glimmer. Each round proposes up to
`--speculative-num-steps` tokens, subject to output-tail, capacity and confidence limits.
`/v1/stats` reports `speculative.dflash_control` and counts the tokens actually drafted and verified.

With drafts, a greedy reply can differ from run to run where two tokens score nearly the
same, because the number of drafts per round varies.

`--dflash-dense-quant fp8` or `nvfp4` optionally quantizes the drafter's attention,
MLP and context-fusion projections, keeping BF16 activations. The default is
`bf16`. FP8 uses one scale per output row; NVFP4 uses E2M1 values with FP8 scales
per 16 weights and FP16 row scales. For the official five-layer checkpoint they
save about 437 MiB and 629 MiB of weight storage respectively; convolution,
normalization and selector weights stay in BF16. The target model is unchanged.
Cache status reports the actual drafter `weight_bytes` and `dense_quant`;
`/v1/stats` reports `speculative.dflash_dense_quant`. These use the existing
W8A16/W4A16 kernels on Ampere and newer GPUs; speed and draft acceptance must be
measured for the workload. The option does not apply to a GGUF drafter.
Use the [same prompts and concurrency settings](../benchmarks/README.md#compare-mtp-and-dflash2) to compare DFlash2 with MTP.

## Pre-converted checkpoints

[`br checkpoint`](cli.md#br-checkpoint) converts a checkpoint into BRW for faster loading. BRW supports one GPU and omits the MTP head.
Use the original checkpoint for `--tp-size 2`, MTP or its bundled Safety plan.

BRW has no bundled Safety plan. Replace `./brw` and `./plan.json` with the converted directory and a matching plan.

```bash
br serve --model ./brw --safety-config ./plan.json
```

To run without Safety monitoring or review, replace `--safety-config ./plan.json` with `--safety-config off`.

## Wan2.1 video

Use a local Diffusers snapshot of [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers)
or [Wan2.1-T2V-14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers).
Keep the model index, tokenizer, text encoder, transformer, scheduler and VAE
directories together. The [video CLI](cli.md#br-video) defaults to 832 × 480,
81 frames at 16 fps without audio. Both dimensions must be multiples of 16
and the frame count must be 4n + 1. It uses the snapshot's UniPC scheduler,
guidance scale 5 and tiled FP32 VAE decoding.
The [video server](cli.md#br-serve---video)
keeps the transformer loaded across requests.
Use a streamed mode for 14B on a 24 GiB card.

## MiniMax-H3 video

`br video` ([CLI](cli.md#br-video)) generates one video with stereo sound from text on one GPU.
Use the root of [snapshot 12253298](https://huggingface.co/MiniMaxAI/MiniMax-H3/tree/12253298adb81e36757eabebb81d2ba1c0cc70cc)
with `modular_model_index.json`, `tokenizer/`, `text_encoder/`, `transformer/`, `scheduler/`,
`audio_scheduler/`, `vae/` and `audio_vae/` (about 134 GiB). `FL2VA/`, `Ref2VA/`,
`transformer_ref/` and `processor/` are not read. The model is read locally only.

The text encoder and denoiser stream BF16 layers from pinned host memory
through two GPU slots by default. Offline generation releases each model
at stage boundaries. The [video server](cli.md#br-serve---video) keeps the
denoiser and its staging buffers alive alongside the encoder or decoder.
Every denoising step transfers the denoiser
weights again, so performance depends on host memory and PCIe bandwidth.

The [model license](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/12253298adb81e36757eabebb81d2ba1c0cc70cc/LICENSE)
restricts where it may be used; check it before downloading. Defaults are 864×480,
124 frames at 24 fps and 32 kHz stereo. Both dimensions must be multiples of 32.
Use 17n + 5 frames within the 5–15 second duration range.
