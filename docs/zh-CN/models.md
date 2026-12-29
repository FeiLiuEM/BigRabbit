# 支持的模型

[English](../models.md) | **简体中文** · [文档目录](README.md)

| 模型 | 格式 | 支持状态 |
|---|---|---|
| Qwen4-35B-A3B | BF16 · FP8 · NVFP4 · Unsloth GGUF | 已支持 |
| Qwen3.8-Flash-Next | bigrabbit-2bit · NVFP4 · [GGUF](gguf-memory.md#检查点) | 已支持 |
| GLM-5.3-Flash | NVFP4 · [GGUF](gguf-memory.md#检查点) | 已支持 |
| GLM-5.3-Flash | bigrabbit-2bit | 实验性支持 |
| Muse Glimmer 1.5 30B | [BF16 · 官方 Q4_K GGUF](#muse-glimmer-15-30b) | 已支持 |
| DeepSeek-V4-Flash-Vision-Exp 和 DeepSeek-V4.1-Flash-1017 | 原生 Hugging Face 检查点 | 实验性支持 |

支持哪些 GPU 系列、需要多少主机内存、如何计算显存用量，详见[硬件和检查点的内存要求](gguf-memory.md)。
`/v1/models` 会返回当前加载配置下实际生效的上下文长度上限。

GLM-5.3 始终会进行推理。它的聊天模板没有关闭思考的开关，因此 `enable_thinking: false` 不生效。
如果想缩短推理过程，可以将 `chat_template_kwargs.reasoning_effort` 设为 `low` 或 `high`（默认为 `max`），
也可以设置思考预算（`thinking_budget`，详见[快速开始](quickstart.md#发送请求)）。

匹配[内置 Safety 方案](safety.md#开始使用)的检查点会自动开启主动审核。
其他检查点请用 `--safety-config ./plan.json` 或环境变量 `BIGRABBIT_SAFETY_CONFIG` 指定匹配的方案路径。
只有在确认要关闭 Safety 监控和审核时，才使用 `--safety-config off`。

## 静态图像

`br serve` 会自动加载可用的兼容视觉编码器。即使已加载编码器，显存不足时服务也可能只接收文本。
启动后请查看 `GET /v1/models` 返回的 `input_modalities`。只有其中包含 `image` 时，才能发送图像。
只需文本时，可用 `--text-model-only` 跳过视觉编码器的加载，节省显存。
`GET /v1/stats` 通过 `vision_weight_bytes` 报告各并行进程的常驻视觉权重大小。

| 语言模型 | 视觉权重来源 |
|---|---|
| Qwen3.5 和 Qwen3.6 的稠密模型或 MoE 模型 | 受支持的 Hugging Face 检查点中的视觉张量 |
| Qwen3.8-Flash-Next 和 Qwen4-35B-A3B | Hugging Face 视觉张量，或与受支持的 GGUF 配套的 Qwen `mmproj` |
| GLM-5.3-Flash | 受支持的 Hugging Face 检查点中的视觉张量，或配套的 `glm5v` GGUF 投影器 |
| Muse Glimmer 1.5 30B | BF16 检查点中的视觉张量，或官方 GGUF 仓库中的 `mmproj` 文件 |
| DeepSeek-V4-Flash-Vision-Exp 和 DeepSeek-V4.1-Flash-1017 | 随模型发布的视觉编码器、对齐模块和图像专用路由权重 |

支持图像输入的 Hugging Face 检查点将预处理器文件和权重放在同一目录下。
使用 GGUF 时，除了语言模型分片，还要下载配套的 `mmproj-*.gguf` 文件。
大白兔会在第一片所在的目录以及发布者提供的 `UD-*` 目录的上一级查找该文件。
也可以显式指定投影器路径。

```bash
br serve --model /models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --mmproj /models/mmproj-BF16.gguf
```

找不到配套文件时，GGUF 仍可提供文本服务。如果显式指定的投影器不兼容，启动时会报错。
使用 BRW 处理图像时，目录中需要包含编码器权重和预处理器元数据。

可通过 HTTP(S) URL 或 base64 传入 PNG 或 JPEG 图像。
请将图像和问题按预期顺序放在同一个内容列表里。以下示例发送本地文件 `photo.jpg`。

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

Responses 接受 `input_image` 和 `input_text`。Anthropic Messages 及其 `/v1/messages/count_tokens` 接口接受 `image` 内容块，图像来源可以是 `url` 或 `base64`。
图像展开后的 token 计入模型上下文。在上下文长度和 GPU 执行容量允许的情况下，即使单张图像展开后的 token 数超过常规预填分块大小，DeepSeek-V4 Vision-Exp 也能将这一段不可拆分的图像 token 一次处理完。

`GET /v1/cache/status` 的 `prefix_cache.runtime.image_token_limit` 给出单张图像的 token 数上限。
显存不足时上限会降低，降到 0 时只支持文本。图像超限会收到 400 错误，错误信息写明可接受的大小。

Qwen4 会逐张编码图像，因此后续轮次新增图像时，已有图像对应的视觉特征行可以复用。
与其他引擎对比贪心解码的输出时，请记录 KV 精度和预填分块大小。即使语言模型权重为 BF16，这两项设置也可能影响回答。

## Qwen4-35B-A3B

`br serve --model` 接受 Hugging Face 仓库 ID、本地检查点目录或 Unsloth GGUF 的第一片。
该模型支持聊天、工具调用、原生多 token 预测（MTP）和[静态图像](#静态图像)。
单卡使用 BF16 激活值且已安装 FlashInfer 时，默认启用自适应 [DFlash2](#dflash2)。首次联网启动时可能下载 229 MiB 的草稿模型。

| 来源 | 下载大小 | 传给 `--model` 的值 |
|---|---:|---|
| [Qwen BF16](https://huggingface.co/Qwen/Qwen4-35B-A3B) | 106 GiB | `Qwen/Qwen4-35B-A3B` |
| [Qwen FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 56 GiB | `Qwen/Qwen4-35B-A3B-FP8` |
| [RadixArk NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 44 GiB | `RadixArk/Qwen4-35B-A3B-NVFP4` |
| [Unsloth UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) | 34 GiB | `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` |
| [Unsloth UD-IQ3_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) | 27 GiB | `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` |

请将两个 GGUF 分片放在同一目录。分片中包含离线提供服务所需的分词器、n-gram 嵌入表和 MTP 层。
将 Hugging Face 检查点复制到本地时，请保留 `tokenizer-compat/` 子目录。
聊天请求的 `reasoning_effort` 支持该检查点提供的 `off`、`low`、`high` 和 `xhigh`。

使用官方 BF16 权重时，指定 `--dense-quant bf16` 可让非专家投影层也保留 BF16 精度。
上述三个 Hugging Face 检查点的稠密层默认都使用 FP8。

检查点标明的上下文长度为 1,048,576 个 token。
如果缓存较小，请显式设置所需的上下文长度，例如 `br serve --model Qwen/Qwen4-35B-A3B-FP8 --max-seq-len-override 32768`。
此 FP8 版本有[内置 Safety 方案](safety.md#开始使用)。Qwen4 NVFP4 需要用 `--safety-config` 指定匹配的方案，或明确选择 `off`。
使用 `--host-table-backend disk` 可按需从检查点读取 n-gram 表。

## Muse Glimmer 1.5 30B

该模型支持聊天、工具调用和[静态图像](#静态图像)，可在单卡或双卡上运行。已测试以下两个官方版本，以及其他发布者的三个 GGUF 文件：unsloth 的 `UD-IQ2_XS` 和 `UD-Q5_K_XL`，ISTA-DASLab 的 `GSQ-RCO-IQ2_XS`。不支持 NVFP4 GGUF 文件。

| 来源 | 下载大小 | 传给 `--model` 的值 |
|---|---:|---|
| [BF16](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | 55 GiB | `meta-models/Muse-Glimmer-1.5-30B` |
| [Q4_K GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | 16 GiB（含图像投影器） | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |

单张 24 GB 显卡请使用 GGUF。实测权重占用 16.0 GiB 显存，其中图像编码器占 1.5 GiB（启动后 `GET /v1/stats` 中的 `weights_bytes` 和 `vision_weight_bytes`）。如需图像输入，请将投影器放在同一目录。

使用 BF16 激活值且已安装 FlashInfer 时，下面的单卡命令默认启用 [DFlash2](#dflash2)。
首次启动可能额外下载约 1.75 GiB。加上 `--speculative-method none` 即可跳过下载，直接使用普通解码。

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --local-dir ./muse-glimmer
br serve --model ./muse-glimmer/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --max-seq-len-override 32768 --safety-config off
```

BF16 需要两张 48 GB 显卡。实测每张卡最多占用 43.2 GiB。

```bash
br serve --model meta-models/Muse-Glimmer-1.5-30B --tp-size 2 --gpu 0,1 \
  --max-seq-len-override 32768 --safety-config off
```

该模型目前没有 Safety 方案，不加 `--safety-config off` 时启动会中止。
检查点标明的上下文长度为 1,048,576 个 token。两条命令都设为 32K，显存充足时可以调大。

#### 在 24 GB 显卡上使用长上下文

不设置 `--max-seq-len-override` 时，Q4_K GGUF 在单张 24 GB 显卡上仍保留完整的 1,048,576 个 token。权重和一个这么长的请求无法同时放下，因此每个前馈层的一部分在主机锁页内存中另有一份副本。请求需要显存时，各层逐一让出这一部分，显存空闲后再放回。此功能需要 `--dense-split auto`（默认）和单 GPU。

在 RTX 4090 上运行单个请求时，52 层都在 GPU 上时每个输出 token 用时 18 ms，26 层时为 41 ms，全部让出时为 62 ms。`GET /v1/cache/status` 中的 [`weight_lent_layers`](monitoring.md#共享-gpu-显存统计) 是当前完整放在 GPU 上的层数。

显存更小时，即使服务空闲，也有一部分权重放不回 GPU，调小 `--max-seq-len-override` 可以让更多权重留在 GPU 上：可用显存为 15 GiB 时，单个请求每个输出 token 用时在 65,536 个 token 的上下文下为 29 ms，不设置该选项时为 77 ms。显存小且上下文短时，可以用 `--max-running-requests` 要求同时运行更多请求：这会让更多权重离开 GPU，单个请求也会变慢。

不支持四卡、官方 INT4 和 NVFP4 safetensors 版本、Muse Glimmer 1.0 和视频输入。使用 namespace 工具或设置了 `defer_loading` 的工具时，请求会被拒绝。

### 推理与工具调用

推理无法关闭。推理强度可设为 `low`、`medium`、`high` 或 `xhigh`，默认为 `xhigh`。其他值（包括 `none`）会返回 HTTP 400。对应的字段在 Chat Completions 中是 `reasoning_effort`，在 Responses 中是 `reasoning.effort`，在 Anthropic Messages 中是 `output_config.effort`。

`thinking: {"type": "disabled"}` 和 `enable_thinking: false` 不起作用。`--reasoning-parser off` 只隐藏推理内容，思考预算仍然生效。

默认在输出达到上限的 75% 时检查模型是否仍在推理。例如，`max_tokens: 256`（Responses 使用 `max_output_tokens`）对应 192 个输出 token，包含开头的消息头。如果模型仍在推理，服务器会用剩余 64 个 token 中的 6 个结束推理并开启正文。输出上限很小时，服务器会尽量提前切换，给这 6 个标记和至少 1 个正文 token 留空间。进度说明、工具调用和正文都不会被预算打断。

要覆盖[自动预算](cli.md)，可以在 Chat Completions 中设置 `thinking_budget`，或在 Messages 中设置 `thinking: {"type": "enabled", "budget_tokens": 64}`。预算从本次回复开头按输出 token 数计算，设为 0 可取消本次请求的限制。

停止字符串也会匹配推理内容和客户端看不到的消息头，因此不要使用 `user` 这样的单个单词。

除推理和最终答案外，回复中还可能有简短的进度说明，例如在两次工具调用之间。无效的工具调用（例如调用请求中未提供的工具）会以进度说明的形式返回原文。

| 回复内容 | Chat Completions | Responses | Anthropic Messages |
|---|---|---|---|
| 推理 | `reasoning_content` | `reasoning` 项 | `thinking` 块 |
| 进度说明 | `content` | 带 `phase: "commentary"` 的 `message` 项 | `text` 块 |
| 最终答案 | `content` | 带 `phase: "final_answer"` 的 `message` 项 | `text` 块 |
| 工具调用 | `tool_calls` | `function_call` 项 | `tool_use` 块 |

只有 Responses 会标明一段文字是进度说明还是最终答案。Chat Completions 将两者拼接在 `content` 中。

发送工具结果时，请一并传回完整的上一轮助手回复，包括其中的推理。服务器不保存对话历史，未传回的推理不会出现在下一轮提示词中。

## 完整的 Hugging Face 检查点

Qwen3.8-Flash-Next 已在单卡和双卡 RTX 4090 上测试过（双卡参数为 `--tp-size 2 --gpu 0,1`）。
单卡使用 BF16 激活值且已安装 FlashInfer 时，以下检查点默认启用自适应 [DFlash2](#dflash2)。使用原生 MTP 时，MTP 专家采用 NVFP4 量化。
服务器会保留配置的上下文长度。当可用的 KV 存储空间容不下一个完整请求时，服务器会报容量不足。

| 检查点 | 专家权重 | 大小 |
|---|---|---|
| [RadixArk/Qwen3.8-Flash-Next-NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | 126 GiB |
| [Samfisheryu/Qwen3.8-flash-next-nowag-2bit](https://huggingface.co/Samfisheryu/Qwen3.8-flash-next-nowag-2bit) | bigrabbit-2bit | 92 GiB |

`--model` 可填写仓库 ID 或本地目录。2-bit 版使用默认的 FP8 稠密层时会自动启用[内置 Safety 方案](safety.md#开始使用)。

```bash
br serve --model Samfisheryu/Qwen3.8-flash-next-nowag-2bit
```

Flash-Next NVFP4 没有内置方案。请将 `./plan.json` 换成与此检查点和精度匹配的 Safety 方案路径。
只有在确认要关闭监控和审核时，才改用 `--safety-config off`。

```bash
br serve --model RadixArk/Qwen3.8-Flash-Next-NVFP4 --safety-config ./plan.json
```

这两个检查点默认都使用 FP8 运行稠密投影层（非专家层），并将输入嵌入表保存在主机锁页内存中，为专家缓存腾出更多显存。
bigrabbit-2bit 的[质量评测结果（英文）](../quality.md)是在稠密层权重为 FP8 时测得的。
`--dense-quant bf16` 可将投影层恢复为 BF16，`--embedding-placement gpu` 可将嵌入表移回 GPU。
首次使用 FP8 启动时，系统会花约 10 分钟选择解码内核并缓存选择结果。

bigrabbit-2bit 仓库包含完整的检查点，其中包括 RadixArk 版本 `7b719225242aacd3dbd3f9407468c2ee9a9d2594` 中未经改动的非专家权重和 MTP 权重、NoWAG 2-bit 专家权重、分词器和配置。
大白兔会自动找到 `nowag/manifest.json`，无需另备基础检查点，也无需指定 `--nowag-expert-path`。
这是大白兔专用的检查点，不适用于 Transformers 的 `AutoModel`。

## GGUF

本例使用 Flash-Next UD-IQ3_XXS 的[四分片版本](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/tree/681a69fde6ae9334a7f9405718a21fd4c85dc79a/UD-IQ3_XXS)。将四个分片保存在同一目录下，再把第一片传给 `br serve`。

```bash
br serve --model /path/to/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
```

[内置 Safety 方案](safety.md#开始使用)匹配此四分片版本。[内存表](gguf-memory.md#检查点)列出的三分片版本布局不同。

大白兔从 GGUF 中读取分词器、聊天模板和默认生成参数。
量化专家和受支持的线性层保留文件中的原始存储格式。
支持的后端、MTP 权重及转换规则见 [GGUF 文件](#gguf-文件)，投影器文件的说明见[静态图像](#静态图像)。

## 权重存放位置

默认情况下，Flash-Next 将路由专家存放在主机内存中，并在 GPU 上缓存专家。可通过 `--moe-backend` 选择后端。

- **offload** 在 GPU 上缓存最近使用的专家，未命中时通过 PCIe 复制。
- **hybrid** 每步通过 PCIe 复制部分未命中的专家，同时由 CPU 计算其余专家。
  对于由 CPU 计算、反复未命中的专家，系统随后会在关键路径之外将其复制到缓存，供下一步使用。
  `br bench bw` 测量传输和计算的开销，系统据此决定如何分配任务。
  `/v1/stats` 会报告这些开销（`execution.effective.moe_hybrid_fetch_costs_us`），并统计每个时间窗口内取回和新加入缓存的专家数（`speculative.windows`）。
- **cpu** 在 CPU 上计算所有专家。
- **auto**（默认）在 `hybrid` 获得 `br bench bw` 推荐时使用混合后端，否则使用 `offload`。没有测量结果时，服务器会在启动时测量并缓存结果。

Flash-Next 各层的嵌入表保存在主机锁页内存中，也可通过 `--host-table-backend disk` 改为存放在磁盘上。
嵌入表大小取决于检查点。上面的 Hugging Face 检查点约为 48 GB，列出的 GGUF 版本则为 26.82 GiB。

## GGUF 文件

`br serve --model` 也接受 llama.cpp 的 GGUF 文件。对于分片文件，只需传入第一片（`*-00001-of-0000N.gguf`），服务器会在同一目录中查找其他分片。
分词器、聊天模板、停止 token 和默认采样参数均从文件中读取。

| 架构 | 已测试的文件 |
|---|---|
| `qwen4exp`（Qwen4-35B-A3B） | Unsloth `UD-Q4_K_XL` 和 `UD-IQ3_XXS`，两者均内置 MTP |
| `qwen4exp`（Qwen3.8-Flash-Next） | unsloth `UD-Q4_K_XL`、`UD-IQ3_XXS`，MTP 文件为 `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`（运行时路由专家已转为 Q2_0） |
| `glm5-next`（GLM-5.3-Flash） | unsloth `UD-Q4_K_XL`（单卡运行需要 48 GB 显存） |
| `muse-glimmer`（[Muse Glimmer 1.5 30B](#muse-glimmer-15-30b)） | 官方 `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |

- 各层保留文件中的 ggml 类型，不支持 `--dense-quant`。当不同层的专家类型不同时，专家缓存按类型组合划分为多个池，类型组合相同的层共用一个池。
- 支持 `--moe-backend offload`、`hybrid` 和 `cpu`，不支持 `fused`。hybrid 和 cpu 使用 llama.cpp 的 CPU 内核计算专家（仅支持 x86-64）。
  当 gate/up 投影使用 K-quant 或 IQ 类型时，这些内核会以每 256 个值为一块对激活值进行舍入。
  因此，使用低比特文件（2–3 bit）进行贪心解码时，输出可能较早就与 offload 的结果出现差异。
- `br bench bw` 按专家类型标识 GGUF 专家，格式为 `gguf:<gate_up type>:<down type>`。
  `--dtype gguf` 测量的是 `gguf:Q4_K:Q5_1`（Qwen `UD-Q4_K_XL`）。
  其他文件需用各自的类型标识进行测量，例如 `--dtype gguf:IQ2_S:IQ4_NL`（Qwen `UD-IQ3_XXS`）或 `--dtype gguf:Q4_K:Q5_K`（GLM `UD-Q4_K_XL`），这样 `auto` 和 hybrid 才能使用对应的测量结果。
- GLM 和上面列出的 Qwen4 GGUF 都内置 MTP 层。GLM 默认使用 MTP，Qwen4-35B-A3B 和 Flash-Next 优先使用 [DFlash2](#dflash2)。
  Flash-Next 还支持独立的 `mtp-*.gguf` 文件，可放在模型文件所在目录或其上一级目录下的 `MTP/` 中。
  自动查找时，文件名后缀的优先顺序为 `-experts-Q2_0`、`-shared-Q8_0`、`-Q8_0`、`-shared-Q4_K_M`、`-Q4_K_M`、`-shared-BF16`、`-BF16`。
  仅当这些后缀都未匹配时，才会使用其他文件。指定 `--mtp-model`（配合 `--speculative-method mtp`）可跳过自动查找，按原样使用任意指定文件。
- Flash-Next 使用独立的 Q8_0 草稿层时，会以 Q2_0 格式运行其中的路由专家（显存占用从 2.8 GB 降至 0.8 GB）。
  如果自动选中的文件使用 Q8_0 路由专家（unsloth 的 `shared-Q8_0`），大白兔会进行一次转换。
  - 转换后的文件名为 `<name without -Q8_0>-experts-Q2_0.gguf`，写入源文件所在目录。如果该目录只读，则写入 `$XDG_CACHE_HOME/bigrabbit/mtp/`。
  - 只要转换文件中记录的源文件信息（绝对路径、大小和修改时间）仍然一致，就会复用该文件，否则重新转换。
  - 如果 Q8_0 文件旁边有按上述规则命名的文件，系统会将其视为转换结果，排除在自动选择范围之外。因此，旧版本生成的文件会在首次启动时重新转换一次。
  - 如果选中的 `-experts-Q2_0` 文件名无法由同目录中的 Q8_0 文件名按上述规则推导出，系统就会将其视为用户提供的文件，按原样使用。

  转换在 CPU 上耗时约一分钟，日志会显示 `MTP experts Q8_0 -> Q2_0`。所有其他张量和元数据条目均原样复制。
  每个包含 64 个值的块使用一个缩放因子。系统在该块最大绝对值的 0.5–1.0 倍范围内，从 17 个候选值中选出平方误差最小的一个。
  该搜索方法来自 Strata 的 `tools/mtp_pack.py`（MIT 许可）。
  可用 `--mtp-model` 按文件原有的存储格式运行，例如直接使用 Q8_0 文件。
  如果 Qwen GGUF 自动回退到 MTP 时找不到相应权重，服务器会使用自回归解码，并在日志中列出查找过的位置。
  `--speculative-method none` 可关闭候选生成。
  MTP 层的专家按文件中存储的类型运行（`--mtp-experts source`），不计入专家缓存池。
  因此，状态信息中的类型计数和各池的 `layers` 只涵盖解码器的 MoE 层（GLM-5.3-Flash 为 42 层）。
- 输入嵌入表默认保存在主机锁页内存中（`--embedding-placement
  host`）。使用 `--embedding-placement gpu` 可将其保留在 GPU 上。
  释放出的显存可供共享缓存存放请求状态，以及为专家分配可回收的槽位。
  配置的上下文长度保持不变。容量不足时，服务器会在启动时报出支持的长度，不会自动缩短上下文。
  两种方式查表时读取的都是相同的打包行，但 hybrid 可用的已缓存专家集合可能不同，因此输出仍可能有差异。
- 目前仍不支持用 `br checkpoint` 从 GGUF 转换，也不支持按张量设置缩放因子的 GGUF 和浮点格式的路由专家。

## DFlash2

DFlash2 用外部草稿模型生成候选 token，由目标模型验证。它需要单卡、BF16 激活值和 FlashInfer（[安装 `[accel]`](install.md) 时已包含）。
目标模型沿用原有的注意力实现。草稿模型需要额外显存来存放权重、注意力窗口和执行缓冲区。

**Qwen4-35B-A3B、Qwen3.8-Flash-Next 和 Muse Glimmer 1.5** 默认使用自适应 DFlash2。
服务器先在目标模型所在目录查找下表中对应的默认 GGUF 草稿文件，再查 Hugging Face 缓存。如果两处都没有，首次联网启动时只下载该文件。
指定 `--speculative-method none` 或 `--speculative-num-steps 0` 可关闭推测解码并跳过查找和下载。

两款 Qwen 只传 `--speculative-num-steps 3` 时沿用原生 MTP。要使用默认的自适应 DFlash2，请省略步数。
如需限制同时起草的请求数，可以单独传 `--speculative-max-requests`。

找不到文件、下载失败或无法启用 DFlash2 时，两款 Qwen 优先使用可用的原生 MTP，否则使用普通解码。Glimmer 直接使用普通解码。
如果加载默认草稿模型时显存不足，三款模型都会直接使用普通解码。

手动启用 DFlash2 需同时指定
`--speculative-method dflash` 和 `--speculative-draft-model-path`。如果指定的草稿模型无法运行，启动会失败。

| 目标模型 | 草稿模型 | 权重 |
|---|---|---|
| Flash-Next，NVFP4、bigrabbit-2bit 或 GGUF | [incoai/Qwen3.8-Flash-Next-DFlash2-GGUF](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF) 中的 `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf`（默认） | 4 bit，345 MiB |
| | [incoai/Qwen3.8-Flash-Next-DFlash2](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) | BF16，1.1 GiB |
| Qwen4-35B-A3B，BF16、FP8、NVFP4 或 Unsloth GGUF | [gufo-org/Qwen4-35B-A3B-DFlash2-GGUF](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF) 中的 `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`（默认） | 4 bit，229 MiB |
| | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | BF16，754 MiB |
| Muse Glimmer 1.5 | [官方 GGUF 仓库](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)中的 `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`（默认） | 4 bit，1.75 GiB |
| | [meta-models/Muse-Glimmer-1.5-30B-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant) | BF16，5.2 GiB |

下面的例子中，Flash-Next 使用自适应模式，Glimmer 使用本地 GGUF 草稿文件和固定模式。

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

草稿模型路径可以是 Hugging Face ID、包含 `config.json` 和对应 Safetensors 权重的本地目录，或 DFlash GGUF 文件。
GGUF 草稿模型保持文件自身的量化格式。
文件不记录目标模型的层数，因此为其他模型制作的草稿模型，只要宽度和词表相同也能加载，但候选很少被接受。
草稿模型也都不记录训练时读取的是目标模型的哪些隐藏状态。服务器按目标模型的系列选择，因此使用其他隐藏状态训练的草稿模型也有同样的问题。

每轮候选数受草稿模型的块大小限制。Flash-Next 和 Qwen4-35B-A3B 最多 7 个，Muse Glimmer 1.5 最多 15 个。
`--speculative-num-steps` 默认为上述上限，卸载专家权重时默认为 4。
一轮中超过 8 个请求时，受工作区大小限制，每个请求最多生成 8 个候选 token。

自适应 DFlash2 和 Glimmer 的固定模式默认不单独设置草稿并发上限。两款 Qwen 在固定模式下默认限制为 16 个请求（卸载专家权重时）或 32 个请求（专家权重常驻显存时）。
可用显存决定能同时运行多少请求，服务器会根据显存使用情况暂停和恢复请求。
服务器单独决定捕获哪些批大小的 CUDA 图，超过最大捕获批大小时仍可生成草稿。
手动设置 [`--speculative-max-requests`](cli.md#组批和推测解码) 后，同时解码的请求数超过该值时，整批请求跳过草稿。

`/v1/stats` 将此草稿模型标识为 `dflash2`。缓存状态会报告它额外占用的内存。
与 MTP 相比，实际吞吐量取决于工作负载和 GPU。

默认设置 `--dflash-control adaptive` 会测量每轮生成和验证候选的开销。如果普通解码开销更低，这一轮可以生成 0 个候选 token。
使用 `--dflash-control fixed` 时，所有模型（包括 Glimmer）都需同时指定 `--speculative-method dflash` 和 `--speculative-draft-model-path`。
此时每轮最多提出 `--speculative-num-steps` 个候选 token，不再由开销控制器决定数量，但仍受剩余输出长度、容量和置信度限制。
`/v1/stats` 会报告 `speculative.dflash_control`，其中有关候选 token 数、验证和候选序列长度的计数器反映实际完成的工作。

使用草稿时，如果两个 token 的得分几乎相同，贪心解码的回复在不同次运行间可能不同，因为每轮的草稿数量会变化。

可用 `--dflash-dense-quant fp8` 或 `nvfp4` 量化草稿模型中的注意力、MLP 和上下文融合投影层，激活值仍使用 BF16。
默认值为 `bf16`，不适用于 GGUF 草稿模型。
FP8 的每个输出行使用一个缩放因子。NVFP4 使用 E2M1 数值，每 16 个权重共用一个 FP8 缩放因子，每行还有一个 FP16 缩放因子。
对于官方的五层检查点，两种方式分别可节省约 437 MiB 和 629 MiB 的权重存储空间。
卷积层、归一化层和选择器的权重仍使用 BF16。目标模型保持不变。
缓存状态会报告草稿模型实际的 `weight_bytes` 和 `dense_quant`，`/v1/stats` 会报告 `speculative.dflash_dense_quant`。
在 Ampere 及更新架构的 GPU 上，两种量化方式分别使用已有的 W8A16 和 W4A16 内核。速度和候选接受率需要针对实际工作负载测量。
可用[同一组提示词和并发设置（英文）](../../benchmarks/README.md#compare-mtp-and-dflash2)对比 DFlash2 和 MTP。

## 预转换的检查点

[`br checkpoint`](cli.md#br-checkpoint) 可将检查点转换为加载更快的 BRW 格式。BRW 仅支持单卡，转换时会丢弃 MTP 头。
如果需要 `--tp-size 2`、MTP 或原检查点的内置 Safety 方案，请使用原检查点。

BRW 没有内置 Safety 方案。请将 `./brw` 和 `./plan.json` 分别换成转换后的目录和匹配的方案路径。

```bash
br serve --model ./brw --safety-config ./plan.json
```

若确认要关闭 Safety 监控和审核，请将 `--safety-config ./plan.json` 改为 `--safety-config off`。
