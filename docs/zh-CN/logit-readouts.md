# 下一步打分与自定义接口

[English](../logit-readouts.md) | **简体中文** · [DMI 使用指南](dmi.md) · [给编程助手的接入指南（英文）](../dmi-extensions.md)

[给下一个 token 打分](#给下一个-token-打分) · [复现打分结果](#复现打分结果) · [AnyJev](#接入-anyjev) · [HTTP 插件](#写一个插件) · [错误处理](#错误处理) · [生成时读取 logits](#观察生成过程)

## 给下一个 token 打分

**已有服务在运行？** 在服务的 `/docs` 中确认有 `/v1/score` 后，可以直接执行下面的 curl 命令。否则先[安装包含此接口的版本](install.md#从源码安装)。以 Qwen4 为例，在存放两个 GGUF 分片的目录里运行以下命令，保留这个终端。

```bash
export BR_MODEL="$PWD/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
br serve --model "$BR_MODEL" --max-seq-len-override 16384 --moe-backend hybrid
```

服务就绪后，在另一个终端给一张工单分类。这位用户说自己被重复扣款了。选项 A 是账单问题，B 是配送问题。在这个模型的词表中，`A` 和 `B` 的 ID 分别是 32 和 33。

```bash
curl -sS http://127.0.0.1:1919/v1/score \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A = billing. B = delivery.\nTicket: I was charged twice.\nAnswer with A or B.\n","token_ids":[32,33]}'
```

下例来自 131,072 token 上下文上限的 Qwen4 服务，分数保留六位小数。请在自己的环境里比较多次运行的结果。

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

A 的分数高于 B，工单分给账单组。每个 `logprob` 都是模型采样前用 FP32 对**整个词表**归一化得到的自然对数概率。用 `exp(logprob)` 可得到该 token 的概率，A 和 B 的概率之和可能小于 1。服务只计算输入，不生成文本。

> **用编程助手接入？** 把[接入指南](../dmi-extensions.md)交给它，先检查服务根地址下的 `/openapi.json`。已知候选 ID 时，只需调用内置接口。示例分数随模型和配置变化。

### 查候选 ID

换模型时，先用对应的分词器确认 ID。`"A"` 和 `" A"` 可能对应不同的 token。请在新终端里设置同一个 `BR_MODEL` 绝对路径，并用安装 `br` 的 Python 环境运行以下代码。下文的 AnyJev 示例会用到这里的变量。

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

一组 ID 表示**同一个位置的不同候选**。如果类别名称会被拆成多个 token，可以在提示词中给每个类别指定一个单 token 的标签。服务不会自动套用聊天模板。打分和插件都接收原始文本。若自定义 Safety 策略要求[结构化对话角色](safety.md#添加策略)，即使文本中含有角色标记，请求也会以 `monitoring_failed` 被拒绝。

对话只渲染一次。本例用 Qwen4 模板的 `enable_thinking=False`，避免给推理过程的第一个词打分。其他模型请使用对应模板的选项。把 `text` 原样传给 `prompt`，并用这段文本重新检查标签拼接处的分词。

```python
messages = [{"role": "user", "content": "Choose A for billing or B for delivery. I was charged twice."}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
```

### 一次提交多条

```json
{
  "prompt": ["First question", "Second question"],
  "token_ids": [[32, 33], [33, 32, 33]]
}
```

一次可提交 1–64 条非空文本，每条对应 1–256 个候选 ID。结果保留文本顺序、候选顺序和重复的 ID。

### 复用前缀缓存

`/v1/score` 和已注册的插件默认复用同一缓存组内普通生成留下的前缀。`cache_group` 是可选字符串，默认为 `""`。如果调用 `/v1/chat/completions` 或 `/v1/completions` 时传了 `"cache_group":"support"`，打分或调用插件时也传同一字段和值。

服务按分词后的 token ID 匹配前缀。要复用对话前缀，请传入用相同聊天模板渲染的文本。服务对每条提示词剩余的部分单独预填，专家计算在 GPU 上执行。即使整条提示词都匹配，也至少计算最后一个 token 以取得 logits。打分和插件都不写入新前缀。普通生成的并批和缓存行为不变。

## 复现打分结果

在上面的 Qwen4 混合卸载服务空闲时，从仓库根目录运行[验证脚本](../examples/verify_score.py)。脚本只依赖 Python 标准库。它先用普通生成建立前缀，再检查每次打分实际复用了多少 token，并将相同文本发到另一个缓存组，验证两组互不影响。

```bash
python3 docs/examples/verify_score.py http://127.0.0.1:1919 --tokens 8192
```

要复现约 100K token 的负载，用 `--max-seq-len-override 131072 --moe-backend hybrid` 启动服务，去掉脚本里的 `--tokens 8192`。保留前缀缓存及命中统计。以服务端实际返回的输入长度为准。

按候选 ID 的顺序比较未舍入的 `logprob`，包括重复的 ID。输入、服务配置和命中的前缀状态（含复用到哪个位置）相同时，分数**逐位一致**。请固定模型、分词器、硬件和[实际打分分块上限](monitoring.md#打分和插件)。从未命中变为命中、命中不同前缀或前缀被淘汰后重新计算，分数都可能变化，请分别记录基准值。

脚本还会检查缓存命中，并要求至少一条打分请求在长请求结束前返回。

[RTX 4090 实测](../data/score-repeatability.txt)中，每次打分的 397 个输入 token 复用了 320 个，只计算 77 个。另一条生成请求预填 100,000 个未命中的 token 时，4 条打分与单独运行的结果逐位一致，耗时 20.5–21.2 秒，均在生成结束前返回。设置超时时间时要考虑预填排队。

## 接入 AnyJev

[复制客户端](../examples/anyjev_backend.py)到你的应用。它实现了 [AnyJev 的后端接口](https://github.com/nokia-applied-research/AnyJev/blob/main/anyjev/backends/base.py)，自动按每批最多 64 条请求拆分。已有分词器的远端客户端只需 `httpx` 和 `numpy` 即可调用适配器。

要跑完整的工单示例，在源码仓库根目录、已安装 BigRabbit 的客户端环境里设置 `BR_MODEL` 后执行下列命令。


```bash
uv pip install "anyjev==0.3.0"
export BIGRABBIT_URL=http://127.0.0.1:1919
python docs/examples/anyjev_backend.py
```

本次示例将重复扣款的工单分给了 `billing`。AnyJev 的 `Decider` 根据分数计算类别分布。若只需要原始分数，可直接用 `BigRabbitBackend.next_token_logprobs(prompts, token_ids)`，每条输入对应一个 NumPy FP32 向量。此适配器不启用 AnyJev 可选的共享前缀优化，服务端仍可复用缓存中的前缀。

## 写一个插件

如果事先不知道候选 ID，可以让模型直接返回最可能的几个 token。[Top-K 示例](../examples/topk/)演示如何定义参数、在 GPU 上计算并返回带字段名的结果。它是单独安装的插件，默认服务不提供这个端点。

在 Linux 上，从源码仓库根目录复制[整个目录](../examples/topk/)，保留 [Python 模块](../examples/topk/br_topk.py)和[注册文件](../examples/topk/pyproject.toml)。要改指标，先编辑副本，再把该副本安装到**运行服务的 Python 环境**。只安装可信插件。

```bash
work=$(mktemp -d)
cp -R docs/examples/topk "$work/"
BR_PY="$(dirname "$(readlink -f "$(command -v br)")")/python"
uv pip install --python "$BR_PY" "$work/topk"
```

用原参数重启 `br serve`，确认 `/openapi.json` 中已有新路径，再发送请求。

```bash
curl -sS http://127.0.0.1:1919/v1/readouts/topk \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","k":2}'
```

实测返回如下，分数保留六位小数。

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

`k` 默认为 3，接受 1–8 的整数。结果按概率从高到低排列。用对应分词器的 `tokenizer.decode([token_id])` 查看文字。要自定义指标，按[插件契约](../dmi-extensions.md#add-a-readout)修改 `compute` 和 `result`，保留现有的服务注册方式。

## 错误处理

| HTTP | 处理方式 |
| --- | --- |
| 400 | 检查非空文本、批次长度、候选数量和词表范围。插件的 `arguments`、`compute` 或 `result` 抛出 `ValueError` 时也可能返回 400。若提示 `monitoring_failed`，检查 Safety 是否要求结构化输入。 |
| 404 | 查看服务版本和 `/openapi.json`。自定义接口需要在服务环境安装插件并重启。 |
| 422 | 请求缺少字段、字段类型错误或未通过 Pydantic 校验，查看 `detail`。 |
| 500 | `readout_failed` 表示插件的 `arguments`、`compute` 或 `result` 执行失败。检查插件错误及已配置的 Safety 报告。 |
| 503 | 查看 `/health` 和响应正文，区分服务尚未就绪、后端不可用和显存不足。 |

例如，向 `/v1/score` 发送 `{"prompt":"Choose A or B. Answer:","token_ids":[]}` 会返回 HTTP 400。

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

## 观察生成过程

下面的 Python 程序会另外加载一次模型，需要一张空闲 GPU。如果唯一的 GPU 正被服务占用，请先停止服务。使用上面的 Qwen4 环境，确保当前终端已设置 `BR_MODEL`。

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

每行打印请求 ID、预测位置、各位置得分最高的 token ID 和投机验证标记。`offset` 是该请求在本次 logits 中的起始行，`[start, end)` 是从零开始的输入位置区间。例如输入有 12 个 token，位置 11 的那一行预测位置 12。回调不含 CUDA Graph 的填充行。`verify=True` 时，候选位置可能重复或被拒绝。采样也可能选中其他 token，最终文本以 `generate` 的返回值为准。

请在当前 CUDA 流中使用张量，要保留数据就先复制。`.tolist()` 会同步 GPU，适合调试。回调抛出异常后会停止接收数据，退出 `with` 时抛出该异常。
