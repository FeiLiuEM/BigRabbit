# 大白兔 · 校园骑行

[English](../video.md) · **简体中文** &nbsp;|&nbsp; [引擎对比](#性能实测) · [本地运行](#本地运行) · [CSV](../../assets/video/minimax-h3-benchmarks.csv)

大白兔骑上橙色单车，从 **UMD** 的秋日草坪骑到 **UCLA** 的拱廊下。两个镜头均由 MiniMax-H3 在一张 RTX 4090 上生成。

<p align="center">
  <a href="../../assets/video/campus-ride-zh.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="../../assets/video/campus-ride.png">
      <source type="image/webp" srcset="../../assets/video/campus-ride.webp">
      <img src="../../assets/video/campus-ride.png" width="832" alt="藏蓝骑行服、橙色围巾的大白兔骑车穿过 UMD 和 UCLA 校园。">
    </picture>
  </a>
</p>

<p align="center">
  <sub>864 × 480 · 24 fps · 10.33 秒 · 无声剪辑</sub><br>
  <a href="../../assets/video/campus-ride-zh.mp4">下载 MP4</a> · <a href="../../assets/video/campus-ride.txt">两条提示词</a> · <a href="#minimax-h3">生成命令</a>
</p>

## 在第 16 步看预览

[视频工作台](cli.md#比较候选视频)依次生成两个镜头。看到预览后，分别点击 **Resume**，从暂停处继续。只想完成一段时，点击该镜头下的 **Keep only this**，其余候选会被丢弃。

<p align="center">
  <a href="../../assets/video/compare-full.png"><img src="../../assets/video/compare-cards.png" width="832" alt="两个镜头都暂停在第 16 步。左侧为 UCLA，右侧为 UMD。"></a>
</p>

<p align="center">
  <a href="../../assets/video/compare-full.png">查看完整界面</a> · <a href="../../assets/video/umd.mp4">UMD 原片</a> · <a href="../../assets/video/ucla.mp4">UCLA 原片</a>
</p>

### 校园骑行 · 单卡实测

| 两段预览 | 续跑两段 | 峰值显存 |
|---:|---:|---:|
| **369 秒** | **454 秒** | **11.37 GiB** |

<sub>单张 RTX 4090 24 GB · 循环预取 · 生成进程的主机内存峰值为 151.9 GiB（RSS）。显存也按进程统计。这是服务启动后的首组请求，计时不含启动、选片和剪辑。<a href="../../assets/video/campus-ride.json">实测记录</a></sub>

## 性能实测

### MiniMax-H3 · 12 GB 显卡

在 RTX 5070 上，与 SGLang（编译 DiT）相比，BigRabbit 每段少用 **52.46 秒**，峰值显存少 **2.31 GiB**。

每次生成一段 5.17 秒的立体声 WebM，832 × 480，124 帧，24 fps，49 次去噪更新。常驻服务预热后取三次请求的耗时中位数，条形越短越快。

原版 SGLang 启用编译后，在 RTX 3060 和 RTX 5070 上均在 VAE 解码阶段失败。表中 SGLang 的 **编译 DiT** 一项使用了自定义基准测试钩子，只编译 DiT，VAE 解码保持 eager 模式。与此配置相比，原版 SGLang 全程使用 eager 模式时在两张卡上都更慢。

<table>
  <tr><th align="left" width="290">推理引擎</th><th align="right" width="270">RTX 3060</th><th align="right" width="270">RTX 5070</th></tr>
  <tr>
    <td><strong>BigRabbit</strong></td>
    <td align="right"><strong>1,777.50 秒</strong><div align="left"><img src="../../assets/video/bar-bigrabbit.svg" width="98.17%" height="5" alt=""></div></td>
    <td align="right"><strong>747.27 秒</strong><div align="left"><img src="../../assets/video/bar-bigrabbit.svg" width="41.27%" height="5" alt=""></div></td>
  </tr>
  <tr>
    <td>SGLang<br><sub>编译 DiT</sub></td>
    <td align="right">1,804.03 秒<div align="left"><img src="../../assets/video/bar-other.svg" width="99.63%" height="5" alt=""></div></td>
    <td align="right">799.73 秒<div align="left"><img src="../../assets/video/bar-other.svg" width="44.17%" height="5" alt=""></div></td>
  </tr>
  <tr>
    <td>SGLang<br><sub>eager</sub></td>
    <td align="right">1,810.68 秒<div align="left"><img src="../../assets/video/bar-other.svg" width="100%" height="5" alt=""></div></td>
    <td align="right">808.28 秒<div align="left"><img src="../../assets/video/bar-other.svg" width="44.64%" height="5" alt=""></div></td>
  </tr>
  <tr>
    <td>vLLM-Omni<br><sub>file-backed</sub></td>
    <td align="right">显存不足</td>
    <td align="right">1,559.47 秒<div align="left"><img src="../../assets/video/bar-other.svg" width="86.13%" height="5" alt=""></div></td>
  </tr>
</table>

<details open>
<summary>峰值显存与主机内存（GiB）</summary>

每格依次列出显存 / 主机内存。每 250 毫秒采样一次，主机内存统计匿名内存和共享内存。

| 推理引擎 | RTX 3060 | RTX 5070 |
|:---|---:|---:|
| <strong>BigRabbit</strong> | 9.03 / 16.59 | 9.15 / 16.96 |
| SGLang<br><sub>编译 DiT</sub> | 11.40 / 27.77 | 11.46 / 28.16 |
| SGLang<br><sub>eager</sub> | 11.24 / 26.87 | 11.54 / 27.85 |
| vLLM-Omni<br><sub>file-backed</sub> | 显存不足 | 9.49 / 16.40 |

</details>

<details>
<summary>测试配置与原始数据</summary>

- 每台机器使用一张 12 GB 显卡、一块 WD Black SN850X NVMe 固态硬盘，可用主机内存为 29.92 GiB。
- BigRabbit 从磁盘分层读取权重，使用 8 GiB 锁页缓存、动态 DiT 编译和 BF16 解码。
- vLLM-Omni 的文件映射卸载采用 eager 模式。另测的逐层卸载配置在两台机器上都因主机内存不足而未进入编译。

[下载三次请求耗时与内存数据（CSV）](../../assets/video/minimax-h3-benchmarks.csv)

</details>

### MiniMax-H3 · RTX 4090 离线对照

这组独立实验使用 832 × 480、124 帧的立体声视频。每个引擎启动三个新进程，耗时取中位数，内存取观测峰值。

| 指标 | BigRabbit | h3-ncnn-vulkan |
|:---|---:|---:|
| 端到端耗时 | **433.16 秒** | 737.07 秒 |
| 去噪耗时 | **304.50 秒** | 341.91 秒 |
| 峰值显存 | **13.04 GiB** | 23.95 GiB |
| 主机内存峰值（RSS） | 123.30 GiB | **93.67 GiB** |

大部分时间差来自准备阶段。BigRabbit 占用的显存更少，主机内存更多。

<details>
<summary>离线实验条件</summary>

BigRabbit `99365d9` 和 [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan/tree/d91ad3f7e91391324f3dfdfb5fb96c1c5e41735f) 共用初始噪声、采样时间表和原生 WebM 编码程序。成片帧率为 24 fps，均执行 49 次去噪更新。两端的去噪计时都包含调度，Vulkan 还计入了释放模型的时间。公开 CLI 使用 PyAV。

</details>

<details>
<summary>BigRabbit 在 RTX 4090 上的 HTTP 首次与后续请求（MP4）</summary>

<table>
  <tr><th align="left" width="505">模型</th><th align="right" width="157">首次（秒）</th><th align="right" width="166">后续（秒）</th></tr>
  <tr>
    <td><strong>Wan2.1 1.3B</strong> <sub>320 × 192 · 17 帧 · 6 步短测</sub></td>
    <td align="right">12.36</td>
    <td align="right"><strong>8.87</strong></td>
  </tr>
  <tr>
    <td><strong>Wan2.1 14B</strong> <sub>320 × 192 · 17 帧 · 6 步短测</sub></td>
    <td align="right">40.35</td>
    <td align="right"><strong>20.42</strong></td>
  </tr>
  <tr>
    <td><strong>MiniMax-H3</strong> <sub>832 × 480 · 124 帧 · 50 个采样点</sub></td>
    <td align="right">389.57</td>
    <td align="right"><strong>352.53</strong></td>
  </tr>
</table>

首次 HTTP 请求包含模型加载时间，后续取三次中位数。每次都从发出请求计时，直到收到完整的 MP4。


Wan 两项均为短测。H3 生成 5.17 秒的视频和立体声。每个模型单独启动服务，使用默认循环预取。服务启动时间另计。

将 `MODEL` 设为本地模型目录。启动服务后，在另一个终端进入仓库根目录，运行对应的命令。每次测试请换用新的结果文件名。

```bash
br serve --video --model "$MODEL" --gpu 0 --port 8000 --execution streamed-cyclic --graph-cache-size 2
```

```bash
# Wan2.1
SIZE=1.3B  # 或 14B
python benchmarks/video/serve.py --results "wan-$SIZE.jsonl" --repeat 3 \
  --width 320 --height 192 --frames 17 --steps 6

# MiniMax-H3
python benchmarks/video/serve.py --results h3.jsonl --repeat 3 \
  --width 832 --height 480 --frames 124 --steps 50
```

[测试脚本](../../benchmarks/video/serve.py)默认使用种子 42，提示词为 “A red car follows a winding road along a lake.”。[完整测试说明](../../benchmarks/video/README.md)

</details>

## 本地运行

视频生成是实验性功能。使用 Python 3.11 或更新版本[安装视频依赖](../install.md#video-generation)，再下载完整的本地 Diffusers 模型。

### MiniMax-H3

将 `H3` 设为 [MiniMax-H3 模型目录](../models.md#minimax-h3-video)，`TAEH3` 设为[预览解码器](../cli.md#progressive-video-preview)的 `taeh3.safetensors` 文件路径。

```bash
OMP_NUM_THREADS=4 br serve --video --model "$H3" --gpu 0 \
  --execution streamed-cyclic --preview-decoder "$TAEH3" --max-pending 2
```

打开 `http://127.0.0.1:8000/video`，粘贴[两条提示词](../../assets/video/campus-ride.txt)，每行一条。将 **Seeds** 设为 `42`，**Steps** 设为 `50`，**Review after** 设为 `16`，点击 **Generate previews**。

每段 124 帧，50 个采样点对应 49 次去噪更新。H3 同时生成画面和立体声。上面的校园场景为模型创作，成片去掉音轨，按 UMD、UCLA 的顺序剪接并加上地名。

### Wan2.1

[Wan2.1 1.3B 和 14B](../models.md#wan21-video) 均生成无声视频。将 `WAN` 设为对应的本地模型目录。

```bash
br video --model "$WAN" --output lake.mp4 --seed 42 \
  --prompt "Soft blue waves reflect the golden evening sky on a quiet lake."
```
