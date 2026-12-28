# BigRabbit · Campus&nbsp;Ride

**English** · [简体中文](zh-CN/video.md) &nbsp;|&nbsp; [Benchmarks](#benchmarks) · [Run](#run-locally) · [CSV](../assets/video/minimax-h3-benchmarks.csv)

Follow BigRabbit on an orange bicycle from the autumn lawns of **UMD** to the arches of **UCLA**. MiniMax-H3 generated both shots on a single RTX 4090.

<p align="center">
  <a href="../assets/video/campus-ride.mp4">
    <picture>
      <source media="(prefers-reduced-motion: reduce)" srcset="../assets/video/campus-ride.png">
      <source type="image/webp" srcset="../assets/video/campus-ride.webp">
      <img src="../assets/video/campus-ride.png" width="832" alt="A white rabbit in a navy jersey and orange scarf cycles through UMD and UCLA.">
    </picture>
  </a>
</p>

<p align="center">
  <sub>864 × 480 · 24 fps · 10.33 s · Silent edit</sub><br>
  <a href="../assets/video/campus-ride.mp4">MP4</a> · <a href="../assets/video/campus-ride.txt">Prompts</a> · <a href="#minimax-h3">Run this example</a>
</p>

## Review both takes at step 16

The [video workspace](cli.md#compare-video-candidates) renders each take in turn. Click **Resume** on each preview to finish both from their checkpoints. To finish one take and discard the others, click **Keep only this** on your favorite.

<p align="center">
  <a href="../assets/video/compare-full.png"><img src="../assets/video/compare-cards.png" width="832" alt="Both takes paused at update 16. UCLA is on the left and UMD on the right."></a>
</p>

<p align="center">
  <a href="../assets/video/compare-full.png">Full interface</a> · <a href="../assets/video/umd.mp4">UMD clip</a> · <a href="../assets/video/ucla.mp4">UCLA clip</a>
</p>

### Campus Ride · Single-GPU run

| Both previews | After resume | Peak VRAM |
|---:|---:|---:|
| **369 s** | **454 s** | **11.37 GiB** |

<sub>One RTX 4090 24 GB · Cyclic prefetch · Peak host RSS of 151.9 GiB. VRAM is the peak for the rendering process. This was the first group on a fresh server. Timings exclude startup, review and editing. <a href="../assets/video/campus-ride.json">Run log</a></sub>

## Benchmarks

### MiniMax-H3 on 12 GB GPUs

On the RTX 5070, BigRabbit finished a clip **52.46 s sooner** and used **2.31 GiB less peak VRAM** than SGLang with a compiled DiT.

Each request produced a 5.17 s stereo WebM at 832 × 480, with 124 frames at 24 fps and 49 denoising updates. Times are medians of three requests per warm worker. Shorter bars mean less time.

Stock SGLang with compilation enabled failed during VAE decoding on both the RTX 3060 and RTX 5070. For the **compiled DiT** results, we used a custom benchmark hook to compile only the DiT and keep VAE decoding in eager mode. Stock SGLang in eager mode was slower on both GPUs.

<table>
  <tr><th align="left" width="290">Engine</th><th align="right" width="270">RTX 3060</th><th align="right" width="270">RTX 5070</th></tr>
  <tr>
    <td><strong>BigRabbit</strong></td>
    <td align="right"><strong>1,777.50 s</strong><div align="left"><img src="../assets/video/bar-bigrabbit.svg" width="98.17%" height="5" alt=""></div></td>
    <td align="right"><strong>747.27 s</strong><div align="left"><img src="../assets/video/bar-bigrabbit.svg" width="41.27%" height="5" alt=""></div></td>
  </tr>
  <tr>
    <td>SGLang<br><sub>compiled DiT</sub></td>
    <td align="right">1,804.03 s<div align="left"><img src="../assets/video/bar-other.svg" width="99.63%" height="5" alt=""></div></td>
    <td align="right">799.73 s<div align="left"><img src="../assets/video/bar-other.svg" width="44.17%" height="5" alt=""></div></td>
  </tr>
  <tr>
    <td>SGLang<br><sub>eager</sub></td>
    <td align="right">1,810.68 s<div align="left"><img src="../assets/video/bar-other.svg" width="100%" height="5" alt=""></div></td>
    <td align="right">808.28 s<div align="left"><img src="../assets/video/bar-other.svg" width="44.64%" height="5" alt=""></div></td>
  </tr>
  <tr>
    <td>vLLM-Omni<br><sub>file-backed</sub></td>
    <td align="right">GPU OOM</td>
    <td align="right">1,559.47 s<div align="left"><img src="../assets/video/bar-other.svg" width="86.13%" height="5" alt=""></div></td>
  </tr>
</table>

<details open>
<summary>Peak VRAM and host memory (GiB)</summary>

Each cell shows VRAM / host memory. Measurements were sampled every 250 ms. Host figures include anonymous and shared memory.

| Engine | RTX 3060 | RTX 5070 |
|:---|---:|---:|
| <strong>BigRabbit</strong> | 9.03 / 16.59 | 9.15 / 16.96 |
| SGLang<br><sub>compiled DiT</sub> | 11.40 / 27.77 | 11.46 / 28.16 |
| SGLang<br><sub>eager</sub> | 11.24 / 26.87 | 11.54 / 27.85 |
| vLLM-Omni<br><sub>file-backed</sub> | GPU OOM | 9.49 / 16.40 |

</details>

<details>
<summary>Test setup and measurements</summary>

- Each machine had one 12 GB GPU, a WD Black SN850X NVMe drive and 29.92 GiB of available host memory.
- BigRabbit streamed weights from disk with an 8 GiB pinned cache, dynamic DiT compilation and BF16 decoding.
- vLLM-Omni used eager execution for file-backed offload. Its separate layerwise configuration ran out of host RAM before compilation on both machines.

[Download per-request times and memory figures (CSV)](../assets/video/minimax-h3-benchmarks.csv)

</details>

### MiniMax-H3 offline on RTX 4090

This separate experiment generated 124 frames at 832 × 480 with stereo audio. Each engine ran in three fresh processes. Times are medians and memory figures are observed peaks.

| Metric | BigRabbit | h3-ncnn-vulkan |
|:---|---:|---:|
| End to end | **433.16 s** | 737.07 s |
| Denoising | **304.50 s** | 341.91 s |
| Peak VRAM | **13.04 GiB** | 23.95 GiB |
| Peak host RSS | 123.30 GiB | **93.67 GiB** |

Most of the time difference came from preparation. BigRabbit used less VRAM and more host memory.

<details>
<summary>Offline test conditions</summary>

BigRabbit `99365d9` and [h3-ncnn-vulkan](https://github.com/nihui/h3-ncnn-vulkan/tree/d91ad3f7e91391324f3dfdfb5fb96c1c5e41735f) shared the initial noise, sampling schedules and native WebM writer. Both engines used 49 denoising updates to generate a 24 fps clip. Both timers include scheduler work. The Vulkan timer also includes transformer cleanup. The public CLI uses PyAV.

</details>

<details>
<summary>BigRabbit on RTX 4090 · First and warm HTTP requests (MP4)</summary>

<table>
  <tr><th align="left" width="505">Model</th><th align="right" width="157">First (s)</th><th align="right" width="166">Warm (s)</th></tr>
  <tr>
    <td><strong>Wan2.1 1.3B</strong> <sub>320 × 192 · 17 frames · 6 steps</sub></td>
    <td align="right">12.36</td>
    <td align="right"><strong>8.87</strong></td>
  </tr>
  <tr>
    <td><strong>Wan2.1 14B</strong> <sub>320 × 192 · 17 frames · 6 steps</sub></td>
    <td align="right">40.35</td>
    <td align="right"><strong>20.42</strong></td>
  </tr>
  <tr>
    <td><strong>MiniMax-H3</strong> <sub>832 × 480 · 124 frames · 50 sampling points</sub></td>
    <td align="right">389.57</td>
    <td align="right"><strong>352.53</strong></td>
  </tr>
</table>

The first HTTP request loads the transformer. Warm times are medians of the next three requests. Both include delivery of the complete MP4.


Both Wan runs use short clips. H3 generates 5.17 seconds of video with stereo audio. Each model starts on a fresh server with cyclic prefetch. Server startup is excluded.

Set `MODEL` to a local snapshot. Run the server, then choose the matching command in a second terminal from the repository root. Use a new results file for each run.

```bash
br serve --video --model "$MODEL" --gpu 0 --port 8000 --execution streamed-cyclic --graph-cache-size 2
```

```bash
# Wan2.1
SIZE=1.3B  # or 14B
python benchmarks/video/serve.py --results "wan-$SIZE.jsonl" --repeat 3 \
  --width 320 --height 192 --frames 17 --steps 6

# MiniMax-H3
python benchmarks/video/serve.py --results h3.jsonl --repeat 3 \
  --width 832 --height 480 --frames 124 --steps 50
```

The [client](../benchmarks/video/serve.py) uses seed 42 and the prompt “A red car follows a winding road along a lake.” [All benchmark modes](../benchmarks/video/README.md)

</details>

## Run locally

Video generation is experimental. Install the [video extra](install.md#video-generation) with Python 3.11 or newer and download a local Diffusers snapshot.

### MiniMax-H3

Set `H3` to your [MiniMax-H3 model directory](models.md#minimax-h3-video) and `TAEH3` to the [preview decoder](cli.md#progressive-video-preview) file, `taeh3.safetensors`.

```bash
OMP_NUM_THREADS=4 br serve --video --model "$H3" --gpu 0 \
  --execution streamed-cyclic --preview-decoder "$TAEH3" --max-pending 2
```

Open `http://127.0.0.1:8000/video` and paste [both prompts](../assets/video/campus-ride.txt), one per line. Set **Seeds** to `42`, **Steps** to `50` and **Review after** to `16`. Click **Generate previews**.

Each take has 124 frames. H3 runs 49 denoising updates for 50 sampling points and generates stereo audio alongside the video. The two campuses are stylized interpretations. We removed the audio, joined the UMD and UCLA shots and added location titles.

### Wan2.1

[Wan2.1 1.3B and 14B](models.md#wan21-video) generate silent video. Set `WAN` to either local snapshot directory.

```bash
br video --model "$WAN" --output lake.mp4 --seed 42 \
  --prompt "Soft blue waves reflect the golden evening sky on a quiet lake."
```
