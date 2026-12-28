# Run BigRabbit on Windows 11 with WSL2

**English** | [简体中文](zh-CN/windows.md)

Run BigRabbit in Ubuntu on WSL2 and chat from your Windows browser. This uses
the Linux release. You don't need Docker or a Linux desktop.

**Before starting** · Use an x86-64 PC with AVX2, a GeForce RTX 30 series GPU or newer
and a current [Windows NVIDIA driver](https://www.nvidia.com/drivers/) (R580 or newer).
Allow about 15 GiB for BigRabbit and its dependencies, plus the model and download cache.
[Check hardware requirements](install.md#requirements).

## 1. Paste into Windows PowerShell

The command runs the [BigRabbit setup script](../install-wsl.ps1). It uses an existing
Ubuntu 22.04 or later on WSL2, checks that the GPU is visible, installs missing build tools and
downloads the latest BigRabbit release if `br` is missing. It leaves the choice
of model and Safety settings to you.

```powershell
Invoke-RestMethod https://raw.githubusercontent.com/ProjectDMX/BigRabbit/main/install-wsl.ps1 | Invoke-Expression
```

- **Already have Ubuntu on WSL2?** The script prints the distribution it uses.
  If `sudo` asks for a password, enter your Ubuntu password. Nothing appears as you type.
- **First time using WSL?** Confirm the Ubuntu 24.04 install. If Windows requires
  administrator rights, run the command in an administrator PowerShell window.
  Restart if prompted. Open Ubuntu from Start and create a Linux username and password.
  Run the **same command again** in your regular PowerShell window.
- **Prefer to install manually?** Use the [Ubuntu commands below](#manual-setup).
  They also work before the script reaches the public repository.

## 2. Pick a model and chat

1. In the picker, use the arrow keys and **Enter** to choose a model, then a version.
   Check its size before confirming. For example, **Qwen4-35B-A3B → UD-Q4_K_XL**
   needs about 34 GiB for the two weight files alone. It has a bundled
   [Safety plan](safety.md#start). Keep **Safety On** to use it. If another model
   shows **No matching plan**, press **Tab** to supply one or **S** if you choose
   to run without Safety. To preview downloads first, run
   `~/.local/bin/br start --choose --plan` in Ubuntu.
2. Already have weights? Choose **Local files or Hub ID** and enter the Linux path
   to the model directory or the **first** GGUF shard. Keep all shards together.
   Prefer [the Linux filesystem](https://learn.microsoft.com/en-us/windows/wsl/filesystems),
   for example `~/models`, over `/mnt/c` for repeated reads.
3. Wait for loading to finish. Copy the **full DSH Web sign-in link** from the terminal
   into Edge or Chrome on Windows. Keep the link private. Try sending “What is 17 × 6?”
   The answer should be 102. Keep the terminal open while chatting.

[Windows can reach WSL services through localhost](https://learn.microsoft.com/en-us/windows/wsl/networking).
DSH Web starts at port 3080 and moves to the next free port. The model API defaults to
`http://127.0.0.1:1919/v1`. You do not need to expose either service to your network.

## 3. Return, switch or stop

Open the Ubuntu distribution named by the script. For example, run
`wsl -d Ubuntu-24.04` in PowerShell. Then use the commands below in Ubuntu.

| Action | Ubuntu command |
|---|---|
| Reopen the saved model and print the sign-in link | `~/.local/bin/br start --no-open` |
| Check the running model | `~/.local/bin/br daemon status` |
| Inspect a failed start | `~/.local/bin/br daemon logs` |
| Stop the model and release its GPU memory | `~/.local/bin/br daemon stop` |
| Choose another model after stopping | `~/.local/bin/br start --choose --no-open` |

Closing the browser leaves the model running. Rerunning the PowerShell command reuses
an installed `br`. To upgrade, rerun the [release installer](install.md#install-with-installsh) in Ubuntu.

## Manual setup

In **PowerShell**, check `wsl --list --verbose`. If Ubuntu already shows version **2**,
skip installation. Otherwise, follow [Microsoft's WSL instructions](https://learn.microsoft.com/en-us/windows/wsl/install)
or install Ubuntu from administrator PowerShell.

```powershell
wsl --install -d Ubuntu-24.04
```

After any required restart and account setup, open **Ubuntu**. Run `nvidia-smi`
and confirm your GPU appears. Then use Bash as your regular Linux user.

```bash
cd ~
sudo apt-get update
sudo apt-get install -y build-essential curl ca-certificates
source <(curl -fsSL https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh) --yes
br --version
br start --no-open
```

## Troubleshooting

- **No GPU in Ubuntu.** Update the NVIDIA driver in Windows and run `wsl --update`
  in PowerShell. Check `wsl --list --verbose` again. CUDA needs WSL2. Do not install
  a Linux display driver inside Ubuntu. See [NVIDIA's CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
- **Model doesn't fit.** In Ubuntu, check `free -h` for RAM and `df -h ~` for disk space.
  WSL2 normally has a [memory limit of half the host RAM](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).
  You can increase it in WSL Settings, leaving room for Windows. Save work in all WSL
  distributions before running `wsl --shutdown` in PowerShell to apply the change.
  CUDA also limits pinned host memory on WSL. Try a smaller model or a shorter
  context with `~/.local/bin/br start --choose --context 8192 --no-open`.
- **No link or blank page.** Check the model status above. If you previously
  selected API-only mode, run `~/.local/bin/br launch dsh -y -- --no-open` while
  the model is running. Use the full link including the sign-in token.
  To skip the browser, open a second Ubuntu terminal and use `~/.local/bin/br shell`.

**What has been tested?** A [community run](https://github.com/ProjectDMX/BigRabbit/blob/main/benchmarks/serving/qwen4-rtx4070.md#reproduce)
served Qwen4 Q4 with BigRabbit v0.0.2 under WSL2 on an RTX 4070 12 GB with 64 GB of
system RAM. It used two-step MTP, disk-backed host tables and Safety off.
That run covered the Linux server and a Windows HTTP client. It did not test this
PowerShell installer or every model and feature.
