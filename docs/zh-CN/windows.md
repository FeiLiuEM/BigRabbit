# 在 Windows 11 上通过 WSL2 运行大白兔

[English](../windows.md) | **简体中文** · [文档目录](README.md)

在 Windows 的 PowerShell 里启动安装，模型在 WSL2 的 Ubuntu 中运行，聊天用 Windows 浏览器。使用 Linux 发布包，无需 Docker 或 Linux 桌面。

**开始前** · 需要支持 AVX2 的 x86-64 电脑、NVIDIA RTX 30 系列或更新显卡，以及新版 [Windows NVIDIA 驱动](https://www.nvidia.com/drivers/)（R580 或更新版本）。大白兔及依赖约需 15 GiB 磁盘空间，另需给模型和下载缓存留空间。详见[环境要求](install.md#环境要求)。

## 1. 在 Windows PowerShell 里粘贴命令

以下命令运行[大白兔安装脚本](../../install-wsl.ps1)。脚本会复用 WSL2 中的 Ubuntu 22.04 或更新版本，检查显卡、补齐编译工具，找不到 `br` 时安装最新发布版。模型和 Safety 设置由你选择。

```powershell
Invoke-RestMethod https://raw.githubusercontent.com/ProjectDMX/BigRabbit/main/install-wsl.ps1 | Invoke-Expression
```

- **已经有 WSL2 Ubuntu** 时，脚本会显示选中的发行版。若 `sudo` 提示输入密码，请用 Ubuntu 密码。输入时屏幕不会显示字符。
- **第一次安装 WSL** 时，按提示确认安装 Ubuntu 24.04。若 Windows 要求管理员权限，请用管理员 PowerShell 再运行。按提示重启后，从开始菜单打开 Ubuntu，创建 Linux 用户名和密码。回到普通 PowerShell，**再运行一次上面的命令**。
- 如需[手动安装](#手动安装)，或脚本尚未同步到公开仓库，请直接使用下方的 Ubuntu 命令。

## 2. 选择模型，在浏览器里聊天

1. 用方向键选择模型，按 **Enter** 查看版本。确认下载大小后再按 **Enter** 启动。例如 **Qwen4-35B-A3B → UD-Q4_K_XL** 的两片主权重合计约 34 GiB。该版本有[内置 Safety 方案](safety.md#开始使用)，保留 **Safety On** 即可启用。如其他版本显示 **No matching plan**，按 **Tab** 指定方案，或在确认不需要审核时按 **S** 关闭 Safety。如需先预览下载量，可在 Ubuntu 中运行 `~/.local/bin/br start --choose --plan`。
2. 已有权重时，选择 **Local files or Hub ID**，填写模型目录或 **GGUF 第一片**的 Linux 路径。同一模型的分片放在一起。建议放到 `~/models` 等 [Linux 文件系统目录](https://learn.microsoft.com/zh-cn/windows/wsl/filesystems)，减少反复跨 `/mnt/c` 读取的开销。
3. 等待模型加载完毕，把终端打印的 **DSH Web 完整登录链接**复制到 Windows 的 Edge 或 Chrome。请勿分享登录链接。试着发一句“17 乘 6 等于多少？”，应当收到 102。聊天期间保持终端打开。

[Windows 可通过 localhost 访问 WSL 服务](https://learn.microsoft.com/zh-cn/windows/wsl/networking)。网页从 3080 端口开始找空闲端口，模型 API 默认地址是 `http://127.0.0.1:1919/v1`。无需把服务开放到局域网。

## 3. 下次启动、切换或停止

打开脚本显示的 Ubuntu 发行版，例如在 PowerShell 中运行 `wsl -d Ubuntu-24.04`。然后在 Ubuntu 里按需执行下表中的命令。

| 操作 | Ubuntu 命令 |
|---|---|
| 打开上次选择的模型，显示登录链接 | `~/.local/bin/br start --no-open` |
| 查看模型状态 | `~/.local/bin/br daemon status` |
| 查看启动失败原因 | `~/.local/bin/br daemon logs` |
| 停止模型并释放显存 | `~/.local/bin/br daemon stop` |
| 停止后重新选择模型 | `~/.local/bin/br start --choose --no-open` |

关闭网页后模型仍在运行。重复执行 PowerShell 命令会复用已安装的 `br`。如需升级，请在 Ubuntu 中重新运行[发布包安装命令](install.md#使用-installsh-安装)。

## 手动安装

在 **PowerShell** 里运行 `wsl --list --verbose`。如果 Ubuntu 的 **VERSION** 已经是 **2**，直接打开 Ubuntu 即可。否则，请参照[微软的 WSL 安装说明](https://learn.microsoft.com/zh-cn/windows/wsl/install)，或在管理员 PowerShell 里安装 Ubuntu。

```powershell
wsl --install -d Ubuntu-24.04
```

按需重启并完成账户设置后，打开 **Ubuntu**。先运行 `nvidia-smi`，确认能看到显卡，再以普通 Linux 用户在 Bash 中运行以下命令。

```bash
cd ~
sudo apt-get update
sudo apt-get install -y build-essential curl ca-certificates
source <(curl -fsSL https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh) --yes
br --version
br start --no-open
```

## 常见问题

- **Ubuntu 看不到显卡**。在 Windows 更新 NVIDIA 驱动，再在 PowerShell 运行 `wsl --update` 和 `wsl --list --verbose`。CUDA 需要 WSL2。不要在 Ubuntu 里再装 Linux 显卡驱动。详见 [NVIDIA 的 CUDA on WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)。
- **模型装不下**。在 Ubuntu 用 `free -h` 查内存，`df -h ~` 查磁盘空间。WSL2 的[内存上限默认是物理内存的一半](https://learn.microsoft.com/zh-cn/windows/wsl/wsl-config)。可在 Windows 的 WSL 设置中适当调高，给 Windows 留出空间。先保存所有 WSL 发行版中的工作，再在 PowerShell 执行 `wsl --shutdown` 使设置生效。WSL 的 CUDA 锁页内存另有限制。也可用 `~/.local/bin/br start --choose --context 8192 --no-open` 重新选择更小的模型或缩短上下文。
- **打不开网页**。先按上表检查模型状态。若上次选了仅启动 API，模型运行时执行 `~/.local/bin/br launch dsh -y -- --no-open`。请复制带登录凭证的完整链接。也可以在另一个 Ubuntu 终端用 `~/.local/bin/br shell` 连接已运行的服务。

**验证范围** · [社区实测](https://github.com/ProjectDMX/BigRabbit/blob/main/benchmarks/serving/qwen4-rtx4070.md#reproduce)在 RTX 4070 12 GB、64 GB 系统内存上，通过 WSL2 运行 BigRabbit v0.0.2 和 Qwen4 Q4。该配置使用两步 MTP，主机查找表放在磁盘上，关闭了 Safety。它验证了 Linux 服务和 Windows HTTP 客户端的连接，未覆盖本页的 PowerShell 脚本及所有模型功能。
