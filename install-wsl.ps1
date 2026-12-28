# Run in a child scope when invoked from an interactive PowerShell prompt.
& {
    if (-not (Get-Command wsl.exe -ErrorAction SilentlyContinue)) {
        throw 'WSL is missing. Install it from https://learn.microsoft.com/windows/wsl/install and rerun this command.'
    }

    # WSL can emit UTF-16 with embedded NULs. The state column is localized.
    $ubuntu = $null
    $wsl1 = $null
    foreach ($line in (wsl.exe --list --verbose)) {
        if (($line -replace "`0", '') -notmatch '^\s*(\*?)\s*(Ubuntu(?:-(\d+\.\d+))?)\s+.+\s+([12])\s*$') {
            continue
        }
        if ($Matches[3] -and [version]$Matches[3] -lt [version]'22.04') { continue }
        if ($Matches[4] -eq '1') {
            $wsl1 = $Matches[2]
        } elseif (-not $ubuntu -or $Matches[1]) {
            $ubuntu = $Matches[2]
        }
    }

    if (-not $ubuntu) {
        if ($wsl1) {
            throw "$wsl1 uses WSL 1. Back up your files, run 'wsl --set-version $wsl1 2', then try again."
        }
        if ((Read-Host 'Install Ubuntu 24.04 with WSL for BigRabbit? [y/N]') -notin 'y', 'yes') {
            return
        }
        Write-Host 'If Ubuntu opens, create your Linux username and password. Type exit to return to PowerShell.'
        wsl.exe --install -d Ubuntu-24.04
        if ($LASTEXITCODE -notin 0, 3010) {
            throw 'WSL installation failed. Run PowerShell as administrator and check https://learn.microsoft.com/windows/wsl/install'
        }
        Write-Host 'Restart Windows if prompted. Finish setup in Ubuntu, then rerun this command in PowerShell.'
        return
    }

    Write-Host "Starting BigRabbit in $ubuntu (WSL 2)."
    # Keep stdin attached to the terminal for sudo and the interactive model picker.
    $setup = @'
set -eo pipefail
cd ~
export PATH=${BIGRABBIT_BIN_DIR:-$HOME/.local/bin}:/usr/lib/wsl/lib:$PATH
if [ -r /etc/os-release ]; then
    . /etc/os-release
    if [[ ${VERSION_ID%%.*} -lt 22 ]]; then
        echo 'Use Ubuntu 22.04 or newer. In PowerShell, run wsl --install -d Ubuntu-24.04.' >&2
        exit 1
    fi
fi
if ! nvidia-smi -L | grep '^GPU '; then
    echo 'No NVIDIA GPU visible. Update the Windows NVIDIA driver and run wsl --update in PowerShell.' >&2
    exit 1
fi
if ! command -v curl >/dev/null || ! command -v gcc >/dev/null || ! command -v make >/dev/null; then
    sudo apt-get update
    sudo apt-get install -y build-essential curl ca-certificates
fi
if ! command -v br >/dev/null; then
    curl -fsSL https://github.com/ProjectDMX/BigRabbit/releases/latest/download/install.sh | bash -s -- --yes
fi
br --version
exec br start --no-open
'@
    wsl.exe -d $ubuntu --exec bash -c ($setup -replace "`r", '')
    if ($LASTEXITCODE -ne 0) {
        throw "BigRabbit setup or startup failed in $ubuntu. See the error above."
    }
}
