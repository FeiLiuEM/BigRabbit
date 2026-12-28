#!/usr/bin/env python3
"""Exercise install-wsl.ps1 with an isolated PATH and simulated WSL responses."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def fake_wsl(args):
    env = os.environ
    if args in (["--list", "--verbose"], ["-l", "-v"], ["-lv"]):
        sys.stdout.buffer.write(env["LIST"].encode(env["ENCODING"]))
        return int(env["LIST_EXIT"])
    with open("actions", "a") as log:
        if args == ["--install", "-d", "Ubuntu-24.04"]:
            print("install", file=log)
        elif args[:1] in (["-d"], ["--distribution"]) and len(args) >= 2:
            if env["CASE"] and args[1] == "Ubuntu":
                os.execv("/bin/bash", ["bash", env["UBUNTU"], *args[2:]])
            print(args[1], file=log)
            if sys.stdin.readline().strip() == "model-choice":
                print("stdin", file=log)
        else:
            print("unexpected command", file=log)
            return 99
    return int(env["EXIT"])


if Path(sys.argv[0]).name == "wsl.exe":
    sys.exit(fake_wsl(sys.argv[1:]))

pwsh, entry = [str(Path(p).resolve()) for p in sys.argv[1:3]]
failures = []
header = "  NAME              STATE           VERSION\r\n"
debian = "* Debian            Running         2\r\n"
ubuntu = "* Ubuntu            Stopped         2\r\n"
legacy = "* Ubuntu            Running         1\r\n"
modern = "  Ubuntu-24.04      Stopped         2\r\n"
remote = 'Get-Content -Raw -LiteralPath $env:ENTRY | Invoke-Expression'
# A native Unix exit status cannot represent Windows ERROR_SUCCESS_REBOOT_REQUIRED.
reboot = """
function wsl.exe {
    & "$env:HOME/wsl.exe" @args
    if ($args -contains '--install') {
        $global:LASTEXITCODE = 3010
        Write-Host 'simulated 3010'
    }
}
""" + remote


def check(name, listing, actions, *, answer="model-choice", command=None,
          encoding="utf-8", list_exit=0, exit_code=0, success=True, hints=(), case=""):
    with tempfile.TemporaryDirectory() as directory:
        base = Path(directory)
        (base / "python3").symlink_to(sys.executable)
        fake = base / "wsl.exe"
        shutil.copyfile(__file__, fake)
        fake.chmod(0o755)
        env = dict(PATH=directory, HOME=directory, LANG="C.UTF-8", TERM="dumb",
                   POWERSHELL_TELEMETRY_OPTOUT="1", ENTRY=entry, LIST=listing,
                   CASE=case, UBUNTU=str(Path(__file__).resolve().with_name("fake_ubuntu.sh")),
                   ENCODING=encoding, LIST_EXIT=str(list_exit), EXIT=str(exit_code))
        args = ["-Command", command] if command else ["-File", entry]
        result = subprocess.run([pwsh, "-NoLogo", "-NoProfile", *args], cwd=directory,
                                input=answer + "\n", text=True, capture_output=True,
                                env=env, timeout=20)
        trace = base / "actions"
        seen = trace.read_text().splitlines() if trace.exists() else []
    output = result.stdout + result.stderr
    ok = seen == actions and (success is None or (result.returncode == 0) == success)
    ok = ok and all(re.search(hint, output, re.I) for hint in hints)
    if not ok:
        failures.append(name)
        print(f"FAIL {name} (exit {result.returncode}, observed {seen}, expected {actions})\n{output}")
    else:
        print(f"PASS {name}")


check("non-default Ubuntu, NUL bytes", header + debian + modern,
      ["Ubuntu-24.04", "stdin"], encoding="utf-16-le")
check("default Ubuntu, localized, iex",
      "  名称              状态            版本\r\n  Ubuntu-24.04      已停止          2\r\n"
      "* Ubuntu-22.04      正在运行        2\r\n", ["Ubuntu-22.04", "stdin"], command=remote)
check("skip WSL1 default", header + legacy + modern, ["Ubuntu-24.04", "stdin"])
check("skip unsupported Ubuntu 20.04 default", header + "* Ubuntu-20.04      Running         2\r\n" + modern,
      ["Ubuntu-24.04", "stdin"])
check("WSL1 only", header + legacy, [], success=None, hints=(r"WSL\s*1", r"WSL\s*2|--set-version"))
check("decline by default", header + debian, [], answer="", hints=("Ubuntu",))
setup = (r"account|user|password|账户|账号|用户|密码", r"again|rerun|re-run|再|重新")
check("confirm install", header + debian, ["install"], answer="yes", hints=setup)
check("unconfigured, needs reboot", "", ["install"], list_exit=1, answer="y",
      command=reboot, hints=(*setup, "simulated 3010"))
check("installation failure", header + debian, ["install"], answer="y", exit_code=31, success=False)
check("bootstrap failure", header + ubuntu, ["Ubuntu", "stdin"], exit_code=17, success=False)
if "--ubuntu" in sys.argv:
    start = ["br start --no-open", "stdin"]
    check("reuse registered install", header + ubuntu, start, case="reuse", hints=("NVIDIA GeForce RTX 4070",))
    check("GPU unavailable", header + ubuntu, [], case="gpu_error", success=False,
          hints=("NVIDIA", "Windows", "WSL"))
    check("failed download", header + ubuntu, ["download"], case="download_error", success=False)
    check("fresh install", header + ubuntu, ["packages", "download", "install", *start], case="fresh")
    check("br failed", header + ubuntu, start, case="start_error", success=False)
sys.exit(bool(failures))
