Run from the repository root on x86-64 Ubuntu with Python 3 and PowerShell 7. Use the path to the test script in your checkout. Keep `fake_ubuntu.sh` beside it.

```sh
python3 tests/cli/wsl/check_wsl.py "$(command -v pwsh)" install-wsl.ps1 --ubuntu
```

The ten PowerShell cases use a temporary home and a fake `wsl.exe`. They include selecting Ubuntu 24.04 when Ubuntu 20.04 is the default. The pipeline uses local script text. PowerShell simulates reboot code 3010 because Linux retains only eight bits of a native process exit code.

The five extra Bash cases require bubblewrap (`bwrap`) with permission to create user and network namespaces. They run in a disposable filesystem without networking, with fake commands standing in for the GPU, package manager, installer and BigRabbit. Omit `--ubuntu` to run just the PowerShell cases. Any failure prints the observed actions and output and sets a nonzero suite exit code.
