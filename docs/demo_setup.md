# Running the demo away from the training PC

Two ways: **A**, on a Mac with Apple Silicon, with no network needed; **B**, over SSH to the training PC (RTX 4060 Ti), as a backup.

## A. On a Mac (Apple Silicon)

The model runs on the Apple GPU (`mps`) in bf16: about 3 GB of memory. `fsk.model.device()` picks `cuda`, then `mps`, then `cpu`; set `FSK_DEVICE=cpu` to force the CPU.

QLoRA needs bitsandbytes for its 4-bit base, and bitsandbytes does not run on a Mac. Instead, the Mac loads `checkpoints/base_nf4_bf16`: the same NF4 weights, stored dequantized in bf16, written on the PC by `python scripts/export_nf4_base.py`. On 40 test complaints this base with the QLoRA adapter gave the same answer line as the saved QLoRA predictions on all 40 (merged and unmerged); the reply text was identical in 30 of 40. On a device other than the GPU that produced the reported numbers, a borderline complaint can get a different answer (seen once in three on the CPU), so the demo shows the models; the numbers in the report come from `predictions/`.

**1. Files.** The code (this repository) and three folders from the PC's `checkpoints/`:

| Folder | Size | Needed for |
|---|---|---|
| `lora_r32_lr0.0003_s0_syn+kz` | 141 MB | `--setup lora` (default) |
| `qlora_r32_lr0.0003_s0_syn+kz` | 141 MB | `--setup qlora` |
| `base_nf4_bf16` | 2.9 GB | `--setup qlora` |

Copy them into `checkpoints/` of the repository on the Mac (USB drive, or `scp -r` over Tailscale once part B works).

**2. Environment.** Python 3.12 or 3.13 (python.org installer or Homebrew):

```
cd format-search-knowledge
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-mac.txt
```

**3. Download the base model once, with internet** (about 3 GB into `~/.cache/huggingface`):

```
python scripts/demo.py --text "Заказала платье, пришло порванное. Верните деньги."
python scripts/demo.py --setup fs --text "Заказала платье, пришло порванное. Верните деньги."
python scripts/demo.py --setup qlora --text "Заказала платье, пришло порванное. Верните деньги."
```

The first line must say `loading lora on mps ...`. If it says `cpu`, PyTorch does not see the Apple GPU: it still works, slower (about 13 s per complaint on the PC's CPU).

**4. At the defense, offline:**

```
source .venv/bin/activate
export HF_HUB_OFFLINE=1
python scripts/demo.py                 # LoRA
python scripts/demo.py --setup qlora   # QLoRA
python scripts/demo.py --setup fs      # few-shot baseline
```

## B. Over SSH to the training PC (backup)

Everything runs on the PC's GPU exactly as in the evaluation, QLoRA on real NF4 included. Needs: the PC switched on and awake, internet on both machines (a phone hotspot works), and Tailscale signed in to the same account on both.

**On the PC, once** (PowerShell as administrator):

```
Add-WindowsCapability -Online -Name OpenSSH.Server~~~~0.0.1.0
Set-Service sshd -StartupType Automatic
Start-Service sshd
Set-NetFirewallRule -Name OpenSSH-Server-In-TCP -RemoteAddress 100.64.0.0/10   # only Tailscale addresses
```

Install Tailscale (tailscale.com/download), sign in, and note the PC's name or `100.x.y.z` address (`tailscale ip -4`).

Key login (Windows refuses SSH logins to an account without a password). On the Mac: `ssh-keygen -t ed25519`, then copy the one line of `~/.ssh/id_ed25519.pub`. On the PC (administrator), because the account is an administrator:

```
Set-Content C:\ProgramData\ssh\administrators_authorized_keys "<the line from id_ed25519.pub>" -Encoding ascii
icacls C:\ProgramData\ssh\administrators_authorized_keys /inheritance:r /grant "*S-1-5-32-544:F" /grant "*S-1-5-18:F"
```

**On the Mac:** install Tailscale, sign in to the same account, then

```
ssh Admin@<PC name or 100.x.y.z>
cd C:\Users\Admin\Desktop\DL_Final_project
python scripts\demo.py
```

Try it the evening before: that Cyrillic typed in the Mac terminal reaches the demo, and that `python` starts over SSH (if not, use the full path `C:\Users\Admin\AppData\Local\Microsoft\WindowsApps\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\python.exe`). If typing fails, `--text "..."` answers one complaint and exits.
