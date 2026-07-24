# Unsloth Foundation Toolkit (`uft`)

One tool that gets [Unsloth](https://github.com/unslothai/unsloth) working on **your** machine — NVIDIA, AMD (yes, RDNA4), Intel Arc, Apple Silicon — with the fixes, community settings, and context-length configs baked in.

Every other guide assumes NVIDIA + Linux. This toolkit detects what you actually have and gives you the plan that works for it, including the paths nobody documents well: **AMD RX 9000-series (gfx1201, ROCm 7)**, **Intel XPU on Windows**, and **what Macs can and can't do**.

## Quick start

Linux / macOS / WSL2:

```sh
curl -fsSL https://raw.githubusercontent.com/AES256Afro/Unsloth-Foundation-Toolkit/main/scripts/install.sh | sh
```

Windows PowerShell:

```powershell
irm https://raw.githubusercontent.com/AES256Afro/Unsloth-Foundation-Toolkit/main/scripts/install.ps1 | iex
```

Both bootstraps end by running the doctor, so you immediately see what your machine needs.

## Commands

```
uft doctor              diagnose: OS, GPU (vendor+arch), Python, torch backend,
                        and every known Unsloth gotcha that applies to you
uft doctor --fix        offer to auto-run the safe fixes
uft install             print the correct install plan for your hardware (dry-run)
uft install --run       execute the automatic steps
uft install --backend rocm|cuda|xpu|mlx|cpu    override detection
uft config --preset long-8k --out train.json   context-length/VRAM presets
uft docker up --backend rocm                   known-good containerized stack
uft gui                 launch Unsloth Studio (or --dashboard for the UFT panel)
uft info                one-line environment summary
```

## What the doctor knows

The fix catalog encodes the failures people actually hit:

| Issue | What you see | What uft does |
|---|---|---|
| Missing Triton | `No module named 'triton'` | installs `triton` (or `triton-windows`) |
| xformers on AMD/Intel | `xFormers can't load C++/CUDA extensions` | removes it — Unsloth uses Triton/CK attention there |
| CUDA-only bitsandbytes on ROCm | 4-bit/QLoRA errors on AMD | reinstalls a multi-backend build |
| RDNA4 + ROCm 6 | rocBLAS/rocBLASLt failures on RX 9000 | tells you ROCm 7.x is required, offers the Docker path |
| Wrong torch backend | GPU idle, CPU pegged | regenerates the right install plan |
| transformers too new | `AttributeError` at model init | re-pins via unsloth's own constraints |
| Python 3.14+ / no venv | assorted breakage | creates a 3.13 uv venv |

## Per-platform reality check

| Platform | Training | Inference | Notes |
|---|---|---|---|
| NVIDIA + Linux/WSL/Windows | ✅ | ✅ | best-supported; CUDA 12.4+ |
| AMD + Linux/WSL2 | ✅ | ✅ | RDNA4 (RX 9070 XT/XTX) needs **ROCm 7.x** |
| AMD + native Windows | ❌ (no torch-ROCm wheels) | ✅ via llama.cpp/Ollama (ROCm 7.1.1+) | uft routes you to WSL2 or Docker |
| Intel Arc/Max | ✅ | ✅ (vLLM Linux-only) | official `[intel-gpu-…]` extra; Windows needs oneAPI 2025.2.1 |
| Apple Silicon | 🚧 upstream WIP | ✅ MLX | uft installs MLX + Unsloth Studio |
| CPU only | impractical | ✅ GGUF chat | |

## Context-length presets

`uft config` ships curated presets so you don't rediscover the settings: `balanced-2k` (7B QLoRA on 6–8 GB), `long-8k` (12–16 GB), `extended-32k-rope` (RoPE-scaled long context, 24 GB+), and `oom-rescue` (minimum-VRAM emergency profile). All use Unsloth's `use_gradient_checkpointing="unsloth"` mode, the single biggest VRAM saver.

## Container stack

`docker/` has ROCm, CUDA, and XPU images plus a compose file with the right device passthrough (`/dev/kfd` + `/dev/dri` for AMD, `nvidia` runtime for NVIDIA, `/dev/dri` for Intel). The ROCm image is the reliable answer to gfx1201 rocBLASLt lookup bugs — the kernels ship inside.

```sh
uft docker up --backend rocm     # or: docker compose --profile rocm up
```

Ports: `8888` Unsloth Studio, `7860` UFT dashboard.

## GUI

Two modes, one flag apart:

- `uft gui` — wraps **Unsloth Studio** (the official local web UI) so you get its full train/chat/export flow.
- `uft gui --dashboard` — the UFT dashboard (in progress): doctor panel, install-plan runner, config-preset editor, VRAM calculator, job launcher.

## Repo layout

```
uft/            the Python package (zero-dependency CLI)
  detect.py     OS/GPU/software probing (CUDA, ROCm gfx, XPU, MLX)
  fixes.py      the known-issue catalog
  doctor.py     diagnose + auto-fix
  installer.py  per-backend install plans
  presets.py    context-length / LoRA presets
  cli.py        the `uft` entrypoint
scripts/        curl|sh and irm|iex bootstraps
docker/         ROCm / CUDA / XPU images + compose
docs/           architecture and platform notes
```

## License

Apache-2.0
