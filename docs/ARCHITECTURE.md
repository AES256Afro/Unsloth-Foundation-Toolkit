# UFT Architecture & Roadmap

## Design principles

1. **The doctor must run on a bare machine.** `uft` has zero runtime dependencies — pure stdlib — so it works before torch, ROCm, or even a venv exists. That's why it can be the first thing a bootstrap script runs.
2. **Detection before prescription.** Every install plan and fix derives from a single `SystemProfile` produced by `detect.py`. New backends = new probe + new planner, nothing else changes.
3. **Dry-run by default.** `uft install` prints the plan; `--run` executes only steps marked `[auto]`, prompting per command. System-level things (ROCm drivers, WSL2, oneAPI) are always `[manual]` — we explain, we don't sudo behind your back.
4. **Encode community knowledge as data.** `fixes.py` is a catalog: id, check-predicate, severity, remedy. Adding a newly-discovered gotcha is a ~15-line PR.

## Backend matrix (July 2026)

| Backend | Detection | Key trap encoded |
|---|---|---|
| cuda | nvidia-smi (name, VRAM, compute cap) | Windows pip needs torch first |
| rocm | rocminfo gfx target, rocm-smi, lspci/WMI fallback | RDNA4 gfx1200/1201 → ROCm 7.x only; native-Windows training impossible → WSL2/Docker; gfx1201 rocBLASLt → use ROCm Docker image |
| xpu | xpu-smi, WMI (Arc/Max/Ultra), lspci | `[intel-gpu-torchXYZ]` extra; Windows needs oneAPI 2025.2.1 + level-zero SDK + long paths |
| mlx | Darwin + arm64 | inference only; training upstream-WIP |
| cpu | fallback | GGUF chat only |

## Roadmap

**v0.2 — dashboard GUI (`uft gui --dashboard`)**
FastAPI + single-page HTML (no build step), runs in the container on :7860. Panels: live doctor with re-scan; install-plan runner with streamed logs; config-preset editor with a VRAM calculator (model size × quant × seq len × batch → fits/doesn't); Unsloth Studio launcher; job runner for headless SFT with saved presets.

**v0.3 — recipes**
`uft run recipe.yaml`: dataset path + model + preset → training script generation (SFT/DPO/GRPO), with per-backend guards (e.g. refuse 4-bit on ROCm until bitsandbytes verifies).

**v0.4 — fleet & export**
GGUF/MLX export helpers post-training; push-to-HF; optional telemetry-free "fix feed" — a versioned JSON of new fixes the doctor can fetch so the catalog stays current without reinstalling.

## Suggested additions (open for discussion)

- **VRAM calculator** in doctor output: given detected VRAM, print the largest model/context combo per preset.
- **`uft bench`**: 60-second tokens/sec micro-benchmark to confirm the GPU is actually doing the work.
- **WSL2 auto-setup on Windows/AMD**: script the whole `wsl --install` → ROCm → uft chain.
- **Model downloader** with resume + hash check into the shared HF cache volume.
- **Context-length advisor**: parse a dataset, histogram token lengths, recommend `max_seq_length` instead of guessing.
- **Fix feed**: publish `fixes.json` from the repo so old installs learn new gotchas.

## Windows/AMD reality (why the plan looks the way it does)

Native Windows has no PyTorch+ROCm wheels, so training on an RX 9070-class card from Windows means WSL2 (real fix) or the ROCm container (fast fix). Native Windows *inference* is fine via llama.cpp/Ollama builds compiled against ROCm 7.1.1+ with Adrenalin 26.5.1+. The doctor says exactly this instead of letting users burn a weekend discovering it.
