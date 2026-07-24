"""Install-plan generation for the Unsloth Foundation Toolkit.

Given a detected SystemProfile, produce an ordered, explained list of steps
for the correct backend. Nothing here runs automatically unless the caller
asks (`execute=True`); by default `uft install` prints a dry-run plan so the
user sees exactly what will touch their machine.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Optional

from .detect import SystemProfile


@dataclass
class Step:
    title: str
    why: str = ""
    commands: list[str] = field(default_factory=list)
    manual: bool = False          # true = we won't/can't auto-run it
    note: str = ""


@dataclass
class Plan:
    backend: str
    summary: str
    steps: list[Step] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _ensure_uv(profile: SystemProfile) -> Step:
    if profile.os == "Windows":
        cmds = ["winget install --id=astral-sh.uv -e"]
    else:
        cmds = ["curl -LsSf https://astral.sh/uv/install.sh | sh"]
    return Step(
        title="Install uv (fast Python package manager)",
        why="Unsloth's own docs recommend uv; it resolves the torch backend "
            "wheel correctly and is far faster than pip.",
        commands=cmds,
        manual=profile.software.uv,  # skip-run if already present
        note="Already installed." if profile.software.uv else "",
    )


def _venv_steps(profile: SystemProfile) -> Step:
    if profile.os == "Windows":
        activate = r".\unsloth_env\Scripts\activate"
    else:
        activate = "source unsloth_env/bin/activate"
    return Step(
        title="Create + activate a Python 3.13 venv",
        why="Isolates Unsloth from system Python. 3.13 is supported and fast.",
        commands=["uv venv unsloth_env --python 3.13", activate],
    )


# --------------------------------------------------------------------------- #
# per-backend plans
# --------------------------------------------------------------------------- #
def _plan_cuda(profile: SystemProfile) -> Plan:
    p = Plan(backend="cuda",
             summary="NVIDIA CUDA path — the best-supported Unsloth target.")
    p.steps.append(_ensure_uv(profile))
    p.steps.append(_venv_steps(profile))
    p.steps.append(Step(
        title="Install Unsloth with auto torch backend",
        why="`--torch-backend=auto` picks the right CUDA wheel (cu121/cu124/"
            "cu128) for your driver.",
        commands=["uv pip install unsloth --torch-backend=auto"],
    ))
    if profile.os == "Windows":
        p.warnings.append(
            "Windows: `pip install unsloth` only works if PyTorch is already "
            "installed. The uv path above handles this; if you fall back to "
            "pip, install torch first.")
    return p


def _plan_rocm(profile: SystemProfile) -> Plan:
    gpu = profile.gpu
    p = Plan(backend="rocm",
             summary=f"AMD ROCm path for {gpu.name or 'AMD GPU'}"
                     f"{' [' + gpu.arch + ']' if gpu.arch else ''}.")

    rdna4 = gpu.is_rdna4 or gpu.arch in ("gfx1200", "gfx1201")

    # ---- Windows AMD: the important, non-obvious case -------------------- #
    if profile.os == "Windows" and not profile.is_wsl:
        p.summary += "  (Windows native)"
        p.warnings.append(
            "There are NO native-Windows PyTorch+ROCm wheels yet, so Unsloth "
            "TRAINING cannot run on native Windows with an AMD GPU. Two real "
            "options below.")
        p.steps.append(Step(
            title="Recommended: install WSL2 + Ubuntu, then run the Linux path",
            why="WSL2 gives you a real Linux ROCm stack where PyTorch wheels "
                "exist. This is the supported way to train on AMD from Windows.",
            commands=["wsl --install -d Ubuntu-24.04"],
            manual=True,
            note="After Ubuntu is up, re-run `uft doctor` inside WSL — it will "
                 "detect ROCm and give the Linux plan.",
        ))
        p.steps.append(Step(
            title="Alternative: use the ROCm Docker image (Linux container)",
            why="Ships a known-good ROCm + PyTorch stack; avoids gfx1201 "
                "rocBLASLt lookup bugs on the host.",
            commands=["uft docker up --backend rocm"],
            manual=True,
        ))
        if rdna4:
            p.warnings.append(
                "For native Windows INFERENCE only (llama.cpp / Ollama), your "
                "gfx1201 needs ROCm 7.1.1+ and AMD Adrenalin 26.5.1+; stock "
                "builds ship ROCm 6 and won't initialize.")
        return p

    # ---- Linux / WSL2 AMD ----------------------------------------------- #
    if rdna4:
        p.warnings.append(
            "RDNA4 (gfx1201) requires ROCm 7.x. ROCm 6.x does NOT support this "
            "architecture and will fail at runtime.")
    rocm_series = "7.2" if rdna4 else "6.3"

    if not profile.software.rocm_version:
        p.steps.append(Step(
            title=f"Install ROCm {rocm_series}.x (system driver stack)",
            why="Provides HIP, rocBLAS and the kernel driver PyTorch links "
                "against.",
            commands=[
                f"wget https://repo.radeon.com/amdgpu-install/{rocm_series}.3/"
                "ubuntu/noble/amdgpu-install_"
                f"{rocm_series.replace('.', '')}03-1_all.deb",
                "sudo apt install ./amdgpu-install_*.deb && sudo apt update",
                "sudo amdgpu-install --usecase=rocm --no-dkms",
                "sudo usermod -a -G render,video $USER   # then reboot",
            ],
            manual=True,
            note="Version/URL move fast — confirm the current .deb at "
                 "repo.radeon.com/amdgpu-install before running.",
        ))
    else:
        p.steps.append(Step(
            title=f"ROCm {profile.software.rocm_version} already installed",
            why="", commands=[], manual=True,
            note="Good. Ensure it is 7.x if you are on RDNA4."))

    p.steps.append(_ensure_uv(profile))
    p.steps.append(_venv_steps(profile))

    torch_index = "rocm6.3" if not rdna4 else "rocm6.3"  # see note
    p.steps.append(Step(
        title="Install PyTorch (ROCm build)",
        why="ROCm torch wheels are published per ROCm-series index URL.",
        commands=[
            "uv pip install torch torchvision torchaudio "
            f"--index-url https://download.pytorch.org/whl/{torch_index}",
        ],
        note="If gfx1201 wheels for your ROCm 7.x aren't on the stable index "
             "yet, use the ROCm Docker image (`uft docker up --backend rocm`) "
             "which bundles a matching build.",
    ))
    p.steps.append(Step(
        title="Install Unsloth (no deps override for AMD)",
        why="Avoids pulling CUDA-only xformers; Unsloth uses Triton/CK flash "
            "attention on ROCm.",
        commands=["uv pip install unsloth unsloth_zoo",
                  "uft doctor --fix   # apply AMD-specific bitsandbytes/triton fixes"],
    ))
    if rdna4:
        p.warnings.append(
            "If you hit 'rocBLASLt lookup failure' on gfx1201, the reliable "
            "fix is the official ROCm Docker image, not "
            "HSA_OVERRIDE_GFX_VERSION (which is unreliable for this arch).")
    return p


def _plan_xpu(profile: SystemProfile) -> Plan:
    p = Plan(backend="xpu",
             summary=f"Intel GPU path ({profile.gpu.name or 'Intel Arc/Max'}) "
                     "— officially supported by Unsloth via torch XPU.")
    p.steps.append(Step(
        title="Install the latest Intel Graphics driver",
        why="XPU needs a current driver (and on Windows, oneAPI runtime).",
        commands=[],
        manual=True,
        note="Windows 11: also install Intel oneAPI Base Toolkit 2025.2.1 and "
             "enable long-path support in the registry.",
    ))
    p.steps.append(_ensure_uv(profile))
    p.steps.append(_venv_steps(profile))
    p.steps.append(Step(
        title="Install Unsloth with the official Intel GPU extra",
        why="Unsloth ships an intel-gpu extra that pulls the matching torch "
            "XPU build and deps.",
        commands=[
            "git clone https://github.com/unslothai/unsloth.git && cd unsloth",
            "uv pip install '.[intel-gpu-torch290]'",
        ],
        note="Extra name tracks the torch version (torch290 = torch 2.9.0); "
             "check unsloth.ai/docs/get-started/install/intel for the current tag.",
    ))
    p.steps.append(Step(
        title="Verify XPU is visible to torch",
        commands=[
            "python -c \"import torch; print('XPU:', torch.xpu.is_available(), "
            "torch.xpu.device_count())\"",
        ],
    ))
    if profile.os == "Windows":
        p.warnings.append(
            "Windows/Intel: needs oneAPI Base Toolkit 2025.2.1, the "
            "level-zero SDK, and registry long-path support. Linux (Ubuntu "
            "22.04+) is the smoother ride; vLLM inference is Linux-only.")
    return p


def _plan_mlx(profile: SystemProfile) -> Plan:
    p = Plan(backend="mlx",
             summary=f"Apple Silicon path ({profile.gpu.name}).")
    p.warnings.append(
        "On Mac, Unsloth supports MLX INFERENCE (chat / run GGUF & MLX "
        "models). Training/fine-tuning on Apple Silicon is still in "
        "development upstream — for real fine-tuning use a Linux+GPU box or "
        "the cloud.")
    p.steps.append(_ensure_uv(profile))
    p.steps.append(_venv_steps(profile))
    p.steps.append(Step(
        title="Install MLX + Unsloth Studio (inference)",
        why="MLX is Apple's array framework; mlx-lm runs LLMs on the Neural "
            "Engine / GPU.",
        commands=[
            "uv pip install mlx mlx-lm",
            "curl -fsSL https://unsloth.ai/install.sh | sh   # Unsloth Studio UI",
        ],
    ))
    return p


def _plan_cpu(profile: SystemProfile) -> Plan:
    p = Plan(backend="cpu",
             summary="No supported training GPU detected — CPU inference only.")
    p.warnings.append(
        "CPU can chat with GGUF models and run Data Recipes, but fine-tuning "
        "will be impractically slow. Attach an NVIDIA/AMD GPU or use cloud.")
    p.steps.append(_ensure_uv(profile))
    p.steps.append(_venv_steps(profile))
    p.steps.append(Step(
        title="Install CPU torch + Unsloth (inference)",
        commands=[
            "uv pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu",
            "uv pip install unsloth unsloth_zoo",
        ],
    ))
    return p


PLANNERS = {
    "cuda": _plan_cuda,
    "rocm": _plan_rocm,
    "xpu": _plan_xpu,
    "mlx": _plan_mlx,
    "cpu": _plan_cpu,
}


def build_plan(profile: SystemProfile, backend: Optional[str] = None) -> Plan:
    backend = backend or profile.recommended_backend
    return PLANNERS.get(backend, _plan_cpu)(profile)


def execute_plan(plan: Plan, yes: bool = False) -> int:
    """Run the auto-runnable steps. Returns exit code (0 ok)."""
    for step in plan.steps:
        if step.manual or not step.commands:
            continue
        for cmd in step.commands:
            if cmd.startswith("uft "):
                continue  # self-referential helper lines are guidance, skip
            print(f"\n$ {cmd}")
            if not yes:
                ans = input("  run this? [y/N] ").strip().lower()
                if ans != "y":
                    print("  skipped.")
                    continue
            rc = subprocess.call(cmd, shell=True)
            if rc != 0:
                print(f"  ! command failed (exit {rc}). Stopping.")
                return rc
    return 0
