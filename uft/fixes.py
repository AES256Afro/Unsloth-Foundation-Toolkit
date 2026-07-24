"""Known-issue catalog + remediations for the Unsloth Foundation Toolkit.

Each Fix declares:
  - detect(profile): return True if this problem is (likely) present.
  - severity: "error" | "warn" | "info"
  - remedy commands / guidance.

The doctor runs every Fix against the detected profile and reports matches.
`uft doctor --fix` will offer to run the auto-runnable remedies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .detect import SystemProfile


@dataclass
class Finding:
    id: str
    title: str
    severity: str            # error | warn | info | ok
    detail: str
    remedy: list[str] = field(default_factory=list)
    auto: bool = False       # remedy is safe to auto-run in current venv


@dataclass
class Fix:
    id: str
    title: str
    severity: str
    check: Callable[[SystemProfile], bool]
    detail: str
    remedy: Callable[[SystemProfile], list[str]] = lambda p: []
    auto: bool = False


def _pkg(profile: SystemProfile, name: str) -> str:
    return profile.software.packages.get(name, "")


# --------------------------------------------------------------------------- #
# Fix catalog
# --------------------------------------------------------------------------- #
FIXES: list[Fix] = [

    Fix(
        id="python-version",
        title="Python version outside Unsloth's supported range",
        severity="error",
        check=lambda p: not p.software.python_ok,
        detail="Unsloth supports Python 3.11–3.13 (not 3.14+). You are on "
               "a version outside that window; create a 3.13 venv with uv.",
        remedy=lambda p: ["uv venv unsloth_env --python 3.13"],
    ),

    Fix(
        id="no-venv",
        title="Not running inside a virtual environment",
        severity="warn",
        check=lambda p: not p.software.in_venv,
        detail="Installing Unsloth into system Python risks breaking other "
               "tools and version conflicts. Use an isolated venv.",
        remedy=lambda p: ["uv venv unsloth_env --python 3.13"],
    ),

    Fix(
        id="triton-missing",
        title="Triton not installed",
        severity="error",
        check=lambda p: bool(p.software.torch_version) and not _pkg(p, "triton"),
        detail="Unsloth's fused kernels require Triton. `ModuleNotFoundError: "
               "No module named 'triton'` is the classic symptom.",
        remedy=lambda p: (
            ["uv pip install triton"] if p.os != "Windows"
            else ["uv pip install triton-windows"]),
        auto=True,
    ),

    Fix(
        id="xformers-cuda-on-amd",
        title="xformers present on an AMD/ROCm system",
        severity="warn",
        check=lambda p: p.recommended_backend in ("rocm", "xpu")
                        and bool(_pkg(p, "xformers")),
        detail="Prebuilt xformers is CUDA-only and its C++/CUDA extension will "
               "fail to load on ROCm/XPU ('xFormers can't load C++/CUDA "
               "extensions'). Unsloth uses Triton/CK attention on AMD/Intel.",
        remedy=lambda p: ["uv pip uninstall xformers"],
        auto=True,
    ),

    Fix(
        id="bitsandbytes-rocm",
        title="bitsandbytes may be the CUDA-only build on ROCm",
        severity="warn",
        check=lambda p: p.recommended_backend == "rocm" and bool(_pkg(p, "bitsandbytes")),
        detail="4-bit / QLoRA needs a ROCm-capable bitsandbytes. The default "
               "PyPI wheel is CUDA-only and 4-bit will error on AMD.",
        remedy=lambda p: [
            "uv pip install --force-reinstall "
            "'bitsandbytes>=0.44'  # multi-backend build with ROCm support",
        ],
    ),

    Fix(
        id="rdna4-rocm6",
        title="RDNA4 GPU with a ROCm version older than 7.x",
        severity="error",
        check=lambda p: (p.gpu.is_rdna4 and p.software.rocm_version
                         and int(p.software.rocm_version.split(".")[0]) < 7),
        detail="gfx1200/gfx1201 (RX 9000 series) is only supported by ROCm "
               "7.x. Your ROCm is older and will fail at runtime "
               "(rocBLAS/rocBLASLt errors).",
        remedy=lambda p: [
            "# Upgrade to ROCm 7.2.x (Linux) — see: uft install --backend rocm",
        ],
    ),

    Fix(
        id="torch-backend-mismatch",
        title="Installed torch backend doesn't match your GPU",
        severity="error",
        check=lambda p: (
            bool(p.software.torch_backend)
            and p.recommended_backend in ("cuda", "rocm", "xpu")
            and p.software.torch_backend != p.recommended_backend
            and p.software.torch_backend != "cpu"),
        detail="Your torch is built for a different accelerator than your GPU "
               "vendor. Reinstall torch for the correct backend.",
        remedy=lambda p: ["# See: uft install --backend " + p.recommended_backend],
    ),

    Fix(
        id="torch-cpu-on-gpu",
        title="CPU-only torch installed but a GPU is present",
        severity="warn",
        check=lambda p: (p.software.torch_backend == "cpu"
                         and p.gpu.vendor in ("nvidia", "amd", "intel")),
        detail="You have a GPU but a CPU build of torch — training will not use "
               "the GPU. Reinstall the accelerated build.",
        remedy=lambda p: ["# See: uft install --backend " + p.recommended_backend],
    ),

    Fix(
        id="transformers-mismatch",
        title="transformers version may be incompatible with Unsloth",
        severity="warn",
        check=lambda p: bool(_pkg(p, "transformers")) and bool(p.software.unsloth_version),
        detail="Unsloth pins tight against specific transformers releases; a "
               "too-new transformers causes AttributeError at model init "
               "(e.g. the gpt-oss / 4.57.x class of bugs). If you see init "
               "errors, pin transformers to the version Unsloth requires.",
        remedy=lambda p: [
            "uv pip install --upgrade unsloth unsloth_zoo  "
            "# let Unsloth pull its matching transformers",
        ],
    ),

    Fix(
        id="mac-training",
        title="Fine-tuning attempted on Apple Silicon",
        severity="info",
        check=lambda p: p.gpu.vendor == "apple",
        detail="MLX inference works on this Mac; training/fine-tuning is still "
               "in development upstream. Use Linux+GPU or cloud for training.",
        remedy=lambda p: [],
    ),

    Fix(
        id="unsloth-missing",
        title="Unsloth not yet installed",
        severity="info",
        check=lambda p: not p.software.unsloth_version,
        detail="Run `uft install` to generate and apply the correct install "
               "plan for your detected backend.",
        remedy=lambda p: ["uft install"],
    ),
]


def run_fixes(profile: SystemProfile) -> list[Finding]:
    findings: list[Finding] = []
    for fx in FIXES:
        try:
            hit = bool(fx.check(profile))
        except Exception:
            hit = False
        if hit:
            findings.append(Finding(
                id=fx.id, title=fx.title, severity=fx.severity,
                detail=fx.detail, remedy=fx.remedy(profile), auto=fx.auto))
    return findings
