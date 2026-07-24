"""`uft setup` — the handheld, resumable setup wizard.

Philosophy: detection IS the state. Every run re-profiles the machine,
figures out where you are on the path, and takes you to the next step.
Nothing to remember, nothing to undo — quit anytime, re-run `uft setup`
and it picks up exactly where reality says you are.

Steps it can run, it offers to run. Steps it can't (activating a venv in
your shell, installing a system driver), it prints as breadcrumbs and
tells you the exact command to come back with.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field

from . import detect, report
from .installer import build_plan
from .report import bold, dim, green, yellow, blue, red, rule


@dataclass
class WizStep:
    key: str
    title: str
    why: str = ""
    commands: list[str] = field(default_factory=list)
    runnable: bool = False        # wizard may execute it for the user
    breadcrumb: str = ""          # what to do & how to come back
    done: bool = False


# --------------------------------------------------------------------------- #
# Build the path for THIS machine, right now
# --------------------------------------------------------------------------- #
def build_path(profile) -> list[WizStep]:
    sw = profile.software
    steps: list[WizStep] = []

    # 1. uv
    steps.append(WizStep(
        key="uv", title="Install uv (package manager)",
        why="Fast installs and correct torch-backend resolution.",
        commands=(["curl -LsSf https://astral.sh/uv/install.sh | sh"]
                  if profile.os != "Windows"
                  else ["winget install --id=astral-sh.uv -e"]),
        runnable=True,
        done=sw.uv,
    ))

    # 2. right python inside a venv
    py_venv_ok = sw.python_ok and sw.in_venv
    activate = (r".\unsloth_env\Scripts\activate" if profile.os == "Windows"
                else "source unsloth_env/bin/activate")
    steps.append(WizStep(
        key="venv", title="Python 3.13 virtual environment",
        why=("Your Python is outside Unsloth's 3.11–3.13 window."
             if not sw.python_ok else
             "Keep Unsloth isolated from system Python."),
        commands=["uv venv unsloth_env --python 3.13"],
        runnable=True,
        breadcrumb=(f"I can create the venv, but only you can enter it.\n"
                    f"        Run:  {activate}\n"
                    f"        Then: python -m uft setup   (I'll pick up here)"),
        done=py_venv_ok,
    ))

    # 3. backend install steps (from the planner)
    plan = build_plan(profile)
    backend_done = bool(sw.unsloth_version) or (
        profile.recommended_backend == "mlx" and sw.packages.get("mlx"))
    for i, s in enumerate(plan.steps):
        if s.title.startswith(("Install uv", "Create + activate")):
            continue  # already covered above
        steps.append(WizStep(
            key=f"plan{i}", title=s.title, why=s.why,
            commands=s.commands,
            runnable=(not s.manual) and sw.in_venv,
            breadcrumb=s.note,
            done=backend_done and not s.manual,
        ))

    # 4. verify
    steps.append(WizStep(
        key="verify", title="Verify the stack",
        why="Prove torch sees your accelerator and unsloth imports.",
        commands=[_verify_cmd(profile)],
        runnable=sw.in_venv,
        done=False,
    ))
    return steps


def _verify_cmd(profile) -> str:
    b = profile.recommended_backend
    if b == "cuda":
        probe = "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('CUDA OK:', torch.cuda.get_device_name(0))"
    elif b == "rocm":
        probe = "import torch; assert torch.version.hip, 'not a ROCm torch'; assert torch.cuda.is_available(), 'GPU not visible'; print('ROCm OK:', torch.cuda.get_device_name(0))"
    elif b == "xpu":
        probe = "import torch; assert torch.xpu.is_available(), 'no XPU'; print('XPU OK, devices:', torch.xpu.device_count())"
    elif b == "mlx":
        probe = "import mlx.core as mx; print('MLX OK:', mx.default_device())"
    else:
        probe = "import torch; print('CPU torch OK:', torch.__version__)"
    return f'python -c "{probe}"'


# --------------------------------------------------------------------------- #
# The interactive loop
# --------------------------------------------------------------------------- #
def _crumbs(steps: list[WizStep], cur: int) -> str:
    parts = []
    for i, s in enumerate(steps):
        if s.done:
            parts.append(green("●"))
        elif i == cur:
            parts.append(yellow("◉"))
        else:
            parts.append(dim("○"))
    return " ".join(parts) + dim(f"   step {cur + 1} of {len(steps)}")


def run(yes: bool = False) -> int:
    profile = detect.profile()
    steps = build_path(profile)
    interactive = sys.stdin.isatty() and not yes

    print()
    print(rule("UFT GUIDED SETUP"))
    print(f"  {bold(profile.os)} / {profile.gpu.vendor} "
          f"{profile.gpu.name or ''} → backend "
          f"{green(profile.recommended_backend.upper())}")
    print()

    pending = [i for i, s in enumerate(steps) if not s.done]
    if not pending:
        print(green("  ✓ Everything on the path is done. Try `uft doctor` "
                    "for a final check, or `uft gui`.\n"))
        return 0

    for idx in pending:
        s = steps[idx]
        print(_crumbs(steps, idx))
        print(f"\n  {bold(s.title)}")
        if s.why:
            for line in report._wrap(s.why, 58):
                print("      " + dim(line))
        for c in s.commands:
            print("      " + blue("$ " + c))

        if not s.runnable:
            # Breadcrumb stop: hand over to the human, tell them how to resume.
            print()
            print(yellow("  ⚑ Your turn:"))
            bc = s.breadcrumb or ("Run the command(s) above, then re-run: "
                                  "uft setup")
            for line in bc.split("\n"):
                print("      " + line)
            print(dim("\n  (uft setup is resumable — it re-detects and "
                      "continues from here.)\n"))
            return 0

        if interactive:
            ans = input("\n  run this now? [Y/n/q] ").strip().lower()
            if ans == "q":
                print(dim("\n  Paused. Resume anytime: uft setup\n"))
                return 0
            if ans == "n":
                print(dim("  skipped — I'll re-check it next run.\n"))
                continue

        for c in s.commands:
            print(dim(f"\n  → {c}"))
            rc = subprocess.call(c, shell=True)
            if rc != 0:
                print(red(f"\n  ✗ That failed (exit {rc})."))
                print("      Run `uft doctor` for a diagnosis, fix, then "
                      "re-run `uft setup` — it resumes here.\n")
                return rc
        print(green("  ✓ done\n"))

        # A venv can only be *entered* by the user's own shell — hand over.
        if s.key == "venv" and s.breadcrumb:
            print(yellow("  ⚑ Your turn:"))
            for line in s.breadcrumb.split("\n"):
                print("      " + line)
            print()
            return 0

    print(rule())
    print(green("\n  ✓ Path complete. `uft doctor` for a final check; "
                "`uft config` for training presets; `uft gui` to launch.\n"))
    return 0
