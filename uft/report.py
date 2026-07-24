"""Terminal rendering — no third-party deps, ANSI colors with graceful
fallback when stdout isn't a TTY (or NO_COLOR is set)."""
from __future__ import annotations

import os
import sys

from .detect import SystemProfile
from .fixes import Finding
from .installer import Plan


_USE_COLOR = sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _c(code: str, text: str) -> str:
    if not _USE_COLOR:
        return text
    return f"\033[{code}m{text}\033[0m"


def bold(t): return _c("1", t)
def dim(t): return _c("2", t)
def red(t): return _c("31", t)
def green(t): return _c("32", t)
def yellow(t): return _c("33", t)
def blue(t): return _c("36", t)


SEV_STYLE = {
    "error": lambda t: red("✗ " + t),
    "warn": lambda t: yellow("▲ " + t),
    "info": lambda t: blue("ℹ " + t),
    "ok": lambda t: green("✓ " + t),
}


def rule(label: str = "") -> str:
    line = "─" * 62
    return dim(line) if not label else dim(f"── {label} " + "─" * (58 - len(label)))


def render_profile(p: SystemProfile) -> str:
    sw, g = p.software, p.gpu
    out = [rule("SYSTEM")]
    wsl = " (WSL2)" if p.is_wsl else ""
    out.append(f"  OS          {bold(p.os)}{wsl}   arch {p.arch}")
    pyc = green if sw.python_ok else red
    out.append(f"  Python      {pyc(sw.python_version)}"
               f"   venv={'yes' if sw.in_venv else 'no'}   uv={'yes' if sw.uv else 'no'}")
    out.append(rule("GPU"))
    vcolor = green if g.vendor in ("nvidia", "amd", "apple") else dim
    out.append(f"  Vendor      {vcolor(g.vendor)}")
    out.append(f"  Device      {g.name or '—'}")
    if g.arch:
        tag = "  ← RDNA4, needs ROCm 7.x" if g.is_rdna4 else ""
        out.append(f"  Arch        {g.arch}{yellow(tag)}")
    if g.memory_mb:
        out.append(f"  VRAM        {g.memory_mb} MB")
    out.append(rule("SOFTWARE"))
    out.append(f"  ROCm        {sw.rocm_version or dim('not found')}")
    out.append(f"  CUDA        {sw.cuda_version or dim('not found')}")
    tb = sw.torch_backend or dim("—")
    out.append(f"  torch       {sw.torch_version or dim('not installed')}  [{tb}]")
    out.append(f"  unsloth     {sw.unsloth_version or dim('not installed')}")
    pkgs = ", ".join(f"{k}={v}" for k, v in sw.packages.items() if v) or dim("none")
    out.append(f"  packages    {pkgs}")
    out.append("")
    out.append(f"  {bold('Recommended backend:')} "
               f"{green(p.recommended_backend.upper())}")
    return "\n".join(out)


def render_findings(findings: list[Finding]) -> str:
    if not findings:
        return green("\n  ✓ No issues detected. You look ready to fine-tune.\n")
    errs = sum(1 for f in findings if f.severity == "error")
    warns = sum(1 for f in findings if f.severity == "warn")
    out = [rule("DIAGNOSIS"),
           f"  {red(str(errs)+' error(s)')}, "
           f"{yellow(str(warns)+' warning(s)')}, "
           f"{len(findings)-errs-warns} info\n"]
    for f in findings:
        style = SEV_STYLE.get(f.severity, lambda t: t)
        out.append("  " + style(bold(f.title)))
        for line in _wrap(f.detail, 58):
            out.append("      " + dim(line))
        for cmd in f.remedy:
            mark = green("fix") if f.auto else blue("do")
            out.append(f"      {mark} {cmd}")
        out.append("")
    return "\n".join(out)


def render_plan(plan: Plan) -> str:
    out = [rule(f"INSTALL PLAN — {plan.backend.upper()}"),
           "  " + bold(plan.summary), ""]
    for i, s in enumerate(plan.steps, 1):
        badge = dim("[manual]") if s.manual else green("[auto]")
        out.append(f"  {bold(str(i)+'.')} {s.title}  {badge}")
        if s.why:
            for line in _wrap(s.why, 58):
                out.append("      " + dim(line))
        for c in s.commands:
            out.append("      " + blue("$ " + c))
        if s.note:
            for line in _wrap("note: " + s.note, 58):
                out.append("      " + yellow(line))
        out.append("")
    if plan.warnings:
        out.append(rule("WARNINGS"))
        for w in plan.warnings:
            for j, line in enumerate(_wrap(w, 58)):
                out.append(("  " + yellow("▲ ") if j == 0 else "      ") + line)
            out.append("")
    return "\n".join(out)


def _wrap(text: str, width: int) -> list[str]:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    if cur:
        lines.append(cur)
    return lines
