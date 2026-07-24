"""The doctor: profile the machine, diagnose, optionally apply auto-fixes."""
from __future__ import annotations

import subprocess
import sys

from . import detect, report
from .fixes import run_fixes, Finding


def diagnose():
    profile = detect.profile()
    findings = run_fixes(profile)
    return profile, findings


def worst_severity(findings: list[Finding]) -> str:
    order = {"error": 3, "warn": 2, "info": 1, "ok": 0}
    return max((f.severity for f in findings), key=lambda s: order.get(s, 0),
              default="ok")


def _next_action(findings: list[Finding]) -> str:
    """The one command to run next: worst finding first, remedy first line."""
    for sev in ("error", "warn", "info"):
        for f in findings:
            if f.severity == sev and f.remedy:
                cmd = f.remedy[0].split("#")[0].strip()
                if cmd:
                    return cmd
    return ""


def apply_auto_fixes(findings: list[Finding], yes: bool = False) -> int:
    auto = [f for f in findings if f.auto and f.remedy]
    if not auto:
        print("\nNo auto-runnable fixes for this machine.")
        return 0
    print("\nAuto-runnable fixes:")
    for f in auto:
        for cmd in f.remedy:
            if cmd.strip().startswith("#") or cmd.startswith("uft "):
                continue
            print(f"\n$ {cmd}")
            if not yes:
                if input("  run? [y/N] ").strip().lower() != "y":
                    print("  skipped.")
                    continue
            rc = subprocess.call(cmd, shell=True)
            if rc != 0:
                print(f"  ! failed (exit {rc})")
    return 0


def run(as_json: bool = False, fix: bool = False, yes: bool = False) -> int:
    profile, findings = diagnose()
    if as_json:
        import json
        print(json.dumps({
            "profile": profile.to_dict(),
            "findings": [f.__dict__ for f in findings],
        }, indent=2))
        return 0 if worst_severity(findings) != "error" else 1

    print()
    print(report.render_profile(profile))
    print(report.render_findings(findings))

    # Breadcrumb: always tell the user the single next thing to do.
    nxt = _next_action(findings)
    if nxt:
        print(report.rule())
        print(f"  {report.bold('→ Next:')} {nxt}")
        print(report.dim("    (or just run `uft setup` and I'll walk you "
                         "through the whole path)\n"))

    if fix:
        apply_auto_fixes(findings, yes=yes)

    return 1 if worst_severity(findings) == "error" else 0
