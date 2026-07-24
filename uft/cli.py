"""`uft` command-line entrypoint.

Subcommands:
  uft setup                               guided, resumable setup wizard
  uft doctor [--json] [--fix] [--yes]     diagnose the machine
  uft install [--backend B] [--run]       show/apply the correct install plan
  uft config  [--preset P] [--model M]    emit a training config (context presets)
  uft docker  up|build [--backend B]      run/build the containerized stack
  uft gui     [--studio|--dashboard]      launch a GUI (Studio wrap or our own)
  uft info                                one-line environment summary
"""
from __future__ import annotations

import argparse
import json
import sys


def _cmd_setup(args) -> int:
    from . import wizard
    return wizard.run(yes=args.yes)


def _cmd_doctor(args) -> int:
    from . import doctor
    return doctor.run(as_json=args.json, fix=args.fix, yes=args.yes)


def _cmd_install(args) -> int:
    from . import detect, installer, report
    profile = detect.profile()
    plan = installer.build_plan(profile, backend=args.backend)
    if args.json:
        print(json.dumps({"backend": plan.backend, "summary": plan.summary,
                          "steps": [s.__dict__ for s in plan.steps],
                          "warnings": plan.warnings}, indent=2))
        return 0
    print()
    print(report.render_plan(plan))
    if args.run:
        print(report.dim("Executing auto steps (manual steps are skipped)…")
              if hasattr(report, "dim") else "Executing…")
        return installer.execute_plan(plan, yes=args.yes)
    print(report.dim("Dry-run. Re-run with --run to execute the [auto] steps.")
          if hasattr(report, "dim") else
          "Dry-run. Re-run with --run to execute.")
    return 0


def _cmd_config(args) -> int:
    from . import detect, presets
    profile = detect.profile()
    cfg = presets.build_training_config(
        args.preset, profile.recommended_backend, args.model)
    text = json.dumps(cfg, indent=2)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.out}")
    else:
        print(text)
    return 0


def _cmd_docker(args) -> int:
    import subprocess
    from . import detect
    backend = args.backend or detect.profile().recommended_backend
    if backend not in ("rocm", "cuda"):
        print(f"Docker stack targets rocm/cuda; detected '{backend}'. "
              "Pass --backend rocm|cuda to override.")
        return 1
    compose = ["docker", "compose", "-f", "docker/docker-compose.yml"]
    profile_args = ["--profile", backend]
    if args.action == "build":
        cmd = compose + profile_args + ["build"]
    else:
        cmd = compose + profile_args + ["up"]
    print("$ " + " ".join(cmd))
    return subprocess.call(cmd)


def _cmd_gui(args) -> int:
    import subprocess
    if args.dashboard:
        print("Launching UFT dashboard (FastAPI) on http://localhost:7860 …")
        print("[stub] the dashboard app lands in a later build "
              "(uft/gui/). For now use --studio.")
        return 0
    # default: wrap Unsloth Studio
    print("Launching Unsloth Studio on http://localhost:8888 …")
    return subprocess.call(["unsloth", "studio", "-H", "0.0.0.0", "-p", "8888"])


def _cmd_info(args) -> int:
    from . import detect
    p = detect.profile()
    print(f"{p.os} {p.arch} | GPU: {p.gpu.vendor} {p.gpu.name} "
          f"{('['+p.gpu.arch+']') if p.gpu.arch else ''} | "
          f"backend: {p.recommended_backend} | "
          f"torch: {p.software.torch_version or 'none'} "
          f"| unsloth: {p.software.unsloth_version or 'none'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="uft",
        description="Unsloth Foundation Toolkit — cross-platform installer, "
                    "doctor, and config manager for Unsloth (NVIDIA/AMD/Apple).")
    sub = p.add_subparsers(dest="cmd", required=False)

    w = sub.add_parser("setup", help="guided, resumable setup wizard")
    w.add_argument("--yes", action="store_true", help="run without prompting")
    w.set_defaults(func=_cmd_setup)

    d = sub.add_parser("doctor", help="diagnose the machine")
    d.add_argument("--json", action="store_true")
    d.add_argument("--fix", action="store_true", help="offer to run auto-fixes")
    d.add_argument("--yes", action="store_true", help="don't prompt; run fixes")
    d.set_defaults(func=_cmd_doctor)

    i = sub.add_parser("install", help="show/apply the correct install plan")
    i.add_argument("--backend", choices=["rocm", "cuda", "xpu", "mlx", "cpu"],
                   help="override auto-detected backend")
    i.add_argument("--run", action="store_true", help="execute [auto] steps")
    i.add_argument("--yes", action="store_true")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=_cmd_install)

    c = sub.add_parser("config", help="emit a training config (context presets)")
    c.add_argument("--preset", default="balanced-2k",
                   choices=["balanced-2k", "long-8k", "extended-32k-rope",
                            "oom-rescue"])
    c.add_argument("--model", default="unsloth/llama-3.1-8b-bnb-4bit")
    c.add_argument("--out", help="write to a file instead of stdout")
    c.set_defaults(func=_cmd_config)

    k = sub.add_parser("docker", help="run/build the containerized stack")
    k.add_argument("action", choices=["up", "build"])
    k.add_argument("--backend", choices=["rocm", "cuda"])
    k.set_defaults(func=_cmd_docker)

    g = sub.add_parser("gui", help="launch a GUI")
    grp = g.add_mutually_exclusive_group()
    grp.add_argument("--studio", action="store_true",
                     help="wrap Unsloth Studio (default)")
    grp.add_argument("--dashboard", action="store_true",
                     help="our own UFT dashboard (later build)")
    g.set_defaults(func=_cmd_gui)

    s = sub.add_parser("info", help="one-line environment summary")
    s.set_defaults(func=_cmd_info)
    return p


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        # bare `uft` → the handheld path
        return _cmd_setup(argparse.Namespace(yes=False))
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
