"""Hardware / OS / software detection for the Unsloth Foundation Toolkit.

Pure standard library so `uft doctor` runs on a bare machine before anything
(torch, unsloth, rocm) is installed. Every probe fails soft: if a tool is
missing we record "unknown", never crash.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, asdict
from typing import Optional


# RDNA4 (Radeon RX 9000 series) compute archs. These need ROCm 7.x.
RDNA4_GFX = {"gfx1200", "gfx1201"}
# gfx -> friendly name (best effort, extend freely).
GFX_NAMES = {
    "gfx1201": "RDNA4 (RX 9070 / 9070 XT / 9070 XTX)",
    "gfx1200": "RDNA4 (RX 9060 XT)",
    "gfx1100": "RDNA3 (RX 7900 XTX / XT)",
    "gfx1101": "RDNA3 (RX 7800 / 7700)",
    "gfx1030": "RDNA2 (RX 6900 / 6800)",
    "gfx942": "CDNA3 (MI300)",
    "gfx90a": "CDNA2 (MI200)",
}


def _run(cmd: list[str], timeout: int = 15) -> Optional[str]:
    """Run a command, return stdout or None. Never raises."""
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, *cmd[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return out.stdout if out.returncode == 0 else (out.stdout or out.stderr)
    except Exception:
        return None


@dataclass
class GpuInfo:
    vendor: str = "none"          # nvidia | amd | intel | apple | none
    name: str = ""
    arch: str = ""                # gfx1201 / cuda cap "8.9" / "apple-silicon"
    memory_mb: Optional[int] = None
    driver: str = ""
    is_rdna4: bool = False


@dataclass
class SoftwareInfo:
    python_version: str = ""
    python_ok: bool = False       # 3.11 <= v < 3.14
    python_exe: str = ""
    in_venv: bool = False
    uv: bool = False
    rocm_version: str = ""        # e.g. "7.2.3"
    cuda_version: str = ""        # e.g. "12.8"
    torch_version: str = ""
    torch_backend: str = ""       # rocm | cuda | cpu | ""
    unsloth_version: str = ""
    packages: dict = field(default_factory=dict)  # name -> version|"" (missing)


@dataclass
class SystemProfile:
    os: str = ""                  # Linux | Windows | Darwin
    os_release: str = ""
    is_wsl: bool = False
    arch: str = ""                # x86_64 | arm64 ...
    gpu: GpuInfo = field(default_factory=GpuInfo)
    software: SoftwareInfo = field(default_factory=SoftwareInfo)
    recommended_backend: str = "cpu"   # rocm | cuda | mlx | cpu

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# OS
# --------------------------------------------------------------------------- #
def detect_os() -> tuple[str, str, bool]:
    system = platform.system()  # Linux / Windows / Darwin
    release = platform.platform()
    is_wsl = False
    if system == "Linux":
        rel = platform.uname().release.lower()
        if "microsoft" in rel or "wsl" in rel:
            is_wsl = True
        # /proc check as backup
        try:
            with open("/proc/version", "r") as fh:
                if "microsoft" in fh.read().lower():
                    is_wsl = True
        except OSError:
            pass
    return system, release, is_wsl


# --------------------------------------------------------------------------- #
# Python / package probes
# --------------------------------------------------------------------------- #
def _pkg_version(name: str) -> str:
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return ""


def detect_software() -> SoftwareInfo:
    sw = SoftwareInfo()
    v = sys.version_info
    sw.python_version = f"{v.major}.{v.minor}.{v.micro}"
    sw.python_ok = (v.major == 3) and (11 <= v.minor < 14)
    sw.python_exe = sys.executable
    sw.in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    sw.uv = shutil.which("uv") is not None

    # ROCm version
    rocm = _run(["hipconfig", "--version"]) or ""
    m = re.search(r"(\d+\.\d+\.\d+)", rocm)
    if not m:
        # /opt/rocm/.info/version
        for p in ("/opt/rocm/.info/version", "/opt/rocm/.info/version-dev"):
            try:
                with open(p) as fh:
                    m = re.search(r"(\d+\.\d+\.\d+)", fh.read())
                    if m:
                        break
            except OSError:
                pass
    if m:
        sw.rocm_version = m.group(1)

    # CUDA version (from nvcc or nvidia-smi)
    nvcc = _run(["nvcc", "--version"]) or ""
    m = re.search(r"release (\d+\.\d+)", nvcc)
    if m:
        sw.cuda_version = m.group(1)

    # torch + backend
    sw.torch_version = _pkg_version("torch")
    if sw.torch_version:
        if "+rocm" in sw.torch_version or "rocm" in sw.torch_version:
            sw.torch_backend = "rocm"
        elif "+cu" in sw.torch_version or "cu1" in sw.torch_version:
            sw.torch_backend = "cuda"
        else:
            # ask torch directly, cheaply
            probe = _run([sys.executable, "-c",
                          "import torch,sys;"
                          "print('rocm' if getattr(torch.version,'hip',None) "
                          "else ('xpu' if (hasattr(torch,'xpu') and "
                          "torch.xpu.is_available()) "
                          "else ('cuda' if torch.version.cuda else 'cpu')))"])
            sw.torch_backend = (probe or "").strip() or "cpu"

    sw.unsloth_version = _pkg_version("unsloth")

    # Key ecosystem packages the doctor cares about.
    for pkg in ("unsloth_zoo", "transformers", "trl", "peft", "bitsandbytes",
                "xformers", "triton", "accelerate", "datasets", "vllm", "mlx",
                "mlx_lm", "flash_attn"):
        sw.packages[pkg] = _pkg_version(pkg)
    return sw


# --------------------------------------------------------------------------- #
# GPU probes
# --------------------------------------------------------------------------- #
def _detect_nvidia() -> Optional[GpuInfo]:
    out = _run(["nvidia-smi",
                "--query-gpu=name,memory.total,driver_version,compute_cap",
                "--format=csv,noheader,nounits"])
    if not out:
        return None
    line = out.strip().splitlines()[0]
    parts = [p.strip() for p in line.split(",")]
    g = GpuInfo(vendor="nvidia")
    if len(parts) >= 1:
        g.name = parts[0]
    if len(parts) >= 2 and parts[1].isdigit():
        g.memory_mb = int(parts[1])
    if len(parts) >= 3:
        g.driver = parts[2]
    if len(parts) >= 4:
        g.arch = parts[3]  # e.g. "8.9"
    return g


def _detect_amd() -> Optional[GpuInfo]:
    # rocminfo gives gfx target; rocm-smi gives name/vram.
    info = _run(["rocminfo"])
    gfx = ""
    if info:
        m = re.search(r"Name:\s+(gfx\d+[a-z]?)", info)
        if m:
            gfx = m.group(1)
    name = ""
    mem = None
    smi = _run(["rocm-smi", "--showproductname"])
    if smi:
        m = re.search(r"Card series:\s*(.+)", smi) or re.search(r"Card model:\s*(.+)", smi)
        if m:
            name = m.group(1).strip()
    vram = _run(["rocm-smi", "--showmeminfo", "vram"])
    if vram:
        m = re.search(r"Total.*?:\s*(\d+)", vram)
        if m:
            mem = int(m.group(1)) // (1024 * 1024)

    # Windows / no-rocminfo fallback: look for HIP or PCI vendor 0x1002.
    if not gfx and not name:
        if _windows_has_amd():
            g = GpuInfo(vendor="amd", name="AMD Radeon (detected via WMI)")
            return g
        # Linux lspci fallback
        lspci = _run(["lspci"])
        if lspci and re.search(r"VGA.*(AMD|ATI|Radeon)", lspci, re.I):
            return GpuInfo(vendor="amd", name="AMD Radeon (lspci)")
        return None

    g = GpuInfo(vendor="amd", name=name or "AMD Radeon", arch=gfx)
    g.memory_mb = mem
    g.is_rdna4 = gfx in RDNA4_GFX
    if gfx in GFX_NAMES:
        g.name = name or GFX_NAMES[gfx]
    return g


def _windows_has_amd() -> bool:
    if platform.system() != "Windows":
        return False
    out = _run(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController).Name"])
    return bool(out and re.search(r"AMD|Radeon", out, re.I))


def _detect_intel() -> Optional[GpuInfo]:
    """Intel Arc / Data Center Max / Ultra AIPC (XPU backend)."""
    # xpu-smi (Linux data center), then generic device listings.
    out = _run(["xpu-smi", "discovery"])
    if out and "Device Name" in out:
        m = re.search(r"Device Name:\s*(.+)", out)
        return GpuInfo(vendor="intel", name=(m.group(1).strip() if m else
                                             "Intel GPU"), arch="xpu")
    if platform.system() == "Windows":
        wmi = _run(["powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_VideoController).Name"])
        if wmi and re.search(r"Intel\s+(Arc|Data Center|Iris|Graphics)", wmi, re.I):
            m = re.search(r"(Intel[^\r\n]*)", wmi)
            name = m.group(1).strip() if m else "Intel GPU"
            # Integrated Iris/UHD isn't a training target; only flag Arc/Max/Ultra.
            if re.search(r"Arc|Data Center|Max|Ultra", name, re.I):
                return GpuInfo(vendor="intel", name=name, arch="xpu")
        return None
    lspci = _run(["lspci"])
    if lspci:
        m = re.search(r"(VGA|Display).*Intel.*(Arc|DG2|Battlemage|BMG|Xe)[^\n]*",
                      lspci, re.I)
        if m:
            return GpuInfo(vendor="intel", name=m.group(0).split(": ")[-1].strip(),
                           arch="xpu")
    return None


def _detect_apple() -> Optional[GpuInfo]:
    if platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"):
        chip = ""
        out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            chip = out.strip()
        return GpuInfo(vendor="apple", name=chip or "Apple Silicon",
                       arch="apple-silicon")
    return None


def detect_gpu() -> GpuInfo:
    for probe in (_detect_nvidia, _detect_amd, _detect_intel, _detect_apple):
        g = probe()
        if g:
            return g
    return GpuInfo(vendor="none", name="No discrete GPU detected")


# --------------------------------------------------------------------------- #
# Backend recommendation
# --------------------------------------------------------------------------- #
def recommend_backend(gpu: GpuInfo) -> str:
    if gpu.vendor == "nvidia":
        return "cuda"
    if gpu.vendor == "amd":
        return "rocm"
    if gpu.vendor == "intel":
        return "xpu"
    if gpu.vendor == "apple":
        return "mlx"
    return "cpu"


def profile() -> SystemProfile:
    system, release, is_wsl = detect_os()
    gpu = detect_gpu()
    sw = detect_software()
    return SystemProfile(
        os=system,
        os_release=release,
        is_wsl=is_wsl,
        arch=platform.machine(),
        gpu=gpu,
        software=sw,
        recommended_backend=recommend_backend(gpu),
    )


if __name__ == "__main__":
    import json
    print(json.dumps(profile().to_dict(), indent=2))
