#!/usr/bin/env python3
"""Collect a JSON-serializable hardware and software snapshot.

Uses only the Python standard library so it can run before any Conda environment exists.
Works on macOS/Linux and degrades gracefully when NVIDIA tools are absent.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Dict, List, Optional


PACKAGES = (
    "torch",
    "transformers",
    "accelerate",
    "datasets",
    "huggingface-hub",
    "safetensors",
    "sglang",
    "loopvq-sglang",
    "lm-eval",
    "evalplus",
    "math-verify",
    "triton",
    "flashinfer-python",
    "wandb",
    "numpy",
    "pandas",
    "pyarrow",
    "jsonschema",
    "PyYAML",
)


def _run(command: List[str], timeout: int = 10) -> Optional[str]:
    try:
        proc = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    output = (proc.stdout or "").strip()
    if proc.returncode != 0:
        return output or None
    return output or None


def _command_version(command: str, args: List[str]) -> Optional[str]:
    output = _run([command, *args])
    if not output:
        return None
    return output.splitlines()[0].strip()


def _package_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _read_text(path: str) -> Optional[str]:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _total_ram_bytes() -> Optional[int]:
    # Linux
    meminfo = _read_text("/proc/meminfo")
    if meminfo:
        match = re.search(r"^MemTotal:\s+(\d+)\s+kB$", meminfo, re.MULTILINE)
        if match:
            return int(match.group(1)) * 1024
    # macOS
    value = _run(["sysctl", "-n", "hw.memsize"])
    if value and value.isdigit():
        return int(value)
    return None


def _cpu_model() -> Optional[str]:
    cpuinfo = _read_text("/proc/cpuinfo")
    if cpuinfo:
        match = re.search(r"^model name\s*:\s*(.+)$", cpuinfo, re.MULTILINE)
        if match:
            return match.group(1).strip()
    if sys.platform == "darwin":
        return _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return platform.processor() or None


def _nvidia_gpus() -> Dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"available": False, "reason": "nvidia-smi not found", "gpus": []}

    listing = _run([smi, "-L"])
    header = _run([smi])
    cuda_version = None
    driver_version = None
    if header:
        match = re.search(r"CUDA Version:\s*([0-9.]+)", header)
        if match:
            cuda_version = match.group(1)
        match = re.search(r"Driver Version:\s*([0-9.]+)", header)
        if match:
            driver_version = match.group(1)

    raw = _run(
        [
            smi,
            "--query-gpu=index,name,uuid,memory.total,memory.used,memory.free,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    gpus: List[Dict[str, Any]] = []
    if raw:
        for line in raw.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) < 8:
                continue
            try:
                memory_total_mb = int(float(parts[3]))
                memory_used_mb = int(float(parts[4]))
                memory_free_mb = int(float(parts[5]))
            except ValueError:
                memory_total_mb = memory_used_mb = memory_free_mb = None
            gpus.append(
                {
                    "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                    "name": parts[1],
                    "uuid": parts[2],
                    "memory_total_mb": memory_total_mb,
                    "memory_used_mb": memory_used_mb,
                    "memory_free_mb": memory_free_mb,
                    "driver_version": parts[6],
                    "compute_capability": parts[7],
                    "cuda_version_reported_by_driver": cuda_version,
                }
            )
    return {
        "available": bool(gpus),
        "reason": None if gpus else "nvidia-smi returned no GPUs",
        "listing": listing,
        "driver_version": driver_version,
        "cuda_version_reported_by_driver": cuda_version,
        "gpus": gpus,
    }


def collect_hardware(root: Optional[Path] = None) -> Dict[str, Any]:
    root = (root or Path(__file__).resolve().parents[1]).resolve()
    usage = shutil.disk_usage(root)
    uname = platform.uname()
    nvidia = _nvidia_gpus()
    packages = {name: _package_version(name) for name in PACKAGES}

    try:
        import torch  # type: ignore

        torch_runtime = {
            "torch_version": getattr(torch, "__version__", None),
            "torch_cuda_version": getattr(torch.version, "cuda", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "mps_available": bool(
                hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
            ),
        }
    except Exception as exc:  # ImportError or broken install
        torch_runtime = {
            "torch_version": None,
            "torch_cuda_version": None,
            "cuda_available": False,
            "cuda_device_count": 0,
            "mps_available": False,
            "import_error": f"{type(exc).__name__}: {exc}",
        }

    return {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "platform": {
            "system": uname.system,
            "release": uname.release,
            "version": uname.version,
            "machine": uname.machine,
            "mac_ver": platform.mac_ver()[0] or None,
            "linux_distribution": _linux_distribution(),
        },
        "cpu": {
            "model": _cpu_model(),
            "logical_cores": os.cpu_count(),
            "architecture": platform.machine(),
        },
        "memory": {
            "total_bytes": _total_ram_bytes(),
            "total_gib": _gib(_total_ram_bytes()),
        },
        "disk": {
            "path": str(root),
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
            "total_gib": _gib(usage.total),
            "free_gib": _gib(usage.free),
        },
        "nvidia": nvidia,
        "torch_runtime": torch_runtime,
        "toolchain": {
            "python": sys.version.replace("\n", " "),
            "python_executable": sys.executable,
            "git": _command_version("git", ["--version"]),
            "conda": _command_version("conda", ["--version"]),
            "mamba": _command_version("mamba", ["--version"]),
            "uv": _command_version("uv", ["--version"]),
            "docker": _command_version("docker", ["--version"]),
            "hf": _command_version("hf", ["--version"]),
            "huggingface_cli": _command_version("huggingface-cli", ["--version"]),
            "nvidia_smi": _command_version("nvidia-smi", ["--version"]),
        },
        "packages": packages,
    }


def _linux_distribution() -> Optional[str]:
    text = _read_text("/etc/os-release")
    if not text:
        return None
    values: Dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key] = value.strip().strip('"')
    return values.get("PRETTY_NAME") or values.get("NAME")


def _gib(value: Optional[int]) -> Optional[float]:
    if value is None:
        return None
    return round(value / (1024**3), 2)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Write JSON to this path instead of stdout")
    args = parser.parse_args()
    data = collect_hardware()
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
