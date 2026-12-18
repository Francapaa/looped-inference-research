"""Metadata and metrics helpers for locally reproducible experiment tracking.

Every run gets an isolated directory under results/raw/<run-id>/ containing:
  - config.json      exact experiment configuration
  - metadata.json    provenance, environment, model/dataset revisions, command, status
  - metrics.json     normalized metrics (null + status when not measured)
  - run.log          combined stdout/stderr
  - raw outputs written by the experiment command

W&B is optional and only used when run_experiment.py is called with --wandb.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from analysis.hardware import collect_hardware

REQUIRED_METADATA_FIELDS = (
    "run_id",
    "experiment",
    "config",
    "git",
    "upstreams",
    "model",
    "data",
    "seed",
    "recurrence",
    "loopcd",
    "loopvq",
    "early_exit",
    "environment",
    "execution",
    "status",
    "started_at_utc",
)

REQUIRED_METRIC_FIELDS = (
    "accuracy",
    "pass_at_1",
    "flops_per_generated_token",
    "peak_vram_mb",
    "prefill_latency_ms",
    "decode_latency_ms",
    "throughput_tok_s",
    "end_to_end_latency_s",
    "metric_status",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    tmp.replace(path)


def sha256_file(path: Path) -> Optional[str]:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run_git(root: Path, args: List[str]) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


def git_info(root: Path) -> Dict[str, Any]:
    commit = _run_git(root, ["rev-parse", "HEAD"])
    if not commit:
        return {"is_repo": False, "commit": None, "branch": None, "dirty": None, "dirty_files": []}
    status = _run_git(root, ["status", "--porcelain"]) or ""
    dirty_files = [line[3:] for line in status.splitlines() if line.strip()]
    return {
        "is_repo": True,
        "commit": commit,
        "short_commit": commit[:12],
        "branch": _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
    }


def load_upstreams(root: Path) -> Dict[str, Any]:
    path = root / "configs" / "upstreams.json"
    if not path.is_file():
        return {}
    return read_json(path)


def _installed_upstream_commit(root: Path, relative_path: str) -> Optional[str]:
    repo = root / relative_path
    if not (repo / ".git").exists():
        return None
    return _run_git(repo, ["rev-parse", "HEAD"])


def upstream_snapshot(root: Path) -> Dict[str, Any]:
    """Record both the pinned manifest and the commits actually checked out locally."""
    declared = load_upstreams(root)
    repos = declared.get("repositories", {})
    installed: Dict[str, Any] = {}
    for name, info in repos.items():
        rel = info.get("path")
        actual = _installed_upstream_commit(root, rel) if rel else None
        installed[name] = {
            "declared_commit": info.get("commit"),
            "checked_out_commit": actual,
            "matches_declared": actual == info.get("commit") if actual else None,
            "path": rel,
        }
    return {
        "declared": repos,
        "installed": installed,
        "model": declared.get("model"),
        "datasets": declared.get("datasets"),
    }


def package_versions(names: Iterable[str]) -> Dict[str, Optional[str]]:
    from importlib import metadata

    versions: Dict[str, Optional[str]] = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except Exception:
            versions[name] = None
    return versions


def environment_snapshot(root: Path) -> Dict[str, Any]:
    hardware = collect_hardware(root)
    return {
        "captured_at_utc": utc_now(),
        "hardware": hardware,
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "prefix": sys.prefix,
        },
        "conda": {
            "conda_prefix": os.environ.get("CONDA_PREFIX"),
            "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        },
        "packages": package_versions(
            (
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
        ),
    }


class GpuMonitor:
    """Poll nvidia-smi in a background thread to approximate peak process VRAM.

    Sampling is host-wide (not process-scoped), so no other GPU work should run
    during tracked experiments. For single-GPU runs peak_vram_mb is the peak
    used memory on that device. For multi-GPU runs both per-device peak and sum
    are recorded.
    """

    def __init__(self, interval_s: float = 0.5) -> None:
        self.interval_s = interval_s
        self.smi = shutil.which("nvidia-smi")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples = 0
        self.error: Optional[str] = None
        self.peak_per_gpu_mb: Dict[str, int] = {}
        self.peak_vram_mb: Optional[int] = None
        self.peak_vram_total_mb: Optional[int] = None
        self._lock = threading.Lock()

    def start(self) -> None:
        if not self.smi:
            self.error = "nvidia-smi not found"
            return
        self._thread = threading.Thread(target=self._run, name="gpu-monitor", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval_s)

    def _sample(self) -> None:
        try:
            proc = subprocess.run(
                [
                    self.smi,
                    "--query-gpu=index,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            return
        if proc.returncode != 0:
            self.error = (proc.stderr or "nvidia-smi failed").strip()
            return
        peaks: Dict[str, int] = {}
        for line in proc.stdout.splitlines():
            parts = [part.strip() for part in line.split(",")]
            if len(parts) != 2:
                continue
            try:
                used = int(float(parts[1]))
            except ValueError:
                continue
            peaks[parts[0]] = used
        if not peaks:
            return
        with self._lock:
            self.samples += 1
            for index, used in peaks.items():
                self.peak_per_gpu_mb[index] = max(self.peak_per_gpu_mb.get(index, 0), used)
            self.peak_vram_mb = max(self.peak_per_gpu_mb.values())
            self.peak_vram_total_mb = sum(self.peak_per_gpu_mb.values())

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            per_gpu = dict(self.peak_per_gpu_mb)
        return {
            "method": "host-wide nvidia-smi polling (idle host required)",
            "available": self.samples > 0,
            "samples": self.samples,
            "interval_s": self.interval_s,
            "error": self.error,
            "peak_per_gpu_mb": per_gpu,
            "peak_vram_mb": self.peak_vram_mb,
            "peak_vram_total_mb": self.peak_vram_total_mb,
        }


def empty_metrics() -> Dict[str, Any]:
    return {
        "accuracy": None,
        "accuracy_strict": None,
        "pass_at_1": None,
        "flops_per_generated_token": None,
        "peak_vram_mb": None,
        "prefill_latency_ms": None,
        "decode_latency_ms": None,
        "throughput_tok_s": None,
        "end_to_end_latency_s": None,
        "metric_status": {
            "accuracy": "not_measured",
            "accuracy_strict": "not_measured",
            "pass_at_1": "not_measured",
            "flops_per_generated_token": "not_measured",
            "peak_vram_mb": "not_measured",
            "prefill_latency_ms": "not_measured",
            "decode_latency_ms": "not_measured",
            "throughput_tok_s": "not_measured",
            "end_to_end_latency_s": "not_measured",
        },
    }


def _finite(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def parse_loopcd_ouro_rows(path: Path, gpu_monitor: Optional[GpuMonitor] = None) -> Dict[str, Any]:
    """Normalize the JSON emitted by loopcd.ouro.run."""
    payload = read_json(path)
    rows = payload.get("rows", [])
    summary = payload.get("summary", {})
    metrics = empty_metrics()

    n_done = len(rows)
    if n_done > 0:
        n_flex = sum(1 for row in rows if row.get("flex_ok"))
        n_strict = sum(1 for row in rows if row.get("strict_ok"))
        total_dt = sum(float(row.get("dt_s", 0.0) or 0.0) for row in rows)
        total_gen = sum(int(row.get("n_gen", 0) or 0) for row in rows)
        metrics["accuracy"] = n_flex / n_done
        metrics["accuracy_strict"] = n_strict / n_done
        metrics["accuracy_metric"] = "flexible_extract (official LoopCD GSM8K scorer)"
        metrics["n_examples"] = n_done
        metrics["n_correct_flex"] = n_flex
        metrics["n_correct_strict"] = n_strict
        metrics["total_generated_tokens"] = total_gen
        if total_dt > 0:
            metrics["end_to_end_latency_s"] = total_dt / n_done
            metrics["throughput_tok_s"] = total_gen / total_dt
            metrics["throughput_note"] = "end-to-end generated tokens / wall time; includes prefill and tokenization/decode overhead"
            metrics["total_generation_time_s"] = total_dt
            metrics["mean_latency_s_per_example"] = total_dt / n_done
        metrics["metric_status"].update(
            {
                "accuracy": "measured",
                "accuracy_strict": "measured",
                "pass_at_1": "not_applicable_for_gsm8k",
                "throughput_tok_s": "measured" if total_dt > 0 else "not_measured",
                "end_to_end_latency_s": "measured" if total_dt > 0 else "not_measured",
                "prefill_latency_ms": "not_measured_by_upstream_driver",
                "decode_latency_ms": "not_measured_by_upstream_driver",
            }
        )
    metrics["upstream_summary"] = summary

    if gpu_monitor is not None:
        gpu_summary = gpu_monitor.summary()
        metrics["gpu_memory"] = gpu_summary
        if gpu_summary.get("peak_vram_mb") is not None:
            metrics["peak_vram_mb"] = gpu_summary["peak_vram_mb"]
            metrics["metric_status"]["peak_vram_mb"] = "measured"
    return metrics


def parse_ouro_preflight(path: Path, gpu_monitor: Optional[GpuMonitor] = None) -> Dict[str, Any]:
    payload = read_json(path)
    metrics = empty_metrics()
    for key in ("model_loaded", "recurrent_cache_verified", "incremental_logits_match", "generation_ok"):
        if key in payload:
            metrics[key] = payload[key]
    if "peak_vram_mb" in payload and payload["peak_vram_mb"] is not None:
        metrics["peak_vram_mb"] = payload["peak_vram_mb"]
        metrics["metric_status"]["peak_vram_mb"] = "measured_by_preflight"
    if gpu_monitor is not None:
        gpu_summary = gpu_monitor.summary()
        metrics["gpu_memory"] = gpu_summary
        if metrics["peak_vram_mb"] is None and gpu_summary.get("peak_vram_mb") is not None:
            metrics["peak_vram_mb"] = gpu_summary["peak_vram_mb"]
            metrics["metric_status"]["peak_vram_mb"] = "measured"
    metrics["metric_status"].update(
        {
            "accuracy": "not_applicable_preflight",
            "accuracy_strict": "not_applicable_preflight",
            "pass_at_1": "not_applicable_preflight",
            "prefill_latency_ms": "not_applicable_preflight",
            "decode_latency_ms": "not_applicable_preflight",
            "throughput_tok_s": "not_applicable_preflight",
            "end_to_end_latency_s": "not_applicable_preflight",
        }
    )
    metrics["preflight_detail"] = payload
    return metrics


PARSERS = {
    "loopcd_ouro_rows": parse_loopcd_ouro_rows,
    "ouro_preflight": parse_ouro_preflight,
}


def validate_config(config: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    if config.get("schema_version") != 1:
        errors.append("schema_version must be 1")
    experiment = config.get("experiment")
    if not isinstance(experiment, dict):
        errors.append("experiment must be an object")
    else:
        if not experiment.get("id") or not re.fullmatch(r"[A-Za-z0-9._-]+", str(experiment["id"])):
            errors.append("experiment.id must contain only letters, digits, dot, underscore, hyphen")
        if not experiment.get("method"):
            errors.append("experiment.method is required")
    model = config.get("model")
    if not isinstance(model, dict):
        errors.append("model must be an object")
    else:
        if not model.get("checkpoint"):
            errors.append("model.checkpoint is required")
        revision = str(model.get("revision") or "")
        if not re.fullmatch(r"[0-9a-f]{40}", revision):
            errors.append("model.revision must be a full 40-character commit SHA")
    if config.get("data") is not None:
        data = config["data"]
        if not isinstance(data, dict):
            errors.append("data must be an object or null")
        else:
            revision = str(data.get("revision") or "")
            if not re.fullmatch(r"[0-9a-f]{40}", revision):
                errors.append("data.revision must be a full 40-character commit SHA")
    for key in ("recurrence", "loopcd", "loopvq", "early_exit", "generation"):
        if key not in config:
            errors.append(f"{key} is required (use null/disabled explicitly when not applicable)")
    if "seed" not in config:
        errors.append("seed is required")
    execution = config.get("execution")
    if not isinstance(execution, dict):
        errors.append("execution must be an object")
    else:
        command = execution.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            errors.append("execution.command must be a non-empty list of strings")
        if not execution.get("expected_output"):
            errors.append("execution.expected_output is required")
        if execution.get("output_format") not in PARSERS:
            errors.append(f"execution.output_format must be one of {sorted(PARSERS)}")
    return errors


def list_files(run_dir: Path, exclude: Iterable[str] = ()) -> List[Dict[str, Any]]:
    excluded = set(exclude)
    files: List[Dict[str, Any]] = []
    for path in sorted(run_dir.rglob("*")):
        if path.is_file():
            relative = str(path.relative_to(run_dir))
            if relative in excluded:
                continue
            files.append(
                {
                    "path": relative,
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
            )
    return files
