#!/usr/bin/env python3
"""Run one configured experiment with raw-output capture and environment metadata.

Example:
  python3 -m analysis.run_experiment \
    --config configs/experiments/baseline_ouro14b_gsm8k_smoke.json \
    --results-dir results/raw \
    -- python3 -m analysis.run_experiment ... # (actual command comes from the config)

The command from execution.command is executed with placeholders expanded:
  {run_dir}     absolute path to results/raw/<run-id>/
  {model_path}  $MODEL_PATH or the contents of models/ouro-1.4b_snapshot.txt

A full benchmark config with execution.requires_approval=true refuses to run
unless --approve is passed.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from analysis.tracking import (
    PARSERS,
    REQUIRED_METRIC_FIELDS,
    GpuMonitor,
    empty_metrics,
    environment_snapshot,
    git_info,
    list_files,
    load_upstreams,
    read_json,
    sha256_file,
    sha256_text,
    upstream_snapshot,
    utc_now,
    validate_config,
    write_json,
)

ROOT = Path(__file__).resolve().parents[1]


def resolve_model_path() -> Optional[str]:
    env_value = os.environ.get("MODEL_PATH")
    if env_value:
        return env_value
    pointer = ROOT / "models" / "ouro-1.4b_snapshot.txt"
    if pointer.is_file():
        value = pointer.read_text(encoding="utf-8").strip()
        if value:
            return value
    return None


def expand_command(
    command: List[str], run_dir: Path, model_path: Optional[str]
) -> List[str]:
    expanded: List[str] = []
    for token in command:
        if "{model_path}" in token and not model_path:
            raise ValueError(
                "Command needs {model_path} but neither MODEL_PATH nor "
                "models/ouro-1.4b_snapshot.txt is available"
            )
        value = token.replace("{run_dir}", str(run_dir))
        if model_path:
            value = value.replace("{model_path}", model_path)
        expanded.append(value)
    return expanded


def _new_run_id(logical_id: str, results_dir: Path) -> str:
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for _ in range(20):
        candidate = f"{logical_id}__{stamp}__{uuid.uuid4().hex[:6]}"
        if not (results_dir / candidate).exists():
            return candidate
    raise RuntimeError("Unable to allocate a unique run id")


def _stream_output(stream: Any, log_handle: Any) -> None:
    try:
        for line in iter(stream.readline, ""):
            log_handle.write(line)
            log_handle.flush()
            sys.stdout.write(line)
            sys.stdout.flush()
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _maybe_wandb(
    run_id: str,
    config: Dict[str, Any],
    metadata: Dict[str, Any],
    metrics: Dict[str, Any],
    run_dir: Path,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {"enabled": False}
    try:
        import wandb  # type: ignore
    except Exception as exc:
        return {"enabled": False, "error": f"wandb not installed: {exc}"}

    try:
        run = wandb.init(
            project=os.environ.get("WANDB_PROJECT", "looped-inference-research"),
            entity=os.environ.get("WANDB_ENTITY") or None,
            id=run_id,
            name=run_id,
            config=config,
            tags=config.get("experiment", {}).get("tags", []),
            reinit=True,
        )
        result = {
            "enabled": True,
            "mode": getattr(run.settings, "mode", None),
            "project": run.project,
            "entity": run.entity,
            "run_id": run.id,
            "url": getattr(run, "url", None),
        }
        scalar_metrics = {
            key: value
            for key, value in metrics.items()
            if isinstance(value, (int, float, bool)) and key not in ("n_examples",)
        }
        scalar_metrics["exit_code"] = metadata.get("exit_code")
        scalar_metrics["duration_s"] = metadata.get("duration_s")
        wandb.log(scalar_metrics)
        artifact = wandb.Artifact(name=f"raw-{run_id}", type="raw-results")
        artifact.add_dir(str(run_dir))
        run.log_artifact(artifact)
        wandb.finish()
    except Exception as exc:
        result = {"enabled": False, "error": f"{type(exc).__name__}: {exc}"}
    return result


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to experiment JSON config")
    parser.add_argument("--results-dir", default="results/raw", help="Directory for raw runs")
    parser.add_argument("--run-id", help="Explicit unique run id (default: generated)")
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Allow execution of a config whose execution.requires_approval is true",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        help="Also log metadata, metrics and raw-output artifact to W&B",
    )
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (ROOT / config_path).resolve()
    if not config_path.is_file():
        print(f"error: config not found: {config_path}", file=sys.stderr)
        return 2
    raw_config_text = config_path.read_text(encoding="utf-8")
    config = json.loads(raw_config_text)
    errors = validate_config(config)
    if errors:
        for error in errors:
            print(f"config error: {error}", file=sys.stderr)
        return 2

    execution = config["execution"]
    if execution.get("requires_approval") and not args.approve:
        print(
            "Refusing to run: this experiment requires explicit approval. "
            "Re-run with --approve only after a human has authorized it.",
            file=sys.stderr,
        )
        return 2

    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = (ROOT / results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    logical_id = str(config["experiment"]["id"])
    run_id = args.run_id or _new_run_id(logical_id, results_dir)
    if not all(ch.isalnum() or ch in "._-" for ch in run_id):
        print("error: --run-id may only contain letters, digits, dot, underscore, hyphen", file=sys.stderr)
        return 2
    run_dir = results_dir / run_id
    try:
        run_dir.mkdir(parents=False, exist_ok=False)
    except FileExistsError:
        print(f"error: run directory already exists: {run_dir}", file=sys.stderr)
        return 2

    model_path = resolve_model_path()
    try:
        resolved_command = expand_command(execution["command"], run_dir, model_path)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    write_json(run_dir / "config.json", config)
    (run_dir / "command.txt").write_text(
        " ".join(shlex.quote(part) for part in resolved_command) + "\n",
        encoding="utf-8",
    )

    started = utc_now()
    upstreams = upstream_snapshot(ROOT)
    upstreams["declared_manifest_sha256"] = sha256_file(ROOT / "configs" / "upstreams.json")
    environment = environment_snapshot(ROOT)
    metadata: Dict[str, Any] = {
        "run_id": run_id,
        "experiment": config["experiment"],
        "config": {
            "path": str(config_path.relative_to(ROOT)) if config_path.is_relative_to(ROOT) else str(config_path),
            "sha256": sha256_text(raw_config_text),
        },
        "git": git_info(ROOT),
        "upstreams": upstreams,
        "model": config["model"],
        "model_path_resolved": model_path,
        "data": config.get("data"),
        "seed": config.get("seed"),
        "recurrence": config["recurrence"],
        "loopcd": config["loopcd"],
        "loopvq": config["loopvq"],
        "early_exit": config["early_exit"],
        "generation": config.get("generation"),
        "environment": environment,
        "execution": {
            "command_template": execution["command"],
            "command_resolved": resolved_command,
            "command_text": " ".join(shlex.quote(part) for part in resolved_command),
            "expected_output": execution["expected_output"],
            "output_format": execution["output_format"],
            "requires_approval": bool(execution.get("requires_approval")),
            "approved": bool(args.approve),
            "timeout_s": execution.get("timeout_s", 3600),
            "wandb_requested": bool(args.wandb),
        },
        "status": "running",
        "started_at_utc": started,
    }
    write_json(run_dir / "metadata.json", metadata)

    env = os.environ.copy()
    env["LOOPED_RUN_ID"] = run_id
    env["LOOPED_EXPERIMENT_ID"] = logical_id
    env["LOOPED_RUN_DIR"] = str(run_dir)
    env["PYTHONHASHSEED"] = str(config.get("seed", 0))
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["CUDA_DEVICE_ORDER"] = env.get("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if model_path:
        env.setdefault("MODEL_PATH", model_path)
    if config.get("data") and config["data"].get("revision"):
        env["LOOPED_DATASET_REVISION"] = str(config["data"]["revision"])

    monitor = GpuMonitor()
    monitor.start()
    start_monotonic = time.monotonic()
    timed_out = False
    returncode: Optional[int] = None
    stream_error: Optional[str] = None

    with (run_dir / "run.log").open("w", encoding="utf-8") as log_handle:
        try:
            proc = subprocess.Popen(
                resolved_command,
                cwd=str(ROOT),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                errors="replace",
            )
        except Exception as exc:
            log_handle.write(f"[tracker] failed to start command: {type(exc).__name__}: {exc}\n")
            stream_error = f"{type(exc).__name__}: {exc}"
            returncode = 127
        else:
            reader = threading.Thread(
                target=_stream_output, args=(proc.stdout, log_handle), daemon=True
            )
            reader.start()
            deadline = start_monotonic + float(execution.get("timeout_s", 3600))
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    timed_out = True
                    proc.terminate()
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=15)
                    break
                time.sleep(0.2)
            returncode = proc.wait()
            reader.join(timeout=10)

    duration = time.monotonic() - start_monotonic
    monitor.stop()
    gpu_summary = monitor.summary()

    expected_output = run_dir / execution["expected_output"]
    metrics = empty_metrics()
    metrics_error: Optional[str] = None
    if expected_output.is_file():
        parser = PARSERS[execution["output_format"]]
        try:
            metrics = parser(expected_output, monitor)
        except Exception as exc:
            metrics_error = f"{type(exc).__name__}: {exc}"
    else:
        metrics_error = f"expected output not found: {expected_output.name}"
    if gpu_summary.get("peak_vram_mb") is not None and metrics.get("peak_vram_mb") is None:
        metrics["peak_vram_mb"] = gpu_summary["peak_vram_mb"]
        metrics.setdefault("metric_status", {})["peak_vram_mb"] = "measured"
    if "gpu_memory" not in metrics:
        metrics["gpu_memory"] = gpu_summary

    missing_metric_keys = [key for key in REQUIRED_METRIC_FIELDS if key not in metrics]
    if missing_metric_keys:
        metrics_error = (metrics_error + "; " if metrics_error else "") + (
            "parser omitted required fields: " + ", ".join(missing_metric_keys)
        )

    status = (
        "completed"
        if (returncode == 0 and not timed_out and expected_output.is_file() and metrics_error is None)
        else "failed"
    )
    error_message = stream_error or metrics_error
    if status == "failed" and not error_message:
        error_message = "experiment timed out" if timed_out else f"command exited with code {returncode}"
    metadata.update(
        {
            "finished_at_utc": utc_now(),
            "duration_s": round(duration, 3),
            "exit_code": returncode,
            "timed_out": timed_out,
            "status": status,
            "error": error_message,
            "gpu_memory_monitor": gpu_summary,
            "expected_output": {
                "path": execution["expected_output"],
                "exists": expected_output.is_file(),
                "sha256": sha256_file(expected_output),
            },
            "git_after": git_info(ROOT),
        }
    )
    metrics["experiment_id"] = logical_id
    metrics["run_id"] = run_id
    metrics["status"] = status
    write_json(run_dir / "metrics.json", metrics)

    if args.wandb:
        metadata["wandb"] = _maybe_wandb(run_id, config, metadata, metrics, run_dir)

    # List files last so metadata.json includes the post-run file manifest.
    # metadata.json itself is excluded because it is being written after this step.
    metadata["raw_outputs"] = list_files(run_dir, exclude=("metadata.json",))
    write_json(run_dir / "metadata.json", metadata)

    print(f"\n[tracker] run_id={run_id}")
    print(f"[tracker] status={status} exit_code={returncode} duration_s={duration:.1f}")
    print(f"[tracker] run_dir={run_dir}")
    if metadata.get("error"):
        print(f"[tracker] note={metadata['error']}")
    return 0 if status == "completed" else (124 if timed_out else (returncode or 1))


if __name__ == "__main__":
    raise SystemExit(main())
