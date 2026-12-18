#!/usr/bin/env python3
"""Validate tracked raw experiment directories against the tracking contract."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from analysis.tracking import (
    REQUIRED_METADATA_FIELDS,
    REQUIRED_METRIC_FIELDS,
    read_json,
    validate_config,
)

ROOT = Path(__file__).resolve().parents[1]


def validate_run(run_dir: Path) -> List[str]:
    errors: List[str] = []
    for name in ("config.json", "metadata.json", "metrics.json", "run.log", "command.txt"):
        if not (run_dir / name).is_file():
            errors.append(f"missing {name}")
    if errors:
        return errors

    config = read_json(run_dir / "config.json")
    metadata = read_json(run_dir / "metadata.json")
    metrics = read_json(run_dir / "metrics.json")

    errors.extend(f"config: {error}" for error in validate_config(config))
    for field in REQUIRED_METADATA_FIELDS:
        if field not in metadata:
            errors.append(f"metadata missing {field}")
    for field in REQUIRED_METRIC_FIELDS:
        if field not in metrics:
            errors.append(f"metrics missing {field}")

    status = metadata.get("status")
    if status not in ("running", "completed", "failed"):
        errors.append(f"invalid metadata.status={status!r}")
    if metrics.get("status") != status:
        errors.append("metrics.status does not match metadata.status")

    environment = metadata.get("environment", {})
    hardware = environment.get("hardware", {})
    nvidia = hardware.get("nvidia", {})
    if status == "completed" and not nvidia.get("available"):
        # No NVIDIA GPU means this could not be a valid CUDA experiment result.
        errors.append("completed run has no NVIDIA GPU in environment metadata")

    output = metadata.get("expected_output", {})
    if status == "completed":
        if not output.get("exists"):
            errors.append("completed run has no expected raw output")
        if not output.get("sha256"):
            errors.append("completed run expected output is missing sha256")
        metric_status = metrics.get("metric_status", {})
        for key in (
            "accuracy",
            "peak_vram_mb",
            "flops_per_generated_token",
            "prefill_latency_ms",
            "decode_latency_ms",
            "throughput_tok_s",
        ):
            if key not in metric_status:
                errors.append(f"metric_status missing {key}")
            elif metrics.get(key) is None and metric_status.get(key) == "measured":
                errors.append(f"{key} is null but marked measured")

    # Validate no NaN/Infinity literals in metrics (non-standard JSON).
    try:
        json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"), parse_constant=_reject)
    except ValueError as exc:
        errors.append(f"metrics.json contains invalid numeric constant: {exc}")
    return errors


def _reject(value: str) -> Any:
    raise ValueError(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results_dir",
        nargs="?",
        default=str(ROOT / "results" / "raw"),
        help="Directory containing run subdirectories",
    )
    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    run_dirs = sorted(
        path for path in results_dir.iterdir() if path.is_dir() and not path.name.startswith(".")
    ) if results_dir.is_dir() else []
    if not run_dirs:
        print(f"No run directories found under {results_dir}")
        return 0
    failed = 0
    for run_dir in run_dirs:
        errors = validate_run(run_dir)
        if errors:
            failed += 1
            print(f"FAIL {run_dir.name}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"OK   {run_dir.name}")
    print(f"\n{len(run_dirs) - failed}/{len(run_dirs)} run directories valid")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
