#!/usr/bin/env python3
"""Run the unmodified LoopCD Ouro baseline driver with two compatibility shims.

The official commit 49a18d992785208ab171ad442bd5e29f04a71354 has:
  1. loopcd/ouro/run.py::_load_task_helper pointing at loopcd/helpers, but
     task helpers live in loopcd/eval. This shim replaces that function at
     runtime without editing upstream files.
  2. datasets.load_dataset called without a revision. This shim injects
     LOOPED_DATASET_REVISION when set, so the dataset snapshot is pinned.

No generation, scoring, prompt, or hyperparameter logic is changed.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
UPSTREAM = ROOT / "implementations" / "LoopCD"


def _load_task_helper(task: str) -> Any:
    mapping = {
        "gsm8k": "eval_gsm8k.py",
        "math500": "eval_math500.py",
        "humaneval": "eval_humaneval.py",
        "mbpp": "eval_mbpp.py",
        "strategyqa": "eval_strategyqa.py",
    }
    if task not in mapping:
        raise ValueError(f"unknown --task: {task}")
    helper_path = UPSTREAM / "loopcd" / "eval" / mapping[task]
    if not helper_path.is_file():
        raise FileNotFoundError(f"official task helper not found: {helper_path}")
    spec = importlib.util.spec_from_file_location(f"loopcd_eval_{task}", str(helper_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load spec for {helper_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[f"loopcd_eval_{task}"] = module
    spec.loader.exec_module(module)
    return module


def main() -> int:
    if not (UPSTREAM / "loopcd" / "ouro" / "run.py").is_file():
        print(
            f"error: LoopCD checkout missing at {UPSTREAM}. "
            "Run scripts/setup_upstreams.sh first.",
            file=sys.stderr,
        )
        return 2

    sys.path.insert(0, str(UPSTREAM))

    # Pin HF datasets when the tracking harness supplies a dataset revision.
    revision = os.environ.get("LOOPED_DATASET_REVISION")
    if revision:
        import datasets

        original_load_dataset = datasets.load_dataset

        def _load_dataset_pinned(*args: Any, **kwargs: Any) -> Any:
            kwargs.setdefault("revision", revision)
            return original_load_dataset(*args, **kwargs)

        datasets.load_dataset = _load_dataset_pinned

    from loopcd.ouro import run as upstream_run

    upstream_run._load_task_helper = _load_task_helper
    upstream_run.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
