#!/usr/bin/env python3
"""Preflight for Ouro-1.4B: load, verify recurrent cache, and generate one token.

This is intentionally a model-loading/recurrent-inference check, not an
accuracy experiment. Run inside the loopcd environment on a CUDA host.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _cache_slots(cache: Any) -> Optional[int]:
    key_cache = getattr(cache, "key_cache", None)
    if key_cache is None:
        return None
    return len(key_cache)


def _cache_seq_len(cache: Any) -> Optional[int]:
    key_cache = getattr(cache, "key_cache", None)
    if not key_cache:
        return None
    first = key_cache[0]
    if first is None or not hasattr(first, "shape") or len(first.shape) < 3:
        return None
    return int(first.shape[2])


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Local snapshot dir or HF repo id")
    parser.add_argument("--revision", default=None, help="Expected model revision (40-char SHA)")
    parser.add_argument("--out", required=True, help="Path to write JSON report")
    parser.add_argument("--expected-steps", type=int, default=4)
    args = parser.parse_args(argv)

    report: Dict[str, Any] = {
        "ok": False,
        "model_path": args.model_path,
        "expected_revision": args.revision,
        "expected_total_ut_steps": args.expected_steps,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "transformers_version": None,
        "python": sys.version,
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
    }

    if not torch.cuda.is_available():
        report["error"] = "CUDA is not available; run this preflight in the CUDA loopcd environment"
        _write_json(Path(args.out), report)
        print(f"error: {report['error']}", file=sys.stderr)
        return 2

    import transformers

    report["transformers_version"] = transformers.__version__
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(0)
    report["gpu"] = {
        "name": props.name,
        "total_memory_mb": round(props.total_memory / (1024**2), 1),
        "compute_capability": f"{props.major}.{props.minor}",
        "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
    }

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            local_files_only=Path(args.model_path).exists(),
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            device_map="auto",
            local_files_only=Path(args.model_path).exists(),
        )
    except Exception as exc:
        report["error"] = f"model load failed: {type(exc).__name__}: {exc}"
        _write_json(Path(args.out), report)
        print(f"error: {report['error']}", file=sys.stderr)
        return 1
    torch.cuda.synchronize()
    report["model_load_s"] = round(time.perf_counter() - t0, 3)
    report["model_loaded"] = True

    config = model.config
    report["config"] = {
        "architectures": getattr(config, "architectures", None),
        "model_type": getattr(config, "model_type", None),
        "num_hidden_layers": getattr(config, "num_hidden_layers", None),
        "total_ut_steps": getattr(config, "total_ut_steps", None),
        "early_exit_threshold": getattr(config, "early_exit_threshold", None),
        "torch_dtype": str(getattr(config, "torch_dtype", None)),
        "commit_hash": getattr(config, "_commit_hash", None),
        "name_or_path": getattr(config, "name_or_path", None),
    }
    if getattr(config, "total_ut_steps", None) != args.expected_steps:
        report["error"] = (
            f"unexpected total_ut_steps={getattr(config, 'total_ut_steps', None)}, "
            f"expected {args.expected_steps}"
        )
        _write_json(Path(args.out), report)
        return 1
    if args.revision and report["config"].get("commit_hash") not in (None, args.revision):
        report["error"] = (
            f"loaded commit_hash={report['config'].get('commit_hash')} does not match {args.revision}"
        )
        _write_json(Path(args.out), report)
        return 1

    expected_slots = int(config.num_hidden_layers) * int(config.total_ut_steps)
    report["expected_cache_slots"] = expected_slots

    # Two-token prompt so we can compare a full forward against one cached decode step.
    inputs = tokenizer("The capital of France is", return_tensors="pt").to(device)
    ids = inputs.input_ids
    if ids.shape[1] < 2:
        ids = torch.cat(
            [ids, torch.tensor([[tokenizer.eos_token_id or 0]], device=device, dtype=ids.dtype)],
            dim=1,
        )
    report["prompt_tokens"] = int(ids.shape[1])

    model.eval()
    with torch.no_grad():
        t_forward = time.perf_counter()
        full = model(input_ids=ids, use_cache=False)
        prefix = model(input_ids=ids[:, :-1], use_cache=True)
        cached = model(
            input_ids=ids[:, -1:],
            past_key_values=prefix.past_key_values,
            use_cache=True,
        )
        torch.cuda.synchronize()
        report["recurrent_forward_s"] = round(time.perf_counter() - t_forward, 3)

        logits_full = full.logits[0, -1].float()
        logits_cached = cached.logits[0, -1].float()
        max_abs_diff = float((logits_full - logits_cached).abs().max().item())
        report["incremental_logits_max_abs_diff"] = max_abs_diff
        report["incremental_logits_match"] = bool(
            torch.allclose(logits_full, logits_cached, atol=2e-2, rtol=2e-2)
        )

        cache = prefix.past_key_values
        report["recurrent_cache"] = {
            "class": type(cache).__name__,
            "slots_after_prefix": _cache_slots(cache),
            "expected_slots": expected_slots,
            "seq_len_after_prefix": _cache_seq_len(cache),
            "prefix_len": int(ids.shape[1] - 1),
            "seq_len_after_step": _cache_seq_len(cached.past_key_values),
            "seq_len_expected_after_step": int(ids.shape[1]),
        }
        cache_info = report["recurrent_cache"]
        report["recurrent_cache_verified"] = bool(
            cache_info["slots_after_prefix"] == expected_slots
            and cache_info["seq_len_after_prefix"] == cache_info["prefix_len"]
            and cache_info["seq_len_after_step"] == cache_info["seq_len_expected_after_step"]
        )

        t_gen = time.perf_counter()
        generated = model.generate(
            input_ids=ids,
            max_new_tokens=1,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        report["generation_s"] = round(time.perf_counter() - t_gen, 3)
        new_tokens = generated[0, ids.shape[1] :].tolist()
        report["generated_token_ids"] = new_tokens
        report["generated_text"] = tokenizer.decode(new_tokens, skip_special_tokens=True)
        report["generation_ok"] = len(new_tokens) == 1

    report["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    report["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / (1024**2), 1)
    report["peak_vram_note"] = "torch.cuda.max_memory_allocated peak during this preflight process"
    report["ok"] = bool(
        report.get("model_loaded")
        and report.get("recurrent_cache_verified")
        and report.get("incremental_logits_match")
        and report.get("generation_ok")
    )
    if not report["ok"] and "error" not in report:
        report["error"] = "one or more preflight checks failed; inspect report fields"
    _write_json(Path(args.out), report)
    print(json.dumps({k: report[k] for k in ("ok", "recurrent_cache_verified", "incremental_logits_match", "generation_ok", "peak_vram_mb", "error") if k in report}, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
