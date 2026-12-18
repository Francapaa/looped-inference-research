#!/usr/bin/env python3
"""Download the pinned Ouro-1.4B snapshot into HF_HOME and write a pointer file.

Run inside an environment that has huggingface_hub installed (loopcd or main).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REVISION = "574fa66cb8bf5abdc979642d01cf2b79b16bfab1"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default="ByteDance/Ouro-1.4B")
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--hf-home", default=os.environ.get("HF_HOME", str(ROOT / ".cache" / "huggingface")))
    args = parser.parse_args()

    # huggingface_hub reads HF_HOME at import time for cache defaults, but we pass
    # cache_dir explicitly below so the snapshot location is deterministic.
    os.environ.setdefault("HF_HOME", args.hf_home)
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"error: huggingface_hub is required: {exc}", file=sys.stderr)
        return 2

    hf_home = Path(args.hf_home).expanduser().resolve()
    cache_dir = hf_home / "hub"
    cache_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] {args.repo_id}@{args.revision} -> {hf_home}")
    try:
        snapshot = snapshot_download(
            repo_id=args.repo_id,
            revision=args.revision,
            cache_dir=str(cache_dir),
        )
    except Exception as exc:
        print(f"error: download failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    snapshot_path = Path(snapshot).resolve()
    head_sha = snapshot_path.name
    if len(head_sha) != 40 or any(ch not in "0123456789abcdef" for ch in head_sha):
        print(
            f"error: snapshot does not resolve to a commit SHA: {snapshot_path}",
            file=sys.stderr,
        )
        return 1
    if head_sha != args.revision:
        print(
            f"error: requested revision {args.revision} but downloaded snapshot is {head_sha}",
            file=sys.stderr,
        )
        return 1

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    pointer = models_dir / "ouro-1.4b_snapshot.txt"
    pointer.write_text(str(snapshot_path) + "\n", encoding="utf-8")
    manifest = {
        "repo_id": args.repo_id,
        "revision": args.revision,
        "snapshot_path": str(snapshot_path),
        "hf_home": str(hf_home),
        "pointer_file": str(pointer.relative_to(ROOT)),
        "required_files": {
            name: (snapshot_path / name).is_file()
            for name in (
                "config.json",
                "modeling_ouro.py",
                "configuration_ouro.py",
                "model.safetensors",
                "tokenizer.json",
                "tokenizer_config.json",
            )
        },
    }
    manifest_path = models_dir / "ouro-1.4b_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[download] snapshot={snapshot_path}")
    print(f"[download] pointer={pointer}")
    if not all(manifest["required_files"].values()):
        print("error: snapshot is missing required files", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
