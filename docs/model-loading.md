# Model download and loading verification

Status: **not executed** (blocked on an approved Ubuntu CUDA host and Phase 3 environment validation).

## Steps scripted

```bash
conda run -n loopcd bash scripts/prepare_ouro_model.sh
```

This does two things:

1. `scripts/download_model.py` downloads `ByteDance/Ouro-1.4B` at exact revision `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` into `$HF_HOME/hub` (default project-local `.cache/huggingface`), verifies the snapshot path resolves to that exact SHA, verifies required files exist (including the 2.87 GB `model.safetensors`), and writes `models/ouro-1.4b_snapshot.txt` + `models/ouro-1.4b_manifest.json`.
2. Runs LoopCD's unmodified `loopcd/ouro/patch_ouro_cache.py` from the pinned checkout. Under `transformers>=4.54`, Ouro's `UniversalTransformerCache` needs the official patch (class-level `key_cache`/`value_cache` shadowing + `get_mask_sizes`). The patch is idempotent and leaves a `.bak_pre_patch` backup in the HF cache. Model access is public/non-gated; no HF token is required.

Download size is about 2.87 GB (weights) plus tokenizer/config (~4 MB). All files under `.cache/` and `models/` are gitignored; the pointer and local manifest are host-specific.

## Verification script

```bash
conda run -n loopcd bash scripts/run_baseline_preflight.sh
```

Runs `experiments/baseline/preflight_ouro.py` inside the tracker (config: `configs/experiments/baseline_ouro14b_preflight.json`). It requires CUDA and checks:

1. Tokenizer/model load in bfloat16 with remote code on CUDA.
2. `config.total_ut_steps == 4` and `num_hidden_layers == 24`; records `_commit_hash` if present and warns/fails on mismatch with expected revision.
3. Full forward vs one-step cached decode on the same two-token prefix; compares last-token logits (`atol=2e-2`, `rtol=2e-2` in bf16).
4. `UniversalTransformerCache` has 96 slots (`24*4`), grows from prefix length to prefix+1, and is used by the second call.
5. One-token greedy `model.generate` succeeds.
6. Records `torch.cuda.max_memory_allocated()` peak VRAM and timings.

Expected success fields in `preflight.json`: `model_loaded=true`, `recurrent_cache_verified=true`, `incremental_logits_match=true`, `generation_ok=true`, `ok=true`.

## Why this has not run

- Local host: Apple M5, no NVIDIA GPU/CUDA, no Conda, no PyTorch stack.
- No remote GPU host/SSH target was provided; creating a paid instance requires explicit approval.
- The upstream cache patch was inspected but not applied locally because the snapshot was not downloaded and CUDA validation is impossible here.

No claim of model-loading success is made until `preflight.json` exists under `results/raw/` with `"status": "completed"` and all checks true.
