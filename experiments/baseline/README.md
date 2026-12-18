# Baseline (Ouro-1.4B, no optimization)

Goal: validate Ouro-1.4B loading, recurrent inference, official GSM8K path, raw-output capture, and efficiency measurements before implementing any optimization (experiments A).

Status: **blocked before execution** — no CUDA host is available yet. Scripts/configs are ready.

## Files

- `preflight_ouro.py`: CUDA model-load and recurrent KV-cache verification.
- `run_upstream_ouro.py`: runtime-only compatibility shim around unmodified `implementations/LoopCD/loopcd/ouro/run.py`:
  - maps the upstream broken `loopcd/helpers` path to the actual `loopcd/eval` task helpers;
  - injects the pinned dataset revision from `LOOPED_DATASET_REVISION`.
  - It does not alter prompts, models, scoring, generation or hyperparameters.

## Tracked configs

- `configs/experiments/baseline_ouro14b_preflight.json` (Phase 4 check)
- `configs/experiments/baseline_ouro14b_gsm8k_smoke.json` (Phase 5: 3 examples, `ka-mode=full`, max_new_tokens=256)
- `configs/experiments/baseline_ouro14b_gsm8k_official.json` (full GSM8K; approval-gated, not part of initial milestone)

## Commands

```bash
conda run -n loopcd bash scripts/prepare_ouro_model.sh
conda run -n loopcd bash scripts/run_baseline_smoke.sh   # preflight + 3-example smoke
conda run -n main python analysis/validate_results.py results/raw
```

Full baseline (only after explicit approval):

```bash
APPROVE_FULL_BASELINE=1 conda run -n loopcd bash scripts/run_baseline_official.sh
```

## Reporting rules

- A 3-example smoke test is a pipeline check, never an accuracy estimate.
- Record peak VRAM, end-to-end latency and throughput from the tracker; leave prefill/decode/FLOPs null until independently profiled.
- Never claim reproduction of published numbers unless protocol, dataset revision, prompt, generation budget, scorer and environment match; document differences otherwise.
