# Experiment tracking contract

The local JSON tracker is the source of truth; Weights & Biases is an optional mirror. No result is edited by hand.

## How a tracked run works

```bash
conda run -n loopcd python -m analysis.run_experiment \
  --config configs/experiments/baseline_ouro14b_gsm8k_smoke.json \
  --results-dir results/raw
```

Optionally add `--wandb` (with `WANDB_PROJECT`, optional `WANDB_ENTITY`; use `WANDB_MODE=offline` on an air-gapped host). The launcher scripts call the same module.

For each invocation, `analysis/run_experiment.py`:

1. Validates the config (schema version, experiment id, full 40-hex model/dataset revisions, explicit recurrence/method sections, execution command, parser).
2. Refuses configs with `execution.requires_approval=true` unless `--approve` is passed.
3. Creates a unique directory `results/raw/<logical-id>__<UTC-timestamp>__<random>/`.
4. Writes `config.json`, `command.txt`, and a pre-run `metadata.json` (status `running`).
5. Runs the command with `LOOPED_RUN_ID`, `LOOPED_EXPERIMENT_ID`, `LOOPED_RUN_DIR`, `LOOPED_DATASET_REVISION`, `PYTHONHASHSEED` and model path placeholders expanded.
6. Streams stdout/stderr into `run.log`.
7. Polls `nvidia-smi` in the background to estimate peak host VRAM (run on an idle GPU host; sampling is host-wide, not process-scoped).
8. Parses the expected raw output (`loopcd_ouro_rows` or `ouro_preflight`) into `metrics.json`.
9. Finalizes `metadata.json` with status, exit code, timeout flag, duration, expected-output existence/SHA-256, post-run git state, GPU monitor summary, optional W&B IDs, and a SHA-256 manifest of all raw files.

## Run directory

```text
results/raw/<run-id>/
├── config.json       # exact experiment configuration
├── command.txt       # exact expanded reproducible command
├── metadata.json     # provenance + environment + status + file hashes
├── metrics.json      # normalized metrics; null + reason when unmeasured
├── run.log           # combined stdout/stderr
└── predictions.json  # (or preflight.json) raw model outputs / reports
```

## Required provenance fields

`metadata.json` records:

- `run_id`, logical `experiment` (id, method, phase, description, tags)
- `config.path` + `config.sha256`
- `git`: repo commit, branch, dirty flag/files (project)
- `upstreams`: declared and actually checked-out LoopCD/LoopVQ commits + match flags
- `model`: checkpoint, revision, dtype, trust_remote_code; `model_path_resolved`
- `data`: dataset, config, split, revision, limit, scorer (or null for preflight)
- `seed`
- `recurrence`: `total_ut_steps`, native early-exit threshold/enabled, external early-exit
- `loopcd`: enabled, `k_amateur`, `k_expert`, `lambda_cd`, `alpha_plaus`
- `loopvq`: enabled, method, bits/element, group_dim, loops_coupled, calibration, fine_tuning
- `early_exit`: enabled, mode, threshold
- `generation`: decoding settings
- `environment`: full hardware/software snapshot (GPU name/VRAM/driver/CUDA, platform, Python, toolchain, package versions, torch CUDA runtime)
- `execution`: template + resolved command, expected output format/timeout, approval status
- `status`, timestamps, duration, exit code, errors, GPU memory summary, raw-output hashes, optional W&B info.

## Required metrics contract

`metrics.json` always contains these top-level keys:

| Key | Meaning |
|---|---|
| `accuracy` | Primary accuracy (for GSM8K baseline: official flexible-extract accuracy) |
| `accuracy_strict` | Official strict-match accuracy when available |
| `pass_at_1` | Pass@1 for code benchmarks; null with status elsewhere |
| `flops_per_generated_token` | Measured/accounted FLOPs per generated token |
| `peak_vram_mb` | Peak GPU memory (MB) |
| `prefill_latency_ms` | Prefill latency |
| `decode_latency_ms` | Decode latency per token/step as defined by the profiler |
| `throughput_tok_s` | Generated tokens / second |
| `end_to_end_latency_s` | Mean wall time per example |
| `metric_status` | Map key -> `measured`, `not_measured`, `not_measured_by_upstream_driver`, `not_applicable_*`, etc. |

**No fabricated placeholders:** fields that the upstream driver does not measure stay `null` and are explained in `metric_status`. For the first smoke test:

- `accuracy`/`accuracy_strict`, `end_to_end_latency_s`, `throughput_tok_s` (end-to-end, includes prefill and decode overhead), and `peak_vram_mb` (nvidia-smi monitor) are measured by the wrapper.
- `prefill_latency_ms`, `decode_latency_ms`, and `flops_per_generated_token` are **not** exposed separately by LoopCD's Ouro driver; they remain null until a dedicated profiler is implemented and validated. Do not report them as measured.
- `pass_at_1` is not applicable to GSM8K.

Peak VRAM from the monitor is an upper bound on process usage because `nvidia-smi` is host-wide; the preflight also reports `torch.cuda.max_memory_allocated()` inside the process.

## Validation

```bash
python analysis/validate_results.py results/raw
```

Checks required files/keys, config validity, status consistency, expected-output hash, presence of NVIDIA hardware for completed runs, null-vs-`measured` consistency, and rejects NaN/Infinity JSON literals.

## W&B

`--wandb` logs config, scalar metrics and uploads the raw run directory as a W&B artifact. If `wandb` is not installed or fails, tracking still succeeds locally and the error is recorded. Local JSON artifacts are always written first. A W&B project/entity is not configured in this repo to avoid inventing credentials; set `WANDB_PROJECT`/`WANDB_ENTITY` or use offline mode.
