# Looped Inference Research

Reproducible research infrastructure for studying the combination of **LoopCD** (loop-wise contrastive decoding), **LoopVQ** (loop-wise KV-cache vector quantization), and **training-free adaptive Early Exit** on Ouro-1.4B.

Research question: *Can we jointly optimize recurrent depth, KV-cache memory consumption, and decoding quality without retraining the base language model?*

## Current status (2026-12-18)

| Phase | Status |
|---|---|
| 1. Hardware and upstream inspection | Completed for the local host and both upstream repositories. No CUDA host is available yet. |
| 2. Project structure | Completed. |
| 3. Isolated environments | Manifests, provisioning scripts and validation scripts are ready. **Not installed/validated on the target host** because the local machine is Apple Silicon without Conda/CUDA and no remote GPU is configured. |
| 4. Download/load Ouro-1.4B | Scripted (`prepare_ouro_model.sh`, `preflight_ouro.py`). **Blocked:** no CUDA host and the model download was not started. |
| 5. GSM8K smoke test | Scripted and tracked. **Blocked:** depends on Phases 3–4. No smoke-test result exists. |
| 6. Report | Completed in [`docs/initial-report.md`](docs/initial-report.md). |

No GPU instance was created, no model weights were downloaded, no calibration or benchmark run was started, and no results were fabricated. `results/raw/`, `results/processed/` and `results/figures/` contain no experimental data.

## Repository layout

```text
looped-inference-research/
├── implementations/          # official LoopCD and LoopVQ checkouts (pinned, unmodified, gitignored)
├── experiments/
│   ├── baseline/             # preflight + runtime compatibility shim for the official Ouro baseline
│   ├── loopcd/               # reserved: not implemented before baseline reproduction
│   ├── loopvq/               # reserved
│   ├── early_exit/           # reserved
│   └── combined/             # reserved
├── benchmarks/               # protocol notes for gsm8k, math500, humaneval
├── configs/
│   ├── upstreams.json        # exact repo/model/dataset SHAs and license notes
│   └── experiments/          # one JSON config per experiment
├── environments/             # Conda manifests, pip direct dependencies, exported locks
├── results/{raw,processed,figures}/
├── scripts/                  # setup, model preparation, guarded baseline launchers
├── analysis/                 # hardware snapshot, tracking, result validation, tests
├── papers/                   # reading list / citations
└── docs/                     # hardware, environments, tracking, compatibility, report
```

## Start here

- [Initial report](docs/initial-report.md)
- [Hardware report and instance recommendation](docs/hardware.md)
- [Upstream repositories, SHAs, model and licenses](docs/upstreams.md)
- [Environments and dependency isolation](docs/environments.md)
- [Experiment tracking contract](docs/experiment-tracking.md)
- [Model download/loading plan and verification status](docs/model-loading.md)
- [Baseline smoke test status](docs/baseline-smoke.md)
- [Known compatibility issues](docs/compatibility.md)

## Quick start on an approved Ubuntu CUDA host

```bash
# 0) Install Miniconda/Miniforge first; accept GPQA terms/token only if calibration will be run later.
bash scripts/setup_remote.sh          # hardware snapshot + pinned upstream checkouts + 5 Conda envs

# 1) Download Ouro-1.4B at its pinned revision and apply LoopCD's official Ouro cache patch
conda run -n loopcd bash scripts/prepare_ouro_model.sh

# 2) Preflight (load + recurrent cache check) then 3-example GSM8K smoke test
conda run -n loopcd bash scripts/run_baseline_smoke.sh

# 3) Validate the raw run directory contract
conda run -n main python analysis/validate_results.py results/raw
```

The full GSM8K baseline is intentionally guarded and is **not** part of the initial smoke test:

```bash
# Only after explicit approval:
APPROVE_FULL_BASELINE=1 conda run -n loopcd bash scripts/run_baseline_official.sh
```

## Rules encoded in this repository

- Upstream source trees are never edited; compatibility fixes live in `experiments/baseline/` or in official patch helpers applied to downloaded model files.
- Each method has its own environment; no single environment mixes LoopCD, LoopVQ serving, LoopVQ eval, LoopVQ calibration and analysis.
- Every run is tracked with config, unique ID, git/upstream SHAs, model/dataset revisions, hardware/software metadata, raw outputs and normalized metrics.
- Unmeasured quantities are stored as `null` with an explicit reason in `metric_status`; they are never filled with estimates as if measured.
- Full benchmark configs set `execution.requires_approval=true` and cannot run without `--approve`.
