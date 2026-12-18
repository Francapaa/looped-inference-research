# Initial infrastructure report (Phases 1–6)

Date: **2026-12-18**  
Scope: research infrastructure setup only. Stopped after Phase 6 as instructed. No GPU instance was launched, no model weights were downloaded, no benchmark/calibration/optimization run was started, and no metrics were fabricated.

## Executive summary

The repository structure, pinned upstream checkouts, isolated environment manifests/scripts, hardware report, model-preparation scripts, official-baseline compatibility shim, and experiment tracking/validation system are complete and locally tested. Execution of Phases 3–5 on GPU is **blocked** by the absence of an Ubuntu/CUDA host with Conda and SSH access. A 24 GB NVIDIA instance (RTX 3090/A5000 class) is recommended within the $20–50/month budget once approved.

## 1. Repository structure

Created and documented:

```text
implementations/            experiments/baseline/       benchmarks/gsm8k/
experiments/loopcd/         experiments/loopvq/         benchmarks/math500/
experiments/early_exit/     experiments/combined/       benchmarks/humaneval/
configs/experiments/        environments/locks/         results/raw/
results/processed/          results/figures/            scripts/
analysis/                   papers/                     docs/
```

Full layout is in `README.md`. Upstream checkouts are in `implementations/LoopCD` and `implementations/LoopVQ` (gitignored, pinned, unmodified). `experiments/baseline/` contains the preflight and runtime compatibility shim; the other experiment directories contain scope/gate documentation but no premature optimization code.

## 2. Installation instructions

On an approved Ubuntu CUDA host with Conda installed:

```bash
bash scripts/setup_remote.sh
conda run -n loopcd bash scripts/prepare_ouro_model.sh
conda run -n loopcd bash scripts/run_baseline_smoke.sh
conda run -n main python analysis/validate_results.py results/raw
```

`setup_remote.sh` captures hardware, verifies/restores pinned upstream clones, creates and validates five isolated environments, and exports lockfiles. Full manual per-environment commands are in `docs/environments.md`. The full baseline is separately guarded:

```bash
APPROVE_FULL_BASELINE=1 conda run -n loopcd bash scripts/run_baseline_official.sh
```

## 3. Environment dependency manifests

- `environments/loopcd.{yml,requirements.txt}`: Python 3.10, torch 2.5.1+cu124, Transformers 4.54.1, evalplus 0.3.1, lm-eval[math] 0.4.9.2.
- `environments/loopvq-serve.yml`: Python 3.10, editable `loopvq-sglang` from pinned LoopVQ `pyproject.toml` (torch 2.9.1, Transformers 5.3.0, CUDA 12.9 runtime packages).
- `environments/loopvq-eval.{yml,requirements.txt}`: Python 3.10, torch 2.5.1+cpu, Transformers 4.53.2, lm_eval 0.4.9, evalplus 0.3.1, math-verify 0.9.0, numpy<2.
- `environments/loopvq-build.{yml,requirements.txt}`: Python 3.11, torch 2.8.0+cu128, Transformers 4.56.2, calibration deps.
- `environments/main.{yml,requirements.txt}`: Python 3.11, CPU-only analysis/plotting/W&B/pytest.

Status: manifests and installer are ready, but **not installed/validated on the target host** (local Mac has no Conda/CUDA). `environments/locks/` is intentionally empty until real installations export exact transitive pins via `scripts/export_env_locks.sh`. Local stdlib unit tests pass (9/9) using system Python 3.9.6.

## 4. Hardware report

- Local: Apple M5, 10 logical CPUs, 16 GiB unified memory, 268.11 GiB free disk, macOS 26.6, no NVIDIA/CUDA, no Conda, no remote GPU configured.
- Target recommendation: 1× RTX 3090 24 GB or RTX A5000 24 GB, ≥16 vCPU, ≥32 GB RAM (64 GB preferred), ≥100 GB disk, Ubuntu 22.04/24.04, CUDA ≥12.9-capable driver for LoopVQ serving.
- Market references on 2026-12-18: Vast.ai RTX 3090 median ~$0.20–0.22/GPU-h (cheapest on-demand ~$0.15–0.17); RunPod Secure RTX A5000 $0.27/h. $20 buys ~74–100 GPU-h; $50 buys ~185–250 GPU-h depending on card. Storage/bandwidth are extra. Details and sources: `docs/hardware.md`.
- No instance was launched; provisioning requires explicit approval.

## 5. Repository commit SHAs and licenses

| Artifact | Revision | License |
|---|---|---|
| LoopCD | `49a18d992785208ab171ad442bd5e29f04a71354` | **No license declared** (all rights reserved; do not redistribute code) |
| LoopVQ | `d5d58c83fe5bc9a4ce470ae96c69b55f085e2977` | Apache-2.0 (with NOTICE; includes SGLang fork Apache-2.0, TaSQ Apache-2.0, LongBench MIT) |
| ByteDance/Ouro-1.4B | `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` | Apache-2.0 declared in card/tags; research-only caveat; public, non-gated |
| GSM8K | `740312add88f781978c0658806c59bc2815b9866` | public |
| MATH-500 | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | public |
| HumanEval | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | public |
| GPQA (future calibration only) | gated | accept terms + HF token |

Machine-readable values: `configs/upstreams.json`. Checkouts were inspected before any dependency installation.

## 6. Model loading verification

**Not executed — blocked.** No CUDA host, no model download (2.87 GB weights) was started. The pipeline is scripted:

1. `scripts/prepare_ouro_model.sh`: downloads exact revision into HF cache, verifies snapshot SHA/files, writes pointer + manifest, applies LoopCD's official `patch_ouro_cache.py` (needed for Transformers ≥4.54).
2. `scripts/run_baseline_preflight.sh` -> `experiments/baseline/preflight_ouro.py`: requires CUDA; checks bfloat16 load, 4 recurrent steps, 96-slot cache, full-vs-cached incremental logits equivalence, one-token greedy generation and process peak VRAM.

No claim of successful model loading is made yet.

## 7. First smoke-test results

**No results exist.** `results/raw/` contains no experimental data. The 3-example GSM8K smoke test is configured and tracked (`configs/experiments/baseline_ouro14b_gsm8k_smoke.json`) but not run. It uses the official LoopCD Ouro baseline path (`ka-mode=full`, greedy, 3-shot, max_new_tokens=256, limit=3) through a runtime shim that fixes the upstream helper-path bug and pins the dataset revision. Planned raw outputs: `predictions.json`, `metrics.json`, `metadata.json`, `run.log`, `config.json`, `command.txt`.

## 8. Exact reproduction commands

```bash
# Local validation of tracking/contracts (no GPU required)
python3 -m unittest discover -s analysis/tests -v

# On approved Ubuntu CUDA host (Conda preinstalled)
bash scripts/setup_upstreams.sh
bash scripts/setup_envs.sh
bash scripts/check_host.sh docs/hardware.remote.json

# Phase 4
conda run -n loopcd bash scripts/prepare_ouro_model.sh
conda run -n loopcd bash scripts/run_baseline_preflight.sh

# Phase 5
conda run -n loopcd bash scripts/run_baseline_smoke.sh
conda run -n main python analysis/validate_results.py results/raw

# Later, only after explicit approval
APPROVE_FULL_BASELINE=1 conda run -n loopcd bash scripts/run_baseline_official.sh
```

## 9. Known compatibility issues

Full list in `docs/compatibility.md`; highlights:

- No CUDA/Conda host available; Phases 3–5 blocked.
- LoopCD has **no license**; no upstream code copied.
- LoopCD `setup_env.sh` only sets `PYTHONPATH` (does not install/apply patches as docs claim).
- LoopCD Ouro driver references nonexistent `loopcd/helpers/`; runtime shim maps to `loopcd/eval/`.
- Ouro cache patch required under Transformers ≥4.54 and not applied by upstream setup script; official patch is invoked explicitly during model preparation.
- Upstream dependency/protocol drift: lm-eval 0.4.9.2 vs doc 0.4.4; LoopVQ build 4.56.2 vs comment 4.57.x; LoopCD vs LoopVQ GSM8K budgets 256 vs 1024; LoopVQ lm-eval lacks dataset revision flag.
- LoopVQ serving needs CUDA 12.9-capable driver and heavy native packages; use Triton prefill on Ampere/Ada; exact environment install must be validated on target.
- Ouro native "early exit" is adaptive readout after computing all steps; our external convergence policy must actually skip loops and is not implemented yet.
- Upstream drivers do not expose separate prefill/decode latency or FLOPs; tracker stores them as null with explicit reasons until profiled.

## 10. Recommended next steps

1. **Approve and provision one 24 GB GPU instance** (or provide SSH access to an existing Ubuntu CUDA host) within budget; verify driver CUDA ≥12.9 and disk ≥100 GB.
2. Run `scripts/setup_remote.sh`; confirm all five env validations pass and commit exported `environments/locks/*`.
3. Run `scripts/prepare_ouro_model.sh` and `scripts/run_baseline_preflight.sh`; verify cache patch status and preflight checks.
4. Run the 3-example GSM8K smoke test via tracker; inspect raw predictions/logs, peak VRAM and latency; resolve any shim/patch issue without editing upstream.
5. Review smoke metrics and request explicit approval for the full GSM8K baseline, then document differences from published conditions.
6. Only after baseline review: pin common evaluation protocol and dataset snapshots, implement/validate one method at a time (LoopCD, LoopVQ, external Early Exit), then combinations E–H and Pareto analysis.
