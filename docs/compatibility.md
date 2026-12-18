# Known compatibility issues and blockers

Status as of 2026-12-18. None of these were hidden by modifying upstream code.

## Environment / execution blockers

1. **No CUDA host available.** Local machine is Apple M5 (macOS, 16 GiB unified memory, Metal only) with no Conda, no NVIDIA GPU/CUDA, and no configured GPU SSH target. Phases 3–5 cannot be truly validated locally. No cloud GPU was created (requires approval). See `docs/hardware.md`.
2. **No exact lockfiles yet.** Upstream dependencies contain ranges/unpinned packages and conda/pip resolution is platform-specific. Locks are exported on the target host to `environments/locks/`; do not treat hand-written manifests as a substitute for frozen transitive versions.

## LoopCD issues

3. **Missing license.** LoopCD has no LICENSE file and GitHub reports no license. Treat as all rights reserved; do not copy/redistribute upstream code without permission. Our code calls the checkout at runtime and does not copy LoopCD source.
4. **`setup_env.sh` is not an installer.** README/INSTALL claim it creates a venv and applies patches; the script only exports `PYTHONPATH`. We install dependencies from our manifest and apply official patch scripts explicitly.
5. **Ouro task-helper path bug.** At pin `49a18d99`, `loopcd/ouro/run.py::_load_task_helper` looks in `loopcd/helpers/`, which does not exist; task helpers are in `loopcd/eval/`. This would make `python -m loopcd.ouro.run --task gsm8k` fail with a missing file. `experiments/baseline/run_upstream_ouro.py` replaces only that loader function at runtime; upstream files remain untouched. This shim has not yet been exercised on a GPU host.
6. **Ouro cache patch must be applied before loading.** LoopCD docs require `loopcd/ouro/patch_ouro_cache.py` under `transformers>=4.54`; the upstream setup script does not apply it. The pinned Ouro modeling file still defines `UniversalTransformerCache` with direct `self.key_cache`/`value_cache` assignment and no `get_mask_sizes` override. `scripts/prepare_ouro_model.sh` runs the official patch against the HF cache. Must verify patch output says `patched` (or `already-patched`) on the target host; if it says `unknown-format`, stop and investigate rather than editing upstream.
7. **Evaluator version drift.** `requirements.txt` pins `lm-eval[math]==0.4.9.2`; `third_party/README.md` says `lm-eval==0.4.4`; `evalplus` is unpinned in requirements but documented as `0.3.1`. We use 0.4.9.2 + 0.3.1; verify MATH-500 Minerva scorer import behavior on the target host.
8. **No dataset revision in upstream driver.** `datasets.load_dataset("gsm8k", ...)` omits revision. Our runtime shim pins the datasets revision from the experiment config. Verify `datasets.load_dataset("gsm8k", "main", revision=<sha>)` accepts the alias offline/online on the target host.
9. **LoopCD reported Ouro numbers vs baseline target.** LoopCD's docs table reports optimized Ouro results but does not give an Ouro baseline row; LoopVQ uses a different GSM8K protocol (1024 tokens). Define a clear reference condition before claiming reproduction; hardware/runtime differences do not invalidate correctness but must be documented.

## LoopVQ issues / risks to validate after baseline

10. **Four incompatible stacks.** `setup_envs.sh` isolates Transformers 4.56.2 + torch 2.8.0+cu128 (build), Transformers 5.3.0 + torch 2.9.1 (serve), Transformers 4.53.2 + lm_eval 0.4.9 (eval), and LoopCD's 4.54.1 + torch 2.5.1. Do not merge them.
11. **CUDA 12.9 serving dependency.** `pyproject.toml` pins `cuda-python==12.9`, `torch==2.9.1`, FlashInfer `0.6.7.post3`, `flash-attn-4>=4.0.0b4`, SGLang kernel 0.4.1. Host driver must support CUDA 12.9. On RTX 3090/A5000 use `PREFILL_BACKEND=triton` (fa3 needs Hopper+). Native extension installation may fail on some marketplace hosts; capture exact error before considering another GPU.
12. **Transformers 4.56.2 vs model-card `<4.56.0`.** LoopVQ's calibration env pins 4.56.2 despite the Ouro model card recommendation. This is upstream's choice; validate Ouro load and calibration numerics in that env before any LoopVQ run.
13. **GPQA is gated.** LoopVQ calibration defaults to GPQA main minus Diamond; accepting its terms and configuring HF auth is required for calibration (not baseline).
14. **External Calibration/fine-tuning changes codebook entries only.** LoopVQ calibration fits Fisher-weighted k-means codebooks and loop-aware fine-tuning optimizes codebook entries to match final-loop output while the base LLM weights are frozen. This distinction must be documented in every LoopVQ run config; it is not base-model weight training.
15. **Memory sizing.** 24 GB is the target for Ouro-1.4B with checkpointing; 2.6B calibration buffers are much larger (comments mention ~48 GB buffers for 2.6B). Out of scope for first milestone.

## Evaluation protocol inconsistency

16. **LoopCD GSM8K protocol:** 3-shot Q/A prompt, greedy, `max_new_tokens=256`, stops `\n\n`, `Q:`, `</s>`, flexible + strict regex.
17. **LoopVQ GSM8K protocol:** lm_eval `gsm8k_cot_3shot` (first 3 fixed exemplars, Q/A completion format), greedy, `max_gen_toks=1024`, same flexible/strict filter families. Same datasets but different generation budget and harness.
18. **Consequence:** scores from LoopCD and LoopVQ harnesses are not directly comparable until a single protocol is chosen for A–H. Keep the official protocol for each method's individual reproduction, then lock a common protocol (dataset revision, prompt, max tokens, stop strings, scorer, seed, generation settings) for Pareto comparisons. Do not tune one method on the other's test protocol.
19. **LoopVQ eval client lacks dataset revision flag.** Before fair comparisons, pin the lm_eval dataset snapshot (e.g., pre-cached offline snapshot or harness extension recorded in config) and store revision in metadata. Upstream current scripts as inspected do not pass `revision`.

## Tracking limitations

20. **Upstream drivers do not measure all required efficiency fields.** LoopCD Ouro JSON has per-example latency (`dt_s`) and generated tokens, not separate prefill/decode latency or FLOPs. The tracker records end-to-end latency/throughput and peak VRAM, and leaves prefill/decode/FLOPs as `null` with reasons. A dedicated profiling harness is required before compute-quality claims.
21. **VRAM polling is host-wide.** Do not run other GPU jobs while a tracked experiment is active; preflight also records process-scoped `torch.cuda.max_memory_allocated()`.
22. **`run_experiment.py` cannot mark a run completed on a host without CUDA**; `validate_results.py` flags completed runs lacking NVIDIA metadata. Local unit tests deliberately do not create results in `results/raw/`.
