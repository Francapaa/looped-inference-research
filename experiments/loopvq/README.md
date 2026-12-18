# LoopVQ (experiment C)

Status: **not started**. Do not calibrate, fine-tune codebooks or run LoopVQ evaluations until the Ouro baseline is validated and LoopCD/LoopVQ individual baselines are approved.

## What LoopVQ changes (and does not change)

- LoopVQ is loop-axis vector quantization of KV-cache keys/values.
- **Codebook calibration:** Fisher-weighted k-means++ on calibration sequences (default: 16 × 2048 tokens GPQA main minus Diamond). This is a calibration procedure, not base-model training.
- **Loop-aware codebook fine-tuning:** upstream `calibration/finetune_codebook.py` optimizes **codebook entries only** (Adam) to match clean final-loop output; base LLM weights are frozen. Every LoopVQ run config must record whether calibration and/or codebook fine-tuning was used (`loopvq.calibration`, `loopvq.fine_tuning`).
- **No base-model weight updates** are performed by LoopVQ in this project.
- Environment isolation:
  - `loopvq-build`: calibration (torch 2.8.0+cu128, Transformers 4.56.2, Python 3.11).
  - `loopvq-serve`: serving engine, `loopvq-sglang` fork from `implementations/LoopVQ/python` (torch 2.9.1, Transformers 5.3.0, CUDA 12.9 deps).
  - `loopvq-eval`: HTTP lm-eval/EvalPlus client (torch 2.5.1+cpu, Transformers 4.53.2).
- Upstream: `implementations/LoopVQ` at `d5d58c83fe5bc9a4ce470ae96c69b55f085e2977` (Apache-2.0, preserve LICENSE/NOTICE).
- Serving on Ampere/Ada cards: `PREFILL_BACKEND=triton`; GPUs must satisfy CUDA 12.9 driver support.
- Calibration defaults require gated `Idavidrein/gpqa` access.

Protocol discrepancy: upstream LoopVQ GSM8K uses lm-eval `gsm8k_cot_3shot` with 1024 max tokens, whereas LoopCD uses its own 3-shot driver with 256 tokens. Resolve/document the common protocol before comparing methods; see `docs/compatibility.md`.

When ready, read the upstream README and `experiments/loopvq_general/*` before running anything; do not start full calibration on a 24 GB host without checking memory requirements and explicit approval.
