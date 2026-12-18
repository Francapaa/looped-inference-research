# Upstream repositories, commits, model and licenses

All values were verified against the remotes/Hugging Face API on **2026-12-18** and are stored machine-readably in [`configs/upstreams.json`](../configs/upstreams.json).

## Repositories

| Project | URL | Pinned commit | Commit date | License |
|---|---|---|---|---|
| LoopCD | <https://github.com/byeonghoyu/LoopCD> | `49a18d992785208ab171ad442bd5e29f04a71354` | 2026-10-16 08:01:28 UTC | **No license declared** |
| LoopVQ | <https://github.com/mscheong01/LoopVQ> | `d5d58c83fe5bc9a4ce470ae96c69b55f085e2977` | 2026-11-11 05:42:12 UTC | Apache-2.0 |

Checkouts live at `implementations/LoopCD` and `implementations/LoopVQ`. They are full Git clones, kept unmodified, and gitignored to avoid committing third-party source. Recreate/verify with `bash scripts/setup_upstreams.sh`.

### License notes

- **LoopCD:** no `LICENSE`/`COPYING` file; GitHub API reports `license: null`. By default this means all rights reserved. We do not copy or redistribute LoopCD code; our baseline compatibility shim calls the checkout at runtime. Obtain permission/clarification from the authors before redistributing code or derived implementations.
- **LoopVQ:** Apache-2.0 with `NOTICE`. It contains an SGLang fork (Apache-2.0, based on upstream SGLang `c554dc5c64b661f2c53225b03a76359eaddc39e4`), TaSQ-derived code (Apache-2.0), and LongBench prompts/metrics (MIT). Preserve `LICENSE` and `NOTICE`.

## Model: ByteDance/Ouro-1.4B

| Field | Value |
|---|---|
| Repo | `ByteDance/Ouro-1.4B` |
| Revision | `574fa66cb8bf5abdc979642d01cf2b79b16bfab1` (last modified 2026-01-18) |
| Access | Public, not gated, not private |
| Declared license | Apache-2.0 in model card/tags; no standalone LICENSE file in the repo at this revision |
| Usage note | Model card: intended for research purposes only, as-is, no production warranty |
| Architecture | `OuroForCausalLM` (custom remote code) |
| Params / layers / heads | 1.4B / 24 / 16 (MHA, head_dim 128) |
| Recurrent steps | `total_ut_steps=4`, `early_exit_threshold=1.0` |
| Context | `max_position_embeddings=65536` (training context 4K) |
| Dtype / weights | bfloat16; `model.safetensors` = 2,869,336,434 bytes |
| Transformers guidance | Model card asks for `transformers<4.56.0`, recommends `4.54.1` |

### Adaptive exit in Ouro (native mechanism)

Ouro's `OuroForCausalLM.forward` always runs all `total_ut_steps` loop iterations and computes an exit distribution from `early_exit_gate` logits. With `exit_threshold=1.0` (default) it selects the last step; with a lower threshold it selects an earlier step's hidden state, but **does not skip computation of later loops** in the reference HF implementation. This is *adaptive readout*, not external compute-saving Early Exit. Our proposed convergence-based policy must be documented and evaluated as a separate external mechanism.

## Datasets (revisions recorded for reproducibility)

| Benchmark | HF repo | Revision | Gated |
|---|---|---|---|
| GSM8K | `openai/gsm8k` (`main`, `test`) | `740312add88f781978c0658806c59bc2815b9866` | No |
| MATH-500 | `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` | No |
| HumanEval | `openai/openai_humaneval` | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` | No |
| GPQA (calibration only) | `Idavidrein/gpqa` | resolve and record at calibration time | **Yes** — accept terms + HF token |

LoopCD's driver does not pass a dataset revision; `experiments/baseline/run_upstream_ouro.py` injects `LOOPED_DATASET_REVISION` into `datasets.load_dataset`. LoopVQ's lm-eval client also lacks a revision flag; pinning its dataset snapshot must be handled before running LoopVQ comparisons (see `docs/compatibility.md`).
