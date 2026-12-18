# First milestone: baseline smoke test

Status: **not run** — blocked on an approved CUDA instance and Phase 3/4 validation. No smoke-test metrics exist.

## Planned command

```bash
conda run -n loopcd bash scripts/run_baseline_smoke.sh
```

By default it runs the Phase 4 preflight first (unless `SKIP_PREFLIGHT=1`), then:

```bash
python -m analysis.run_experiment \
  --config configs/experiments/baseline_ouro14b_gsm8k_smoke.json \
  --results-dir results/raw
```

The config executes the official LoopCD path **without optimization**:

- `--model {model_path}` (pinned local snapshot; no network model resolution)
- `--task gsm8k --ka-mode full --max-new-tokens 256 --limit 3 --shard-idx 0 --shard-count 1`
- `experiments/baseline/run_upstream_ouro.py` calls unmodified `loopcd.ouro.run.main()` with two runtime shims:
  - fixes the upstream helper lookup from nonexistent `loopcd/helpers` to `loopcd/eval`;
  - injects dataset revision `740312add88f781978c0658806c59bc2815b9866` into `datasets.load_dataset`.
- LoopCD's official GSM8K prompt, 3-shot exemplars, stop strings, scoring regexes (`flex`/`strict`) and greedy generation are unchanged.
- `data.limit=3`; this is only a pipeline smoke test, not an accuracy result and must not be compared to full-benchmark numbers.

## What will be saved

Under `results/raw/baseline_ouro14b_gsm8k_smoke__<timestamp>__<suffix>/`:

- `predictions.json`: official upstream JSON with per-row `doc_id`, completion, flex/strict flags, generated token count, latency.
- `metrics.json`: flexible/strict accuracy on 3 examples, mean end-to-end latency, end-to-end throughput, peak VRAM via `nvidia-smi`, and explicit nulls/reasons for unmeasured prefill/decode/FLOPs.
- `metadata.json`: environment, GPU/CUDA/torch/transformers, model/dataset revisions, upstream SHAs, config hash, command, status.
- `config.json`, `command.txt`, `run.log`.

## Planned next validation (not smoke)

After reviewing smoke results and explicitly approving:
1. Run the full GSM8K official baseline (`configs/experiments/baseline_ouro14b_gsm8k_official.json`, requires `APPROVE_FULL_BASELINE=1` and `--approve`).
2. Save predictions/metrics and compare with published conditions; document any differences (prompt protocol, max tokens, dataset revision, Transformers version, hardware, greedy determinism).
3. Do not start LoopCD, LoopVQ, Early Exit or combined experiments until their individual baselines are reproduced/characterized.
