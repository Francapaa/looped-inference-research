# GSM8K evaluation notes

Dataset: `openai/gsm8k`, config `main`, split `test` (1,319 examples), pinned revision `740312add88f781978c0658806c59bc2815b9866`. Public, non-gated.

## Protocol A — LoopCD official Ouro baseline/smoke (used for first milestone)

- Driver: `implementations/LoopCD/loopcd/ouro/run.py` (`--ka-mode full` for baseline), wrapped by `experiments/baseline/run_upstream_ouro.py`.
- Prompt: 3 fixed Q/A exemplars from `loopcd/eval/eval_gsm8k.py`; completion format.
- Decoding: greedy (`do_sample=False`), `max_new_tokens=256`.
- Stop strings: `\n\n`, `Q:`, `</s>`.
- Scoring: official flexible extract (last number) and strict (`The answer is X.`).
- Dataset revision injected by our shim because upstream omits it.
- Smoke config uses `limit=3` (pipeline check only).

## Protocol B — LoopVQ official general table

- lm-eval task `gsm8k_cot_3shot` from `implementations/LoopVQ/tasks/gsm8k_cot_3shot`.
- First 3 fixed exemplars, completion format (base models use `BASE_MODEL_EVAL=1`).
- Greedy, `max_gen_toks=1024`.
- Stop strings: `Q:`, `Question:`, `</s>`, `<|im_end|>`.
- Strict and flexible regex filters (same families as lm-eval's gsm8k_cot).
- LoopVQ scripts currently do not pass a dataset revision; must be pinned before comparative runs.

## Comparability warning

Protocols A and B differ in generation budget (256 vs 1024) and harness. Use A for the initial official baseline reproduction, then define and lock one common protocol before comparing methods A–H. Never mix numbers from different protocols in a Pareto plot without labeling.
