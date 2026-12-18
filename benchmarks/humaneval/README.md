# HumanEval / HumanEval+ evaluation notes

Status: protocol notes only; **not executed**.

- Dataset: HumanEval+ loaded via `evalplus.data.get_human_eval_plus()` (base `openai/openai_humaneval` revision `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544`, public/non-gated; evalplus resolves its own version/hash, record it in metadata).
- LoopCD: `loopcd/eval/eval_humaneval.py` uses evalplus sanitization/test harness; docs list `max_new_tokens=512` for Ouro paper runs.
- LoopVQ: general table uses `evalplus_humaneval` with `scripts/run_evalplus_api.py --prompt_style plain`; EvalPlus version pinned to `0.3.1` in `loopvq-eval`.
- Report `pass@1` (and note whether base or plus tests), prompt format, generation budget, sandbox/execution policy and evalplus version. Keep raw completions for re-scoring.
