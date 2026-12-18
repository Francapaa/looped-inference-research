# MATH-500 evaluation notes

Status: protocol notes only; **not executed**.

- Dataset: `HuggingFaceH4/MATH-500`, pinned revision `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`, public/non-gated.
- LoopCD: `loopcd/eval/eval_math500.py` uses lm-evaluation-harness Minerva answer normalization/scorer and `math_verify` equivalence; docs list `max_new_tokens=512` for Ouro paper runs.
- LoopVQ: general table uses `math500_mv` via `scripts/run_math500_api.py` (ResidualQuant-aligned protocol); implementation has not been audited in detail yet.
- Must unify prompt, max tokens, stop strings, revision and scorer before method comparisons. Do not assume LoopCD and LoopVQ MATH-500 numbers are directly comparable.
