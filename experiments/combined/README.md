# Combined experiments (E–H)

Status: **not started**. Hard gate: only after individual baselines A (baseline), B (LoopCD), C (LoopVQ) and D (Early Exit) are reproduced/validated and explicitly approved.

Planned matrix:

| ID | LoopCD | LoopVQ | External Early Exit |
|---|---|---|---|
| E | yes | yes | no |
| F | yes | no | yes |
| G | no | yes | yes |
| H | yes | yes | yes |

Use one locked common evaluation protocol across A–H (GSM8K, MATH-500, HumanEval; same dataset revisions, prompts, seeds, decoding settings, scorer) and report quality vs FLOPs/token, end-to-end latency, peak VRAM, KV-cache memory and throughput, producing Pareto curves. Raw outputs and per-run metadata must be retained, not just aggregates.
