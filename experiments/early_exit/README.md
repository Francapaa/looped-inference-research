# Early Exit (experiment D)

Status: **not started**. No external early-exit implementation exists yet; only design constraints and tracking fields are prepared.

## Distinguish two mechanisms

1. **Ouro native adaptive readout:** the model's `early_exit_gate` produces an exit distribution; `early_exit_threshold` selects an earlier loop's hidden state for logits. In the reference HF `OuroForCausalLM.forward`, **all four loop iterations still execute** — this is adaptive readout, not compute-saving early termination. Default `early_exit_threshold=1.0` chooses the final loop.
2. **Proposed external convergence-based Early Exit (ours):** a training-free policy that decides per token whether to stop executing remaining recurrent loops based on convergence of hidden states/logits (e.g., agreement between consecutive loop iterations), actually skipping compute and KV slots.

Tracker fields:
- `recurrence.total_ut_steps`, `recurrence.native_early_exit_threshold`, `recurrence.native_early_exit_enabled`
- `early_exit.{enabled,mode,threshold}` for the external policy.

Evaluation must report actual loops executed on average (compute saved), not merely the nominal threshold, plus quality, latency, peak VRAM, KV-cache size and FLOPs. Baselines should include native Ouro threshold sweeps and fixed-loop truncation so the external policy is compared fairly. Do not modify the base model weights.
