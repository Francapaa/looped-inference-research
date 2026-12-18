# LoopCD (experiment B)

Status: **not started**. Do not implement or run until the Ouro baseline (experiment A) is validated and the baseline has been reviewed.

- Method type: **training-free** loop-wise contrastive decoding.
- Upstream: `implementations/LoopCD` at `49a18d992785208ab171ad442bd5e29f04a71354` (no declared license; see `docs/upstreams.md`).
- Environment: `loopcd` (Transformers 4.54.1, torch 2.5.1+cu124).
- Ouro driver parameters for future runs: `ka-mode=fixed`, `k-amateur`, `lambda-cd`, `alpha-plaus`; expert loop is final step (`total_ut_steps=4`).
- Planned config fields already exist in the tracker schema: `loopcd.{enabled,k_amateur,k_expert,lambda_cd,alpha_plaus}`.

Any adaptation must live under this directory and keep the upstream checkout unmodified. For the first LoopCD run, mirror the official Ouro evaluation protocol and track seed, dataset revision, recurrent loops, and all decoding hyperparameters. The official Ouro helper-path bug and cache patch requirements are documented in `docs/compatibility.md`; verify the unmodified driver path with the shim before adding any adaptation.
