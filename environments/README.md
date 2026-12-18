# Environment manifests

Five isolated environments are defined here:

- `loopcd.yml` + `loopcd.requirements.txt`
- `loopvq-serve.yml` (authoritative deps: `implementations/LoopVQ/python/pyproject.toml`)
- `loopvq-eval.yml` + `loopvq-eval.requirements.txt`
- `loopvq-build.yml` + `loopvq-build.requirements.txt`
- `main.yml` + `main.requirements.txt`

Exact installed package sets are exported on the target Ubuntu host to `locks/<env>.pip.txt` and `locks/<env>.conda.txt` by `scripts/setup_envs.sh` or `scripts/export_env_locks.sh`. See `docs/environments.md` for commands, rationale and current validation status.
