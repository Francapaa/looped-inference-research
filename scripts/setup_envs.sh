#!/usr/bin/env bash
# Create/validate the five isolated Conda environments on an Ubuntu CUDA host.
# Usage: bash scripts/setup_envs.sh [loopcd|loopvq-serve|loopvq-eval|loopvq-build|main ...]
# With no arguments, all environments are processed.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"

command -v conda >/dev/null 2>&1 || {
  echo "error: conda not found on PATH. Install Miniconda/Miniforge first (see docs/environments.md)." >&2
  exit 2
}
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

ALL=(loopcd loopvq-serve loopvq-eval loopvq-build main)
if [[ $# -gt 0 ]]; then
  TARGETS=("$@")
else
  TARGETS=("${ALL[@]}")
fi
for target in "${TARGETS[@]}"; do
  case "$target" in
    loopcd|loopvq-serve|loopvq-eval|loopvq-build|main) ;;
    *) echo "error: unknown environment '$target'" >&2; exit 2 ;;
  esac
done

env_exists() {
  local name="$1"
  conda env list | awk 'NF && $1 !~ /^#/ {print $1}' | grep -qx "$name"
}

ensure_env() {
  local name="$1" python_version="$2"
  if ! env_exists "$name"; then
    echo "== creating $name (python=$python_version)"
    conda create -y -n "$name" "python=$python_version" pip
  else
    echo "== reusing existing $name"
  fi
}

pip_in_env() {
  local name="$1"; shift
  conda run -n "$name" --no-capture-output python -m pip "$@"
}

export_lock() {
  local name="$1"
  mkdir -p "$ROOT/environments/locks"
  conda run -n "$name" python -m pip freeze \
    > "$ROOT/environments/locks/${name}.pip.txt"
  conda list -n "$name" --explicit \
    > "$ROOT/environments/locks/${name}.conda.txt"
  echo "[lock] environments/locks/${name}.{pip,conda}.txt"
}

setup_loopcd() {
  ensure_env loopcd 3.10
  pip_in_env loopcd install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
  pip_in_env loopcd install -r "$ROOT/environments/loopcd.requirements.txt"
  conda run -n loopcd python - <<'PY'
import evalplus, lm_eval, torch, transformers
assert transformers.__version__ == "4.54.1", transformers.__version__
assert torch.__version__.startswith("2.5.1"), torch.__version__
print(f"ok loopcd: torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
PY
  export_lock loopcd
}

setup_loopvq_serve() {
  ensure_env loopvq-serve 3.10
  pip_in_env loopvq-serve install -e "$ROOT/implementations/LoopVQ/python"
  if [[ "${LOOPVQ_SKIP_CUDA_CHECK:-0}" == "1" ]]; then
    conda run -n loopvq-serve python - <<'PY'
import sglang, torch, transformers
print(f"ok loopvq-serve (import only): torch={torch.__version__} transformers={transformers.__version__}")
PY
  else
    conda run -n loopvq-serve python - <<'PY'
import torch, sglang, transformers
assert torch.__version__.startswith("2.9.1"), torch.__version__
assert transformers.__version__ == "5.3.0", transformers.__version__
if not torch.cuda.is_available():
    raise SystemExit("loopvq-serve installed but CUDA is not available; rerun on the GPU host")
print(f"ok loopvq-serve: torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
PY
  fi
  export_lock loopvq-serve
}

setup_loopvq_eval() {
  ensure_env loopvq-eval 3.10
  pip_in_env loopvq-eval install torch==2.5.1+cpu \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple
  pip_in_env loopvq-eval install -r "$ROOT/environments/loopvq-eval.requirements.txt"
  conda run -n loopvq-eval python - <<'PY'
import evalplus, lm_eval, math_verify, torch, transformers
assert transformers.__version__ == "4.53.2", transformers.__version__
print(f"ok loopvq-eval: torch={torch.__version__} transformers={transformers.__version__}")
PY
  export_lock loopvq-eval
}

setup_loopvq_build() {
  ensure_env loopvq-build 3.11
  pip_in_env loopvq-build install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
  pip_in_env loopvq-build install -r "$ROOT/environments/loopvq-build.requirements.txt"
  conda run -n loopvq-build python - <<'PY'
import networkx, torch, transformers
assert transformers.__version__ == "4.56.2", transformers.__version__
assert torch.__version__.startswith("2.8.0"), torch.__version__
print(f"ok loopvq-build: torch={torch.__version__} cuda={torch.version.cuda} transformers={transformers.__version__}")
PY
  export_lock loopvq-build
}

setup_main() {
  ensure_env main 3.11
  pip_in_env main install -r "$ROOT/environments/main.requirements.txt"
  conda run -n main python - <<'PY'
import jsonschema, matplotlib, numpy, pandas, pytest, wandb, yaml
print(f"ok main: numpy={numpy.__version__} pandas={pandas.__version__} wandb={wandb.__version__}")
PY
  export_lock main
}

for target in "${TARGETS[@]}"; do
  "setup_${target//-/_}"
done
echo "Environment setup requested completed: ${TARGETS[*]}"
