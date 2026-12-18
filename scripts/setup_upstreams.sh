#!/usr/bin/env bash
# Clone or verify the two official repositories at their pinned commits.
# Never edits upstream files. If a checkout is missing or at the wrong commit,
# it is restored/moved to the pinned commit; tracked local modifications abort.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

clone_pinned() {
  local name="$1" url="$2" path="$3" expected="$4"
  local full="$ROOT/$path"
  if [[ ! -d "$full/.git" ]]; then
    mkdir -p "$(dirname "$full")"
    git clone "$url" "$full"
  fi
  git -C "$full" fetch --all --tags --prune
  local actual
  actual="$(git -C "$full" rev-parse HEAD)"
  if [[ "$actual" != "$expected" ]]; then
    if ! git -C "$full" cat-file -e "$expected^{commit}" 2>/dev/null; then
      echo "error: pinned commit $expected for $name not found in $url" >&2
      exit 1
    fi
    git -C "$full" checkout --detach "$expected"
    actual="$(git -C "$full" rev-parse HEAD)"
  fi
  if [[ "$actual" != "$expected" ]]; then
    echo "error: $name checkout is $actual, expected $expected" >&2
    exit 1
  fi
  if [[ -n "$(git -C "$full" status --porcelain --untracked-files=no)" ]]; then
    echo "error: $name has tracked modifications; refusing to touch upstream source" >&2
    git -C "$full" status --short >&2
    exit 1
  fi
  echo "[upstream] $name @ $actual ($full)"
}

clone_pinned LoopCD "https://github.com/byeonghoyu/LoopCD.git" \
  "implementations/LoopCD" "49a18d992785208ab171ad442bd5e29f04a71354"
clone_pinned LoopVQ "https://github.com/mscheong01/LoopVQ.git" \
  "implementations/LoopVQ" "d5d58c83fe5bc9a4ce470ae96c69b55f085e2977"

echo "Upstream checkouts verified. Licenses: LoopVQ Apache-2.0; LoopCD has no declared license."
