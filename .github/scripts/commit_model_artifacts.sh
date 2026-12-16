#!/usr/bin/env bash
# Commit one model's public folder and push it to main.
# Parallel model jobs touch disjoint folders, so a rebase onto a commit pushed
# by another job in the meantime never conflicts; retry a few times.
# Usage: PATHS="<git pathspecs>" commit_model_artifacts.sh "<commit message>"
set -euo pipefail
message="$1"
read -r -a pathspecs <<< "$PATHS"

# Never publish the literal API key, whatever wrote it.
python - "${pathspecs[@]}" <<'PY'
import os, sys
from pathlib import Path
key = os.getenv("ENTSOE_API_KEY", "").encode()
if key:
    for spec in sys.argv[1:]:
        if spec.startswith(":"):
            continue
        for path in Path(spec).rglob("*"):
            if path.is_file() and key in path.read_bytes():
                raise SystemExit(f"Credential value found in public artifact: {path.name}")
PY

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
git add -- "${pathspecs[@]}"
if git diff --cached --quiet; then
  echo "No changes to commit."
  exit 0
fi
git commit -q -m "$message"
for attempt in 1 2 3 4 5; do
  if git pull -q --rebase --autostash origin main && git push -q origin HEAD:main; then
    echo "Pushed on attempt $attempt."
    exit 0
  fi
  git rebase --abort 2>/dev/null || true
  sleep $((attempt * 5 + RANDOM % 5))
done
echo "Could not push after 5 attempts." >&2
exit 1
