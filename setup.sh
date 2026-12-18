#!/usr/bin/env bash
# One script that prepares everything: environment, database, datasets, trained model.
#   ./setup.sh            full run (downloads public Kaggle datasets, ~1.5 GB, trains, evaluates)
#   ./setup.sh --sample   fast demo on the tiny synthetic sample (no downloads)
set -euo pipefail
cd "$(dirname "$0")"

# uv may be installed but not on PATH yet (fresh install, new terminal)
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] uv not found, installing it (Python environment manager) ..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

echo "[setup] installing Python dependencies (uv sync) ..."
uv sync

echo "[setup] database + datasets + training ..."
uv run phishguard setup "$@"

echo "[setup] demo scan of the sample .eml files ..."
uv run phishguard scan samples/eml
