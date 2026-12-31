#!/usr/bin/env bash
# Start the local demo without Docker: creates .venv on first run, then serves the UI.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
.venv/bin/python -m pip install --quiet --upgrade pip
.venv/bin/python -m pip install --quiet -e ".[web]"

echo "Open http://127.0.0.1:${PORT:-8000} in your browser. Press Ctrl+C to stop."
exec .venv/bin/biomed-rag serve --port "${PORT:-8000}"
