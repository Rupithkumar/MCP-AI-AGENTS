#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-ui}"
VENV_PY=".venv/bin/python"

if [ ! -x "$VENV_PY" ]; then
  echo "[AegisMCP] Creating virtual environment (.venv)..."
  python3 -m venv .venv
  "$VENV_PY" -m pip install --upgrade pip --quiet
  "$VENV_PY" -m pip install -e . --quiet
fi

case "$MODE" in
  test)      "$VENV_PY" -W default -m unittest discover -s tests -v ;;
  demo)      "$VENV_PY" -m src.cli demo ;;
  benchmark) "$VENV_PY" -m src.cli benchmark ;;
  gateway)   "$VENV_PY" -m src.cli gateway --port 8091 ;;
  ui)
    "$VENV_PY" -m unittest discover -s tests
    echo "[AegisMCP] Security Console running at http://127.0.0.1:8090"
    "$VENV_PY" -m src.cli ui --port 8090
    ;;
  *)
    echo "Usage: ./run.sh [ui|demo|benchmark|test|gateway]"
    exit 1
    ;;
esac
