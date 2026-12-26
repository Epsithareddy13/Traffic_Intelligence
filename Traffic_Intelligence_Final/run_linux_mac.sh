#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    PYTHON_BIN=""
    for cmd in python3.12 python3.11 python3.10 python3 python; do
        if command -v "$cmd" >/dev/null 2>&1; then
            if "$cmd" -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) and sys.maxsize > 2**32 else 1)" >/dev/null 2>&1; then
                PYTHON_BIN="$cmd"
                break
            fi
        fi
    done
    if [ -z "$PYTHON_BIN" ]; then
        echo "Error: Could not find a 64-bit Python 3.9+ interpreter." >&2
        exit 1
    fi
    "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python research_app.py
