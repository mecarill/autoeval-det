#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3.10}"
VENV_DIR="${VENV_DIR:-.venv}"

"${PYTHON_BIN}" -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-venv.txt

cat <<'EOF'

Venv is ready.

Activate it with:
  source .venv/bin/activate

For local imports from this repo, run commands from the repo root or set:
  export PYTHONPATH="$PWD:${PYTHONPATH:-}"
EOF
