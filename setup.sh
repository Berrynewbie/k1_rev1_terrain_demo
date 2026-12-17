#!/usr/bin/env bash
# One-time environment setup: creates .venv (Python 3.11) and installs the
# pinned packages from requirements.lock.txt. Requires uv:
#   curl -LsSf https://astral.sh/uv/install.sh | sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
command -v uv >/dev/null || { echo "uv is not installed (see the comment at the top of setup.sh)"; exit 1; }
unset PYTHONPATH
uv venv --python 3.11 .venv
VIRTUAL_ENV="$PWD/.venv" uv pip install -r requirements.lock.txt
echo
echo "Done. Activate with:  source activate.sh"
