#!/usr/bin/env bash
# Local checkout launcher. No installation into the system environment.
set -euo pipefail
cd -- "$(dirname -- "$0")"
if command -v uv >/dev/null 2>&1; then
    exec uv run --no-project --with . looped-moe-cpu "$@"
fi
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install --quiet --disable-pip-version-check .
export PATH="$PWD/.venv/bin:$PATH"
exec .venv/bin/python -m looped_moe_cpu "$@"
