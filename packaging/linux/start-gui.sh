#!/usr/bin/env bash
set -euo pipefail

STRATA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export STRATA_PREBUILT=1
export STRATA_DEFAULT_VARIANT="${STRATA_DEFAULT_VARIANT:-GSQ-RCO-IQ2_XS-1214-Uncensored}"
export STRATA_DEFAULT_SOURCE="${STRATA_DEFAULT_SOURCE:-huggingface}"
export STRATA_USER_DATA_DIR="${STRATA_USER_DATA_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/strata-deepseek41}"
export LD_LIBRARY_PATH="$STRATA_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

if [ "$#" -eq 0 ]; then
  set -- gui
fi

PYTHON_BIN="${STRATA_PYTHON:-}"
if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$STRATA_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$STRATA_ROOT/.venv/bin/python"
  elif [ -x "$STRATA_USER_DATA_DIR/.venv/bin/python" ]; then
    PYTHON_BIN="$STRATA_USER_DATA_DIR/.venv/bin/python"
  else
    PYTHON_BIN="$(command -v python3)"
  fi
fi

exec "$PYTHON_BIN" "$STRATA_ROOT/tools/deepseek41/launcher.py" "$@"
