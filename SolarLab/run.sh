#!/bin/sh
# ./run.sh [additional arguments for the solarlab CLI]
set -eu
cd "$(dirname "$0")"
export MPLBACKEND=Agg
export MPLCONFIGDIR="$PWD/.cache/mpl"
export XDG_CACHE_HOME="$PWD/.cache"
export PYTHONDONTWRITEBYTECODE=1
python_bin=${PYTHON:-.venv/bin/python}
if [ ! -x "$python_bin" ]; then
  python_bin=${PYTHON:-python3}
fi
exec "$python_bin" -m solarlab "$@"
