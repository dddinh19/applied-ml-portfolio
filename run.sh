#!/bin/sh
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export VECLIB_MAXIMUM_THREADS="${VECLIB_MAXIMUM_THREADS:-2}"
PYTHON="${NEW_DIRECTION_PYTHON:-.venv-ml/bin/python}"
if [ ! -x "$PYTHON" ]; then
  echo 'Python environment missing. Follow README.md setup instructions.' >&2
  exit 1
fi
command="${1:-help}"
if [ "$#" -gt 0 ]; then shift; fi
case "$command" in
  demo) exec "$PYTHON" run_all.py "$@" ;;
  serve) exec "$PYTHON" server.py "$@" ;;
  test) exec "$PYTHON" -m unittest discover -s tests -v "$@" ;;
  discovery) exec "$PYTHON" -m DiscoveryLab.main "$@" ;;
  search) exec "$PYTHON" -m IntentSearch.main "$@" ;;
  feedback) exec "$PYTHON" -m FeedbackLab.main "$@" ;;
  *) echo 'Usage: ./run.sh {demo [--quick]|serve|test|discovery|search|feedback} [arguments]' ;;
esac
