#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
py=${PYTHON:-.venv/Scripts/python.exe}
if [[ ! -f "$py" && -z "${PYTHON:-}" ]]; then py=python; fi
"$py" -I packaging/build.py native "$@"
