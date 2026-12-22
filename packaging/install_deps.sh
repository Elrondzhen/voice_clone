#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
[ -f .venv/Scripts/python.exe ] || uv venv --python 3.11 .venv
py=.venv/Scripts/python.exe
uv pip install --python "$py" torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$py" -r requirements-build.txt
