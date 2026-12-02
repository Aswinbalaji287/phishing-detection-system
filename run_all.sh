#!/usr/bin/env bash
# One-shot setup + training + tests + web app (Linux / macOS)
set -e
cd "$(dirname "$0")/.."
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
[ -f models/full_model.joblib ] || python train.py
python -m pytest -q tests
python app.py
