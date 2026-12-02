@echo off
REM One-shot setup + training + tests + web app (Windows)
cd /d "%~dp0\.."
python -m venv .venv
call .venv\Scripts\activate
pip install -r requirements.txt
if not exist models\full_model.joblib python train.py
python -m pytest -q tests
python app.py
