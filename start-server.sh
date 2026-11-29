#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
[ -f .env ] || { cp .env.example .env; echo "Fill in .env, then run this again."; exit 1; }
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
exec .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
