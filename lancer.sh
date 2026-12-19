#!/usr/bin/env bash
# Mac / Linux : installe l'environnement au premier lancement, puis calcule et ouvre le rapport.
# Usage : bash lancer.sh   |   bash lancer.sh --year 2025   |   bash lancer.sh --skip-extract
set -e
cd "$(dirname "$0")"
export PYTHONUTF8=1
if [ ! -x .venv/bin/python ]; then
  echo "Premier lancement : installation de l'environnement Python..."
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip -q
  .venv/bin/python -m pip install -r requirements.txt -q
fi
.venv/bin/python run.py "$@"
