#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ -x .share-env/bin/python ]]; then
  runtime=.share-env/bin/python
else
  runtime=.venv/bin/python
  if [[ ! -x "$runtime" ]]; then
    python3.12 -m venv .venv
  fi
fi
if ! "$runtime" -c 'import libsumo, traci, sumolib, numpy' &>/dev/null; then
  "$runtime" -m pip install -r requirements.txt
fi
if ! command -v ollama >/dev/null; then
  echo "未偵測到 Ollama 指令，仍可用內建指令試跑。"
fi
exec "$runtime" app.py --open
