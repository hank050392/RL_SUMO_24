#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -x .share-env/bin/python ]]; then
  python3.12 -m venv .share-env || {
    echo "請先安裝 Python 3.12 和 python3.12-venv。Ubuntu 24.04 可執行 sudo apt install python3.12-venv"
    exit 1
  }
fi
source .share-env/bin/activate
python -m pip install --disable-pip-version-check -q -r requirements-share.txt
python download_models.py --video-only
exec python tunnel.py
