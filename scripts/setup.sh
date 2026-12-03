#!/usr/bin/env bash
# 在项目独立环境中安装支持 Blackwell 显卡的 CUDA 12.8 版 PyTorch。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
if [[ "${1:-}" == "--locked" ]]; then
  .venv/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-lock.txt
  .venv/bin/python -m pip install --no-deps --no-build-isolation -e .
else
  .venv/bin/python -m pip install -e '.[dev]'
fi
.venv/bin/disaster-tweets doctor
echo "安装完成。使用 source .venv/bin/activate 激活环境。"
