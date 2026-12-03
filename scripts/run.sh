#!/usr/bin/env bash
# 从项目根目录启动完整实验，后续参数原样传递给命令行。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
.venv/bin/disaster-tweets run --config configs/default.yaml "$@"
