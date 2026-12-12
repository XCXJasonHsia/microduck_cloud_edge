#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Shares .venv with scene.sh. --only-group skips the project's training dependencies.
# Override the default config with --config, and pass through --host / --port / --help.
exec uv run --only-group local scripts/run_planner.py \
    --config configs/edge_cloud/deepseek.local.yaml "$@"
