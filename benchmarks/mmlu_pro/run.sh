#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PYTHON="${PYTHON:-python}"
exec "$PYTHON" "$SCRIPT_DIR/evaluate.py" "$@"
