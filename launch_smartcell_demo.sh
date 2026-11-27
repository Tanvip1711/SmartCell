#!/usr/bin/env bash
# Launch the SmartCell web demo (Linux / macOS). Usage: ./launch_smartcell_demo.sh [port]
set -e
cd "$(dirname "$0")"
export SMARTCELL_ROOT="$PWD"
PORT="${1:-8501}"
PY="python3"; [ -x venv/bin/python ] && PY="venv/bin/python"
echo "SmartCell demo -> http://127.0.0.1:${PORT}"
exec "$PY" -m smartcell app --host 127.0.0.1 --port "$PORT"
