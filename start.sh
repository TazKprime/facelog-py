#!/usr/bin/env bash
# FaceLog Backend — start script
# Usage: bash start.sh [port]
set -e

PORT="${1:-8000}"
cd "$(dirname "$0")"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  FaceLog AI Backend v2.0"
echo "  Model : ArcFace  |  Detector: RetinaFace"
echo "  Port  : $PORT"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# Install deps if not present
pip install -r requirements.txt -q

# Launch
uvicorn main:app --host 0.0.0.0 --port "$PORT" --workers 1
