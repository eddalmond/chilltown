#!/usr/bin/env bash
# Screenshot the ChillTown board via headless Chromium.
set -euo pipefail
OUT="${1:-/tmp/chilltown-board.png}"
/home/edd/.local/bin/chromium \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --hide-scrollbars \
  --window-size=1280,900 \
  --virtual-time-budget=8000 \
  --screenshot="$OUT" \
  http://127.0.0.1:8095/ 2>/dev/null
ls -la "$OUT"
