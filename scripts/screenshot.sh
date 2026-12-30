#!/usr/bin/env bash
# Screenshot the ChillTown board via headless Chromium.
set -euo pipefail
OUT="${1:-/tmp/chilltown-board.png}"
CHROMIUM="${CHROMIUM:-$(command -v chromium || command -v chromium-browser || command -v google-chrome)}"
if [ -z "$CHROMIUM" ]; then
  echo "No chromium found; set CHROMIUM=/path/to/chromium" >&2
  exit 1
fi
"$CHROMIUM" \
  --headless=new \
  --disable-gpu \
  --no-sandbox \
  --hide-scrollbars \
  --window-size=1280,900 \
  --virtual-time-budget=8000 \
  --screenshot="$OUT" \
  http://127.0.0.1:8095/ 2>/dev/null
ls -la "$OUT"
