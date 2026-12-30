#!/usr/bin/env bash
# Install ChillTown as a systemd user unit.
#
# No root, no container. The board and the model server run as your own
# processes on the same box.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/chilltown"
UNIT="$UNIT_DIR/chilltown.service"

mkdir -p "$UNIT_DIR" "$CONFIG_DIR" "${XDG_DATA_HOME:-$HOME/.local/share}/chilltown"

if [ ! -f "$CONFIG_DIR/config.yaml" ]; then
  cp "$REPO/config.example.yaml" "$CONFIG_DIR/config.yaml"
  echo "wrote $CONFIG_DIR/config.yaml — edit it for your setup"
fi

cat > "$UNIT" <<EOF
[Unit]
Description=ChillTown batch LLM queue
After=network-online.target

[Service]
Type=simple
WorkingDirectory=$REPO
ExecStart=/usr/bin/env python3 -m chilltown.cli run
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now chilltown.service
echo
echo "ChillTown installed and started."
echo "  board:   http://localhost:8095"
echo "  logs:    journalctl --user -u chilltown -f"
echo "  config:  $CONFIG_DIR/config.yaml"
