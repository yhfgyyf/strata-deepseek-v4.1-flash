#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${STRATA_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/strata-deepseek41-app}"
BIN_DIR="$HOME/.local/bin"
APP_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ICON_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/icons/hicolor/256x256/apps"

echo "[Strata] Installing Strata DeepSeek V4.1 Flash to: $INSTALL_DIR"
mkdir -p "$INSTALL_DIR" "$BIN_DIR" "$APP_DIR" "$ICON_DIR"

if [ "$(realpath "$SCRIPT_DIR")" != "$(realpath "$INSTALL_DIR")" ]; then
  rm -rf "$INSTALL_DIR"
  mkdir -p "$INSTALL_DIR"
  cp -a "$SCRIPT_DIR"/. "$INSTALL_DIR"/
fi

chmod +x "$INSTALL_DIR/strata-gui.sh" "$INSTALL_DIR/install-ubuntu.sh" "$INSTALL_DIR"/bin/*

if command -v python3 >/dev/null 2>&1; then
  if [ ! -x "$INSTALL_DIR/.venv/bin/python" ]; then
    echo "[Strata] Creating Python virtual environment..."
    python3 -m venv "$INSTALL_DIR/.venv" || true
  fi
  if [ -x "$INSTALL_DIR/.venv/bin/python" ]; then
    if ! "$INSTALL_DIR/.venv/bin/python" -c "import numpy,jinja2,regex,PIL,requests,psutil" >/dev/null 2>&1; then
      echo "[Strata] Installing Python runtime dependencies..."
      "$INSTALL_DIR/.venv/bin/python" -m pip install --upgrade pip >/dev/null 2>&1 || true
      "$INSTALL_DIR/.venv/bin/python" -m pip install -r "$INSTALL_DIR/requirements.txt" || \
        echo "[Strata] Warning: offline or pip failed; dependencies will be installed when you click 'Set up and start' in the GUI."
    fi
  fi
fi

ln -sf "$INSTALL_DIR/strata-gui.sh" "$BIN_DIR/strata-deepseek41"

if [ -f "$INSTALL_DIR/docs/assets/readme/whale-girl.png" ]; then
  cp -f "$INSTALL_DIR/docs/assets/readme/whale-girl.png" "$ICON_DIR/strata-deepseek41.png"
fi

cat > "$APP_DIR/strata-deepseek41.desktop" <<EOF
[Desktop Entry]
Version=1.0
Type=Application
Name=Strata DeepSeek V4.1 Flash
GenericName=Local LLM Inference Manager
Comment=Launch Strata GUI to manage DeepSeek-V4.1-Flash and automatically download models
Exec=$INSTALL_DIR/strata-gui.sh gui
Icon=$ICON_DIR/strata-deepseek41.png
Terminal=false
Categories=Development;Science;Utility;
StartupNotify=true
EOF

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
fi

echo ""
echo "[Strata] Installation complete!"
echo "  - Desktop menu: Strata DeepSeek V4.1 Flash"
echo "  - CLI / GUI command: $BIN_DIR/strata-deepseek41 (or $INSTALL_DIR/strata-gui.sh)"
echo "  - User data & downloaded models: ${XDG_DATA_HOME:-$HOME/.local/share}/strata-deepseek41"
echo ""
if [ "${STRATA_NO_LAUNCH:-0}" != "1" ]; then
  echo "[Strata] Launching Strata GUI (http://127.0.0.1:30010)..."
  exec "$INSTALL_DIR/strata-gui.sh" gui
fi
