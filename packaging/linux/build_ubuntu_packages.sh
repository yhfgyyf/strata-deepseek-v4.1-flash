#!/usr/bin/env bash
set -euo pipefail

# Build Ubuntu one-click .deb installer and portable .tar.gz archive.
# Usage:
#   ./packaging/linux/build_ubuntu_packages.sh <version> <build_dir> <out_dir> [cuda_lib_dir]

VERSION="${1:?version required, e.g. 0.4.1-r3}"
BUILD_DIR="$(realpath "${2:?build_dir required}")"
OUT_DIR="$(realpath -m "${3:?out_dir required}")"
CUDA_LIB_DIR="${4:-/usr/local/cuda-13.2/lib64}"
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

DEB_VERSION="${VERSION//-/\~}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/strata-ubuntu-pkg.XXXXXX")"
trap 'rm -rf "$WORK_DIR"' EXIT

STAGE="$WORK_DIR/strata-deepseek-v4.1-flash-${VERSION}-ubuntu-x86_64"
mkdir -p "$STAGE/bin" "$STAGE/lib" "$STAGE/serve" "$STAGE/tools/deepseek41" "$STAGE/data" "$STAGE/examples" "$STAGE/docs/assets/readme"

echo "[Package] Staging native CUDA binaries from $BUILD_DIR..."
for bin in strata-deepseek41-experimental strata-deepseek41 strata-deepseek41-inspect; do
  if [ ! -x "$BUILD_DIR/$bin" ]; then
    echo "ERROR: missing executable $BUILD_DIR/$bin" >&2
    exit 1
  fi
  cp -L "$BUILD_DIR/$bin" "$STAGE/bin/$bin"
  chmod 0755 "$STAGE/bin/$bin"
done

echo "[Package] Bundling CUDA runtime libraries from $CUDA_LIB_DIR..."
for lib in libcudart.so.13 libcublas.so.13 libcublasLt.so.13; do
  if [ ! -f "$CUDA_LIB_DIR/$lib" ]; then
    echo "ERROR: missing CUDA library $CUDA_LIB_DIR/$lib" >&2
    exit 1
  fi
  cp -L "$CUDA_LIB_DIR/$lib" "$STAGE/lib/$lib"
  chmod 0644 "$STAGE/lib/$lib"
done

echo "[Package] Staging Python runtime, web UI, manifests, and launcher..."
for f in "$REPO_ROOT"/serve/*.py "$REPO_ROOT"/serve/chat_template.jinja "$REPO_ROOT"/serve/deepseek41_LICENSE; do
  base="$(basename "$f")"
  case "$base" in
    test_*.py|mcp_fake_server.py) continue ;;
  esac
  cp "$f" "$STAGE/serve/$base"
done
cp -r "$REPO_ROOT/serve/web" "$STAGE/serve/web"
find "$STAGE/serve" -name "__pycache__" -prune -exec rm -rf {} +

for f in strata_tokenizer.py gguf_reader.py _paths.py; do
  [ -f "$REPO_ROOT/tools/$f" ] && cp "$REPO_ROOT/tools/$f" "$STAGE/tools/$f"
done
for f in launcher.py launcher_web.py serve_experimental.py download_assets.py startup_assets.py hash_proof.py verify_inputs.py; do
  cp "$REPO_ROOT/tools/deepseek41/$f" "$STAGE/tools/deepseek41/$f"
done

cp -r "$REPO_ROOT/data/." "$STAGE/data/"
cp -r "$REPO_ROOT/examples/." "$STAGE/examples/"
cp "$REPO_ROOT/requirements.txt" "$STAGE/requirements.txt"
cp "$REPO_ROOT/LICENSE" "$STAGE/LICENSE"
[ -f "$REPO_ROOT/docs/THIRD_PARTY.md" ] && cp "$REPO_ROOT/docs/THIRD_PARTY.md" "$STAGE/docs/THIRD_PARTY.md"
[ -f "$REPO_ROOT/docs/assets/readme/whale-girl.png" ] && cp "$REPO_ROOT/docs/assets/readme/whale-girl.png" "$STAGE/docs/assets/readme/whale-girl.png"

cp "$REPO_ROOT/packaging/linux/start-gui.sh" "$STAGE/strata-gui.sh"
cp "$REPO_ROOT/packaging/linux/install-ubuntu.sh" "$STAGE/install-ubuntu.sh"
chmod 0755 "$STAGE/strata-gui.sh" "$STAGE/install-ubuntu.sh"

mkdir -p "$OUT_DIR"

echo "[Package] Building Ubuntu .deb package..."
DEB_ROOT="$WORK_DIR/deb"
mkdir -p "$DEB_ROOT/DEBIAN" "$DEB_ROOT/opt/strata-deepseek41" "$DEB_ROOT/usr/bin" \
         "$DEB_ROOT/usr/share/applications" "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps"

cp -a "$STAGE"/. "$DEB_ROOT/opt/strata-deepseek41/"
rm -f "$DEB_ROOT/opt/strata-deepseek41/install-ubuntu.sh"
ln -sf /opt/strata-deepseek41/strata-gui.sh "$DEB_ROOT/usr/bin/strata-deepseek41"
cp "$REPO_ROOT/packaging/linux/strata-deepseek41.desktop" "$DEB_ROOT/usr/share/applications/strata-deepseek41.desktop"
if [ -f "$STAGE/docs/assets/readme/whale-girl.png" ]; then
  cp "$STAGE/docs/assets/readme/whale-girl.png" "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps/strata-deepseek41.png"
fi

INSTALLED_KB="$(du -sk "$DEB_ROOT/opt" | awk '{print $1}')"
cat > "$DEB_ROOT/DEBIAN/control" <<EOF
Package: strata-deepseek-v4.1-flash
Version: ${DEB_VERSION}
Section: science
Priority: optional
Architecture: amd64
Installed-Size: ${INSTALLED_KB}
Depends: python3 (>= 3.10), python3-venv, libc6, libstdc++6
Maintainer: Strata DeepSeek Contributors <https://github.com/yhfgyyf/strata-deepseek-v4.1-flash>
Homepage: https://github.com/yhfgyyf/strata-deepseek-v4.1-flash
Description: Strata native CUDA inference engine and GUI for DeepSeek-V4.1-Flash
 One-click installer for running DeepSeek-V4.1-Flash locally with Strata's
 browser management GUI (http://127.0.0.1:30010), resumable SHA-256 verified
 automatic model download, DSpark speculative decoding, and bundled CUDA 13.2
 runtime libraries (SM89/SM120).
EOF

cat > "$DEB_ROOT/DEBIAN/postinst" <<'EOF'
#!/usr/bin/env bash
set -e
APP_DIR="/opt/strata-deepseek41"
if command -v python3 >/dev/null 2>&1; then
  if [ ! -x "$APP_DIR/.venv/bin/python" ]; then
    python3 -m venv "$APP_DIR/.venv" || true
  fi
  if [ -x "$APP_DIR/.venv/bin/python" ]; then
    if ! "$APP_DIR/.venv/bin/python" -c "import numpy,jinja2,regex,PIL,requests,psutil" >/dev/null 2>&1; then
      "$APP_DIR/.venv/bin/python" -m pip install --no-input -r "$APP_DIR/requirements.txt" >/dev/null 2>&1 || \
        echo "[strata-deepseek-v4.1-flash] Note: Python packages will be installed automatically on first 'Set up and start'."
    fi
  fi
fi
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
fi
echo ""
echo "Strata DeepSeek V4.1 Flash installed!"
echo "Launch the GUI from your Applications menu or run: strata-deepseek41"
EOF

cat > "$DEB_ROOT/DEBIAN/prerm" <<'EOF'
#!/usr/bin/env bash
set -e
if [ "$1" = "remove" ] || [ "$1" = "purge" ]; then
  rm -rf /opt/strata-deepseek41/.venv /opt/strata-deepseek41/__pycache__
  find /opt/strata-deepseek41 -name "__pycache__" -prune -exec rm -rf {} + 2>/dev/null || true
fi
EOF
chmod 0755 "$DEB_ROOT/DEBIAN/postinst" "$DEB_ROOT/DEBIAN/prerm"

DEB_OUT="$OUT_DIR/strata-deepseek-v4.1-flash_${VERSION}_amd64.deb"
dpkg-deb --root-owner-group -Zxz -z3 --build "$DEB_ROOT" "$DEB_OUT"

echo "[Package] Building portable Ubuntu .tar.gz archive..."
TAR_OUT="$OUT_DIR/strata-deepseek-v4.1-flash-${VERSION}-ubuntu-x86_64.tar.gz"
tar -C "$WORK_DIR" -czf "$TAR_OUT" "$(basename "$STAGE")"

echo "[Package] Done:"
ls -lh "$DEB_OUT" "$TAR_OUT"
