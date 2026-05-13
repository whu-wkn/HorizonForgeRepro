#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_DIR="${CLIP_CACHE_DIR:-$HOME/.cache/clip}"
OUT_NAME="${CLIP_OUT_NAME:-ViT-L-14.pt}"
OUT_PATH="$CACHE_DIR/$OUT_NAME"
URL="https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt"

mkdir -p "$CACHE_DIR"

echo "[clip] target=$OUT_PATH"

if [[ -f "$OUT_PATH" ]]; then
  echo "[clip] existing size: $(stat -c '%s' "$OUT_PATH") bytes"
fi

if command -v aria2c >/dev/null 2>&1; then
  echo "[clip] downloader=aria2c"
  exec aria2c -c -x 16 -s 16 -k 1M -d "$CACHE_DIR" -o "$OUT_NAME" "$URL"
fi

if command -v wget >/dev/null 2>&1; then
  echo "[clip] downloader=wget"
  exec wget -c -O "$OUT_PATH" "$URL"
fi

if command -v curl >/dev/null 2>&1; then
  echo "[clip] downloader=curl"
  exec curl -L -C - -o "$OUT_PATH" "$URL"
fi

echo "No downloader found. Install aria2c, wget, or curl." >&2
exit 1
