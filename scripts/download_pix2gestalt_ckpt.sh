#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:-$ROOT_DIR/third_party/pix2gestalt/ckpt}"
OUT_FILE="${OUT_FILE:-epoch=000005.ckpt}"
URL="${URL:-https://gestalt.cs.columbia.edu/assets/epoch=000005.ckpt}"

mkdir -p "$CKPT_DIR"
cd "$CKPT_DIR"

echo "[pix2gestalt] CKPT_DIR=$CKPT_DIR"
echo "[pix2gestalt] OUT_FILE=$OUT_FILE"
echo "[pix2gestalt] URL=$URL"

if command -v aria2c >/dev/null 2>&1; then
  echo "[pix2gestalt] downloader=aria2c"
  exec aria2c \
    --continue=true \
    --file-allocation=none \
    --split=16 \
    --max-connection-per-server=16 \
    --summary-interval=5 \
    --dir="$CKPT_DIR" \
    --out="$OUT_FILE" \
    "$URL"
fi

echo "[pix2gestalt] downloader=wget"
exec wget \
  -c \
  --progress=bar:force:noscroll \
  -O "$OUT_FILE" \
  "$URL"
