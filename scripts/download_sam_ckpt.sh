#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CKPT_DIR="${CKPT_DIR:-$ROOT_DIR/third_party/pix2gestalt/ckpt}"
MODEL_TYPE="${MODEL_TYPE:-vit_b}"

case "$MODEL_TYPE" in
  vit_b) URL="${URL:-https://gestalt.cs.columbia.edu/assets/sam_vit_b.pth}" ;;
  vit_l) URL="${URL:-https://gestalt.cs.columbia.edu/assets/sam_vit_l.pth}" ;;
  vit_h) URL="${URL:-https://gestalt.cs.columbia.edu/assets/sam_vit_h.pth}" ;;
  *)
    echo "Unsupported MODEL_TYPE=$MODEL_TYPE. Use vit_b, vit_l, or vit_h." >&2
    exit 1
    ;;
esac

OUT_FILE="${OUT_FILE:-sam_${MODEL_TYPE}.pth}"

mkdir -p "$CKPT_DIR"
cd "$CKPT_DIR"

echo "[sam] CKPT_DIR=$CKPT_DIR"
echo "[sam] MODEL_TYPE=$MODEL_TYPE"
echo "[sam] OUT_FILE=$OUT_FILE"
echo "[sam] URL=$URL"

if command -v aria2c >/dev/null 2>&1; then
  echo "[sam] downloader=aria2c"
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

echo "[sam] downloader=wget"
exec wget \
  -c \
  --progress=bar:force:noscroll \
  -O "$OUT_FILE" \
  "$URL"
