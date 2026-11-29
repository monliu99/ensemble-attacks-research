#!/usr/bin/env bash
# Download the NIPS 2017 Adversarial Learning Development Set (1,000 images) and the
# ImageNet class names into data/ (gitignored). Safe to re-run.
#
# Usage (from the repo root):  bash scripts/fetch_data.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data"
SRC="$DATA/targeted-transfer"
mkdir -p "$DATA"

if [ ! -f "$SRC/dataset/images.csv" ]; then
  rm -rf "$SRC"
  git clone --depth 1 --filter=blob:none --sparse \
    https://github.com/ZhengyuZhao/Targeted-Transfer.git "$SRC"
  git -C "$SRC" sparse-checkout set dataset
fi

if [ ! -f "$DATA/imagenet_classes.txt" ]; then
  curl -fsSL -o "$DATA/imagenet_classes.txt" \
    https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
fi

n_png=$(find "$SRC/dataset/images" -name '*.png' | wc -l | tr -d ' ')
n_cls=$(grep -c '' "$DATA/imagenet_classes.txt")  # last line has no trailing newline
echo "images: $n_png (expect 1000); class names: $n_cls (expect 1000)"
