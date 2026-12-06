#!/usr/bin/env bash
set -euo pipefail

SUBSET=paper_5700  # ["paper_5700", "full_mcq"]; full_mcq uses 29,841 cleaned QAs.
ANNOTATION="datasets/downloads/OmniVideo-100K/train_mcq_30k.jsonl"  # Raw MCQ annotations.
VIDEO_DIR="datasets/downloads/OmniVideo-100K/videos"              # Extracted MCQ videos.
OUTPUT_DIR="datasets/manifests"  # New manifest directory; must not already exist.

cd "$(dirname "$0")/.."
exec python tools/prepare_data.py \
  --subset "$SUBSET" \
  --annotation "$ANNOTATION" \
  --video-dir "$VIDEO_DIR" \
  --output-dir "$OUTPUT_DIR"
