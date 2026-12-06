#!/usr/bin/env bash
set -euo pipefail

# Edit settings here. Paths may be repository-relative or absolute.
export CUDA_VISIBLE_DEVICES=0  # One physical GPU ID.

RUN_DIR="outputs/train/divprune_5_default"  # Training run or saved checkpoint directory.
MODEL_PATH="checkpoints/Qwen2.5-Omni-7B"    # Base model used for training.
OUTPUT_DIR="outputs/merged/divprune_5_default"  # New merged-model directory.

# Run. No command-line arguments are needed.
cd "$(dirname "$0")/.."
exec python merge.py \
  --run-dir "$RUN_DIR" \
  --model-path "$MODEL_PATH" \
  --output-dir "$OUTPUT_DIR"
