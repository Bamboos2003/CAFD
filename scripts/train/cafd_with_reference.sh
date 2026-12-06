#!/usr/bin/env bash
set -euo pipefail

# Edit settings here. Paths may be repository-relative or absolute.
# Choices: ["uniform", "divprune", "divprune_merge_weighted", "omnizip", "seats"].
METHOD=divprune              # Compressor.
RETAINED_RATIO=0.05          # Budget; presets in configs/evaluation.json.
TRAINING_TYPE=cafd          # Objective: ["cafd", "sft"].
# Choices: ["default", "question_only", "fixed_generic", "with_reference"].
PROMPT_MODE=with_reference   # CAFD prompt variant; ignored for SFT.

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7  # Physical GPU IDs, comma-separated.
GPUS=8                      # Process count; match the selected GPUs.
EPOCHS=2                    # Training epochs, positive integer.
BATCH_SIZE=1                # Samples per GPU per microbatch; keep at 1.
GRAD_ACCUM=4                # Accumulation steps; effective batch = GPUS * BATCH_SIZE * GRAD_ACCUM.
LEARNING_RATE=5e-6           # Learning rate, positive number.
SEED=42                     # Random seed, nonnegative integer.

MODEL_PATH="checkpoints/Qwen2.5-Omni-7B"  # Local base-model directory.
DATA_DIR="datasets/manifests"                # Prepared training-manifest directory.
VIDEO_DIR="datasets/downloads/OmniVideo-100K/videos"  # Extracted training videos.
OUTPUT_DIR="outputs/train/divprune_5_with_reference"  # New training-run directory.
DEEPSPEED_CONFIG="configs/zero2.json"    # DeepSpeed configuration file.

# Run. No command-line arguments are needed.
cd "$(dirname "$0")/../.."
exec python train.py \
  --method "$METHOD" \
  --retained-ratio "$RETAINED_RATIO" \
  --training-type "$TRAINING_TYPE" \
  --prompt-mode "$PROMPT_MODE" \
  --gpus "$GPUS" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --grad-accum "$GRAD_ACCUM" \
  --lr "$LEARNING_RATE" \
  --seed "$SEED" \
  --model-path "$MODEL_PATH" \
  --data-dir "$DATA_DIR" \
  --video-dir "$VIDEO_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --deepspeed "$DEEPSPEED_CONFIG"
