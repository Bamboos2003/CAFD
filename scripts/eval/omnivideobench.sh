#!/usr/bin/env bash
set -euo pipefail

# Edit settings here. Paths may be repository-relative or absolute.
# Choices: ["full", "uniform", "divprune", "divprune_merge_weighted", "omnizip", "seats"].
METHOD=divprune              # Compressor; "full" disables compression.
# Budget presets are in configs/evaluation.json.
RETAINED_RATIO=0.05          # Evaluation budget; ignored when METHOD="full".
# Choices: ["worldsense", "dailyomni", "avut", "omnivideobench", "videomme", "all"].
BENCHMARK=omnivideobench          # Dataset; "all" runs the five benchmarks in order.
export CUDA_VISIBLE_DEVICES=0  # One physical GPU ID.

MODEL_PATH="outputs/merged/divprune_5_default"  # Base or merged model directory.
DATASETS_CONFIG="configs/datasets.json"  # Benchmark annotation/video path settings.
OUTPUT_DIR="outputs/eval/divprune_5_default/omnivideobench"  # New run directory or existing directory to resume.
RESUME=false                # Set true to resume an interrupted run.
LIMIT=all                   # ["all", "<positive integer>"]; 10 = first 10 samples.

# Run. No command-line arguments are needed.
cd "$(dirname "$0")/../.."
exec python evaluate.py \
  --benchmark "$BENCHMARK" \
  --method "$METHOD" \
  --retained-ratio "$RETAINED_RATIO" \
  --model-path "$MODEL_PATH" \
  --datasets "$DATASETS_CONFIG" \
  --output-dir "$OUTPUT_DIR" \
  --resume "$RESUME" \
  --limit "$LIMIT"
