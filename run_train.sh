#!/bin/bash
# run_train.sh
# Trains on generated training data only.
#
# Usage:
#   nohup env CUDA_VISIBLE_DEVICES=0 \
#     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
#     TRAIN_DATASET_PATH_OVERRIDE=/path/to/train.csv \
#     OUTPUT_PATH_OVERRIDE=/path/to/output/dir \
#     OUTPUT_NAME=my_model \
#     CONFIG=config \
#     bash run_train_only.sh > output/my_model/train.log 2>&1 &

set -e

if [ -z "$TRAIN_DATASET_PATH_OVERRIDE" ] || [ -z "$OUTPUT_PATH_OVERRIDE" ]; then
    echo "ERROR: TRAIN_DATASET_PATH_OVERRIDE and OUTPUT_PATH_OVERRIDE must be set"
    exit 1
fi

OUTPUT_NAME=${OUTPUT_NAME:-model}
mkdir -p $OUTPUT_PATH_OVERRIDE

echo "=================================================="
echo "TRAINING CONFIG"
echo "=================================================="
echo "TRAIN_DATASET_PATH_OVERRIDE=$TRAIN_DATASET_PATH_OVERRIDE"
echo "OUTPUT_PATH_OVERRIDE=$OUTPUT_PATH_OVERRIDE"
echo "OUTPUT_NAME=$OUTPUT_NAME"
echo "CONFIG=${CONFIG:-train_config}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}"
echo "MODEL=${MODEL:-mistralai/Mistral-7B-Instruct-v0.3}"
echo "=================================================="

echo "=================================================="
echo "Training"
echo "=================================================="
env CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
  CONFIG=${CONFIG:-config_2} \
  TRAIN_DATASET_PATH_OVERRIDE=$TRAIN_DATASET_PATH_OVERRIDE \
  OUTPUT_PATH_OVERRIDE=$OUTPUT_PATH_OVERRIDE \
  python3 c3ai_train/train.py

echo "=================================================="
echo "COMPLETE"
echo "=================================================="
echo "Model saved to: $OUTPUT_PATH_OVERRIDE"