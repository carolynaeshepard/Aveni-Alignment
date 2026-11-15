#!/bin/bash
# run_data_gen.sh
# Runs data generation using async_gen.py with a specified config.
#
# Usage:
#   bash run_data_gen.sh [CONFIG]
#
# CONFIG defaults to train_config if not provided.
#
# Environment variable overrides (optional):
#   OUTPUT_PATH_OVERRIDE    — where to save generated data
#   RUN                     — run identifier
#
# Example:
#   bash run_data_gen.sh train_config
#   RUN=32 OUTPUT_PATH_OVERRIDE=/path/to/out bash run_data_gen.sh train_config

set -e

CONFIG=${1:-train_config}

echo "=================================================="
echo "DATA GENERATION"
echo "CONFIG:  $CONFIG"
echo "RUN:     ${RUN:-not set}"
echo "OUTPUT:  ${OUTPUT_PATH_OVERRIDE:-from config}"
echo "=================================================="

source .env

CONFIG=$CONFIG python3 c3ai_train/async_gen.py

echo "=================================================="
echo "DATA GENERATION COMPLETE"
echo "=================================================="