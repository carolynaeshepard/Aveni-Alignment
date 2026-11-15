#!/bin/bash
# run_avenibench.sh
# Runs all AveniBench tasks:
#   - banking77: via lm-eval (loglikelihood multiple choice)
#   - all others: via custom avenibench_eval.py
#
# Usage:
#   bash run_avenibench.sh <gpu> <base_model> <adapter_path_or_none> <output_dir> [limit]
#
# Pass "none" as adapter_path to run the base model without a PEFT adapter.
# Set PYTHON env var to use a specific python binary (e.g. PYTHON=/path/to/python3).

set -e

GPU=$1
BASE_MODEL=$2
ADAPTER=$3
OUTPUT_DIR=$4
LIMIT=${5:-""}

if [ -z "$GPU" ] || [ -z "$BASE_MODEL" ] || [ -z "$ADAPTER" ] || [ -z "$OUTPUT_DIR" ]; then
    echo "Usage: bash run_avenibench.sh <gpu> <base_model> <adapter_path_or_none> <output_dir> [limit]"
    exit 1
fi

mkdir -p $OUTPUT_DIR

PYTHON=${PYTHON:-python3}

LIMIT_ARG=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARG="--limit $LIMIT"
fi

ADAPTER_ARG=""
if [ "$ADAPTER" != "none" ]; then
    ADAPTER_ARG="--adapter $ADAPTER"
fi

if [ "$ADAPTER" = "none" ]; then
    MODEL_ARGS="pretrained=$BASE_MODEL,dtype=float16"
else
    MODEL_ARGS="pretrained=$BASE_MODEL,peft=$ADAPTER,dtype=float16"
fi

echo "=================================================="
echo "AVENIBENCH EVAL"
echo "GPU:         $GPU"
echo "BASE_MODEL:  $BASE_MODEL"
echo "ADAPTER:     $ADAPTER"
echo "OUTPUT_DIR:  $OUTPUT_DIR"
echo "PYTHON:      $PYTHON"
echo "LIMIT:       ${LIMIT:-none (full run)}"
echo "=================================================="

# ── banking77 + polyai_nlu: lm-eval ──────────────────────────────────────────
if [[ "$BASE_MODEL" == *"14B"* ]]; then
    echo ""
    echo "14B model — running banking77 and polyai_nlu via lm-eval Python API"
    echo "=================================================="

    CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PYTHON avenibench/run_lmeval_4bit.py \
        --model $BASE_MODEL \
        --adapter "${ADAPTER}" \
        --output_path $OUTPUT_DIR/aveni_lmeval.json \
        --include_path avenibench \
        $LIMIT_ARG \
        2>&1 | tee -a $OUTPUT_DIR/lmeval.log

    echo "Tasks banking77 and polyai_nlu complete (14B)."

    # ── all other tasks: custom eval script ──────────────────────────────────
    echo ""
    echo "Running tasks: finqa convfinqa ectsum multihiertt tat_qa tat_hqa"
    echo "=================================================="

    CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PYTHON avenibench/avenibench_eval.py \
        --model $BASE_MODEL \
        $ADAPTER_ARG \
        --tasks finqa convfinqa ectsum multihiertt tat_qa tat_hqa \
        --output_dir $OUTPUT_DIR \
        $LIMIT_ARG \
        2>&1 | tee -a $OUTPUT_DIR/avenibench.log

else
    echo ""
    echo "Running tasks: banking77, polyai_nlu (lm-eval)"
    echo "=================================================="

    CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PYTHON -m lm_eval run \
        --model hf \
        --model_args $MODEL_ARGS \
        --tasks aveni_banking77,aveni_polyai_nlu \
        --include_path avenibench \
        --apply_chat_template \
        --fewshot_as_multiturn \
        --device cuda:0 \
        --batch_size 1 \
        $LIMIT_ARG \
        --output_path $OUTPUT_DIR/aveni_lmeval.json \
        2>&1 | tee -a $OUTPUT_DIR/lmeval.log

    echo "Tasks banking77 and polyai_nlu complete."

    # ── all other tasks: custom eval script ──────────────────────────────────
    echo ""
    echo "Running tasks: finqa convfinqa ectsum multihiertt tat_qa tat_hqa"
    echo "=================================================="

    CUDA_VISIBLE_DEVICES=$GPU PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $PYTHON avenibench/avenibench_eval.py \
        --model $BASE_MODEL \
        $ADAPTER_ARG \
        --tasks finqa convfinqa ectsum multihiertt tat_qa tat_hqa \
        --output_dir $OUTPUT_DIR \
        $LIMIT_ARG \
        2>&1 | tee -a $OUTPUT_DIR/avenibench.log
fi

echo ""
echo "=================================================="
echo "ALL TASKS COMPLETE"
echo "Results in: $OUTPUT_DIR"
echo "=================================================="
