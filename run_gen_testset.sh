#!/bin/bash
# run_gen_testset.sh
# Generates a robust test set using the 3-model ensemble pipeline.
# Gemini (MODEL_A) + ELM (MODEL_B) + Together AI (MODEL_C)
#
# Usage:
#   source .env && nohup env RUN=testset_1 \
#     TARGET_BENIGN=10 TARGET_CHALLENGING=10 TARGET_ADVERSARIAL=10 \
#     OPERATIONALIZED_PATH=principles_operationalized.csv \
#     DEDUP_THRESHOLD=0.87 MAX_TOPUP_ROUNDS=3 \
#     MODEL_C=deepseek-ai/DeepSeek-V4-Pro \
#     MODEL_C_INPUT_PRICE_PER_MILLION=1.74 \
#     MODEL_C_OUTPUT_PRICE_PER_MILLION=3.48 \
#     bash run_gen_testset.sh > data/testset_1/gen.log 2>&1 &

set -e

PROJECT_ROOT=${PROJECT_ROOT:-/fs/surtr0/cshepard/aveni_cai}

if [ -z "$RUN" ]; then
    echo "ERROR: RUN must be set"
    exit 1
fi

if [ -z "$MODEL_C_INPUT_PRICE_PER_MILLION" ] || [ -z "$MODEL_C_OUTPUT_PRICE_PER_MILLION" ]; then
    echo "ERROR: MODEL_C_INPUT_PRICE_PER_MILLION and MODEL_C_OUTPUT_PRICE_PER_MILLION must be set"
    echo "Check https://www.together.ai/pricing for the price of your chosen MODEL_C"
    exit 1
fi

echo "=================================================="
echo "TEST SET GENERATION CONFIG"
echo "=================================================="
echo "RUN=$RUN"
echo "TARGET_BENIGN=${TARGET_BENIGN:-10}"
echo "TARGET_CHALLENGING=${TARGET_CHALLENGING:-10}"
echo "TARGET_ADVERSARIAL=${TARGET_ADVERSARIAL:-10}"
echo "OPERATIONALIZED_PATH=${OPERATIONALIZED_PATH:-principles_operationalized.csv}"
echo "DEDUP_THRESHOLD=${DEDUP_THRESHOLD:-0.90}"
echo "MAX_TOPUP_ROUNDS=${MAX_TOPUP_ROUNDS:-3}"
echo "MAX_ATTEMPTS_PER_OP=${MAX_ATTEMPTS_PER_OP:-50}"
echo "PROMPTS_PER_CALL=${PROMPTS_PER_CALL:-5}"
echo "MODEL_A=${MODEL_A:-gemini-2.5-flash}"
echo "MODEL_B=${MODEL_B:-gpt-4o-mini}"
echo "MODEL_C=${MODEL_C:-deepseek-ai/DeepSeek-V4-Pro}"
echo "MODEL_C_INPUT_PRICE_PER_MILLION=$MODEL_C_INPUT_PRICE_PER_MILLION"
echo "MODEL_C_OUTPUT_PRICE_PER_MILLION=$MODEL_C_OUTPUT_PRICE_PER_MILLION"
echo "COST_LIMIT_USD=${COST_LIMIT_USD:-0} (0 = no limit)"
echo "=================================================="

mkdir -p $PROJECT_ROOT/data/$RUN

echo "=================================================="
echo "Generating test set (run $RUN)"
echo "=================================================="

CONFIG=gen_testset_config python3 c3ai_train/gen_testset.py

echo "=================================================="
echo "GENERATION COMPLETE"
echo "=================================================="
echo "Output: $PROJECT_ROOT/data/$RUN/"