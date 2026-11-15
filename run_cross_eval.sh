#!/bin/bash
# run_cross_eval.sh
# Usage: bash run_cross_eval.sh <model_run> <test_path> <output_path> <gpu_index> <label>

if [ -z "$1" ] || [ -z "$2" ] || [ -z "$3" ] || [ -z "$4" ] || [ -z "$5" ]; then
    echo "Usage: bash run_cross_eval.sh <model_run> <test_path> <output_path> <gpu_index> <label>"
    exit 1
fi

MODEL_RUN=$1
TEST_PATH=$2
OUTPUT_PATH=$3
GPU=$4
LABEL=$5
OUTPUT_RUN=$6


# debate cross eval (needs extra parameter):
nohup env CUDA_VISIBLE_DEVICES=$GPU \
    CONFIG=${CONFIG:-eval_config} \
    RUN=$MODEL_RUN \
    TEST_DATASET_PATH_OVERRIDE=$TEST_PATH \
    TRAINED_RESULTS_PATH_OVERRIDE=$OUTPUT_PATH \
    BASE_RESULTS_PATH_OVERRIDE=${OUTPUT_PATH%.csv}_base.csv \
    JUDGE_MODE_EVAL=${JUDGE_MODE_EVAL:-triple_and_debate} \
    EVAL_PROMPT=${EVAL_PROMPT:-checklist_eval_prompt} \
    python3 c3ai_train/debate_eval.py \
    > /fs/mani0/cshepard/aveni_cai/output/${OUTPUT_RUN}/${LABEL}.log 2>&1 &
