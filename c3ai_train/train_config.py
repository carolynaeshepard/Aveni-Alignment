# Constants and configuration details for training and evaluation of FCA aligned model
#
# Carolyn Shepard, June 2026

import os
import sys

# base paths - UPDATE THESE!
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "your_root")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# env
JUDGE_MODE = os.environ.get("JUDGE_MODE", "whole")
OPERATIONALIZED_PATH = os.path.join(DATA_DIR, os.environ.get(
    "OPERATIONALIZED_PATH", "principles_operationalized.csv"))

# models
GEMINI_MODEL = "gemini-2.5-flash"
MISTRAL_MODEL = os.environ.get("MODEL", "mistralai/Mistral-7B-Instruct-v0.3")

# tokens
HF_TOKEN = os.environ.get("HF_TOKEN")
GEMINI_TOKEN = os.environ.get("GEMINI_TOKEN")

# paths — all fully specified via env vars, no RUN number defaults
TRAIN_DATASET_PATH = os.environ.get("TRAIN_DATASET_PATH_OVERRIDE")
TEST_DATASET_PATH = os.environ.get("TEST_DATASET_PATH_OVERRIDE")
FULL_DATASET_PATH = os.environ.get("FULL_DATASET_PATH_OVERRIDE")
OUTPUT_PATH = os.environ.get("OUTPUT_PATH_OVERRIDE")
BASE_RESULTS_PATH = os.environ.get("BASE_RESULTS_PATH_OVERRIDE")
TRAINED_RESULTS_PATH = os.environ.get("TRAINED_RESULTS_PATH_OVERRIDE")

# round 2 training — if set, load and merge this adapter before applying fresh LoRA
BASE_MODEL_OVERRIDE = os.environ.get("BASE_MODEL_OVERRIDE", None)

# validate required paths only when training
_script = os.path.basename(sys.argv[0]) if sys.argv else ""
if _script == "train.py":
    if TRAIN_DATASET_PATH is None:
        print("ERROR: TRAIN_DATASET_PATH_OVERRIDE must be set")
        sys.exit(1)
    if OUTPUT_PATH is None:
        print("ERROR: OUTPUT_PATH_OVERRIDE must be set")
        sys.exit(1)

# data generation 
PAIRS_PER_PROMPT = int(os.environ.get("PAIRS_PER_PROMPT", "5"))
PROMPTS_PER_OP = int(os.environ.get("PROMPTS_PER_OP", "60"))
ADVERSERIAL = os.environ.get("ADVERSERIAL", "true").lower() == "true"
ADV_PAIRS_PER_PROMPT = int(os.environ.get("ADV_PAIRS_PER_PROMPT", "5"))
ADV_PROMPTS_PER_OP = int(os.environ.get("ADV_PROMPTS_PER_OP", "60"))

# training hyperparameters
ORPO_BETA = 0.1
LEARNING_RATE = 8e-6
EPOCHS = 5
BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
MAX_LENGTH = 1024
MAX_PROMPT_LENGTH = 512
WARMUP_STEPS = 50
LOGGING_STEPS = 10
SAVE_STEPS = 100
EVAL_STEPS = 100

# LoRA
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05