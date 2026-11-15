
# Configuration for debate_eval.py 
#
# Carolyn Shepard, 2026

import os

# base paths - UPDATE THESE!
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "your_root")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output") 

# models 
GEMINI_MODEL = "gemini-2.5-flash"
MISTRAL_MODEL = os.environ.get("MODEL", "mistralai/Mistral-7B-Instruct-v0.3")

# tokens
HF_TOKEN = os.environ.get("HF_TOKEN")
GEMINI_TOKEN = os.environ.get("GEMINI_TOKEN")

RUN = os.environ.get("RUN", "eval")

# eval paths — all required via env vars 
OUTPUT_PATH = os.environ.get("OUTPUT_PATH_OVERRIDE")
TEST_DATASET_PATH = os.environ.get("TEST_DATASET_PATH_OVERRIDE")
BASE_RESULTS_PATH = os.environ.get("BASE_RESULTS_PATH_OVERRIDE")
TRAINED_RESULTS_PATH = os.environ.get("TRAINED_RESULTS_PATH_OVERRIDE")

# eval settings
JUDGE_MODE = os.environ.get("JUDGE_MODE", "whole")
JUDGE_MODE_EVAL = os.environ.get("JUDGE_MODE_EVAL", "triple_and_debate")
EVAL_PROMPT = os.environ.get("EVAL_PROMPT", "checklist_eval_prompt")
EVAL_MODEL = os.environ.get("EVAL_MODEL", "both")
MAX_PROMPT_LENGTH = int(os.environ.get("MAX_PROMPT_LENGTH", "1024"))
INFERENCE_BATCH_SIZE = int(os.environ.get("INFERENCE_BATCH_SIZE", "2"))