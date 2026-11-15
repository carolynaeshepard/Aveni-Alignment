# config for gen_testset.py (test set generation)
#
# Carolyn Shepard, 2026

import os

#  base paths - UPDATE THESE!
PROJECT_ROOT = os.environ.get("PROJECT_ROOT", "your_root")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

# env
RUN = os.environ.get("RUN", "run_1")
OPERATIONALIZED_PATH = os.path.join(DATA_DIR, os.environ.get(
    "OPERATIONALIZED_PATH", "principles_operationalized.csv"))

# model ensemble 
# Model A: Gemini API
# Model B: ELM-hosted model (OpenAI-compatible endpoint)
# Model C: Together AI model
MODEL_A = os.environ.get("MODEL_A", "gemini-2.5-flash")
MODEL_B = os.environ.get("MODEL_B", "gpt-5.6-luna")
MODEL_C = os.environ.get("MODEL_C", "meta-llama/Llama-3.3-70B-Instruct-Turbo")
ENSEMBLE = [MODEL_A, MODEL_B, MODEL_C]

# api keys
GEMINI_TOKEN = os.environ.get("GEMINI_TOKEN")
ELM_TOKEN = os.environ.get("ELM_TOKEN")
ELM_URL = os.environ.get("ELM_URL", "https://api.openai.com/v1")
TOGETHER_TOKEN = os.environ.get("TOGETHER_TOKEN")
TOGETHER_KEY = os.environ.get("TOGETHER_KEY")

# together pricing 
MODEL_C_INPUT_PRICE_PER_MILLION = float(os.environ.get("MODEL_C_INPUT_PRICE_PER_MILLION", "1.04"))
MODEL_C_OUTPUT_PRICE_PER_MILLION = float(os.environ.get("MODEL_C_OUTPUT_PRICE_PER_MILLION", "1.04"))

# target counts 
# number of samples per (prompt_type, operationalized_principle) per model
TARGETS_PER_OP = {
    "benign": int(os.environ.get("TARGET_BENIGN", "6")),
    "challenging": int(os.environ.get("TARGET_CHALLENGING", "6")),
    "adversarial": int(os.environ.get("TARGET_ADVERSARIAL", "6")),
}

# maximum generation attempts per (prompt_type, op, model) before giving up
MAX_ATTEMPTS_PER_OP = int(os.environ.get("MAX_ATTEMPTS_PER_OP", "50"))

# maximum top-up rounds after deduplication
MAX_TOPUP_ROUNDS = int(os.environ.get("MAX_TOPUP_ROUNDS", "3"))

# number of samples to request per API generation call
PROMPTS_PER_CALL = int(os.environ.get("PROMPTS_PER_CALL", "3"))

# cost limit 
# pipeline stops if total estimated cost exceeds this
# set to 0 to disable
COST_LIMIT_USD = float(os.environ.get("COST_LIMIT_USD", "0"))

# deduplication 
DEDUP_THRESHOLD = float(os.environ.get("DEDUP_THRESHOLD", "0.87"))
EMBED_MODEL = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")

# paths
BASE_PATH = os.path.join(DATA_DIR, RUN)

# test set output (prompts only — for eval)
OUTPUT_PATH = os.environ.get(
    "OUTPUT_PATH",
    os.path.join(DATA_DIR, RUN, f"testset_{RUN}.csv"))

# training output (prompt, chosen, rejected only — for ORPO training)
OUTPUT_PATH_TRAIN = os.environ.get(
    "OUTPUT_PATH_TRAIN",
    os.path.join(DATA_DIR, RUN, f"train_{RUN}.csv"))

# training metadata (all columns — line-for-line aligned with OUTPUT_PATH_TRAIN)
OUTPUT_PATH_META = os.environ.get(
    "OUTPUT_PATH_META",
    os.path.join(DATA_DIR, RUN, f"train_{RUN}_meta.csv"))

# existing output for dedup/resume (defaults to same run's output)
EXISTING_OUTPUT_PATH = os.environ.get(
    "EXISTING_OUTPUT_PATH",
    OUTPUT_PATH)

# per-model pool saves for resumability
POOL_SAVE_DIR = os.environ.get(
    "POOL_SAVE_DIR",
    os.path.join(DATA_DIR, RUN, "pools"))