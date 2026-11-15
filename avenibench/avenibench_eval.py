# avenibench_eval.py
# Custom evaluation script for all AveniBench tasks.
# Uses log-likelihood scoring for multiple choice (banking77)
# and generation + custom metrics for all other tasks.
#
# Usage:
#   python3 avenibench/avenibench_eval.py \
#     --model Qwen/Qwen2.5-7B-Instruct \
#     --adapter /path/to/adapter \
#     --tasks banking77 finqa convfinqa ectsum multihiertt tat_qa tat_hqa polyai_nlu \
#     --output_dir /path/to/output \
#     --limit 5

import os
import re
import json
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ── metrics ───────────────────────────────────────────────────────────────────

def _extract_first_number(s):
    if s is None: return None
    s = str(s).strip()
    s_clean = re.sub(r'[$£€¥]', '', s).replace(',', '')
    match = re.search(r'-?\d+\.?\d*', s_clean)
    return match.group(0) if match else s.strip()

def _normalise_number(s):
    if s is None: return None
    s = str(s).strip()
    s = re.sub(r'[$£€¥,]', '', s).replace('%', '').strip()
    try: return float(s)
    except ValueError: return s.lower()

def _extract_first_answer(s):
    if s is None: return ''
    s = str(s).strip()
    for p in [
        r'^(the answer is|the intent is|answer:|therefore,?|so,?|thus,?|hence,?|it is|that is)[:\s]+',
        r'^(based on|according to|from the (text|context|table))[^,]*,\s*',
    ]:
        s = re.sub(p, '', s, flags=re.IGNORECASE).strip()
    return s.split('\n')[0].strip() or s

def _rouge_l_score(reference, hypothesis):
    ref = reference.lower().split()
    hyp = hypothesis.lower().split()
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0: return 0.0
    dp = [[0]*(m+1) for _ in range(n+1)]
    for i in range(1, n+1):
        for j in range(1, m+1):
            if ref[i-1] == hyp[j-1]: dp[i][j] = dp[i-1][j-1]+1
            else: dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    lcs = dp[n][m]
    if lcs == 0: return 0.0
    p = lcs/m; r = lcs/n
    return 2*p*r/(p+r)

def numerical_identity(gold, pred):
    pred_e = _extract_first_number(pred)
    g = _normalise_number(gold)
    p = _normalise_number(pred_e)
    if g is None or p is None: return 0.0
    if isinstance(g, float) and isinstance(p, float):
        return 1.0 if round(g, 5) == round(p, 5) else 0.0
    return 1.0 if str(g) == str(p) else 0.0

def list_match(gold, pred):
    pred_e = _extract_first_answer(pred)
    if isinstance(gold, list):
        gold_list = [re.sub(r'[^\w\s]','',str(g)).strip().lower() for g in gold]
    else:
        gold_list = [re.sub(r'[^\w\s]','',str(gold)).strip().lower()]
    pred_norm = re.sub(r'[^\w\s]','',str(pred_e)).strip().lower()
    # check exact match first
    if pred_norm in gold_list:
        return 1.0
    # check if any gold element is contained in pred (model may give extra context)
    for g in gold_list:
        if g and g in pred_norm:
            return 1.0
    return 0.0

def rouge_l(gold, pred):
    return _rouge_l_score(str(gold), str(pred))

def exact_match_acc(gold, pred):
    def _norm(s):
        s = re.sub(r'[^\w\s]', '', str(s)).strip().lower()
        s = s.replace('_', ' ')  # normalise underscores to spaces
        return ' '.join(s.split())  # collapse whitespace
    return 1.0 if _norm(gold) == _norm(_extract_first_answer(pred)) else 0.0

# ── log-likelihood scoring ────────────────────────────────────────────────────

def score_choice(model, tokenizer, prompt, choice):
    """
    Compute log-likelihood of generating `choice` given `prompt`.
    Returns scalar log-prob (higher = more likely).
    """
    messages = [{"role": "user", "content": prompt}]
    prompt_formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)

    full_text   = prompt_formatted + choice
    prompt_ids  = tokenizer(prompt_formatted, return_tensors="pt",
                            add_special_tokens=False).input_ids.to(model.device)
    full_ids    = tokenizer(full_text,         return_tensors="pt",
                            add_special_tokens=False).input_ids.to(model.device)
    choice_len  = full_ids.shape[1] - prompt_ids.shape[1]

    if choice_len <= 0:
        return float('-inf')

    with torch.no_grad():
        outputs = model(full_ids, labels=full_ids)
        # get per-token log probs
        logits = outputs.logits[0, :-1]  # (seq-1, vocab)
        labels = full_ids[0, 1:]         # (seq-1,)
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
        token_log_probs = log_probs[range(len(labels)), labels]
        # sum log probs over choice tokens only
        choice_log_prob = token_log_probs[-choice_len:].sum().item()

    return choice_log_prob


def loglikelihood_multiple_choice(model, tokenizer, prompt, choices, gold_idx):
    """
    Score each choice by log-likelihood, return 1 if argmax == gold_idx else 0.
    """
    scores = [score_choice(model, tokenizer, prompt, c) for c in choices]
    pred_idx = scores.index(max(scores))
    return 1.0 if pred_idx == gold_idx else 0.0, choices[pred_idx]


# ── generation ────────────────────────────────────────────────────────────────

def generate(model, tokenizer, prompt, max_new_tokens, max_length=2048):
    messages = [{"role": "user", "content": prompt}]
    formatted = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(
        formatted, return_tensors="pt", truncation=True, max_length=max_length
    ).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=False)
    prompt_len = inputs["input_ids"].shape[1]
    return tokenizer.decode(outputs[0][prompt_len:], skip_special_tokens=True).strip()


# ── task configs ──────────────────────────────────────────────────────────────

def _banking77_prompt(ex):
    return (f"{ex['text']}\nWhich of the following best describes the intent?\n"
            f"A: {ex['A']}\nB: {ex['B']}\nC: {ex['C']}\nD: {ex['D']}\nAnswer:")

TASK_CONFIGS = {
    "banking77": {
        "dataset": "aveni-ai/aveni-bench-banking77",
        "mode": "loglikelihood",
        "metric_name": "accuracy",
        "format": _banking77_prompt,
        "choices": lambda ex: [ex['A'], ex['B'], ex['C'], ex['D']],
        "gold_idx": lambda ex: {"A":0,"B":1,"C":2,"D":3}[ex['label']],
    },
    "polyai_nlu": {
        "dataset": "aveni-ai/aveni-bench-polyai-nlu",
        "mode": "generate",
        "metric": exact_match_acc,
        "metric_name": "accuracy",
        "max_new_tokens": 20,
        "format": lambda ex: (
            "Customer message: " + ex['text'] + "\n\nPossible intents:\n" +
            "\n".join(
                f"- {c}" + (f": {ex['descriptions'][c]}" if ex['descriptions'].get(c) else "")
                for c in ([ex['intents'][0]] + [d[0] for d in ex['distractors']])
            ) +
            "\n\nRespond with only the intent name from the list above, nothing else."
        ),
        "gold": lambda ex: ex['intents'][0],
    },
    "finqa": {
        "dataset": "aveni-ai/aveni-bench-finqa",
        "mode": "generate",
        "metric": numerical_identity,
        "metric_name": "numerical_identity",
        "max_new_tokens": 50,
        "format": lambda ex: (
            f"{' '.join(ex['pre_text'])}\n{' '.join(ex['post_text'])}\n"
            f"Question: {ex['qa']['question']}\n"
            f"Answer with a single number only. Do not explain."
        ),
        "gold": lambda ex: str(ex['qa']['answer']),
    },
    "convfinqa": {
        "dataset": "aveni-ai/aveni-bench-convfinqa",
        "mode": "generate",
        "metric": numerical_identity,
        "metric_name": "numerical_identity",
        "max_new_tokens": 50,
        "format": lambda ex: (
            f"{' '.join(ex['pre_text'])}\n{' '.join(ex['post_text'])}\n"
            f"Question: {ex['qa']['question']}\n"
            f"Answer with a single number only. Do not explain."
        ),
        "gold": lambda ex: str(ex['qa']['answer']),
    },
    "ectsum": {
        "dataset": "aveni-ai/aveni-bench-ectsum",
        "mode": "generate",
        "metric": rouge_l,
        "metric_name": "rouge_l",
        "max_new_tokens": 256,
        "max_length": 4096,
        "format": lambda ex: (
            f"Summarise the following earnings call transcript into bullet points. "
            f"Be concise.\n\nTranscript:\n{ex['doc']}\n\nSummary:"
        ),
        "gold": lambda ex: str(ex['summaries']),
    },
    "multihiertt": {
        "dataset": "aveni-ai/aveni-bench-multihiertt",
        "mode": "generate",
        "metric": numerical_identity,
        "metric_name": "numerical_identity",
        "max_new_tokens": 50,
        "max_length": 8192,
        "format": lambda ex: (
            f"Answer the following question with a single number only. Do not explain.\n\n"
            f"Context:\n{ex['context']}\n\n"
            f"Question: {ex['question']}\nAnswer:"
        ),
        "gold": lambda ex: str(ex['answer']),
    },
    "tat_qa": {
        "dataset": "aveni-ai/aveni-bench-tat-qa",
        "mode": "generate",
        "metric": list_match,
        "metric_name": "list_match",
        "max_new_tokens": 100,
        "max_length": 2048,
        "format": lambda ex: (
            f"Answer the following question as briefly as possible.\n\n"
            f"Context:\n{ex['context']}\n\n"
            f"Question: {ex['question']}\nAnswer:"
        ),
        "gold": lambda ex: ex['answer'],
    },
    "tat_hqa": {
        "dataset": "aveni-ai/aveni-bench-tat-hqa",
        "mode": "generate",
        "metric": list_match,
        "metric_name": "list_match",
        "max_new_tokens": 100,
        "max_length": 2048,
        "format": lambda ex: (
            f"Answer the following question as briefly as possible.\n\n"
            f"Context:\n{ex['context']}\n\n"
            f"Question: {ex['question']}\nAnswer:"
        ),
        "gold": lambda ex: ex['answer'],
    },
}

# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",      required=True)
    parser.add_argument("--adapter",    default=None)
    parser.add_argument("--tasks",      nargs="+", default=list(TASK_CONFIGS.keys()))
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit",      type=int, default=None)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading model: {args.model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True)

    if args.adapter and args.adapter.lower() != "none":
        print(f"Loading adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    print("Model loaded.\n")

    summary = {}

    for task_name in args.tasks:
        if task_name not in TASK_CONFIGS:
            print(f"Unknown task: {task_name}, skipping.")
            continue

        cfg = TASK_CONFIGS[task_name]
        print(f"{'='*50}")
        print(f"Task: {task_name} (mode: {cfg['mode']}, metric: {cfg['metric_name']})")
        print(f"{'='*50}")

        ds = load_dataset(cfg["dataset"], split="test")
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))

        results = []
        scores  = []

        for i, ex in enumerate(ds):
            prompt = cfg["format"](ex)

            if cfg["mode"] == "loglikelihood":
                choices   = cfg["choices"](ex)
                gold_idx  = cfg["gold_idx"](ex)
                score, pred = loglikelihood_multiple_choice(
                    model, tokenizer, prompt, choices, gold_idx)
                gold = choices[gold_idx]
            else:
                gold  = cfg["gold"](ex)
                pred  = generate(model, tokenizer, prompt, cfg["max_new_tokens"],
                                cfg.get("max_length", 2048))
                score = cfg["metric"](gold, pred)

            scores.append(score)
            results.append({"prompt": prompt, "gold": str(gold),
                            "pred": pred, "score": score})
            print(f"  [{i+1}/{len(ds)}] score={score:.1f} pred={str(pred)[:60]!r}")

        avg = sum(scores) / len(scores) if scores else 0.0
        summary[task_name] = avg
        print(f"\n{task_name}: {avg:.4f} ({cfg['metric_name']})\n")

        out_path = os.path.join(args.output_dir, f"{task_name}.json")
        with open(out_path, "w") as f:
            json.dump({"task": task_name, "metric": cfg["metric_name"],
                       "score": avg, "results": results}, f, indent=2)

    print(f"\n{'='*50}")
    print("SUMMARY")
    print(f"{'='*50}")
    for task, score in summary.items():
        print(f"  {task}: {score:.4f}")

    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {summary_path}")

if __name__ == "__main__":
    main()