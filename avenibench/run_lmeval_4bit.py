# run_lmeval_4bit.py
# Runs lm-eval banking77 + polyai_nlu with 4-bit quantization for 14B models.
# Loads the model manually with BitsAndBytesConfig then passes to HFLM.

import argparse
import json
import os
import torch
import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",        required=True)
    parser.add_argument("--adapter",      default="none")
    parser.add_argument("--output_path",  required=True)
    parser.add_argument("--include_path", default="avenibench")
    parser.add_argument("--limit",        type=int, default=None)
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )

    if args.adapter and args.adapter.lower() != "none":
        print(f"Loading adapter: {args.adapter}")
        model = PeftModel.from_pretrained(model, args.adapter)

    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    print("Model loaded.\n")

    # pass pre-loaded model to HFLM
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=1,
    )

    task_manager = TaskManager(include_path=args.include_path)

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=["aveni_banking77", "aveni_polyai_nlu"],
        task_manager=task_manager,
        apply_chat_template=True,
        fewshot_as_multiturn=True,
        limit=args.limit,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\nResults:")
    for task, metrics in results["results"].items():
        print(f"  {task}: {metrics}")


if __name__ == "__main__":
    main()
    