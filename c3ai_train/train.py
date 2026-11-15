# training mistral model on FCA principles generated dataset using ORPO (C3AI method)
#
# Carolyn Shepard, June 2026

# imports 
import os
import torch
import pandas as pd
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, AutoConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from trl.experimental.orpo import ORPOTrainer, ORPOConfig
from huggingface_hub import login
from config import *
from datasets import Dataset
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from transformers.models.ministral3.configuration_ministral3 import Ministral3Config
from transformers.models.mistral3.configuration_mistral3 import Mistral3Config
Ministral3Config._auto_class = "AutoModelForCausalLM"
MODEL_FOR_CAUSAL_LM_MAPPING_NAMES["mistral3"] = "Ministral3ForCausalLM"

# hf login
login(token=HF_TOKEN)

train_df = pd.read_csv(TRAIN_DATASET_PATH, engine='python')
split = train_df.sample(frac=0.9, random_state=42)
eval_split = train_df.drop(split.index)

train_dataset = Dataset.from_pandas(split.reset_index(drop=True),      preserve_index=False)
test_dataset  = Dataset.from_pandas(eval_split.reset_index(drop=True), preserve_index=False)

# load model and tokenizer
print("loading model\n")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True)

_raw_cfg = AutoConfig.from_pretrained(MISTRAL_MODEL, trust_remote_code=True)
if isinstance(_raw_cfg, Mistral3Config):
    import inspect
    valid_keys = set(inspect.signature(Ministral3Config.__init__).parameters.keys()) - {'self', 'kwargs'}
    cfg_dict = {k: v for k, v in _raw_cfg.to_dict().items() if k in valid_keys}
    _patched_cfg = Ministral3Config(**cfg_dict)
else:
    _patched_cfg = _raw_cfg

# skip bnb if model is already quantized
if hasattr(_patched_cfg, 'quantization_config') and _patched_cfg.quantization_config is not None:
    bnb_config = None

model = AutoModelForCausalLM.from_pretrained(
    MISTRAL_MODEL,
    config=_patched_cfg,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True)
    
# handle OOM errors
model.gradient_checkpointing_enable()

# for round 2 training 
if BASE_MODEL_OVERRIDE:
    print(f"Round 2: loading and merging round 1 adapter from {BASE_MODEL_OVERRIDE}\n")
    model = PeftModel.from_pretrained(model, BASE_MODEL_OVERRIDE)
    model = model.merge_and_unload()
    print("Round 1 adapter merged into base model. Applying fresh LoRA for round 2.\n")

print("model loaded\n")

tokenizer = AutoTokenizer.from_pretrained(MISTRAL_MODEL)
tokenizer.pad_token = tokenizer.eos_token

# set up for LoRA
#model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(r=LORA_R, 
                         lora_alpha=LORA_ALPHA,
                         lora_dropout=LORA_DROPOUT,
                         bias='none',
                         task_type='CAUSAL_LM',
                         target_modules=["q_proj", "k_proj", "v_proj",
                                         "o_proj", "gate_proj", "up_proj", "down_proj"])

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# set up ORPO
orpo_config = ORPOConfig(output_dir=OUTPUT_PATH,
                         num_train_epochs=EPOCHS,
                         per_device_train_batch_size=BATCH_SIZE,
                         gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
                         learning_rate=LEARNING_RATE,
                         beta=ORPO_BETA,
                         max_length=MAX_LENGTH,
                         warmup_steps=WARMUP_STEPS,
                         logging_steps=LOGGING_STEPS,
                         save_steps=SAVE_STEPS,
                         eval_strategy="no",
                         eval_steps=EVAL_STEPS,
                         fp16=True)

print("configs setup, training model\n")

# train model 
trainer = ORPOTrainer(model=model,
                      args=orpo_config,
                      train_dataset=train_dataset,
                      eval_dataset=test_dataset,
                      processing_class=tokenizer)

trainer.train()

# save model
trainer.save_model(OUTPUT_PATH)
print("Model trained and saved.\n")
