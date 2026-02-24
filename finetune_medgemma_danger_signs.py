"""
Fine-tune MedGemma for ASHA Danger Sign Recognition (Text-only)

Adapted from the official MedGemma fine-tuning notebook:
https://github.com/google-health/medgemma/blob/main/notebooks/fine_tune_with_hugging_face.ipynb

Key changes from official tutorial:
- Text-only (no images) - uses our synthetic ASHA danger signs dataset
- Uses AutoModelForCausalLM instead of AutoModelForImageTextToText
- Simpler text-only data collator
- Tuned for Kaggle T4/P100 (16GB VRAM) or Colab A100

Usage:
  Run as Kaggle notebook or Colab notebook. Upload data/part1_danger_signs.jsonl
  as a Kaggle dataset or to the Colab filesystem.
"""

# ===========================================================================
# Cell 1: Setup & Authentication
# ===========================================================================

import os
import sys

# Kaggle
if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
    from kaggle_secrets import UserSecretsClient
    secrets = UserSecretsClient()
    os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
# Colab
elif "google.colab" in sys.modules:
    from google.colab import userdata
    os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

# ===========================================================================
# Cell 2: Install dependencies
# ===========================================================================

# !pip install --upgrade --quiet bitsandbytes datasets peft transformers trl accelerate

# ===========================================================================
# Cell 3: Load dataset
# ===========================================================================

import json
from datasets import Dataset

# Path to our generated JSONL - adjust for your environment
DATASET_PATH = "data/part1_danger_signs.jsonl"  # Local
# DATASET_PATH = "/kaggle/input/asha-danger-signs/part1_danger_signs.jsonl"  # Kaggle

def load_jsonl(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line))
    return examples

raw_data = load_jsonl(DATASET_PATH)
print(f"Loaded {len(raw_data)} examples")

# Convert to HF Dataset
dataset = Dataset.from_list(raw_data)

# Train/val split (80/20)
split = dataset.train_test_split(test_size=0.2, seed=42)
train_dataset = split["train"]
val_dataset = split["test"]

print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")
print(f"Sample: {train_dataset[0]['messages'][1]['content'][:100]}...")

# ===========================================================================
# Cell 4: Load model with QLoRA quantization
# ===========================================================================

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

model_id = "google/medgemma-4b-it"

# Quantization config for 4-bit QLoRA
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_storage=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    attn_implementation="eager",
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.padding_side = "right"

print(f"Model loaded: {model_id}")
print(f"Model parameters: {model.num_parameters():,}")

# ===========================================================================
# Cell 5: Configure LoRA
# ===========================================================================

from peft import LoraConfig

peft_config = LoraConfig(
    lora_alpha=16,
    lora_dropout=0.05,
    r=16,
    bias="none",
    target_modules="all-linear",
    task_type="CAUSAL_LM",
    modules_to_save=["lm_head", "embed_tokens"],
)

# ===========================================================================
# Cell 6: Data collator for text-only chat
# ===========================================================================

def collate_fn(examples):
    """Text-only collator: apply chat template, tokenize, mask labels."""
    texts = []
    for example in examples:
        text = tokenizer.apply_chat_template(
            example["messages"],
            add_generation_prompt=False,
            tokenize=False,
        ).strip()
        texts.append(text)

    batch = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    )

    # Labels = input_ids with padding masked
    labels = batch["input_ids"].clone()
    labels[labels == tokenizer.pad_token_id] = -100
    batch["labels"] = labels

    return batch

# ===========================================================================
# Cell 7: Training config
# ===========================================================================

from trl import SFTConfig

OUTPUT_DIR = "medgemma-4b-asha-danger-signs"

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=8,
    gradient_checkpointing=True,
    optim="adamw_torch_fused",
    logging_steps=10,
    save_strategy="epoch",
    eval_strategy="epoch",
    learning_rate=2e-4,
    bf16=True,
    max_grad_norm=0.3,
    warmup_ratio=0.03,
    lr_scheduler_type="linear",
    push_to_hub=False,                                      # Set True to push to HF Hub
    report_to="none",                                       # Change to "tensorboard" if needed
    gradient_checkpointing_kwargs={"use_reentrant": False},
    dataset_kwargs={"skip_prepare_dataset": True},
    remove_unused_columns=False,
    label_names=["labels"],
)

# ===========================================================================
# Cell 8: Create trainer and train
# ===========================================================================

from trl import SFTTrainer

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    peft_config=peft_config,
    processing_class=tokenizer,
    data_collator=collate_fn,
)

print("Starting training...")
trainer.train()

# ===========================================================================
# Cell 9: Save model
# ===========================================================================

trainer.save_model()
print(f"Model saved to {OUTPUT_DIR}")

# ===========================================================================
# Cell 10: Test the fine-tuned model
# ===========================================================================

# Free training memory
del trainer
torch.cuda.empty_cache()

# Load fine-tuned model for inference
from peft import PeftModel

base_model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
ft_model = PeftModel.from_pretrained(base_model, OUTPUT_DIR)
ft_model.eval()

# Test with sample scenarios
TEST_CASES = [
    "Didi, one pregnant woman 8 months. Bahut zyada bleeding ho rahi hai. She is very weak. Kya karna chahiye?",
    "Newborn baby 3 days old, not feeding since yesterday. Baby is very sleepy and limp. Please help.",
    "Pregnant woman having fits, body became stiff and shaking. Hosh mein nahi hai. What should I do?",
    "Baby 5 days old, naabhi mein pus aa raha hai aur laal ho gayi hai. Bukhar bhi hai.",
    "Woman delivered 2 days ago, very high fever, foul smelling discharge. Paracetamol not working.",
]

SYSTEM_PROMPT = (
    "You are a clinical triage assistant for ASHA (Accredited Social Health Activist) "
    "workers in rural India. When an ASHA describes a patient's symptoms, respond with:\n"
    "1. ACTION: One of REFER IMMEDIATELY, REFER, MONITOR, or TREAT AT HOME\n"
    "2. REASON: Why this action is needed, based on ASHA training guidelines\n"
    "3. WHAT TO DO: Immediate steps while arranging referral or treatment\n\n"
    "Be clear, concise, and use simple language. The ASHA may describe symptoms in "
    "Hindi-English mix. Always prioritize patient safety - when in doubt, REFER."
)

print("\n" + "=" * 60)
print("TESTING FINE-TUNED MODEL")
print("=" * 60)

for i, test_input in enumerate(TEST_CASES):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": test_input},
    ]

    input_text = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False
    )
    inputs = tokenizer(input_text, return_tensors="pt").to(ft_model.device)

    with torch.no_grad():
        outputs = ft_model.generate(
            **inputs,
            max_new_tokens=300,
            do_sample=False,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )

    print(f"\n--- Test {i+1} ---")
    print(f"INPUT: {test_input[:80]}...")
    print(f"OUTPUT: {response[:200]}...")
    print()
