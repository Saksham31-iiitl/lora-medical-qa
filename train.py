"""
Fine-tune TinyLlama with LoRA on medical Q&A data.

This is the core script. It:
1. Loads the base model in 4-bit quantization
2. Attaches LoRA adapters
3. Trains on the formatted dataset
4. Saves the adapter weights (not the full model)

Usage:
    python train.py
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig

from config import *
from prepare_data import prepare_dataset


def create_bnb_config():
    """Configure 4-bit quantization."""
    return BitsAndBytesConfig(
        load_in_4bit=LOAD_IN_4BIT,
        bnb_4bit_compute_dtype=getattr(torch, BNB_4BIT_COMPUTE_DTYPE),
        bnb_4bit_quant_type=BNB_4BIT_QUANT_TYPE,
        bnb_4bit_use_double_quant=True,  # Nested quantization — saves even more memory
    )


def create_lora_config():
    """Configure LoRA adapter."""
    return LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=TARGET_MODULES,
        bias="none",
        task_type="CAUSAL_LM",
    )


def load_model_and_tokenizer():
    """Load the base model in 4-bit and attach LoRA."""
    print(f"Loading model: {MODEL_NAME}")
    print(f"4-bit quantization: {LOAD_IN_4BIT}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load model with quantization
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=create_bnb_config(),
        device_map="auto",       # Automatically places layers on GPU/CPU
        trust_remote_code=True,
    )

    # Prepare for training with quantization
    model = prepare_model_for_kbit_training(model)

    # Attach LoRA
    lora_config = create_lora_config()
    model = get_peft_model(model, lora_config)

    # Print trainable parameters
    trainable, total = model.get_nb_trainable_parameters()
    print(f"\nTrainable parameters: {trainable:,} / {total:,}")
    print(f"Trainable %: {100 * trainable / total:.2f}%")

    return model, tokenizer


def create_training_args():
    """Configure the training loop."""
    return SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        warmup_steps=10,
        weight_decay=WEIGHT_DECAY,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_total_limit=3,          # Keep only last 3 checkpoints
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,                    # Mixed precision training (bf16 works with 4-bit quant)
        report_to="none",            # Set to "wandb" if you want W&B logging
        optim="paged_adamw_32bit",   # Memory-efficient optimizer
        lr_scheduler_type="cosine",
        seed=42,
        max_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
        packing=False,
    )


def main():
    # 1. Load data
    train_dataset, val_dataset = prepare_dataset()

    # 2. Load model
    model, tokenizer = load_model_and_tokenizer()

    # 3. Create trainer
    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        args=create_training_args(),
    )

    # 4. Train!
    print("\n" + "=" * 50)
    print("STARTING TRAINING")
    print("=" * 50)

    trainer.train()

    # 5. Save the final adapter
    final_path = f"{OUTPUT_DIR}/final_adapter"
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)

    print(f"\nTraining complete! Adapter saved to: {final_path}")
    print(
        f"Adapter size: ~"
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad) * 2 / 1024 / 1024:.1f} MB"
    )


if __name__ == "__main__":
    main()
