"""
Evaluate the fine-tuned model in multiple ways:
1. Perplexity on validation set (lower = better)
2. Sample generation quality (visual inspection)
3. Before/after comparison with base model

Usage:
    python evaluate.py
"""

import torch
import math
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from config import *
from prepare_data import prepare_dataset


def calculate_perplexity(model, tokenizer, dataset, num_samples=100):
    """
    Calculate perplexity on a dataset.
    Perplexity measures how 'surprised' the model is by the text.
    Lower = the model predicts the text better = it learned the domain.
    """
    model.eval()
    total_loss = 0
    total_tokens = 0

    samples = dataset.select(range(min(num_samples, len(dataset))))

    for i, example in enumerate(samples):
        inputs = tokenizer(
            example["text"],
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        ).to(model.device)

        with torch.no_grad():
            outputs = model(**inputs, labels=inputs["input_ids"])
            total_loss += outputs.loss.item() * inputs["input_ids"].shape[1]
            total_tokens += inputs["input_ids"].shape[1]

        if (i + 1) % 20 == 0:
            print(f"  Processed {i + 1}/{len(samples)} samples...")

    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    return perplexity


def compare_models(base_model_name, adapter_path, questions):
    """
    Generate answers from both the base model and fine-tuned model
    so you can see the difference side by side.
    """
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name)
    tokenizer.pad_token = tokenizer.eos_token

    # Load base model (no adapter)
    print("\nLoading BASE model (no fine-tuning)...")
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    base_model.eval()

    # Load fine-tuned model
    print("Loading FINE-TUNED model...")
    ft_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        quantization_config=bnb_config,
        device_map="auto",
    )
    ft_model = PeftModel.from_pretrained(ft_model, adapter_path)
    ft_model.eval()

    print("\n" + "=" * 70)
    print("BASE vs FINE-TUNED COMPARISON")
    print("=" * 70)

    for q in questions:
        prompt = format_prompt(q)
        inputs = tokenizer(prompt, return_tensors="pt").to(base_model.device)

        print(f"\nQ: {q}")
        print("-" * 70)

        # Base model response
        with torch.no_grad():
            base_out = base_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        base_response = tokenizer.decode(
            base_out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        print(f"BASE:       {base_response[:300]}")

        # Fine-tuned model response
        inputs = inputs.to(ft_model.device)
        with torch.no_grad():
            ft_out = ft_model.generate(
                **inputs,
                max_new_tokens=200,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
            )
        ft_response = tokenizer.decode(
            ft_out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        print(f"FINE-TUNED: {ft_response[:300]}")


def main():
    adapter_path = f"{OUTPUT_DIR}/final_adapter"

    # ── 1. Perplexity Evaluation ───────────────────────
    print("=" * 50)
    print("PERPLEXITY EVALUATION")
    print("=" * 50)

    _, val_dataset = prepare_dataset()

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(adapter_path)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(model, adapter_path)

    ppl = calculate_perplexity(model, tokenizer, val_dataset)
    print(f"\nValidation Perplexity: {ppl:.2f}")
    print(f"  -> Under 10:  Excellent")
    print(f"  -> 10-30:     Good")
    print(f"  -> 30-100:    Okay (might need more training)")
    print(f"  -> Over 100:  Something is wrong")

    # Free memory
    del model
    torch.cuda.empty_cache()

    # ── 2. Side-by-Side Comparison ─────────────────────
    comparison_questions = [
        "What are the symptoms of anemia?",
        "How is hypertension diagnosed?",
        "What is the treatment for strep throat?",
    ]

    compare_models(MODEL_NAME, adapter_path, comparison_questions)

    print("\n\nEvaluation complete!")


if __name__ == "__main__":
    main()
