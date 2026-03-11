"""
Load the fine-tuned model and run inference.
Use this to quickly test if your model learned anything.

Usage:
    python inference.py
    python inference.py --adapter_path ./outputs/checkpoint-200
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from config import MODEL_NAME, OUTPUT_DIR, format_prompt


def load_finetuned_model(adapter_path=None):
    """Load base model + LoRA adapter for inference."""
    if adapter_path is None:
        adapter_path = f"{OUTPUT_DIR}/final_adapter"

    print(f"Loading base model: {MODEL_NAME}")
    print(f"Loading adapter from: {adapter_path}")

    tokenizer = AutoTokenizer.from_pretrained(adapter_path)

    # Load base model in 4-bit
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
    )

    # Attach the trained LoRA adapter
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    print("Model loaded successfully!\n")
    return model, tokenizer


def generate_response(model, tokenizer, question, max_new_tokens=256):
    """Generate a response to a medical question."""
    prompt = format_prompt(question)

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.15,
            do_sample=True,
        )

    # Decode only the new tokens (skip the prompt)
    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1] :],
        skip_special_tokens=True,
    )
    return response.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--adapter_path",
        type=str,
        default=None,
        help="Path to adapter (default: outputs/final_adapter)",
    )
    args = parser.parse_args()

    model, tokenizer = load_finetuned_model(args.adapter_path)

    # Test questions
    test_questions = [
        "What are the common symptoms of type 2 diabetes?",
        "How does ibuprofen work to reduce pain?",
        "What is the difference between a bacterial and viral infection?",
        "What are the risk factors for heart disease?",
        "Explain what an MRI scan is used for.",
    ]

    print("=" * 60)
    print("TESTING FINE-TUNED MODEL")
    print("=" * 60)

    for i, question in enumerate(test_questions, 1):
        print(f"\n{'─' * 60}")
        print(f"Q{i}: {question}")
        print(f"{'─' * 60}")
        response = generate_response(model, tokenizer, question)
        print(f"A: {response}")

    # Interactive mode
    print(f"\n{'=' * 60}")
    print("INTERACTIVE MODE (type 'quit' to exit)")
    print(f"{'=' * 60}")

    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        if not question:
            continue
        response = generate_response(model, tokenizer, question)
        print(f"\nAssistant: {response}")


if __name__ == "__main__":
    main()
