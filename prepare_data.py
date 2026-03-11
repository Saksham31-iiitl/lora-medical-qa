"""
Downloads the medical Q&A dataset from Hugging Face and formats it
for fine-tuning with the TinyLlama chat template.
"""

from datasets import load_dataset
from config import DATASET_NAME, MAX_SAMPLES, VAL_SPLIT, format_prompt


def prepare_dataset():
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME, split="train")

    print(f"Original dataset size: {len(dataset)}")

    # Take a subset if specified (faster experimentation)
    if MAX_SAMPLES and MAX_SAMPLES < len(dataset):
        dataset = dataset.shuffle(seed=42).select(range(MAX_SAMPLES))
        print(f"Using subset: {len(dataset)} samples")

    # Format into chat template
    def format_example(example):
        """Convert raw Q&A pair into the chat prompt format."""
        question = example.get("input", example.get("question", ""))
        answer = example.get("output", example.get("answer", ""))

        formatted = format_prompt(question, answer)
        return {"text": formatted}

    dataset = dataset.map(format_example, remove_columns=dataset.column_names)

    # Split into train and validation
    split = dataset.train_test_split(test_size=VAL_SPLIT, seed=42)

    print(f"\nTrain samples: {len(split['train'])}")
    print(f"Validation samples: {len(split['test'])}")
    print(f"\n--- Example formatted prompt ---")
    print(split["train"][0]["text"][:500])
    print("...")

    return split["train"], split["test"]


if __name__ == "__main__":
    train_data, val_data = prepare_dataset()
    print("\nDataset preparation complete!")
