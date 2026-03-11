"""
All hyperparameters and paths in one place.
Change these to experiment — that's the whole point!
"""

# ── Model ──────────────────────────────────────────────
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# ── Dataset ────────────────────────────────────────────
DATASET_NAME = "medalpaca/medical_meadow_medical_flashcards"
MAX_SAMPLES = 3000          # Use subset for faster training. Set to None for full dataset.
VAL_SPLIT = 0.1             # 10% for validation
MAX_SEQ_LENGTH = 512        # Max tokens per example

# ── LoRA Hyperparameters ───────────────────────────────
LORA_R = 16                 # Rank — higher = more capacity, more memory
LORA_ALPHA = 32             # Scaling factor — usually 2 * r
LORA_DROPOUT = 0.05         # Regularization
TARGET_MODULES = [           # Which layers to apply LoRA to
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
]

# ── Quantization ───────────────────────────────────────
LOAD_IN_4BIT = True          # 4-bit quantization (saves ~4x memory)
BNB_4BIT_COMPUTE_DTYPE = "bfloat16"
BNB_4BIT_QUANT_TYPE = "nf4"  # Normalized float 4-bit (best for LLMs)

# ── Training ───────────────────────────────────────────
OUTPUT_DIR = "./outputs"
NUM_EPOCHS = 3
BATCH_SIZE = 1               # Reduce to 2 if you get OOM errors
GRADIENT_ACCUMULATION_STEPS = 16  # Effective batch = BATCH_SIZE * this = 16
LEARNING_RATE = 2e-4
WARMUP_RATIO = 0.03
WEIGHT_DECAY = 0.001
LOGGING_STEPS = 10
SAVE_STEPS = 100
EVAL_STEPS = 100

# ── Prompt Template ────────────────────────────────────
# TinyLlama uses ChatML format
SYSTEM_MESSAGE = (
    "You are a helpful medical assistant. Provide accurate, clear medical "
    "information. Always recommend consulting a healthcare professional for "
    "serious concerns."
)


def format_prompt(question, answer=None):
    """Format a single example into the chat template."""
    prompt = (
        f"<|system|>\n{SYSTEM_MESSAGE}</s>\n"
        f"<|user|>\n{question}</s>\n"
        f"<|assistant|>\n"
    )
    if answer:
        prompt += f"{answer}</s>"
    return prompt
