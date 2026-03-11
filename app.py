"""
Gradio web interface for the fine-tuned medical Q&A model.
Run this and open the URL in your browser to chat with your model.

Usage:
    python app.py
    Then open http://localhost:7860 in your browser.
"""

import gradio as gr
import torch
from inference import load_finetuned_model, generate_response

# Load model once at startup
print("Loading model for Gradio app...")
model, tokenizer = load_finetuned_model()
print("Ready!\n")


def chat(message, history):
    """Handle a chat message and return the response."""
    print(f"[QUERY] {message}")
    response = generate_response(model, tokenizer, message, max_new_tokens=300)
    print(f"[RESPONSE] {response}\n")
    return response


# Build the Gradio interface
demo = gr.ChatInterface(
    fn=chat,
    title="🏥 Medical Q&A Assistant (LoRA Fine-tuned)",
    description=(
        "This is a TinyLlama model fine-tuned with LoRA on medical Q&A data. "
        "Ask any medical question! **Note:** This is a demo — always consult "
        "a real healthcare professional for medical advice."
    ),
    examples=[
        "What are the symptoms of pneumonia?",
        "How does insulin regulate blood sugar?",
        "What is the difference between an X-ray and a CT scan?",
        "What causes high blood pressure?",
        "Explain how vaccines work.",
    ],
)

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",  # Accessible on local network
        server_port=7860,
        share=True,              # Public URL (valid for 72 hours)
    )
