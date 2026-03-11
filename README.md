# 🏥 LoRA Medical Q&A — Fine-Tune TinyLlama

Fine-tune TinyLlama-1.1B with LoRA to build a medical Q&A assistant.
Runs on any GPU with 6GB+ VRAM.

## Quick Start (VS Code)

### 1. Open this folder in VS Code, then open a terminal (Ctrl+`)

### 2. Create virtual environment
```bash
python -m venv venv

# Windows:
venv\Scripts\activate

# Mac/Linux:
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> Windows `bitsandbytes` error? Run: `pip install bitsandbytes-windows`

### 4. Verify GPU
```bash
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
```
> Must show `CUDA: True`. If not: `pip install torch --index-url https://download.pytorch.org/whl/cu121`

### 5. Run in order
```bash
python prepare_data.py      # Test dataset loading (~1 min)
python train.py              # Train the model (~30 min - 2 hrs)
python inference.py          # Test from terminal
python app.py                # Launch web UI → http://localhost:7860
python evaluate.py           # Perplexity + base vs fine-tuned comparison
```

## What to Watch During Training

- **Loss** should drop from ~2.5 → ~1.0 over training
- **Val loss** should follow train loss (if it rises = overfitting)
- **Adapter size** after training: ~10 MB in `outputs/final_adapter/`

## Troubleshooting

| Problem | Fix |
|---------|-----|
| CUDA out of memory | Set `BATCH_SIZE = 2` in `config.py` |
| Loss doesn't decrease | Increase `LEARNING_RATE` to `5e-4` |
| Model outputs gibberish | Reduce `NUM_EPOCHS` to 1 |
| bitsandbytes error (Windows) | `pip install bitsandbytes-windows` |

## Files

| File | Purpose |
|------|---------|
| `config.py` | All settings (change these to experiment) |
| `prepare_data.py` | Downloads & formats the dataset |
| `train.py` | Main training script |
| `inference.py` | Test model from terminal |
| `app.py` | Gradio web chat UI |
| `evaluate.py` | Perplexity + model comparison |
