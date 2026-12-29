# Basic Transformer Implementation

A small GPT-style transformer written from scratch in PyTorch, to learn how each part works.

- `Tokenizer.py`: byte-pair style tokenizer, trained on your own text
- `Attention.py`: self-attention, masked multi-head attention, sinusoidal positions and RoPE
- `Transformer.py`: encoder, encoder-decoder and GPT-style decoder layers
- `Model.py`: the full language model and its training loop
- `GPT2_Tokenizer/`: the same model with a Hugging Face tokenizer, plus `Infer.py` to generate text

## Train

```bash
python Tokenizer.py
python Model.py --project_name my_run --optimizer adamw --learning_rate 3e-4 --epochs 50
```

Both ask for the folder with your `.txt` files. Training needs a GPU and a Weights & Biases login.

## Fixes, December 2026

- Every layer now has its own weights. Before, `[layer] * num_layers` reused a single layer.
- RoPE is applied to the queries and keys instead of the embeddings.
- The encoder-decoder layer runs, and uses cross-attention.

Models trained before these fixes should be trained again.
