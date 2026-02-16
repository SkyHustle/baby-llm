"""
Pre-training script: Teaching the model language from scratch.

This is where the magic happens! You'll see:
- Loss going down (model learning!)
- Generated text improving
- How training actually works

PRE-TRAINING vs FINE-TUNING:
- Pre-training: Learn general language (this script)
- Fine-tuning: Adapt to specific task (next script)

This is the expensive part for real LLMs (GPT-3: $4.6M in compute!)
Our version: ~10 minutes on CPU 😊
"""

import torch
import torch.nn as nn
from pathlib import Path
import time
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from model.architecture import BabyGPT
from model.config import ModelConfig, SMALL_CONFIG
from model.tokenizer import CharTokenizer


class DataLoader:
    """
    Simple data loader for training.

    WHAT IT DOES:
    - Reads text corpus
    - Creates random batches of sequences
    - Each batch has input (X) and target (Y)
    - Y is just X shifted by 1 (predict next token!)

    EXAMPLE:
      Text: "Hello world"
      X: "Hello worl"
      Y: "ello world"

    The model learns to predict Y given X.
    """

    def __init__(self, text: str, tokenizer: CharTokenizer, config: ModelConfig):
        self.tokenizer = tokenizer
        self.config = config

        # Encode entire corpus
        self.data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
        print(f"📊 Dataset: {len(self.data):,} tokens")

        # Split into train/val
        n = int(0.9 * len(self.data))
        self.train_data = self.data[:n]
        self.val_data = self.data[n:]

    def get_batch(self, split='train'):
        """
        Get a random batch of data.

        Returns:
            x: Input sequences, shape (batch_size, block_size)
            y: Target sequences, shape (batch_size, block_size)
        """
        data = self.train_data if split == 'train' else self.val_data

        # Random starting positions
        ix = torch.randint(len(data) - self.config.block_size, (self.config.batch_size,))

        # Create input and target sequences
        x = torch.stack([data[i:i+self.config.block_size] for i in ix])
        y = torch.stack([data[i+1:i+self.config.block_size+1] for i in ix])

        return x.to(self.config.device), y.to(self.config.device)


@torch.no_grad()
def estimate_loss(model, data_loader, config):
    """
    Estimate loss on train and val sets.

    We do this periodically to monitor training progress.
    Validation loss tells us if we're overfitting.

    OVERFITTING:
    - Train loss ↓, val loss ↑ = model memorizing, not learning
    - Train loss ↓, val loss ↓ = good! Model generalizing
    """
    model.eval()
    out = {}

    for split in ['train', 'val']:
        losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            X, Y = data_loader.get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()

    model.train()
    return out


def train(config: ModelConfig = None, data_path: str = None):
    """
    Main training loop.

    THE TRAINING PROCESS:
    1. Load data
    2. Initialize model
    3. Loop:
       - Get batch
       - Forward pass (compute loss)
       - Backward pass (compute gradients)
       - Update weights
       - Repeat!

    This is the same process for ALL neural networks.
    """
    # === Setup ===
    if config is None:
        config = SMALL_CONFIG

    # Use GPU if available (10-100x faster!)
    config.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️  Using device: {config.device}")

    # Load data
    if data_path is None:
        data_path = Path(__file__).parent.parent / "data" / "hackernews.txt"

    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"📚 Loaded {len(text):,} characters")

    # Create tokenizer
    tokenizer = CharTokenizer.from_text(text)
    config.vocab_size = tokenizer.vocab_size

    # Save tokenizer
    tokenizer_path = Path(__file__).parent.parent / "model" / "tokenizer.json"
    tokenizer.save(tokenizer_path)
    print(f"💾 Tokenizer saved to {tokenizer_path}")

    # Create data loader
    data_loader = DataLoader(text, tokenizer, config)

    # === Initialize Model ===
    model = BabyGPT(config).to(config.device)
    print(config)

    # Optimizer (Adam is standard for transformers)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay
    )

    # === Training Loop ===
    print("\n🚀 Starting training...\n")
    start_time = time.time()

    for iter in range(config.max_iters):

        # Evaluate periodically
        if iter % config.eval_interval == 0 or iter == config.max_iters - 1:
            losses = estimate_loss(model, data_loader, config)
            elapsed = time.time() - start_time
            print(f"Step {iter:5d} | Train loss: {losses['train']:.4f} | Val loss: {losses['val']:.4f} | Time: {elapsed:.1f}s")

            # Generate sample text
            if iter % (config.eval_interval * 2) == 0:
                print("\n📝 Sample generation:")
                context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
                generated = model.generate(context, max_new_tokens=200, temperature=0.8, top_k=40)
                sample = tokenizer.decode(generated[0].tolist())
                print(f"{sample}\n")

        # Get batch
        xb, yb = data_loader.get_batch('train')

        # Forward pass
        logits, loss = model(xb, yb)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Clip gradients (prevents exploding gradients)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)

        # Update weights
        optimizer.step()

    # === Save Model ===
    model_path = Path(__file__).parent.parent / "model" / "pretrained.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'iter': iter,
        'val_loss': losses['val'],
    }, model_path)

    print(f"\n✅ Training complete!")
    print(f"💾 Model saved to {model_path}")
    print(f"⏱️  Total time: {time.time() - start_time:.1f}s")

    return model, tokenizer


if __name__ == "__main__":
    # Run training
    train()


# === Understanding the Training Process ===
"""
WHAT JUST HAPPENED?

1. **Forward Pass**:
   - Input tokens → Model → Predictions
   - Compare predictions to actual next tokens
   - Calculate "loss" (how wrong we are)

2. **Backward Pass**:
   - Calculate gradients (how to change each weight to reduce loss)
   - This is automatic in PyTorch! (autograd magic)

3. **Weight Update**:
   - Adjust weights slightly in direction that reduces loss
   - Learning rate controls step size

4. **Repeat**:
   - Do this thousands of times
   - Loss goes down, model gets better!

KEY METRICS:

- **Training Loss**: How well model fits training data
  - Goes down = learning!
  - Too low = might be overfitting

- **Validation Loss**: How well model generalizes
  - Goes down = good generalization
  - Goes up while train loss goes down = overfitting!

- **Time per iteration**:
  - GPU: ~10-50ms per iteration
  - CPU: ~100-500ms per iteration

WHAT'S HAPPENING INSIDE:

The model is learning:
- Which characters follow which
- Common word patterns
- Sentence structure
- (Eventually) semantic relationships

At first: Random noise
After 100 steps: Character patterns
After 1000 steps: Words forming
After 5000 steps: Coherent sentences!

This is the SAME process for GPT-4, just:
- Bigger model (175B vs 10M parameters)
- More data (trillion tokens vs thousand)
- More compute (thousands of GPUs for months)

The ALGORITHM is identical!
"""
