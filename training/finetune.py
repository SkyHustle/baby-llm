"""
Fine-tuning: Adapting a pre-trained model to specific tasks/styles.

WHAT IS FINE-TUNING?
- Start with pre-trained model (already knows language)
- Train on specific data (e.g., formal writing, code, specific domain)
- Much faster than training from scratch!

EXAMPLES:
- ChatGPT = GPT-3 + fine-tuning on conversations
- GitHub Copilot = GPT + fine-tuning on code
- Medical LLM = Base model + fine-tuning on medical texts

WHY IT WORKS:
- Pre-training learns general language
- Fine-tuning adapts to specific style/domain
- Transfer learning at its finest!

We'll fine-tune on different writing styles to see the difference.
"""

import torch
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from model.architecture import BabyGPT
from model.tokenizer import CharTokenizer
from training.pretrain import DataLoader, estimate_loss


def create_style_dataset(style: str = "formal") -> str:
    """
    Create a small dataset for fine-tuning on specific style.

    In production, you'd use real data. For learning, we'll create synthetic examples.
    """
    if style == "formal":
        return """
In the realm of distributed systems, the CAP theorem presents a fundamental constraint
on the design of highly available databases. One must necessarily choose between
consistency and availability in the presence of network partitions.

The architectural patterns employed in microservice design require careful consideration
of the tradeoffs between system complexity and operational flexibility. One observes
that the benefits of independent deployment often outweigh the costs of inter-service
communication overhead.

Regarding the implementation of authentication mechanisms, it is generally advisable
to employ established protocols such as OAuth 2.0 rather than developing bespoke
solutions. The security implications of improper implementation are substantial.
"""

    elif style == "casual":
        return """
lol microservices are just distributed monoliths with extra steps. change my mind.

everyone's obsessed with kubernetes but honestly docker-compose works fine for most stuff.
k8s is overkill unless you're actually google scale.

hot take: typescript is great but sometimes you just want to ship code without fighting
the compiler for 30 minutes. js gets a bad rap but it gets stuff done.

also can we talk about how every framework claims to be "blazingly fast"? like cool story
but show me the actual benchmarks not just marketing speak.
"""

    elif style == "tutorial":
        return """
Let's walk through how to build a REST API step by step.

First, we'll set up our project structure:
1. Create a new directory
2. Initialize npm with `npm init -y`
3. Install Express: `npm install express`

Now let's write our first endpoint:
```javascript
const express = require('express');
const app = express();

app.get('/api/hello', (req, res) => {
  res.json({ message: 'Hello World' });
});
```

Notice how we're using arrow functions here. This is important because...
"""

    return ""


def finetune(
    pretrained_path: str = None,
    style: str = "formal",
    max_iters: int = 500
):
    """
    Fine-tune a pre-trained model.

    Args:
        pretrained_path: Path to pre-trained model checkpoint
        style: Writing style to fine-tune on
        max_iters: Number of fine-tuning iterations (much less than pre-training!)
    """
    # Load pre-trained model
    if pretrained_path is None:
        pretrained_path = Path(__file__).parent.parent / "model" / "pretrained.pt"

    print(f"📦 Loading pre-trained model from {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location='cpu')

    config = checkpoint['config']
    config.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = BabyGPT(config).to(config.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    print(f"✅ Model loaded (pre-trained for {checkpoint['iter']} iterations)")

    # Load tokenizer
    tokenizer_path = Path(__file__).parent.parent / "model" / "tokenizer.json"
    tokenizer = CharTokenizer.load(tokenizer_path)

    # Create fine-tuning dataset
    print(f"\n🎨 Fine-tuning on '{style}' style...")
    ft_text = create_style_dataset(style)

    # Create data loader (smaller batch size for fine-tuning)
    config.batch_size = 16
    data_loader = DataLoader(ft_text, tokenizer, config)

    # Optimizer with lower learning rate (important!)
    # Fine-tuning uses lower LR to avoid forgetting pre-trained knowledge
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate * 0.1,  # 10x smaller!
        weight_decay=config.weight_decay
    )

    # Fine-tuning loop
    print("\n🚀 Fine-tuning...\n")
    model.train()

    for iter in range(max_iters):
        # Evaluate
        if iter % 100 == 0:
            losses = estimate_loss(model, data_loader, config)
            print(f"Step {iter:4d} | Train loss: {losses['train']:.4f} | Val loss: {losses['val']:.4f}")

        # Training step
        xb, yb = data_loader.get_batch('train')
        logits, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()

    # Save fine-tuned model
    ft_model_path = Path(__file__).parent.parent / "model" / f"finetuned_{style}.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'style': style,
    }, ft_model_path)

    print(f"\n✅ Fine-tuning complete!")
    print(f"💾 Model saved to {ft_model_path}")

    # Test generation
    print("\n📝 Sample generation:")
    context = torch.zeros((1, 1), dtype=torch.long, device=config.device)
    generated = model.generate(context, max_new_tokens=200, temperature=0.8)
    sample = tokenizer.decode(generated[0].tolist())
    print(f"{sample}\n")

    return model


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--style', type=str, default='formal',
                       choices=['formal', 'casual', 'tutorial'],
                       help='Writing style to fine-tune on')
    args = parser.parse_args()

    finetune(style=args.style)


# === Fine-Tuning Best Practices ===
"""
KEY INSIGHTS:

1. **Lower Learning Rate**:
   - Pre-training: 3e-4
   - Fine-tuning: 3e-5 (10x smaller)
   - Why? Avoid "catastrophic forgetting" of pre-trained knowledge

2. **Less Data Needed**:
   - Pre-training: Millions/billions of tokens
   - Fine-tuning: Thousands/millions of tokens
   - Why? Model already knows language, just adapting style

3. **Faster Training**:
   - Pre-training: Days/weeks
   - Fine-tuning: Minutes/hours
   - Why? Fewer iterations needed

4. **Quality Over Quantity**:
   - Fine-tuning data quality matters MORE than pre-training
   - Bad fine-tuning data = bad model behavior
   - ChatGPT's quality comes from carefully curated fine-tuning data

REAL-WORLD EXAMPLES:

- **ChatGPT**: GPT-3.5 + fine-tuning on human conversations + RLHF
- **Copilot**: GPT + fine-tuning on GitHub code
- **Med-PaLM**: PaLM + fine-tuning on medical data
- **LegalAI**: Base model + fine-tuning on legal documents

WHAT YOU CAN FINE-TUNE FOR:

- Specific domains (medical, legal, technical)
- Writing styles (formal, casual, academic)
- Tasks (summarization, Q&A, code generation)
- Languages (adapt English model to other languages)
- Safety (reduce harmful outputs)

The same model, infinite applications!
"""
