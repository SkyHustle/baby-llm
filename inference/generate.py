"""
Text Generation: Using your trained model!

This is the fun part - seeing what your model can do.
We'll explore different sampling strategies and their effects.

SAMPLING STRATEGIES:
1. Greedy: Always pick most likely token (boring, repetitive)
2. Temperature: Control randomness (lower = focused, higher = creative)
3. Top-k: Only sample from k most likely tokens
4. Top-p (nucleus): Sample from smallest set with cumulative prob p

Understanding these is key to using LLMs effectively!
"""

import torch
import torch.nn.functional as F
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from model.architecture import BabyGPT
from model.tokenizer import CharTokenizer


def generate_text(
    prompt: str = "",
    model_path: str = None,
    max_length: int = 500,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    sampling_strategy: str = "top_k"
):
    """
    Generate text from a prompt.

    Args:
        prompt: Starting text (can be empty)
        model_path: Path to model checkpoint
        max_length: Number of tokens to generate
        temperature: Sampling temperature (0.1 = focused, 2.0 = creative)
        top_k: Top-k sampling parameter
        top_p: Top-p (nucleus) sampling parameter
        sampling_strategy: One of ['greedy', 'temperature', 'top_k', 'top_p']
    """
    # Load model
    if model_path is None:
        model_path = Path(__file__).parent.parent / "model" / "pretrained.pt"

    print(f"📦 Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')

    config = checkpoint['config']
    config.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = BabyGPT(config).to(config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load tokenizer
    tokenizer_path = Path(__file__).parent.parent / "model" / "tokenizer.json"
    tokenizer = CharTokenizer.load(tokenizer_path)

    print(f"✅ Model loaded")
    print(f"🎯 Strategy: {sampling_strategy}")
    print(f"🌡️  Temperature: {temperature}")

    # Encode prompt
    if prompt:
        context = torch.tensor(
            tokenizer.encode(prompt),
            dtype=torch.long,
            device=config.device
        ).unsqueeze(0)
    else:
        context = torch.zeros((1, 1), dtype=torch.long, device=config.device)

    print(f"\n📝 Prompt: '{prompt}'\n")
    print("=" * 80)

    # Generate!
    with torch.no_grad():
        generated = generate_with_strategy(
            model,
            context,
            max_length,
            temperature,
            top_k,
            top_p,
            sampling_strategy
        )

    # Decode
    text = tokenizer.decode(generated[0].tolist())
    print(text)
    print("=" * 80)

    return text


def generate_with_strategy(
    model,
    idx,
    max_new_tokens,
    temperature,
    top_k,
    top_p,
    strategy
):
    """
    Generate tokens using specified sampling strategy.

    This is where you learn how different strategies affect output!
    """
    for _ in range(max_new_tokens):
        # Crop context if needed
        idx_cond = idx if idx.size(1) <= model.config.block_size else idx[:, -model.config.block_size:]

        # Get predictions
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # Focus on last position

        if strategy == "greedy":
            # Always pick most likely token
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        elif strategy == "temperature":
            # Apply temperature scaling
            logits = logits / temperature
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

        elif strategy == "top_k":
            # Only consider top k tokens
            logits = logits / temperature
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('Inf')
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

        elif strategy == "top_p":
            # Nucleus sampling
            logits = logits / temperature
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0

            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            logits[indices_to_remove] = -float('Inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)

        # Append to sequence
        idx = torch.cat((idx, idx_next), dim=1)

    return idx


def compare_strategies(prompt: str = "The problem with"):
    """
    Compare different sampling strategies on the same prompt.

    This is educational - you'll see how strategy affects output!
    """
    strategies = [
        ("greedy", {}),
        ("temperature", {"temperature": 0.5}),
        ("temperature", {"temperature": 1.0}),
        ("temperature", {"temperature": 1.5}),
        ("top_k", {"temperature": 0.8, "top_k": 10}),
        ("top_k", {"temperature": 0.8, "top_k": 40}),
        ("top_p", {"temperature": 0.8, "top_p": 0.9}),
    ]

    print("\n🔬 COMPARING SAMPLING STRATEGIES\n")
    print("Same prompt, different strategies. Watch how output changes!\n")

    for strategy, kwargs in strategies:
        print(f"\n{'='*80}")
        print(f"Strategy: {strategy} | Params: {kwargs}")
        print('='*80)

        generate_text(
            prompt=prompt,
            max_length=200,
            sampling_strategy=strategy,
            **kwargs
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Generate text with trained model')
    parser.add_argument('--prompt', type=str, default="",
                       help='Starting text for generation')
    parser.add_argument('--length', type=int, default=500,
                       help='Number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.8,
                       help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=40,
                       help='Top-k sampling parameter')
    parser.add_argument('--top-p', type=float, default=0.9,
                       help='Top-p (nucleus) sampling parameter')
    parser.add_argument('--strategy', type=str, default='top_k',
                       choices=['greedy', 'temperature', 'top_k', 'top_p'],
                       help='Sampling strategy')
    parser.add_argument('--compare', action='store_true',
                       help='Compare all sampling strategies')
    parser.add_argument('--model', type=str, default=None,
                       help='Path to model checkpoint')

    args = parser.parse_args()

    if args.compare:
        compare_strategies(args.prompt)
    else:
        generate_text(
            prompt=args.prompt,
            model_path=args.model,
            max_length=args.length,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            sampling_strategy=args.strategy
        )


# === Understanding Sampling ===
"""
WHY SAMPLING MATTERS:

Language models output PROBABILITIES for each token.
We need to choose which token to actually generate.

STRATEGIES EXPLAINED:

1. **GREEDY** (argmax):
   - Always pick highest probability token
   - Pros: Deterministic, safe
   - Cons: Boring, repetitive, gets stuck in loops
   - Example: "the the the the the"

2. **TEMPERATURE**:
   - Divide logits by temperature before softmax
   - T < 1: More focused (higher prob tokens favored)
   - T = 1: No change (default probabilities)
   - T > 1: More random (flatten distribution)
   - Pros: Simple, intuitive
   - Cons: All tokens still possible (even weird ones)

   Math: softmax(logits / T)
   - T→0: Approaches greedy
   - T→∞: Approaches uniform random

3. **TOP-K**:
   - Only consider k most likely tokens
   - Sample from those k with temperature
   - Pros: Prevents totally weird tokens
   - Cons: Fixed k might be wrong (sometimes 1 good option, sometimes many)

   Common values: k=40-50 (GPT-2 default)

4. **TOP-P** (Nucleus Sampling):
   - Sample from smallest set of tokens with cumulative prob ≥ p
   - Adaptive! Uses 1 token if one is very likely, many if uncertain
   - Pros: Adapts to model confidence
   - Cons: Slightly more complex

   Common values: p=0.9-0.95
   Used by GPT-3, ChatGPT!

PRACTICAL GUIDANCE:

- **Code generation**: Low temp (0.2-0.5) or top-k=10
- **Creative writing**: High temp (0.8-1.2) or top-p=0.9
- **Factual answers**: Greedy or temp=0.3
- **Brainstorming**: temp=1.5 or top-p=0.95

ChatGPT uses: top-p=1.0, temp=0.7 (approximately)

TRY IT:
  python inference/generate.py --compare

You'll see the same model produce very different outputs!
"""
