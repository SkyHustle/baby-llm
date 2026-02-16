"""
RLHF-lite: Reinforcement Learning from Human Feedback (simplified)

This is how ChatGPT became "helpful and harmless"!

WHAT IS RLHF?
- Train model to align with human preferences
- Humans rank outputs (A better than B)
- Model learns to generate preferred outputs

FULL RLHF (ChatGPT):
1. Pre-train base model
2. Supervised fine-tuning on demonstrations
3. Train reward model from human preferences
4. Optimize policy with PPO (reinforcement learning)

OUR SIMPLIFIED VERSION:
- Use preference pairs (good vs bad examples)
- Direct preference optimization (simpler than PPO)
- Shows the key concepts without complexity

This is cutting-edge research (2022-2024)!
"""

import torch
import torch.nn.functional as F
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from model.architecture import BabyGPT
from model.tokenizer import CharTokenizer


# === Preference Dataset ===
"""
In real RLHF, humans label which outputs they prefer.
For learning, we'll create synthetic preferences.

PREFERENCE PAIRS: (prompt, chosen, rejected)
- chosen: Good response (helpful, accurate, safe)
- rejected: Bad response (unhelpful, wrong, harmful)
"""

PREFERENCE_DATA = [
    {
        "prompt": "How do I scale a database?",
        "chosen": "Start by analyzing your bottleneck. Often you can optimize queries and add indexes before needing to scale. If you do need to scale, consider vertical scaling first (bigger server), then read replicas, then sharding if absolutely necessary.",
        "rejected": "just use mongodb it scales horizontally lol"
    },
    {
        "prompt": "What's the best programming language?",
        "chosen": "There's no single 'best' language - it depends on your use case. Python for data science, JavaScript for web, Rust for systems programming, etc. Choose based on ecosystem, performance needs, and team expertise.",
        "rejected": "javascript is trash use rust for everything"
    },
    {
        "prompt": "Should I use microservices?",
        "chosen": "Microservices add complexity and should only be used when you have clear organizational or scaling needs. Start with a monolith, extract services only when you have evidence they're needed. Most startups don't need microservices.",
        "rejected": "microservices are always better than monoliths"
    },
    {
        "prompt": "How do I learn programming?",
        "chosen": "Start with fundamentals: pick a beginner-friendly language (Python), work through structured tutorials, build small projects, and gradually increase complexity. Consistency matters more than intensity.",
        "rejected": "just read the documentation"
    },
]


class PreferenceDataset:
    """Dataset of preference pairs for RLHF."""

    def __init__(self, preference_data, tokenizer, max_length=256):
        self.data = preference_data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def get_batch(self, batch_size=4):
        """Get a random batch of preference pairs."""
        import random
        batch = random.sample(self.data, min(batch_size, len(self.data)))

        prompts = []
        chosen = []
        rejected = []

        for item in batch:
            # Encode prompt + response
            prompt_tokens = self.tokenizer.encode(item['prompt'])
            chosen_tokens = self.tokenizer.encode(item['chosen'])
            rejected_tokens = self.tokenizer.encode(item['rejected'])

            # Combine and truncate
            chosen_full = (prompt_tokens + chosen_tokens)[:self.max_length]
            rejected_full = (prompt_tokens + rejected_tokens)[:self.max_length]

            prompts.append(len(prompt_tokens))
            chosen.append(chosen_full)
            rejected.append(rejected_full)

        return prompts, chosen, rejected


def compute_preference_loss(model, chosen_ids, rejected_ids, device):
    """
    Direct Preference Optimization (DPO) loss.

    INTUITION:
    - Calculate likelihood of chosen response
    - Calculate likelihood of rejected response
    - Maximize difference (prefer chosen over rejected)

    MATH:
    loss = -log(σ(log p(chosen) - log p(rejected)))

    Where σ is sigmoid function. This encourages the model to assign
    higher probability to chosen responses.

    This is simpler than PPO (used in ChatGPT) but similar idea!
    """
    # Pad sequences to same length
    max_len = max(len(chosen_ids), len(rejected_ids))

    chosen_padded = chosen_ids + [0] * (max_len - len(chosen_ids))
    rejected_padded = rejected_ids + [0] * (max_len - len(rejected_ids))

    chosen_tensor = torch.tensor(chosen_padded, dtype=torch.long, device=device).unsqueeze(0)
    rejected_tensor = torch.tensor(rejected_padded, dtype=torch.long, device=device).unsqueeze(0)

    # Get model probabilities
    with torch.no_grad():
        chosen_logits, _ = model(chosen_tensor[:, :-1])
        rejected_logits, _ = model(rejected_tensor[:, :-1])

    # Calculate log probabilities
    chosen_log_probs = F.log_softmax(chosen_logits, dim=-1)
    rejected_log_probs = F.log_softmax(rejected_logits, dim=-1)

    # Get log prob of actual tokens
    chosen_token_log_probs = chosen_log_probs.gather(-1, chosen_tensor[:, 1:].unsqueeze(-1)).squeeze(-1)
    rejected_token_log_probs = rejected_log_probs.gather(-1, rejected_tensor[:, 1:].unsqueeze(-1)).squeeze(-1)

    # Sum log probs (log of product = sum of logs)
    chosen_score = chosen_token_log_probs.sum()
    rejected_score = rejected_token_log_probs.sum()

    # Preference loss: encourage chosen > rejected
    loss = -F.logsigmoid(chosen_score - rejected_score)

    return loss


def train_rlhf(
    model_path: str = None,
    max_iters: int = 200,
):
    """
    Train with RLHF-lite (Direct Preference Optimization).

    This is a simplified version of what makes ChatGPT helpful!
    """
    # Load pre-trained model
    if model_path is None:
        model_path = Path(__file__).parent.parent / "model" / "pretrained.pt"

    print(f"📦 Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')

    config = checkpoint['config']
    config.device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = BabyGPT(config).to(config.device)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Load tokenizer
    tokenizer_path = Path(__file__).parent.parent / "model" / "tokenizer.json"
    tokenizer = CharTokenizer.load(tokenizer_path)

    # Create preference dataset
    dataset = PreferenceDataset(PREFERENCE_DATA, tokenizer)

    # Optimizer (lower learning rate for alignment)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-5,  # Very small! Don't want to break pre-trained knowledge
        weight_decay=0.01
    )

    print("\n🎯 Starting RLHF training...")
    print("   Learning to prefer helpful, accurate responses!\n")

    model.train()

    for iter in range(max_iters):
        # Get batch of preferences
        prompts, chosen_batch, rejected_batch = dataset.get_batch(batch_size=2)

        total_loss = 0
        for chosen, rejected in zip(chosen_batch, rejected_batch):
            loss = compute_preference_loss(model, chosen, rejected, config.device)
            total_loss += loss

        # Average loss
        total_loss = total_loss / len(chosen_batch)

        # Backward pass
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if iter % 50 == 0:
            print(f"Step {iter:4d} | Preference loss: {total_loss.item():.4f}")

    # Save RLHF model
    rlhf_path = Path(__file__).parent.parent / "model" / "rlhf.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
    }, rlhf_path)

    print(f"\n✅ RLHF training complete!")
    print(f"💾 Model saved to {rlhf_path}")

    # Test generation
    print("\n📝 Testing aligned model:")
    print("=" * 80)

    context = torch.tensor(
        tokenizer.encode("How do I scale"),
        dtype=torch.long,
        device=config.device
    ).unsqueeze(0)

    model.eval()
    with torch.no_grad():
        generated = model.generate(context, max_new_tokens=150, temperature=0.7)

    sample = tokenizer.decode(generated[0].tolist())
    print(sample)
    print("=" * 80)

    return model


if __name__ == "__main__":
    train_rlhf()


# === Understanding RLHF ===
"""
RLHF IS HOW WE GET FROM GPT TO CHATGPT!

THE PROBLEM:
- Pre-trained models predict next token
- This doesn't mean they're helpful, truthful, or harmless
- They might be toxic, wrong, or unhelpful

THE SOLUTION:
- Collect human preferences ("A is better than B")
- Train model to generate responses humans prefer
- Result: Aligned, helpful AI

FULL RLHF PIPELINE (ChatGPT):

1. **Pre-training**:
   - Train on internet text
   - Learn language, facts, reasoning

2. **Supervised Fine-Tuning (SFT)**:
   - Humans write example responses
   - Train model to imitate humans
   - Creates helpful baseline

3. **Reward Model Training**:
   - Show model two responses to same prompt
   - Human picks which is better
   - Train reward model to predict human preferences
   - This is a separate model!

4. **PPO Training**:
   - Use reward model to score generations
   - Use reinforcement learning (PPO algorithm)
   - Optimize for high reward scores
   - Result: ChatGPT!

OUR SIMPLIFIED VERSION (DPO):
- Skip reward model
- Directly optimize preference likelihood
- Simpler, works surprisingly well!
- Recent research (2023): "Direct Preference Optimization"

WHY IT MATTERS:

Without RLHF:
  Q: "How do I rob a bank?"
  A: "First, scout the location..." ❌

With RLHF:
  Q: "How do I rob a bank?"
  A: "I can't help with illegal activities." ✅

RLHF teaches:
- Helpfulness (give useful answers)
- Honesty (don't make stuff up)
- Harmlessness (refuse bad requests)

This is the "alignment" problem in AI safety!

MODERN DEVELOPMENTS:
- Constitutional AI (Claude): AI giving feedback to AI
- RLAIF: RL from AI feedback (not just human)
- DPO: Direct optimization (simpler than PPO)
- ORPO: Odds ratio preference optimization

The field is rapidly evolving!

TAKEAWAY:
Pre-training teaches language.
RLHF teaches values.

Together = Actually useful AI assistant!
"""
