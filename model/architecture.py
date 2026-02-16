"""
GPT-style Transformer Architecture

This is where you learn how LLMs ACTUALLY work.
Every component is explained in detail.

ARCHITECTURE OVERVIEW:
  Text → Embeddings → Transformer Blocks → Language Model Head → Predictions

  Each Transformer Block contains:
    - Multi-Head Self-Attention (the "magic")
    - Feed-Forward Network (the "learning")
    - Layer Normalization (the "stability")
    - Residual Connections (the "gradient flow")

This is the SAME architecture as GPT-2, GPT-3, GPT-4 (with tweaks).
Understanding this means understanding modern LLMs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from .config import ModelConfig


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention: The core innovation of transformers.

    WHAT IT DOES:
    - Lets each position "attend to" (look at) other positions
    - Learns which parts of the input are relevant to each other
    - Does this in parallel with multiple "heads" (different attention patterns)

    WHY IT'S POWERFUL:
    - Captures long-range dependencies (unlike RNNs)
    - Parallelizable (fast training)
    - Learns complex relationships

    ANALOGY:
    Imagine reading a sentence. Your brain doesn't process each word in isolation.
    When you read "it", you look back to see what "it" refers to.
    That's attention!

    MATH (simplified):
    - Query (Q): What am I looking for?
    - Key (K): What do I contain?
    - Value (V): What do I output?
    - Attention = softmax(Q @ K^T / sqrt(d)) @ V

    The softmax creates a probability distribution over which positions to focus on.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # These projections create Q, K, V for ALL heads at once (efficient!)
        self.query = nn.Linear(config.d_model, config.d_model)
        self.key = nn.Linear(config.d_model, config.d_model)
        self.value = nn.Linear(config.d_model, config.d_model)

        # Output projection (combines all heads)
        self.proj = nn.Linear(config.d_model, config.d_model)

        # Dropout for regularization
        self.attn_dropout = nn.Dropout(config.dropout)
        self.proj_dropout = nn.Dropout(config.dropout)

        # Causal mask: prevents attending to future tokens (GPT is autoregressive)
        # This is CRITICAL - without it, the model could "cheat" by looking ahead
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )

    def forward(self, x):
        """
        Forward pass of multi-head attention.

        Args:
            x: Input tensor of shape (batch, seq_len, d_model)

        Returns:
            Output tensor of shape (batch, seq_len, d_model)
        """
        B, T, C = x.shape  # Batch, Time (sequence), Channels (d_model)

        # Calculate Q, K, V for all heads in batch
        q = self.query(x)  # (B, T, d_model)
        k = self.key(x)    # (B, T, d_model)
        v = self.value(x)  # (B, T, d_model)

        # Split into multiple heads
        # Shape: (B, T, d_model) → (B, T, n_heads, head_size) → (B, n_heads, T, head_size)
        q = q.view(B, T, self.config.n_heads, C // self.config.n_heads).transpose(1, 2)
        k = k.view(B, T, self.config.n_heads, C // self.config.n_heads).transpose(1, 2)
        v = v.view(B, T, self.config.n_heads, C // self.config.n_heads).transpose(1, 2)

        # Compute attention scores
        # (B, n_heads, T, head_size) @ (B, n_heads, head_size, T) → (B, n_heads, T, T)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))

        # Apply causal mask (can't attend to future)
        attn = attn.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))

        # Softmax to get attention weights (probabilities)
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_dropout(attn)

        # Apply attention to values
        # (B, n_heads, T, T) @ (B, n_heads, T, head_size) → (B, n_heads, T, head_size)
        out = attn @ v

        # Concatenate all heads
        # (B, n_heads, T, head_size) → (B, T, d_model)
        out = out.transpose(1, 2).contiguous().view(B, T, C)

        # Final projection
        out = self.proj(out)
        out = self.proj_dropout(out)

        return out


class FeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network.

    WHAT IT DOES:
    - Applies same transformation to each position independently
    - Expands to 4x size, then contracts back (creates representational capacity)

    WHY IT MATTERS:
    - This is where the model actually "learns" patterns
    - Attention finds relationships, FFN processes them
    - The expand-contract creates a bottleneck (good for learning)

    ARCHITECTURE:
    - Linear: d_model → 4*d_model
    - GELU activation (smooth version of ReLU)
    - Linear: 4*d_model → d_model

    FUN FACT:
    - The "4x" is a magic number from "Attention is All You Need" paper
    - Larger = more capacity but slower
    - GPT-3 uses 4x, some models experiment with different ratios
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, 4 * config.d_model),
            nn.GELU(),  # GELU is smoother than ReLU, works better for LLMs
            nn.Linear(4 * config.d_model, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """
    A single Transformer block.

    STRUCTURE:
      x → LayerNorm → Attention → Add(x) → LayerNorm → FFN → Add(x) → output
          ↑                        ↓        ↑                  ↓
          └────────────────────────┘        └──────────────────┘
               Residual Connection              Residual Connection

    KEY COMPONENTS:
    1. **Layer Normalization**: Stabilizes training (normalize across features)
    2. **Attention**: Finds relationships between positions
    3. **Feed-Forward**: Processes information
    4. **Residual Connections**: Allows gradients to flow (enables deep networks)

    WHY THIS STRUCTURE:
    - LayerNorm before (Pre-LN) is more stable than after (Post-LN)
    - Residual connections prevent vanishing gradients
    - The order matters! This is from years of research.

    DEEP DIVE: Residual Connections
    Without: output = FFN(Attention(x))
    With: output = x + FFN(x + Attention(x))

    The "+" is crucial! It lets gradients flow straight through during backprop.
    This is why we can train 96-layer GPT-3 instead of ~6 layer networks.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x):
        # Attention block with residual
        x = x + self.attn(self.ln1(x))

        # Feed-forward block with residual
        x = x + self.ffn(self.ln2(x))

        return x


class BabyGPT(nn.Module):
    """
    The complete GPT-style language model.

    ARCHITECTURE:
      Input IDs
         ↓
      Token Embeddings + Positional Embeddings
         ↓
      Transformer Block 1
         ↓
      Transformer Block 2
         ↓
      ...
         ↓
      Transformer Block N
         ↓
      Layer Norm
         ↓
      Language Model Head (linear projection to vocab)
         ↓
      Logits (unnormalized probabilities for each token)

    This is EXACTLY how GPT-2/3/4 work (with some optimizations).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # === Embeddings ===
        # Token embeddings: convert token IDs to vectors
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # Positional embeddings: encode position information
        # Why? Attention has no inherent notion of order!
        # These learned embeddings tell the model "this is position 5"
        self.position_embedding = nn.Embedding(config.block_size, config.d_model)

        # === Transformer Blocks ===
        self.blocks = nn.ModuleList([
            TransformerBlock(config) for _ in range(config.n_layers)
        ])

        # === Output ===
        self.ln_f = nn.LayerNorm(config.d_model)  # Final layer norm
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embeddings with output projection
        # Why? Reduces parameters and improves training
        # The same representation works for input and output!
        self.token_embedding.weight = self.lm_head.weight

        # Initialize weights properly (critical for training!)
        self.apply(self._init_weights)

        print(f"🧠 Model initialized:")
        print(f"   Parameters: {self.count_parameters():,}")
        print(f"   Layers: {config.n_layers}")
        print(f"   Attention heads: {config.n_heads}")
        print(f"   Model dimension: {config.d_model}")

    def _init_weights(self, module):
        """
        Initialize weights properly.

        This is subtle but CRITICAL for training!
        Bad initialization = model won't learn.

        Following GPT-2 initialization scheme.
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """
        Forward pass.

        Args:
            idx: Input token IDs, shape (batch, seq_len)
            targets: Target token IDs for training, shape (batch, seq_len)

        Returns:
            If targets provided: (logits, loss)
            If targets None: (logits, None)
        """
        B, T = idx.shape

        # Get embeddings
        tok_emb = self.token_embedding(idx)  # (B, T, d_model)
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)
        pos_emb = self.position_embedding(pos)  # (T, d_model)

        # Combine token and position embeddings
        x = tok_emb + pos_emb  # (B, T, d_model)

        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)

        # Final layer norm
        x = self.ln_f(x)

        # Project to vocabulary
        logits = self.lm_head(x)  # (B, T, vocab_size)

        # Calculate loss if targets provided
        loss = None
        if targets is not None:
            # Cross-entropy loss (standard for language modeling)
            # We're predicting the next token at each position
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        Generate new tokens autoregressively.

        This is how you actually USE the model!

        Args:
            idx: Starting context, shape (B, T)
            max_new_tokens: How many tokens to generate
            temperature: Randomness (1.0 = default, <1 = focused, >1 = random)
            top_k: Only sample from top k tokens (None = all vocab)

        Returns:
            Generated sequence, shape (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]

            # Get predictions
            logits, _ = self(idx_cond)

            # Focus on last position (we're predicting next token)
            logits = logits[:, -1, :] / temperature

            # Optionally apply top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')

            # Convert to probabilities
            probs = F.softmax(logits, dim=-1)

            # Sample from distribution
            idx_next = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)

        return idx

    def count_parameters(self):
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# === Key Takeaways ===
"""
IF YOU REMEMBER NOTHING ELSE, REMEMBER THIS:

1. **Attention is all you need**: Multi-head attention finds relationships
2. **Residuals enable depth**: Without them, gradients vanish
3. **Layer norm stabilizes**: Training deep networks is hard without it
4. **Position matters**: Embeddings encode order (attention doesn't!)
5. **Autoregressive = causal mask**: Can't look at future during training

This architecture is:
- Used by GPT-2, GPT-3, GPT-4
- Used by LLaMA, Mistral, Claude (with tweaks)
- The foundation of modern LLMs

The ONLY differences in larger models:
- More layers (96+ instead of 6)
- Bigger dimensions (12k+ instead of 384)
- Better training data
- More compute

The ARCHITECTURE is the same!
"""
