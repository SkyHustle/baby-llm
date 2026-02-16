"""
Model configuration.

This defines the hyperparameters for our transformer model.
Understanding these is key to understanding how LLMs work.
"""

from dataclasses import dataclass

@dataclass
class ModelConfig:
    """
    Configuration for our baby GPT model.

    These are the "knobs" you can tune when building an LLM.
    Each one has tradeoffs between model quality, speed, and memory.
    """

    # === Vocabulary ===
    vocab_size: int = 256  # Character-level: all ASCII chars
    # Why: Simpler than word/subword tokenization for learning
    # Real LLMs: GPT-3 uses ~50k tokens (BPE), Claude uses ~100k

    # === Architecture Size ===
    n_layers: int = 6  # Number of transformer blocks
    # Why: More layers = more "thinking" but slower & more memory
    # Real LLMs: GPT-3 has 96 layers, small models have 12-24

    n_heads: int = 6  # Number of attention heads per layer
    # Why: Multi-head lets model attend to different aspects simultaneously
    # Real LLMs: Usually 12-16 heads per layer

    d_model: int = 384  # Model dimension (embedding size)
    # Why: Bigger = more capacity to learn, but more compute
    # Real LLMs: GPT-3 uses 12,288, BERT-base uses 768

    # === Context Window ===
    block_size: int = 256  # Max sequence length (context window)
    # Why: This is how much text the model can "remember"
    # Real LLMs: GPT-4 has 128k, Claude has 200k tokens

    # === Training ===
    batch_size: int = 64  # How many sequences to train on at once
    # Why: Bigger batch = more stable gradients but more memory
    # Real LLMs: Often 1000s via gradient accumulation

    learning_rate: float = 3e-4  # How fast the model learns
    # Why: Too high = unstable, too low = slow learning
    # Standard: Adam with 3e-4 is a good default (from "Attention is All You Need")

    max_iters: int = 5000  # Training iterations
    # Why: More = better learning (until overfitting)
    # Real LLMs: Train for weeks/months on thousands of GPUs

    dropout: float = 0.2  # Regularization (randomly drop connections)
    # Why: Prevents overfitting by forcing redundancy
    # Real LLMs: Usually 0.1-0.2

    # === Optimization ===
    weight_decay: float = 0.1  # L2 regularization
    # Why: Prevents weights from getting too large
    # Real LLMs: Standard practice, usually 0.1

    grad_clip: float = 1.0  # Gradient clipping threshold
    # Why: Prevents exploding gradients during training
    # Real LLMs: Critical for training stability

    # === Evaluation ===
    eval_interval: int = 500  # How often to check validation loss
    eval_iters: int = 200  # How many batches to use for eval
    # Why: More frequent = more overhead but better monitoring

    # === Device ===
    device: str = 'cpu'  # Will be set to 'cuda' if GPU available
    # Why: GPUs are 10-100x faster for training neural nets

    def __post_init__(self):
        """Validate configuration."""
        # d_model must be divisible by n_heads (for multi-head attention)
        assert self.d_model % self.n_heads == 0, \
            f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"

    @property
    def head_size(self) -> int:
        """Size of each attention head."""
        return self.d_model // self.n_heads

    def total_parameters(self) -> int:
        """
        Estimate total model parameters.

        Understanding parameter count helps you understand model size.
        GPT-3: 175B params, our model: ~10M params
        """
        # Embeddings
        token_embed = self.vocab_size * self.d_model
        pos_embed = self.block_size * self.d_model

        # Each transformer block has:
        # - Multi-head attention: 4 linear layers (Q,K,V,proj)
        # - Feed-forward: 2 linear layers
        # - Layer norms: 2
        per_block = (
            # Attention
            4 * (self.d_model * self.d_model) +  # Q,K,V,proj
            # FFN (expand to 4x then back)
            (self.d_model * 4 * self.d_model) +  # expand
            (4 * self.d_model * self.d_model) +  # contract
            # Layer norms (negligible but included)
            2 * self.d_model
        )

        total = token_embed + pos_embed + (per_block * self.n_layers)
        return total

    def __str__(self) -> str:
        """Pretty print configuration."""
        params = self.total_parameters()
        return f"""
ModelConfig:
  Vocab: {self.vocab_size:,} tokens
  Architecture: {self.n_layers} layers × {self.n_heads} heads × {self.d_model}d
  Context: {self.block_size} tokens
  Parameters: ~{params/1e6:.1f}M
  Batch size: {self.batch_size}
  Learning rate: {self.learning_rate}
"""


# Predefined configurations
TINY_CONFIG = ModelConfig(
    n_layers=4,
    n_heads=4,
    d_model=128,
    block_size=128,
    batch_size=32,
    max_iters=2000,
)

SMALL_CONFIG = ModelConfig(
    n_layers=6,
    n_heads=6,
    d_model=384,
    block_size=256,
    batch_size=64,
    max_iters=5000,
)

MEDIUM_CONFIG = ModelConfig(
    n_layers=12,
    n_heads=12,
    d_model=768,
    block_size=512,
    batch_size=32,
    max_iters=10000,
)
