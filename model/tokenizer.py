"""
Character-level tokenizer.

This is the simplest form of tokenization - each character becomes a token.
Real LLMs use more sophisticated methods (BPE, WordPiece, SentencePiece).

WHY CHARACTER-LEVEL?
- Simple to understand
- No special tokenization algorithm needed
- Same principles as BPE/WordPiece, just simpler
- Great for learning!

WHAT REAL LLMS USE:
- GPT: BPE (Byte-Pair Encoding) - ~50k tokens
- BERT: WordPiece - ~30k tokens
- Claude/Llama: SentencePiece - ~100k tokens

The key insight: Text → Numbers → Model → Numbers → Text
"""

class CharTokenizer:
    """
    Character-level tokenizer.

    Converts text to integers and back. That's it!
    But this is the foundation of all LLM input/output.
    """

    def __init__(self, vocab: str = None):
        """
        Initialize tokenizer with vocabulary.

        Args:
            vocab: String containing all unique characters
                   If None, will be built from training data
        """
        self.vocab = vocab
        if vocab:
            self.char_to_idx = {ch: i for i, ch in enumerate(vocab)}
            self.idx_to_char = {i: ch for i, ch in enumerate(vocab)}

    @classmethod
    def from_text(cls, text: str) -> 'CharTokenizer':
        """
        Build tokenizer from text corpus.

        This extracts all unique characters and creates mappings.

        Args:
            text: Training corpus

        Returns:
            CharTokenizer instance
        """
        # Get all unique characters, sorted for consistency
        vocab = sorted(set(text))

        print(f"📚 Vocabulary built:")
        print(f"   - {len(vocab)} unique characters")
        print(f"   - Sample: {repr(''.join(vocab[:20]))}...")

        return cls(vocab=''.join(vocab))

    def encode(self, text: str) -> list[int]:
        """
        Convert text to list of integers.

        This is what the model actually sees!

        Example:
            "Hi" -> [72, 105]  (ASCII codes essentially)

        Args:
            text: Input string

        Returns:
            List of token IDs
        """
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]

    def decode(self, tokens: list[int]) -> str:
        """
        Convert list of integers back to text.

        This is how we get human-readable output from the model.

        Example:
            [72, 105] -> "Hi"

        Args:
            tokens: List of token IDs

        Returns:
            Decoded string
        """
        return ''.join([self.idx_to_char[idx] for idx in tokens])

    @property
    def vocab_size(self) -> int:
        """Size of vocabulary (number of unique tokens)."""
        return len(self.vocab) if self.vocab else 0

    def save(self, path: str):
        """Save tokenizer vocabulary to file."""
        with open(path, 'w', encoding='utf-8') as f:
            f.write(self.vocab)

    @classmethod
    def load(cls, path: str) -> 'CharTokenizer':
        """Load tokenizer from file."""
        with open(path, 'r', encoding='utf-8') as f:
            vocab = f.read()
        return cls(vocab=vocab)

    def __len__(self) -> int:
        return self.vocab_size

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"


# === Why tokenization matters ===
"""
TOKENIZATION IS CRITICAL because:

1. **Models work with numbers**: Neural nets can't process text directly
2. **Vocabulary size matters**:
   - Small vocab = less memory but longer sequences
   - Large vocab = more compact but bigger embedding matrix
3. **Out-of-vocabulary (OOV) problem**:
   - Character-level: No OOV! Every character is known
   - Word-level: New words are UNK (bad!)
   - BPE/WordPiece: Can handle any word via subwords

EXAMPLE: "Hello" tokenization
- Character-level: ['H', 'e', 'l', 'l', 'o'] = 5 tokens
- BPE (GPT): ['Hello'] = 1 token
- WordPiece (BERT): ['Hello'] = 1 token

For rare words like "anthropomorphization":
- Character-level: 23 tokens (each letter)
- BPE: ~3-4 tokens (anthropo-morph-ization)
- Word-level: 1 token OR UNK if not in vocab

TRADEOFFS:
- Char-level: Simple, no OOV, but long sequences
- Subword (BPE): Balanced, handles new words, industry standard
- Word-level: Compact but huge vocab and OOV issues

For learning, character-level is perfect!
For production, use SentencePiece or tiktoken (BPE).
"""
