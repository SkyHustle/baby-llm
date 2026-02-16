# Baby LLM Learning Guide

A complete walkthrough of how LLMs work, from first principles to production.

## 🎯 Learning Objectives

By the end of this project, you'll understand:

1. **How transformers work** (the architecture behind all modern LLMs)
2. **How models learn** (training, loss, optimization)
3. **How to adapt models** (fine-tuning, RLHF)
4. **How to use models** (sampling strategies, generation)
5. **Why design choices matter** (hyperparameters, architecture decisions)

## 📚 Learning Path

### Level 1: Run It First (30 minutes)

**Goal**: See the full pipeline in action

```bash
# Install dependencies
pip install -r requirements.txt

# Run full pipeline
python run.py
```

**What to observe**:
- Watch loss decrease during training (model learning!)
- See generated text improve over iterations
- Compare different sampling strategies

**Key insight**: You're running the SAME process as GPT-4, just smaller!

---

### Level 2: Understand the Code (2-3 hours)

**Goal**: Read and understand each component

**Recommended reading order**:

1. **`model/tokenizer.py`** (15 min)
   - Simplest component
   - Understand text → numbers conversion
   - See why tokenization matters

2. **`model/config.py`** (15 min)
   - Learn about hyperparameters
   - Understand tradeoffs (size vs speed vs quality)
   - See how model size is calculated

3. **`model/architecture.py`** (60 min)
   - **THE MOST IMPORTANT FILE**
   - Read every comment carefully
   - Understand: embeddings, attention, feed-forward, residual connections
   - This is the transformer architecture!

4. **`training/pretrain.py`** (30 min)
   - See how training works
   - Understand: forward pass, loss, backward pass, weight updates
   - Watch the training loop

5. **`inference/generate.py`** (30 min)
   - Learn sampling strategies
   - Understand temperature, top-k, top-p
   - See how generation works

6. **`training/finetune.py`** (20 min)
   - Learn transfer learning
   - Understand why fine-tuning is faster than pre-training

7. **`training/rlhf_simple.py`** (30 min)
   - See how alignment works
   - Understand preference learning
   - Learn why ChatGPT is helpful (not just predictive)

**Activity**: Add print statements to see tensor shapes at each step.

---

### Level 3: Experiment (2-4 hours)

**Goal**: Modify and see what happens

**Experiments to try**:

#### 3.1 Architecture Changes

```python
# In model/config.py, try:

# Tiny model (faster training, worse quality)
TINY_CONFIG = ModelConfig(
    n_layers=2,
    n_heads=2,
    d_model=128,
    ...
)

# Bigger model (slower, better quality)
BIG_CONFIG = ModelConfig(
    n_layers=12,
    n_heads=12,
    d_model=768,
    ...
)
```

**Question**: How does model size affect:
- Training time?
- Quality of generated text?
- Overfitting (train vs val loss)?

#### 3.2 Training Changes

```python
# Try different learning rates
config.learning_rate = 1e-3  # Too high? Unstable?
config.learning_rate = 1e-5  # Too low? Slow?

# Try different batch sizes
config.batch_size = 16   # Smaller: more noise, maybe better generalization?
config.batch_size = 128  # Larger: more stable, requires more memory
```

**Question**: What's the sweet spot for your dataset?

#### 3.3 Data Changes

```python
# Try different datasets
# - Collect tweets on a topic
# - Download code from GitHub
# - Use Wikipedia on a specific subject

# Modify data/download.py to use your data
```

**Question**: How does data quality affect model output?

#### 3.4 Sampling Changes

```bash
# Compare strategies
python inference/generate.py --compare

# Try extreme temperatures
python inference/generate.py --temperature 0.1  # Very focused
python inference/generate.py --temperature 2.0  # Very random

# Try different top-k
python inference/generate.py --top-k 1   # Almost greedy
python inference/generate.py --top-k 100 # More diversity
```

**Question**: Which strategy works best for different use cases?

---

### Level 4: Deep Dives (4-8 hours)

**Goal**: Master the concepts

#### 4.1 Attention Mechanism

**Task**: Visualize attention patterns

```python
# In model/architecture.py, after computing attention:
import matplotlib.pyplot as plt

# After: attn = F.softmax(attn, dim=-1)
plt.imshow(attn[0, 0].detach().cpu(), cmap='viridis')
plt.title('Attention Pattern')
plt.show()
```

**Study**: Which positions attend to which? Why?

#### 4.2 Training Dynamics

**Task**: Plot loss curves

```python
# Modify training/pretrain.py to save losses
losses = []

# In training loop:
losses.append((iter, train_loss, val_loss))

# After training:
import matplotlib.pyplot as plt
iters, train, val = zip(*losses)
plt.plot(iters, train, label='Train')
plt.plot(iters, val, label='Val')
plt.legend()
plt.show()
```

**Study**: When does overfitting start? How can you detect it?

#### 4.3 Implement New Features

Choose one to implement:

**A. Beam Search**
```python
# In model/architecture.py, add beam_search method
# Instead of sampling, keep top-k sequences at each step
```

**B. Different Position Encodings**
```python
# Replace learned embeddings with sinusoidal (original Transformer)
# See "Attention is All You Need" paper
```

**C. Layer Visualization**
```python
# Extract and visualize activations at different layers
# See what each layer learns
```

**D. Gradient Analysis**
```python
# Track gradient magnitudes during training
# Detect vanishing/exploding gradients
```

---

### Level 5: Scale Up (Optional)

**Goal**: Apply to real problems

#### 5.1 Better Tokenization

```python
# Replace character-level with BPE
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

# Train BPE tokenizer on your data
# Update model to use it
```

**Result**: Better efficiency, shorter sequences

#### 5.2 Larger Dataset

```bash
# Download larger corpus (e.g., full Wikipedia, GitHub code)
# Will need GPU for training!
```

#### 5.3 Advanced Techniques

Implement one:
- **Flash Attention**: Faster attention computation
- **LoRA**: Efficient fine-tuning (only train small adapter)
- **Quantization**: Reduce model size (int8 instead of float32)
- **Gradient Checkpointing**: Trade compute for memory

---

## 🎓 Conceptual Understanding

### Key Concepts to Master

#### 1. Attention Mechanism

**What**: Lets model focus on relevant parts of input

**Why**: Captures long-range dependencies (RNNs struggle with this)

**How**:
- Query: What am I looking for?
- Key: What do I contain?
- Value: What should I output?
- Attention = softmax(Q·K^T / √d) · V

**Real-world analogy**: Reading a reference manual - you scan (attention) for relevant sections instead of reading sequentially.

#### 2. Residual Connections

**What**: Add input to output (x + f(x) instead of f(x))

**Why**: Enables training deep networks (gradient flow)

**Impact**: Without them, can't train >10 layers. With them, can train 100+ layers.

#### 3. Layer Normalization

**What**: Normalize activations to have mean=0, std=1

**Why**: Stabilizes training (prevents activations from exploding/vanishing)

**When**: Pre-LN (before attention/FFN) is more stable than Post-LN

#### 4. Autoregressive Generation

**What**: Generate one token at a time, feeding output back as input

**Why**: How LLMs produce text (GPT is autoregressive)

**Limitation**: Slow! Can't parallelize generation (but training is parallel)

#### 5. Transfer Learning

**What**: Pre-train on general task, fine-tune on specific task

**Why**: Drastically reduces data/compute for downstream tasks

**Example**: GPT-3 → ChatGPT (same base, different fine-tuning)

---

## 🔬 Experiments & Questions

### Questions to Investigate

1. **Does model size matter more than training time?**
   - Train small model for 10k iterations
   - Train large model for 2k iterations
   - Which is better?

2. **How much data is enough?**
   - Train on 10%, 50%, 100% of data
   - Plot quality vs data size

3. **Does fine-tuning forget pre-training?**
   - Generate with pre-trained model
   - Fine-tune heavily
   - Generate again - what changed?

4. **What's the optimal learning rate?**
   - Try 1e-5, 3e-5, 1e-4, 3e-4, 1e-3
   - Track convergence speed and final loss

5. **How does context length affect quality?**
   - Try block_size = 64, 128, 256, 512
   - Can model learn longer dependencies?

---

## 🚀 Next Steps

### Resources to Learn More

**Papers** (read in order):
1. "Attention Is All You Need" (original Transformer)
2. "BERT: Pre-training of Deep Bidirectional Transformers"
3. "Language Models are Unsupervised Multitask Learners" (GPT-2)
4. "Language Models are Few-Shot Learners" (GPT-3)
5. "Training language models to follow instructions with human feedback" (InstructGPT)

**Courses**:
- Andrej Karpathy's "Neural Networks: Zero to Hero"
- Stanford CS224N: Natural Language Processing
- Fast.ai's Practical Deep Learning

**Code**:
- nanoGPT (Karpathy) - minimal GPT implementation
- Hugging Face Transformers - production LLM library
- llama.cpp - efficient LLM inference

### Project Ideas

1. **Code completion tool**: Fine-tune on your own codebase
2. **Writing assistant**: Fine-tune on your writing style
3. **Domain expert**: Fine-tune on specialized knowledge (legal, medical)
4. **Chatbot**: Add RLHF for conversational ability
5. **Text classifier**: Use embeddings for classification

---

## 💡 Key Takeaways

### What You Built

You built a REAL language model with:
- ✅ Transformer architecture (same as GPT-4)
- ✅ Pre-training (learning language from scratch)
- ✅ Fine-tuning (domain adaptation)
- ✅ RLHF (alignment with preferences)
- ✅ Multiple generation strategies

### What Scales to Production

**Same concepts, different scale**:

| Aspect | Your Model | GPT-4 |
|--------|-----------|-------|
| Architecture | Transformer | Transformer |
| Layers | 6 | ~100+ |
| Parameters | ~10M | ~1.7T |
| Training data | ~50KB | ~10TB |
| Training time | 10 mins | Months |
| Training cost | $0 | $100M+ |

**But the CODE is nearly identical!**

### The Most Important Insight

> **LLMs are not magic. They're just:
> - Matrix multiplications
> - Attention mechanisms
> - Learned parameters
> - Clever sampling**

Understanding this demystifies AI and empowers you to build your own systems.

---

## 🎉 You Did It!

You now understand more about LLMs than 99% of people.

You know:
- ✅ How transformers work (attention, embeddings, residuals)
- ✅ How training works (forward, backward, optimization)
- ✅ How fine-tuning works (transfer learning)
- ✅ How RLHF works (alignment, preferences)
- ✅ How generation works (sampling, temperature, top-k/p)

**This is the foundation for:**
- Building AI applications
- Understanding AI research papers
- Contributing to open-source LLM projects
- Making informed decisions about AI systems

**Go build something amazing! 🚀**
