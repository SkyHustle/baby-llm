# Baby LLM: Learning to Build Language Models from Scratch

A complete educational project that teaches you **every step** of building, training, and deploying a language model.

## 🎯 Project Goal

Build a **character-level transformer** trained on Hacker News posts and tech blog content. You'll implement everything from scratch and understand:

- **Tokenization**: How text becomes numbers
- **Architecture**: Transformers, attention mechanisms, embeddings
- **Pre-training**: Learning language from scratch
- **Fine-tuning**: Adapting to specific styles/tasks
- **RLHF-lite**: Basic preference learning
- **Inference**: Different text generation strategies

## 🏗️ Architecture

We're building a **mini-GPT** (decoder-only transformer):
- Self-attention layers (the magic behind LLMs)
- Feed-forward networks
- Positional embeddings
- Layer normalization
- Residual connections

**Model size**: ~10M parameters (vs GPT-3's 175B - but same concepts!)

## 📊 Dataset

**Hacker News + Tech Blogs**:
- HN comments and posts (technical discussions)
- Tech blog articles (deeper content)
- ~50MB of text (trains in minutes, not days)

## 🚀 Learning Path

### Phase 1: Architecture (Learn the "what")
- Implement transformer from scratch
- Understand attention, embeddings, layer norm
- **Time**: ~30 mins to code, lifetime to master

### Phase 2: Pre-training (Learn the "how")
- Training loop, loss calculation, backprop
- Watch the model learn language patterns
- **Time**: ~10 mins to train on CPU

### Phase 3: Fine-tuning (Learn customization)
- Adapt pre-trained model to specific styles
- See how fine-tuning changes behavior
- **Time**: ~5 mins to fine-tune

### Phase 4: RLHF-lite (Learn alignment)
- Simple preference learning
- Understand how ChatGPT gets "helpful"
- **Time**: ~10 mins to train

### Phase 5: Inference (Learn generation)
- Greedy, temperature, top-k, top-p sampling
- Beam search (optional)
- **Time**: Instant, endless fun

## 🎓 What Makes This Educational

- **Full transparency**: You implement everything, no black boxes
- **Fast iteration**: Train in minutes, not hours
- **Immediate feedback**: See what works and what doesn't
- **Scalable concepts**: Same principles power GPT-4

## 📦 Requirements

```
Python 3.8+
PyTorch 2.0+
numpy
requests (for downloading data)
jupyter (for walkthrough)
matplotlib (for visualizations)
```

## 🎮 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download and prepare data
python data/download.py

# 3. Train the model
python training/pretrain.py

# 4. Generate some tech commentary!
python inference/generate.py --prompt "The problem with microservices is"
```

## 📚 Learning Resources

Each file has extensive comments explaining:
- **Why** we do things this way
- **What** each component does
- **How** it connects to real LLMs like GPT-4

## 🎯 Project Status

This is a teaching project - not production code. It prioritizes:
- ✅ Clarity over performance
- ✅ Understanding over optimization
- ✅ Completeness over shortcuts

---

**Ready to understand how LLMs really work? Let's build!**
