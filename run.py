#!/usr/bin/env python3
"""
Quick-start script: Run the full LLM pipeline!

This executes all phases of LLM development:
1. Download data
2. Pre-train model
3. Fine-tune on specific style
4. Run RLHF
5. Generate text

Perfect for learning the full lifecycle!
"""

import sys
from pathlib import Path

# Add to path
sys.path.append(str(Path(__file__).parent))


def main():
    print("""
╔═══════════════════════════════════════════════════════════════╗
║                     BABY LLM PIPELINE                         ║
║            Learn How LLMs Are Built From Scratch              ║
╚═══════════════════════════════════════════════════════════════╝

This will run through all phases of LLM development:
  1. 📥 Data Collection
  2. 🧠 Pre-training (the expensive part!)
  3. 🎨 Fine-tuning
  4. 🎯 RLHF (alignment)
  5. 📝 Text Generation

Total time: ~15-20 minutes on CPU
""")

    response = input("Ready to start? [Y/n]: ").lower()
    if response and response != 'y':
        print("Cancelled.")
        return

    # Phase 1: Download Data
    print("\n" + "="*70)
    print("PHASE 1: DATA COLLECTION")
    print("="*70 + "\n")

    from data.download import main as download_data
    download_data()

    # Phase 2: Pre-training
    print("\n" + "="*70)
    print("PHASE 2: PRE-TRAINING")
    print("="*70)
    print("\nThis is where the model learns language from scratch.")
    print("⏱️  Expected time: ~5-10 minutes\n")

    input("Press Enter to start training...")

    from training.pretrain import train
    model, tokenizer = train()

    # Phase 3: Generate samples
    print("\n" + "="*70)
    print("PHASE 3: GENERATION TEST")
    print("="*70 + "\n")

    from inference.generate import generate_text

    prompts = [
        "The problem with microservices",
        "Why you should use",
        "The best way to scale",
    ]

    print("Let's see what the model learned!\n")
    for prompt in prompts:
        print(f"\n🎲 Prompt: '{prompt}'\n")
        generate_text(prompt=prompt, max_length=200, temperature=0.8)
        print()

    # Phase 4: Fine-tuning (optional)
    print("\n" + "="*70)
    print("PHASE 4: FINE-TUNING (OPTIONAL)")
    print("="*70)
    print("\nFine-tuning adapts the model to specific writing styles.")

    do_finetune = input("Run fine-tuning? [y/N]: ").lower() == 'y'

    if do_finetune:
        from training.finetune import finetune

        styles = ['formal', 'casual', 'tutorial']
        print(f"\nAvailable styles: {', '.join(styles)}")
        style = input("Choose style [formal]: ").lower() or 'formal'

        if style in styles:
            finetune(style=style, max_iters=300)
        else:
            print(f"Unknown style, skipping.")

    # Phase 5: RLHF (optional)
    print("\n" + "="*70)
    print("PHASE 5: RLHF - ALIGNMENT (OPTIONAL)")
    print("="*70)
    print("\nRLHF teaches the model to be helpful and accurate.")

    do_rlhf = input("Run RLHF training? [y/N]: ").lower() == 'y'

    if do_rlhf:
        from training.rlhf_simple import train_rlhf
        train_rlhf(max_iters=100)

    # Done!
    print("\n" + "="*70)
    print("🎉 COMPLETE!")
    print("="*70)
    print("""
You've now built, trained, and used a complete language model!

What you learned:
  ✅ Tokenization (text → numbers)
  ✅ Transformer architecture (attention, embeddings, etc.)
  ✅ Pre-training (learning language from scratch)
  ✅ Fine-tuning (adapting to specific domains)
  ✅ RLHF (alignment with human preferences)
  ✅ Inference (sampling strategies, generation)

Next steps:
  • Experiment with different hyperparameters
  • Try different datasets
  • Compare sampling strategies
  • Read the detailed comments in each file

Commands to try:
  python inference/generate.py --prompt "Your prompt here"
  python inference/generate.py --compare
  python training/finetune.py --style casual

The same concepts scale to GPT-4!
""")


if __name__ == "__main__":
    main()
