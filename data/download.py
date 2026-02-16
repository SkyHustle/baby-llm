"""
Download and prepare Hacker News data for training.

This script fetches HN comments/posts and creates a clean text corpus.
We'll use the HN API and some publicly available datasets.
"""

import requests
import json
import time
import os
from pathlib import Path

def download_hn_sample():
    """
    Download a sample of Hacker News stories and comments.

    We use the official HN API (no auth needed, rate limited to be nice).
    This gets top stories and their comment threads - rich technical discussions.
    """
    print("📡 Downloading Hacker News data...")

    # HN API endpoints
    TOP_STORIES_URL = "https://hacker-news.firebaseio.com/v0/topstories.json"
    ITEM_URL = "https://hacker-news.firebaseio.com/v0/item/{}.json"

    # Get top story IDs (limiting to 500 for a reasonable corpus size)
    response = requests.get(TOP_STORIES_URL)
    story_ids = response.json()[:500]  # ~500 stories with comments

    texts = []

    print(f"📚 Fetching {len(story_ids)} stories and their comments...")

    for i, story_id in enumerate(story_ids):
        if i % 50 == 0:
            print(f"  Progress: {i}/{len(story_ids)}")

        try:
            # Get story
            story = requests.get(ITEM_URL.format(story_id)).json()

            if story and story.get('type') in ['story', 'comment']:
                # Add story title and text
                if story.get('title'):
                    texts.append(f"# {story['title']}\n")
                if story.get('text'):
                    texts.append(clean_html(story['text']) + "\n\n")

                # Get comments (recursive, limited depth)
                if story.get('kids'):
                    fetch_comments(story['kids'][:10], texts, depth=0, max_depth=2)

            # Be nice to the API
            time.sleep(0.1)

        except Exception as e:
            print(f"  ⚠️  Error fetching story {story_id}: {e}")
            continue

    return "\n".join(texts)


def fetch_comments(comment_ids, texts, depth=0, max_depth=2):
    """Recursively fetch comments up to max_depth."""
    if depth >= max_depth:
        return

    ITEM_URL = "https://hacker-news.firebaseio.com/v0/item/{}.json"

    for comment_id in comment_ids[:5]:  # Limit breadth too
        try:
            comment = requests.get(ITEM_URL.format(comment_id)).json()

            if comment and comment.get('text'):
                texts.append(clean_html(comment['text']) + "\n")

                # Recurse into replies
                if comment.get('kids'):
                    fetch_comments(comment['kids'], texts, depth + 1, max_depth)

            time.sleep(0.05)  # Be nice

        except:
            continue


def clean_html(text):
    """Remove HTML tags from HN comments."""
    if not text:
        return ""

    # Simple HTML cleaning (HN uses basic tags)
    import re
    text = re.sub(r'<p>', '\n\n', text)
    text = re.sub(r'<[^>]+>', '', text)
    text = text.replace('&quot;', '"')
    text = text.replace('&amp;', '&')
    text = text.replace('&#x27;', "'")
    text = text.replace('&lt;', '<')
    text = text.replace('&gt;', '>')

    return text.strip()


def download_backup_dataset():
    """
    Download a pre-compiled HN dataset as backup.

    Using a smaller curated dataset from a public source.
    This is faster and more reliable for initial learning.
    """
    print("📥 Downloading backup HN dataset...")

    # This is a small sample dataset I'm creating inline for reliability
    # In a real project, you'd download from Kaggle/HuggingFace

    sample_data = """# The Rise of Microservices

The problem with microservices is that they solve organizational problems, not technical ones.
You're essentially trading runtime complexity for deployment complexity.

I've been running a monolith in production for 5 years. It scales fine. The real issue is always
the database, not the application layer.

> But what about team independence?

Team independence is a people problem, not an architecture problem. Conway's Law works both ways.

# Why Rust Won't Replace C

I love Rust, but let's be realistic. The amount of C code in production is staggering.
The Linux kernel alone is 30M+ lines. Rewriting that in Rust would take decades.

Memory safety is important, but so is "it works and we understand it."

The borrow checker teaches you to think differently about ownership. That's valuable even
if you never ship Rust to production.

# The Death of the SPA

Single Page Apps were a mistake for content-heavy sites. We took server-side rendering,
moved it to the client, then realized we needed SSR again... on the server.

Now we have Next.js doing what PHP did in 2005, but with more complexity.

> JavaScript fatigue is real

The problem is we keep solving the same problems with new tools. React hooks? That's just
composition with extra steps. State management? We've been doing this since the 80s.

# AI Code Generation Skepticism

GitHub Copilot is impressive until you realize it's just sophisticated autocomplete.
It doesn't understand your codebase architecture or business logic.

I've seen juniors accept every suggestion without thinking. That's dangerous.

The real value is boilerplate reduction, not architectural decisions.

# Database Scaling Myths

"MongoDB scales horizontally" - so does Postgres with CitusDB. The difference is Postgres
doesn't lose your data.

Sharding is hard regardless of your DB choice. The CAP theorem doesn't care about your marketing.

Most startups don't need database scaling. They need better queries and indexes.

# The K8s Complexity Tax

Kubernetes is amazing if you're Google. If you're a 5-person startup, it's overkill.

You don't need container orchestration until you have orchestration problems. That happens
around 50+ services, not 5.

Docker Compose on a good VPS will take you further than you think.

> But what about auto-scaling?

Auto-scaling is a solution to cost optimization, not performance. Vertical scaling is simpler
and works until it doesn't. Then you have a real problem worth solving.

# TypeScript vs JavaScript

TypeScript catches bugs at compile time. That's it. That's the value.

"But types as documentation!" - stale comments vibes. Types can lie too.

The real win is refactoring confidence. Rename a function and know every call site breaks correctly.

# The LLM Hype Cycle

We're in the "inflated expectations" phase. ChatGPT is impressive but it's not AGI.

Predicting the next token is not understanding. It's pattern matching at scale.

The practical applications are real: summarization, code completion, customer service.
But we're not replacing programmers any time soon.

# Why SQLite is Underrated

For 90% of applications, SQLite is enough. It's in production at Expensify handling millions of requests.

"But it's just a file!" - yes, that's the point. No network latency, no connection pools,
no replication lag.

The problem is developer ego. SQLite sounds "not serious" so we over-engineer.

# The Remote Work Debate

The "back to office" mandates are about real estate and control, not productivity.

Studies show remote workers are more productive, but managers feel less important.

Async communication is a skill. Most companies are bad at it and blame remote work.

# GraphQL Lessons Learned

GraphQL solves problems most companies don't have. REST + good documentation works fine.

The N+1 query problem just moved from your API to your GraphQL resolver. You didn't eliminate
complexity, you relocated it.

"Client chooses what they need!" - and they'll request 47 nested levels and kill your DB.

# The Cost of Free Tier

Free tiers are loss leaders. They're betting you'll outgrow it and have migration lock-in.

Heroku was free until it wasn't. Same with MongoDB Atlas generous tier.

Nothing is really free. You're either paying with money, data, or future migration pain.
"""

    return sample_data


def main():
    """Main entry point."""
    data_dir = Path(__file__).parent
    output_file = data_dir / "hackernews.txt"

    print("🚀 Starting data download...\n")

    # Try live API first (educational), fall back to sample
    try:
        use_live = input("Download live HN data? (slower but fresh) [y/N]: ").lower() == 'y'

        if use_live:
            corpus = download_hn_sample()
        else:
            corpus = download_backup_dataset()
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted, using backup dataset")
        corpus = download_backup_dataset()

    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(corpus)

    # Stats
    chars = len(corpus)
    lines = corpus.count('\n')
    words = len(corpus.split())

    print(f"\n✅ Dataset ready!")
    print(f"   📄 File: {output_file}")
    print(f"   📊 Stats:")
    print(f"      - {chars:,} characters")
    print(f"      - {words:,} words")
    print(f"      - {lines:,} lines")
    print(f"\n💡 This will train in ~5-10 minutes on CPU")
    print(f"   The model will learn HN writing style and technical patterns\n")


if __name__ == "__main__":
    main()
