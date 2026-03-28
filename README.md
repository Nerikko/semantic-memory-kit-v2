# Semantic Memory Kit v2

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org)

Semantic search over AI agent memory files. No vector database. No server. Runs on CPU.

Three retrieval modes — use what fits your use case:

| Class | Retrieval | Use when |
|-------|-----------|----------|
| `SemanticMemory` | BM25 + embeddings, hybrid | Default — best balance of speed and recall |
| `SemanticMemoryWithRerank` | Hybrid + cross-encoder reranking | Precision matters more than latency |
| `SemanticMemoryFull` | Hybrid + reranking + MMR + source filter | Production agent memory |

> Free core version. [Pro pack on Gumroad](https://sagnelli.gumroad.com/l/rplxp) (€29) — integrations, scripts, agent templates.
>
> Main site: https://datis-agent.com

## Install

```bash
pip install sentence-transformers numpy rank-bm25
```

Copy `semantic_memory_v2.py` into your project.

## Quick Start

```python
from semantic_memory_v2 import SemanticMemoryFull

mem = SemanticMemoryFull("~/.agent/memory")
mem.index()

# Hybrid BM25 + embeddings + reranking + diversity
results = mem.query("Stripe payment integration", top_k=3)
for r in results:
    print(f"[{r.score:.3f}] {r.source}: {r.text[:100]}")
```

## Retrieval Pipeline

```
Memory files (.md / .txt / .json)
        │
        ▼
  ┌─────────────┐
  │   Chunker   │  ~400-char overlapping segments
  └──────┬──────┘
         │
         ▼
  ┌─────────────────────────────────┐
  │  Hybrid Index                   │
  │  • BM25 (keyword)               │
  │  • all-MiniLM-L6-v2 (semantic)  │
  └──────┬──────────────────────────┘
         │  alpha * BM25 + (1-alpha) * cosine
         ▼
  ┌─────────────┐
  │  Candidates │  top-N from hybrid score
  └──────┬──────┘
         │
         ▼
  ┌──────────────────────────────────┐
  │  Cross-encoder Reranker          │  optional
  │  ms-marco-MiniLM-L-6-v2         │
  └──────┬───────────────────────────┘
         │
         ▼
  ┌─────────────┐
  │  MMR Filter │  optional — removes redundant results
  └──────┬──────┘
         │
         ▼
  Ranked chunks → inject into model context
```

## API

### `SemanticMemory(memory_dir, alpha=0.5)`

```python
mem = SemanticMemory("~/.agent/memory", alpha=0.5)
mem.index()
results = mem.query("database performance", top_k=5)
```

- `alpha`: BM25 weight. `0.0` = pure embeddings, `1.0` = pure BM25, `0.5` = hybrid (default)
- Override per query: `mem.query("...", alpha=0.8)`

### `SemanticMemoryWithRerank(memory_dir, rerank_top_n=20)`

```python
mem = SemanticMemoryWithRerank("~/.agent/memory")
mem.index()
results = mem.query("remote access setup", top_k=5, rerank=True)
```

- `rerank=True` (default): fetch `rerank_top_n` candidates, rerank with cross-encoder
- `rerank=False`: skip reranking, pure hybrid

### `SemanticMemoryFull(memory_dir)`

```python
mem = SemanticMemoryFull("~/.agent/memory")
mem.index()

# Filter to only recent memory files
results = mem.query("Stripe setup", top_k=5, source_filter="memory/")

# Diverse results (no 5 chunks from the same file)
results = mem.query("ETL pipeline", top_k=5, mmr=True, mmr_lambda=0.7)

# Everything
results = mem.query("agent architecture", top_k=5, rerank=True, mmr=True, source_filter="memory/")
```

### Inject into model context

```python
context = mem.query_and_format("current project status", top_k=4)

response = client.messages.create(
    model="claude-sonnet-4-6",
    system=f"You are an assistant.\n\nMemory:\n{context}",
    messages=[{"role": "user", "content": user_message}]
)
```

## Benchmark

MacBook Air M4 · CPU-only · 1,000 chunks:

| Mode | Avg latency | Min latency |
|------|-------------|-------------|
| Hybrid (BM25 + embeddings) | 11ms | 5ms |
| Hybrid + cross-encoder reranking | 514ms | 26ms |
| Index build (1,000 chunks) | 3.5s | — |

Model sizes: `all-MiniLM-L6-v2` = 22MB · `ms-marco-MiniLM-L-6-v2` = 80MB

## When to Use This vs a Vector Database

**Use this when:**
- Fewer than ~50,000 memory chunks
- Zero infrastructure — no server, no Docker, no account
- Privacy — all data stays local
- Single-process agent

**Use Chroma / Pinecone / pgvector when:**
- More than 50,000 chunks
- Multiple processes need concurrent access
- Sub-5ms latency required at any scale

## Requirements

```
sentence-transformers>=2.2.0
numpy>=1.21.0
rank-bm25>=0.2.2
```

Python 3.8+. No other dependencies.

## License

MIT

---

Extended integrations (Anthropic, OpenAI, Ollama), agent templates, and production patterns: [Gumroad](https://sagnelli.gumroad.com/l/rplxp)
