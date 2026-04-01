# Semantic Memory Kit v2

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)

Semantic search over AI agent memory files. No vector database. No server. Runs entirely on CPU.

Two production-ready tiers:

| | Tier 1 — `SemanticMemoryFinal` | Tier 2 — `SemanticMemoryLLMFull` |
|---|---|---|
| **Recall@2** | 71.8% | **76.4%** |
| **Latency** | ~196ms | ~22s |
| **LLM calls** | 0 | ~3 per query |
| **Cost** | Free | ~$0.002/query (Haiku) |
| **Requires** | Nothing | `claude` CLI logged in |

> Free core version. [Pro pack on Gumroad](https://sagnelli.gumroad.com/l/rplxp) (€29) — integrations, agent templates, production patterns.
>
> Main site: https://datis-agent.com

---

## Benchmark — HotpotQA (250 multi-hop questions, 984 distractor documents)

CPU-only, no GPU, MacBook Air M4:

| Mode | Recall@1 | Recall@2 | Latency |
|------|----------|----------|---------|
| Baseline (MiniLM, chunk=400) | 45.5% | 69.5% | 60ms |
| **Tier 1** — chunk=600 + reranker | 45.4% | **71.8%** | 196ms |
| **Tier 2** — HyDE + 3-hop Claude Haiku | 45.4% | **76.4%** | ~22s |

HotpotQA uses 984 distractor documents designed to fool retrieval systems.
No LLM in the loop for Tier 1. No vector database for either tier.

---

## Install

### Option A — Poetry (recommended)

```bash
git clone https://github.com/Nerikko/semantic-memory-kit-v2
cd semantic-memory-kit-v2
poetry install
poetry shell
```

### Option B — pip

```bash
pip install sentence-transformers numpy rank-bm25
```

Then copy `semantic_memory_v2.py` into your project.

---

## Tier 1 — Fast, free, no LLM

```python
from semantic_memory_v2 import SemanticMemoryFinal

mem = SemanticMemoryFinal("~/.agent/memory")
mem.index()

results = mem.query("Stripe payment integration", top_k=3)
for r in results:
    print(f"[{r.score:.3f}] {r.source}: {r.text[:120]}")
```

**71.8% Recall@2. ~196ms. Zero cost. CPU-only.**

---

## Tier 2 — Accurate, LLM-guided

Requires `claude` CLI: `pip install claude-cli && claude auth login`

```python
from semantic_memory_v2 import SemanticMemoryLLMFull

mem = SemanticMemoryLLMFull(
    "~/.agent/memory",
    llm_model="claude-haiku-4-5",
    hops=3,
    hyde_cache=True,
)
mem.index()

results = mem.query_llm("what is the email of the Databricks project lead?", top_k=3)
```

**76.4% Recall@2. ~22s. ~$0.002/query.**

---

## Inject into model context

```python
context = mem.format_llm("current project status", top_k=4)

response = client.messages.create(
    model="claude-haiku-4-5",
    system=f"You are an assistant.\n\nMemory:\n{context}",
    messages=[{"role": "user", "content": user_message}]
)
```

---

## How it works

```
Memory files (.md / .txt / .json)
        │
        ▼
  ┌─────────────┐
  │   Chunker   │  600-char overlapping segments
  └──────┬──────┘
         │
         ▼
  ┌──────────────────────────────┐
  │  Hybrid Index                │
  │  • BM25 (keyword match)      │
  │  • all-MiniLM-L6-v2 (22MB)  │
  └──────┬───────────────────────┘
         │
         ▼
  ┌──────────────────────────────┐
  │  Cross-encoder Reranker      │  ← Tier 1 stops here (71.8% R@2, ~196ms)
  │  ms-marco-MiniLM-L-6-v2      │
  └──────┬───────────────────────┘
         │  (Tier 2 only)
         ▼
  ┌──────────────────────────────┐
  │  HyDE + sub-query decompose  │
  │  + 3-hop agentic retrieval   │  (76.4% R@2, ~22s, ~$0.002/query)
  └──────────────────────────────┘
```

---

## API Reference

### `SemanticMemoryFinal(memory_dir, alpha=0.5)`
- `.index()` — scan and embed all `.md`, `.txt`, `.json` files
- `.query(query, top_k, rerank=True)` → `List[MemoryChunk]`
- `.query_and_format(query, top_k)` → formatted string for prompt injection

### `SemanticMemoryLLMFull(memory_dir, llm_model, hops, hyde_cache)`
Inherits all Tier 1 methods, adds:
- `.query_llm(query, top_k)` → full LLM pipeline
- `.format_llm(query, top_k)` → formatted string for prompt injection

### `MemoryChunk`
```python
chunk.text      # chunk content
chunk.source    # file path
chunk.score     # relevance score
```

---

## Requirements

- Python 3.10+
- `sentence-transformers>=2.2.0`
- `numpy>=1.21`
- `rank-bm25>=0.2.2`
- Optional (Tier 2): `claude` CLI authenticated

---

## License

MIT

---

Extended integrations (Anthropic, OpenAI, Ollama), agent templates, production patterns: [Gumroad](https://sagnelli.gumroad.com/l/rplxp)
