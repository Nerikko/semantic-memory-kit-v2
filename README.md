# Semantic Memory Kit v2

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org)

Semantic search over AI agent memory files. No vector database. No server. Runs entirely on CPU.

Three retrieval classes — use what fits:

| Class | Retrieval | Best for |
|-------|-----------|----------|
| `SemanticMemory` | BM25 + embeddings hybrid | Fast, lightweight agents |
| `SemanticMemoryWithRerank` | Hybrid + cross-encoder reranking | Higher precision |
| `SemanticMemoryFull` | Hybrid + reranking + MMR + source filter | Production agents |
| `SemanticMemoryMultiHop` | Full + parent docs + iterative multi-hop | Complex multi-document questions |

> Free core version. [Pro pack on Gumroad](https://sagnelli.gumroad.com/l/rplxp) (€29) — integrations, scripts, agent templates.
>
> Main site: https://datis-agent.com

---

## Benchmark — HotpotQA (100 multi-hop questions, 984 distractor documents)

Measured on MacBook Air M4, CPU-only, no GPU, no LLM in the retrieval loop:

| Mode | Recall@1 | Recall@2 | Avg latency |
|------|----------|----------|-------------|
| Single-hop (BM25 + embeddings) | 45.0% | **69.5%** | 188ms |
| Multi-hop 2x | 39.5% | 56.5% | 25ms |
| V3 BGE+alpha | 41.0% | 64.5% | 17ms |
| V3 BGE+RRF+expand | 38.0% | 61.5% | 21ms |

HotpotQA is a public adversarial benchmark with 984 distractor documents specifically designed to fool retrieval systems.
69.5% Recall@2 with zero infrastructure and no LLM in the loop.

---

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

results = mem.query("Stripe payment integration", top_k=3)
for r in results:
    print(f"[{r.score:.3f}] {r.source}: {r.text[:100]}")
```

## Multi-hop retrieval

For questions that require connecting information across multiple documents:

```python
from semantic_memory_v2 import SemanticMemoryMultiHop

mem = SemanticMemoryMultiHop("~/.agent/memory")
mem.index()

# Returns full parent documents alongside matching chunks
context = mem.format_with_parents(
    "what is the email of the person leading the Databricks project?",
    top_k=3,
    multihop=True   # 2 rounds of iterative retrieval
)
```

## Inject into model context

```python
context = mem.format_with_parents("current project status", top_k=4)

response = client.messages.create(
    model="claude-sonnet-4-6",
    system=f"You are an assistant.\n\nMemory:\n{context}",
    messages=[{"role": "user", "content": user_message}]
)
```

## API Reference

### `SemanticMemory(memory_dir, alpha=0.5)`
- `alpha`: BM25 weight — `0.0` = pure embeddings, `1.0` = pure BM25, `0.5` = hybrid
- `.index()` — scan and embed all `.md`, `.txt`, `.json` files
- `.query(query, top_k, alpha)` — returns `List[MemoryChunk]`
- `.query_and_format(query, top_k)` — returns formatted string ready for prompt injection

### `SemanticMemoryFull(memory_dir)`
Adds to above:
- `rerank=True` — cross-encoder reranking with `ms-marco-MiniLM-L-6-v2`
- `mmr=True, mmr_lambda=0.7` — diverse results (no 5 chunks from same file)
- `source_filter="memory/"` — only return chunks from matching paths
- `fusion="rrf"` — Reciprocal Rank Fusion instead of weighted alpha

### `SemanticMemoryMultiHop(memory_dir)`
Adds to above:
- `.query_with_parents(query, top_k)` — attach full parent document to each result
- `.query_multihop(query, top_k, hops=2, llm_fn=None)` — iterative retrieval
- `.format_with_parents(query, top_k, multihop=True)` — formatted context with full docs

## How it works

```
Memory files (.md / .txt / .json)
        │
        ▼
  ┌───────────┐
  │  Chunker  │  ~400-char overlapping segments
  └─────┬─────┘
        │
        ▼
  ┌────────────────────────────┐
  │  Hybrid Index              │
  │  • BM25 (keyword)          │
  │  • all-MiniLM-L6-v2 (22MB) │
  └─────┬──────────────────────┘
        │  RRF or alpha fusion
        ▼
  ┌─────────────┐
  │  Candidates │  top-30 from hybrid
  └─────┬───────┘
        │
        ▼  (optional)
  ┌──────────────────────────────┐
  │  Cross-encoder Reranker      │
  │  ms-marco-MiniLM-L-6-v2      │
  └─────┬────────────────────────┘
        │
        ▼  (optional)
  ┌─────────────┐
  │  MMR Filter │  diverse results
  └─────────────┘
```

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
