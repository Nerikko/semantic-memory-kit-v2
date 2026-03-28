# Step 1 Brief: BM25 Hybrid Search

## Task
Build `semantic_memory_v2.py` — extends v1 with BM25 hybrid search.

## Reference
- v1 is at: `semantic_memory_v1.py` in this directory (198 lines, read it first)

## What to build

### `semantic_memory_v2.py`
Same public API as v1, plus:
- Import `rank_bm25.BM25Okapi` alongside sentence-transformers
- In `.index()`: build BM25 index from tokenized chunk texts alongside embedding index
- In `.query()`: compute both BM25 score and cosine similarity score, combine as:
  `final_score = alpha * norm_bm25 + (1 - alpha) * cosine_score`
  where both scores are normalized to [0,1] range before combining
- `alpha` param in `__init__` (default 0.5) and overridable per `.query()` call
- BM25 index rebuilt from chunks on load (fast, no serialization needed)
- Keep `.semantic_index_v2.json` for embeddings cache (same format as v1's .semantic_index.json)
- Add `bm25_score` and `embedding_score` fields to MemoryChunk for transparency

### `requirements.txt`
```
sentence-transformers>=2.2.0
numpy>=1.21.0
rank-bm25>=0.2.2
```

### `example_hybrid.py`
Working demo that:
1. Creates a temp directory with 5 sample .md files on different topics
2. Indexes them
3. Runs 3 queries showing hybrid results with both scores visible
4. Shows alpha=0.0 (pure embedding) vs alpha=1.0 (pure BM25) vs alpha=0.5 (hybrid)

## Quality gates
- `python semantic_memory_v2.py /tmp/smk_test --index` works
- `python semantic_memory_v2.py /tmp/smk_test "test query"` returns results
- `python example_hybrid.py` runs end to end with no errors

## When done
1. Run: `git add . && git commit -m "feat: Step 1 — BM25 hybrid search"`
2. Run: `GIT_SSH_COMMAND="ssh -i ~/.ssh/NerikkoKey" git push -u origin main`
3. Run: `openclaw system event --text "Builder Step 1 done: BM25 hybrid added to smk-v2" --mode now`
