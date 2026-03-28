# Step 6 Brief: Retrieval Quality Improvements (no LLM)

## Context
- Repo: /Users/enrico/PROJECTS/PERSONAL/semantic-memory-kit-v2/
- Current recall on HotpotQA (100 samples): Recall@1=37.5%, Recall@2=55.0%
- Goal: push Recall@2 to 70%+ without any LLM in the retrieval loop
- All changes go in: semantic_memory_v2.py (append a new class `SemanticMemoryV3`)

## What to build

### Fix 1 — Sentence-aware chunking
Replace character-count chunking with sentence-boundary chunking:
- Use `re.split(r'(?<=[.!?])\s+', text)` to split on sentence boundaries
- Group sentences into chunks of ~3-5 sentences (not fixed char count)
- Keep overlap of 1 sentence between chunks
- Store sentence count per chunk

### Fix 2 — Larger rerank candidate pool  
In SemanticMemoryV3.__init__: set `rerank_top_n=30` default (was 20)
Also expose `fetch_k` param in query() to override per-call

### Fix 3 — Reciprocal Rank Fusion (RRF)
Replace `alpha * bm25 + (1-alpha) * emb` with RRF:
```python
def rrf_score(rank, k=60):
    return 1.0 / (k + rank)

# Get BM25 rankings and embedding rankings separately
# For each doc: rrf = rrf(bm25_rank) + rrf(emb_rank)
```
Add `fusion="rrf"` param to query() alongside existing `alpha` param

### Fix 4 — Upgraded embedding model
Add `model_name` param to __init__ with default `"BAAI/bge-small-en-v1.5"` (134MB, much better than all-MiniLM-L6-v2 on retrieval tasks)
- Keep `all-MiniLM-L6-v2` as fast option
- BGE models need query prefix: encode queries as `"Represent this sentence for searching relevant passages: " + query`

### Fix 5 — Query expansion (no LLM)
Before retrieval, expand query terms:
- Split query into keywords (remove stopwords)
- For each keyword, add simple morphological variants (plurals, -ing, -ed, -er forms)
- Also add to query: any capitalized tokens found in top-3 BM25 hits (entity bridging)
- Return expanded query string

## Deliverables
1. `semantic_memory_v2.py` — append `SemanticMemoryV3` class with all 5 fixes
2. `benchmark_hotpotqa.py` — update to also benchmark SemanticMemoryV3 alongside existing modes
3. Run the benchmark and show the numbers

## Quality gates
- SemanticMemoryV3 indexes and queries without errors
- benchmark_hotpotqa.py runs end to end showing 3 rows: Single-hop, Multi-hop, V3
- Recall@2 for V3 should be higher than 55%

## When done
1. `git add . && git commit -m "feat: Step 6 — retrieval quality improvements (RRF, BGE, sentence chunking, query expansion)"`
2. `GIT_SSH_COMMAND="ssh -i ~/.ssh/NerikkoKey" git push`
3. `openclaw system event --text "Builder Step 6 done: retrieval improvements on HotpotQA" --mode now`
