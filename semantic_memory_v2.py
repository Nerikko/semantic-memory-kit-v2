"""
Semantic Memory Kit v2
----------------------
Hybrid semantic search: BM25 keyword + sentence embeddings, combined.

Usage:
    mem = SemanticMemory("~/.agent/memory", alpha=0.5)
    mem.index()
    results = mem.query("Stripe integration", top_k=3)
    for r in results: print(r.score, r.bm25_score, r.embedding_score, r.text[:80])
"""

import os, json, hashlib, glob, re
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

MODEL_NAME    = "all-MiniLM-L6-v2"
CHUNK_SIZE    = 400
CHUNK_OVERLAP = 80


@dataclass
class MemoryChunk:
    text: str
    source: str
    line_start: int
    score: float = 0.0
    bm25_score: float = 0.0
    embedding_score: float = 0.0


class SemanticMemory:
    def __init__(self, memory_dir: str, index_path: str = None, alpha: float = 0.5):
        """
        alpha: weight for BM25 score (0.0 = pure embeddings, 1.0 = pure BM25, 0.5 = hybrid)
        """
        self.memory_dir = Path(memory_dir).expanduser()
        self.index_path = Path(index_path or (self.memory_dir / ".semantic_index_v2.json"))
        self.alpha = alpha
        self._model = None
        self._chunks: List[MemoryChunk] = []
        self._embeddings: Optional[np.ndarray] = None
        self._bm25: Optional[BM25Okapi] = None
        self._load_index()

    @property
    def model(self):
        if self._model is None:
            print("Loading embedding model (first run only)...")
            self._model = SentenceTransformer(MODEL_NAME)
        return self._model

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def _rebuild_bm25(self):
        if self._chunks:
            tokenized = [self._tokenize(c.text) for c in self._chunks]
            self._bm25 = BM25Okapi(tokenized)

    def _chunk_text(self, text: str, source: str) -> List[MemoryChunk]:
        chunks = []
        lines = text.split('\n')
        current, line_start, length = [], 0, 0
        for i, line in enumerate(lines):
            current.append(line)
            length += len(line) + 1
            if length >= CHUNK_SIZE:
                chunk_text = '\n'.join(current).strip()
                if chunk_text:
                    chunks.append(MemoryChunk(chunk_text, source, line_start))
                overlap_lines = current[-3:] if len(current) > 3 else current
                line_start = i - len(overlap_lines) + 1
                current = overlap_lines
                length = sum(len(l) + 1 for l in overlap_lines)
        if current:
            chunk_text = '\n'.join(current).strip()
            if chunk_text:
                chunks.append(MemoryChunk(chunk_text, source, line_start))
        return chunks

    def index(self, patterns: List[str] = None):
        if patterns is None:
            patterns = ["**/*.md", "**/*.txt", "**/*.json"]

        all_chunks, checksums = [], {}
        for pattern in patterns:
            for path in self.memory_dir.glob(pattern):
                if path.name.startswith('.'):
                    continue
                try:
                    text = path.read_text(encoding='utf-8', errors='ignore')
                    checksum = hashlib.md5(text.encode()).hexdigest()
                    checksums[str(path)] = checksum
                    all_chunks.extend(self._chunk_text(text, str(path)))
                except Exception as e:
                    print(f"Skip {path}: {e}")

        if not all_chunks:
            print("No files found to index.")
            return

        print(f"Indexing {len(all_chunks)} chunks from {len(checksums)} files...")
        texts = [c.text for c in all_chunks]
        embeddings = self.model.encode(texts, batch_size=32, show_progress_bar=False)

        self._chunks = all_chunks
        self._embeddings = embeddings
        self._rebuild_bm25()
        self._save_index(checksums)
        print(f"Index built. {len(all_chunks)} chunks ready.")

    def query(self, query: str, top_k: int = 5, min_score: float = 0.1,
              alpha: float = None) -> List[MemoryChunk]:
        """
        alpha overrides instance default for this query only.
        0.0 = pure embeddings, 1.0 = pure BM25, 0.5 = hybrid
        """
        if self._embeddings is None or not self._chunks:
            print("No index. Run .index() first.")
            return []

        _alpha = alpha if alpha is not None else self.alpha

        # --- Embedding score (cosine similarity) ---
        q_emb = self.model.encode([query])[0]
        norms = np.linalg.norm(self._embeddings, axis=1) * np.linalg.norm(q_emb)
        norms = np.where(norms == 0, 1e-9, norms)
        emb_scores = np.dot(self._embeddings, q_emb) / norms
        # Normalize to [0, 1]
        emb_min, emb_max = emb_scores.min(), emb_scores.max()
        if emb_max > emb_min:
            emb_norm = (emb_scores - emb_min) / (emb_max - emb_min)
        else:
            emb_norm = np.zeros_like(emb_scores)

        # --- BM25 score ---
        bm25_scores = np.array(self._bm25.get_scores(self._tokenize(query)))
        bm25_min, bm25_max = bm25_scores.min(), bm25_scores.max()
        if bm25_max > bm25_min:
            bm25_norm = (bm25_scores - bm25_min) / (bm25_max - bm25_min)
        else:
            bm25_norm = np.zeros_like(bm25_scores)

        # --- Hybrid score ---
        hybrid_scores = _alpha * bm25_norm + (1 - _alpha) * emb_norm

        top_indices = np.argsort(hybrid_scores)[::-1][:top_k * 2]
        results = []
        seen = set()
        for i in top_indices:
            score = float(hybrid_scores[i])
            if score < min_score:
                break
            chunk = self._chunks[i]
            key = f"{chunk.source}:{chunk.line_start}"
            if key not in seen:
                results.append(MemoryChunk(
                    text=chunk.text,
                    source=chunk.source,
                    line_start=chunk.line_start,
                    score=round(score, 3),
                    bm25_score=round(float(bm25_norm[i]), 3),
                    embedding_score=round(float(emb_norm[i]), 3),
                ))
                seen.add(key)
            if len(results) >= top_k:
                break
        return results

    def query_and_format(self, query: str, top_k: int = 5) -> str:
        results = self.query(query, top_k=top_k)
        if not results:
            return f"[SemanticMemory: no relevant context found for '{query}']"
        parts = [f"[SemanticMemory: {len(results)} relevant chunks for '{query}']\n"]
        for i, r in enumerate(results, 1):
            source = Path(r.source).name
            parts.append(f"--- [{i}] {source} (score: {r.score}) ---")
            parts.append(r.text)
            parts.append("")
        return '\n'.join(parts)

    def _save_index(self, checksums: dict):
        data = {
            "version": 2,
            "checksums": checksums,
            "chunks": [{"text": c.text, "source": c.source, "line_start": c.line_start}
                       for c in self._chunks],
            "embeddings": self._embeddings.tolist()
        }
        self.index_path.write_text(json.dumps(data))

    def _load_index(self):
        if not self.index_path.exists():
            return
        try:
            data = json.loads(self.index_path.read_text())
            self._chunks = [MemoryChunk(**c) for c in data["chunks"]]
            self._embeddings = np.array(data["embeddings"])
            self._rebuild_bm25()
        except Exception as e:
            print(f"Could not load index: {e}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: semantic_memory_v2.py <memory_dir> <query>")
        print("       semantic_memory_v2.py <memory_dir> --index")
        sys.exit(1)
    memory_dir = sys.argv[1]
    mem = SemanticMemory(memory_dir)
    if sys.argv[2] == "--index":
        mem.index()
    else:
        query = ' '.join(sys.argv[2:])
        print(mem.query_and_format(query, top_k=5))


# ---------------------------------------------------------------------------
# Step 2: Cross-encoder reranking
# ---------------------------------------------------------------------------
from sentence_transformers import CrossEncoder as _CrossEncoder

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class SemanticMemoryWithRerank(SemanticMemory):
    """Extends SemanticMemory with cross-encoder reranking for higher precision."""

    def __init__(self, *args, rerank_top_n: int = 20, **kwargs):
        super().__init__(*args, **kwargs)
        self._reranker = None
        self.rerank_top_n = rerank_top_n  # fetch this many candidates, rerank, return top_k

    @property
    def reranker(self):
        if self._reranker is None:
            print("Loading reranker model (first run only)...")
            self._reranker = _CrossEncoder(RERANK_MODEL)
        return self._reranker

    def query(self, query: str, top_k: int = 5, min_score: float = 0.0,
              alpha: float = None, rerank: bool = True) -> List[MemoryChunk]:
        """
        rerank=True (default): fetch rerank_top_n candidates via hybrid, rerank with cross-encoder.
        rerank=False: standard hybrid retrieval only (faster).
        """
        candidates = super().query(
            query,
            top_k=self.rerank_top_n if rerank else top_k,
            min_score=min_score,
            alpha=alpha,
        )
        if not rerank or len(candidates) <= 1:
            return candidates[:top_k]

        pairs = [(query, c.text) for c in candidates]
        rerank_scores = self.reranker.predict(pairs)

        for chunk, rs in zip(candidates, rerank_scores):
            chunk.score = round(float(rs), 4)

        reranked = sorted(candidates, key=lambda c: c.score, reverse=True)
        return reranked[:top_k]


# ---------------------------------------------------------------------------
# Step 3: MMR diversification + metadata filtering
# ---------------------------------------------------------------------------

def _mmr(query_emb: np.ndarray, candidate_embs: np.ndarray,
         candidates: List[MemoryChunk], top_k: int, lambda_param: float = 0.5) -> List[MemoryChunk]:
    """
    Maximal Marginal Relevance — balances relevance vs diversity.
    lambda_param: 1.0 = pure relevance, 0.0 = pure diversity.
    """
    if len(candidates) <= top_k:
        return candidates

    # Relevance scores (cosine vs query)
    q_norm = query_emb / (np.linalg.norm(query_emb) + 1e-9)
    emb_norms = candidate_embs / (np.linalg.norm(candidate_embs, axis=1, keepdims=True) + 1e-9)
    relevance = emb_norms @ q_norm

    selected_idx = []
    remaining_idx = list(range(len(candidates)))

    for _ in range(top_k):
        if not remaining_idx:
            break
        if not selected_idx:
            # First pick: highest relevance
            best = max(remaining_idx, key=lambda i: relevance[i])
        else:
            # MMR: maximize lambda*relevance - (1-lambda)*max_sim_to_selected
            sel_embs = candidate_embs[selected_idx]
            sel_norms = sel_embs / (np.linalg.norm(sel_embs, axis=1, keepdims=True) + 1e-9)
            scores = []
            for i in remaining_idx:
                sim_to_selected = float(np.max(sel_norms @ emb_norms[i]))
                mmr_score = lambda_param * relevance[i] - (1 - lambda_param) * sim_to_selected
                scores.append((i, mmr_score))
            best = max(scores, key=lambda x: x[1])[0]
        selected_idx.append(best)
        remaining_idx.remove(best)

    return [candidates[i] for i in selected_idx]


class SemanticMemoryFull(SemanticMemoryWithRerank):
    """Full-featured semantic memory: hybrid BM25+embeddings, reranking, MMR, metadata filtering."""

    def query(self, query: str, top_k: int = 5, min_score: float = 0.0,
              alpha: float = None, rerank: bool = True,
              mmr: bool = False, mmr_lambda: float = 0.5,
              source_filter: str = None) -> List[MemoryChunk]:
        """
        source_filter: only return chunks from files matching this substring (e.g. "memory/")
        mmr: apply Maximal Marginal Relevance for diverse results
        mmr_lambda: 1.0 = pure relevance, 0.0 = pure diversity (default 0.5)
        """
        # Fetch a larger candidate pool for filtering/MMR
        fetch_n = self.rerank_top_n * 2 if (mmr or source_filter) else self.rerank_top_n

        # Get hybrid candidates (skip reranking for now, do it after filtering)
        candidates = SemanticMemory.query(
            self, query,
            top_k=fetch_n,
            min_score=min_score,
            alpha=alpha,
        )

        # Metadata filter
        if source_filter:
            candidates = [c for c in candidates if source_filter in c.source]

        # Rerank
        if rerank and len(candidates) > 1:
            pairs = [(query, c.text) for c in candidates]
            rs = self.reranker.predict(pairs)
            for chunk, score in zip(candidates, rs):
                chunk.score = round(float(score), 4)
            candidates = sorted(candidates, key=lambda c: c.score, reverse=True)

        # MMR diversification
        if mmr and len(candidates) > top_k:
            indices = [self._chunks.index(c) if c in self._chunks else 0 for c in candidates]
            candidate_embs = self._embeddings[indices] if self._embeddings is not None else None
            if candidate_embs is not None:
                q_emb = self.model.encode([query])[0]
                candidates = _mmr(q_emb, candidate_embs, candidates, top_k, mmr_lambda)
                return candidates

        return candidates[:top_k]


# ---------------------------------------------------------------------------
# Step 5: Parent document retrieval (A) + Iterative multi-hop retrieval (C)
# ---------------------------------------------------------------------------

@dataclass
class MemoryChunk:
    text: str
    source: str
    line_start: int
    score: float = 0.0
    bm25_score: float = 0.0
    embedding_score: float = 0.0
    parent_text: str = ""   # full parent document text


class SemanticMemoryMultiHop(SemanticMemoryFull):
    """
    Extends SemanticMemoryFull with:
    A) Parent document retrieval — returns full source doc alongside the matching chunk
    C) Iterative multi-hop retrieval — 2-3 rounds of retrieval with LLM-guided sub-queries
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._parent_docs: dict = {}  # source_path -> full text

    def index(self, patterns=None):
        """Index chunks + store full parent documents."""
        if patterns is None:
            patterns = ["**/*.md", "**/*.txt", "**/*.json"]

        self._parent_docs = {}
        for pattern in patterns:
            for path in self.memory_dir.glob(pattern):
                if path.name.startswith('.'):
                    continue
                try:
                    self._parent_docs[str(path)] = path.read_text(encoding='utf-8', errors='ignore')
                except Exception:
                    pass

        super().index(patterns)

    def query_with_parents(self, query: str, top_k: int = 5, **kwargs) -> List[MemoryChunk]:
        """
        Option A: retrieve chunks, attach full parent document text to each result.
        The model can then read the full doc for context instead of just the chunk.
        """
        results = super().query(query, top_k=top_k, **kwargs)
        for r in results:
            r.parent_text = self._parent_docs.get(r.source, r.text)
        return results

    def query_multihop(self, query: str, top_k: int = 5,
                       hops: int = 2, llm_fn=None, **kwargs) -> List[MemoryChunk]:
        """
        Option C: iterative multi-hop retrieval.

        hops: number of retrieval rounds (default 2)
        llm_fn: optional callable(query, context) -> str that returns a refined sub-query.
                If None, uses simple entity extraction to build sub-queries.

        Returns deduplicated results from all hops, ranked by score.
        """
        all_results = {}
        current_query = query

        for hop in range(hops):
            results = self.query_with_parents(current_query, top_k=top_k, **kwargs)

            for r in results:
                key = f"{r.source}:{r.line_start}"
                if key not in all_results or r.score > all_results[key].score:
                    all_results[key] = r

            if hop < hops - 1:
                # Build next sub-query
                if llm_fn:
                    context = "\n".join(r.text for r in results[:3])
                    current_query = llm_fn(query, context)
                else:
                    # Fallback: extract nouns/entities from top result and append to query
                    if results:
                        words = [w for w in results[0].text.split()
                                 if len(w) > 5 and w[0].isupper() and w not in query.split()]
                        if words:
                            current_query = query + " " + " ".join(words[:3])

        ranked = sorted(all_results.values(), key=lambda r: r.score, reverse=True)
        return ranked[:top_k]

    def format_with_parents(self, query: str, top_k: int = 3, multihop: bool = False,
                             llm_fn=None) -> str:
        """
        Format results for injection into model context.
        Includes full parent document when it differs from the chunk.
        """
        if multihop:
            results = self.query_multihop(query, top_k=top_k, llm_fn=llm_fn)
        else:
            results = self.query_with_parents(query, top_k=top_k)

        if not results:
            return f"[SemanticMemory: no relevant context found for '{query}']"

        parts = [f"[SemanticMemory: {len(results)} results for '{query}' "
                 f"({'multi-hop' if multihop else 'single-hop'})]\n"]

        for i, r in enumerate(results, 1):
            source = Path(r.source).name
            parts.append(f"--- [{i}] {source} (score: {r.score}) ---")
            if r.parent_text and r.parent_text != r.text:
                parts.append(r.parent_text)  # full document
            else:
                parts.append(r.text)
            parts.append("")

        return '\n'.join(parts)


# ---------------------------------------------------------------------------
# Step 6: SemanticMemoryV3 — all retrieval quality improvements
# ---------------------------------------------------------------------------
import re
from collections import defaultdict

STOPWORDS = {
    "a","an","the","is","it","in","on","at","to","for","of","and","or","but",
    "was","are","were","be","been","has","had","have","with","from","by","as",
    "that","this","which","who","what","when","where","how","did","do","does",
    "its","their","they","he","she","we","you","i","my","your","his","her",
    "not","no","so","if","then","than","there","here","will","would","could",
    "should","may","might","can","about","into","up","out","over","after",
}

BGE_SMALL = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _sentence_chunks(text: str, source: str,
                     sentences_per_chunk: int = 4,
                     overlap: int = 1) -> List[MemoryChunk]:
    """Sentence-aware chunking — splits on sentence boundaries."""
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if s.strip()]
    if not sentences:
        return [MemoryChunk(text.strip(), source, 0)] if text.strip() else []

    chunks = []
    i = 0
    while i < len(sentences):
        window = sentences[i: i + sentences_per_chunk]
        chunk_text = " ".join(window).strip()
        if chunk_text:
            chunks.append(MemoryChunk(chunk_text, source, i))
        i += max(1, sentences_per_chunk - overlap)
    return chunks


def _rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank + 1)


def _expand_query(query: str, bm25_top_texts: List[str], top_n_entities: int = 3) -> str:
    """Expand query with morphological variants + entity bridging from BM25 top hits."""
    words = [w.lower().strip(".,;:?!\"'") for w in query.split() if w.lower() not in STOPWORDS]

    # Morphological variants
    variants = set(words)
    for w in words:
        if w.endswith("ing"):
            variants.add(w[:-3])
            variants.add(w[:-3] + "e")
        elif w.endswith("ed"):
            variants.add(w[:-2])
            variants.add(w[:-1])
        elif w.endswith("s") and len(w) > 3:
            variants.add(w[:-1])
        else:
            variants.add(w + "s")
            variants.add(w + "ing")

    # Entity bridging: capitalized tokens from BM25 top results not already in query
    q_lower = query.lower()
    entities = []
    for text in bm25_top_texts[:2]:
        for tok in text.split():
            t = tok.strip(".,;:?!\"'()")
            if t and t[0].isupper() and t.lower() not in q_lower and len(t) > 2:
                entities.append(t)
    # Pick top unique entities
    seen = set()
    unique_entities = []
    for e in entities:
        if e.lower() not in seen:
            seen.add(e.lower())
            unique_entities.append(e)
        if len(unique_entities) >= top_n_entities:
            break

    expanded = query
    if unique_entities:
        expanded = query + " " + " ".join(unique_entities)
    return expanded


class SemanticMemoryV3(SemanticMemoryMultiHop):
    """
    V3: all retrieval quality improvements.
    - Sentence-aware chunking
    - BGE-small embedding model (much better retrieval quality)
    - Reciprocal Rank Fusion (RRF) instead of weighted alpha sum
    - Larger candidate pool (rerank_top_n=30)
    - Query expansion (morphological variants + entity bridging)
    """

    def __init__(self, memory_dir: str, index_path: str = None,
                 alpha: float = 0.5, rerank_top_n: int = 30,
                 model_name: str = BGE_SMALL, use_bge: bool = True):
        self._use_bge = use_bge
        self._model_name_override = model_name if use_bge else MODEL_NAME
        super().__init__(memory_dir, index_path=index_path,
                         alpha=alpha, rerank_top_n=rerank_top_n)

    @property
    def model(self):
        if self._model is None:
            print(f"Loading embedding model ({self._model_name_override})...")
            self._model = SentenceTransformer(self._model_name_override)
        return self._model

    def _encode_query(self, query: str) -> np.ndarray:
        """BGE models need a prefix for queries."""
        if self._use_bge:
            return self.model.encode([BGE_QUERY_PREFIX + query])[0]
        return self.model.encode([query])[0]

    def _chunk_text(self, text: str, source: str) -> List[MemoryChunk]:
        """Override: use sentence-aware chunking."""
        return _sentence_chunks(text, source, sentences_per_chunk=4, overlap=1)

    def query(self, query: str, top_k: int = 5, min_score: float = 0.0,
              alpha: float = None, rerank: bool = False,
              mmr: bool = False, mmr_lambda: float = 0.5,
              source_filter: str = None,
              fusion: str = "rrf",
              expand_query: bool = True) -> List[MemoryChunk]:
        """
        fusion: "rrf" (default) or "alpha" (weighted sum like v2)
        expand_query: expand query terms before retrieval
        """
        if self._embeddings is None or not self._chunks:
            print("No index. Run .index() first.")
            return []

        _alpha = alpha if alpha is not None else self.alpha
        fetch_n = self.rerank_top_n

        # --- Query expansion ---
        search_query = query
        if expand_query and self._bm25:
            bm25_top = self._bm25.get_top_n(
                self._tokenize(query),
                [c.text for c in self._chunks],
                n=3
            )
            search_query = _expand_query(query, bm25_top)

        # --- Embedding scores ---
        q_emb = self._encode_query(search_query)
        norms = np.linalg.norm(self._embeddings, axis=1) * np.linalg.norm(q_emb)
        norms = np.where(norms == 0, 1e-9, norms)
        emb_scores = np.dot(self._embeddings, q_emb) / norms
        emb_ranks  = np.argsort(-emb_scores)  # indices sorted best→worst

        # --- BM25 scores ---
        bm25_raw   = np.array(self._bm25.get_scores(self._tokenize(search_query)))
        bm25_ranks = np.argsort(-bm25_raw)

        if fusion == "rrf":
            # Build rank lookup
            emb_rank_of  = {idx: rank for rank, idx in enumerate(emb_ranks)}
            bm25_rank_of = {idx: rank for rank, idx in enumerate(bm25_ranks)}
            hybrid = np.array([
                _rrf_score(emb_rank_of.get(i, len(self._chunks))) +
                _rrf_score(bm25_rank_of.get(i, len(self._chunks)))
                for i in range(len(self._chunks))
            ])
        else:
            # Fallback to alpha weighted sum (normalised)
            emb_n  = (emb_scores  - emb_scores.min())  / (emb_scores.max()  - emb_scores.min()  + 1e-9)
            bm25_n = (bm25_raw    - bm25_raw.min())    / (bm25_raw.max()    - bm25_raw.min()    + 1e-9)
            hybrid = _alpha * bm25_n + (1 - _alpha) * emb_n

        top_indices = np.argsort(-hybrid)[:fetch_n * 2]
        candidates, seen = [], set()
        for i in top_indices:
            chunk = self._chunks[i]
            if source_filter and source_filter not in chunk.source:
                continue
            key = f"{chunk.source}:{chunk.line_start}"
            if key not in seen:
                candidates.append(MemoryChunk(
                    text=chunk.text, source=chunk.source, line_start=chunk.line_start,
                    score=round(float(hybrid[i]), 4),
                    bm25_score=round(float(bm25_raw[i]), 3),
                    embedding_score=round(float(emb_scores[i]), 3),
                ))
                seen.add(key)
            if len(candidates) >= fetch_n:
                break

        if rerank and len(candidates) > 1:
            pairs = [(query, c.text) for c in candidates]
            rs = self.reranker.predict(pairs)
            for c, s in zip(candidates, rs):
                c.score = round(float(s), 4)
            candidates = sorted(candidates, key=lambda c: c.score, reverse=True)

        if mmr and len(candidates) > top_k:
            indices = []
            for c in candidates:
                try:
                    indices.append(self._chunks.index(c))
                except ValueError:
                    indices.append(0)
            candidate_embs = self._embeddings[indices]
            candidates = _mmr(q_emb, candidate_embs, candidates, top_k, mmr_lambda)
            return candidates

        return candidates[:top_k]
