"""
HotpotQA benchmark — single-hop vs multi-hop vs V3 (all improvements)
"""
import json, time, tempfile, urllib.request, numpy as np
from pathlib import Path
from semantic_memory_v2 import SemanticMemoryMultiHop, SemanticMemoryV3

N_SAMPLES = 100

def download_hotpotqa(dest):
    url = "http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json"
    print("Downloading HotpotQA dev set...")
    urllib.request.urlretrieve(url, dest)

def load_samples(path, n):
    data = json.loads(Path(path).read_text())
    multi = [d for d in data if len(d.get("supporting_facts", [])) > 2]
    return multi[:n]

def build_corpus(samples, tmpdir):
    docs = {}
    for s in samples:
        for title, sentences in s["context"]:
            if title not in docs:
                docs[title] = " ".join(sentences)
    for title, text in docs.items():
        safe = title.replace("/","_").replace("\\","_")[:80]
        (tmpdir / f"{safe}.md").write_text(text)

def recall_at_k(retrieved_sources, gold_titles, k):
    top_k = [Path(s).stem for s in retrieved_sources[:k]]
    hits = sum(1 for g in gold_titles
               if any(g.lower() in n.lower() or n.lower() in g.lower() for n in top_k))
    return hits / len(gold_titles) if gold_titles else 0

def benchmark(mem, samples, label, multihop=False):
    mem.query("warm up", top_k=1)
    r1, r2, ms = [], [], []
    for s in samples:
        q = s["question"]
        gold = list({f[0] for f in s["supporting_facts"]})
        t0 = time.time()
        if multihop:
            res = mem.query_multihop(q, top_k=5, hops=2, rerank=False)
        else:
            res = mem.query(q, top_k=5)
        ms.append((time.time()-t0)*1000)
        srcs = [r.source for r in res]
        r1.append(recall_at_k(srcs, gold, 1))
        r2.append(recall_at_k(srcs, gold, 2))
    print(f"{label:<22} R@1={np.mean(r1):.1%}  R@2={np.mean(r2):.1%}  avg={np.mean(ms):.0f}ms")
    return np.mean(r1), np.mean(r2)

if __name__ == "__main__":
    tmpdir = Path(tempfile.mkdtemp())
    hpq = tmpdir / "hotpotqa.json"
    download_hotpotqa(hpq)
    samples = load_samples(hpq, N_SAMPLES)
    build_corpus(samples, tmpdir)
    print(f"Loaded {len(samples)} multi-hop samples, {len(list(tmpdir.glob('*.md')))} docs\n")

    print(f"{'Mode':<22} {'Recall@1':>8}  {'Recall@2':>8}  {'Avg ms':>8}")
    print("-" * 55)

    # Baseline
    m1 = SemanticMemoryMultiHop(str(tmpdir),
         index_path=str(tmpdir/".idx_baseline.json"))
    m1.index()
    benchmark(m1, samples, "Single-hop (v2)")
    benchmark(m1, samples, "Multi-hop 2x (v2)", multihop=True)

    # V3 — all improvements
    print("\nLoading V3 (BGE-small model, downloading ~134MB first run)...")
    m3 = SemanticMemoryV3(str(tmpdir),
         index_path=str(tmpdir/".idx_v3.json"))
    m3.index()
    benchmark(m3, samples, "V3 (RRF+BGE+expand)")

    print(f"\nDataset: HotpotQA distractor dev · {N_SAMPLES} multi-hop questions")
    print("MacBook Air M4 · CPU-only · No vector DB · No LLM in retrieval loop")
