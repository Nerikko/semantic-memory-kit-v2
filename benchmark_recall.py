"""
Recall@K benchmark — tests retrieval accuracy against ground truth.
Compares: BM25-only, embeddings-only, hybrid v2
"""
import time, tempfile, numpy as np
from pathlib import Path
from semantic_memory_v2 import SemanticMemory

# Ground truth dataset: (query, expected_source_file)
GROUND_TRUTH = [
    ("Stripe payment webhook setup",           "stripe.md"),
    ("configure idempotency keys",             "stripe.md"),
    ("payment flow testing",                   "stripe.md"),
    ("remote access VPN tunnel",               "tailscale.md"),
    ("SSH across different networks",          "tailscale.md"),
    ("connect to home server remotely",        "tailscale.md"),
    ("PySpark ETL medallion architecture",     "databricks.md"),
    ("bronze silver gold data lakehouse",      "databricks.md"),
    ("Azure Unity Catalog cluster policies",   "databricks.md"),
    ("async coroutine event loop Python",      "python.md"),
    ("concurrent programming asyncio",         "python.md"),
    ("non-blocking IO patterns",               "python.md"),
    ("Docker container volume networking",     "docker.md"),
    ("container orchestration deployment",     "docker.md"),
    ("microservice isolation Docker",          "docker.md"),
    ("local LLM inference Apple Silicon",      "homelab.md"),
    ("Mac Mini Ollama model serving",          "homelab.md"),
    ("home server rack setup Pi",              "homelab.md"),
    ("GitHub Actions CI pipeline matrix",      "github.md"),
    ("automated testing build workflow",       "github.md"),
    ("FastAPI endpoint Pydantic validation",   "api.md"),
    ("REST API async routes OpenAPI",          "api.md"),
    ("Redis cache pub sub messaging",          "redis.md"),
    ("high traffic caching strategy TTL",      "redis.md"),
    ("PostgreSQL index query optimization",    "postgres.md"),
    ("EXPLAIN ANALYZE slow query tuning",      "postgres.md"),
]

CORPUS = {
    "stripe.md":     "Stripe webhook handler configured with idempotency keys. Live Stripe keys added to Vercel env vars. Full payment flow tested end-to-end with test card. Stripe checkout session verified via /api/verify-purchase endpoint.",
    "tailscale.md":  "Tailscale installed for remote access. VPN tunnel connects MacBook Air M4 to work machine across different networks. SSH now works without port forwarding. Tailscale also planned for Pi 5 exit node in homelab.",
    "databricks.md": "PySpark ETL pipeline built on Databricks with medallion architecture. Bronze layer ingests raw data, silver cleanses and deduplicates, gold is business-ready. Deployed on Azure with Unity Catalog and cluster policies for governance.",
    "python.md":     "Python asyncio event loop and coroutine patterns for concurrent programming. Non-blocking IO with async/await. Task groups and gather for parallel execution. Avoiding blocking calls in async context.",
    "docker.md":     "Docker container networking with bridge and overlay networks. Volume mounting for persistent storage. Container isolation for microservices. Multi-stage builds to reduce image size. Orchestration with Compose.",
    "homelab.md":    "Mac Mini M4 32GB 512GB ordered from Fnac Portugal. Running Ollama for local LLM inference on Apple Silicon. Planned rack: Lanberg 9U, TP-Link switch, Raspberry Pi 5 for AdGuard Home and Tailscale exit node.",
    "github.md":     "GitHub Actions CI/CD pipeline with matrix builds for Python 3.9-3.12. Automated testing on pull requests. Workflow permissions for write access. Cache pip dependencies between runs for speed.",
    "api.md":        "FastAPI REST API with Pydantic validation on all request/response models. Async route handlers for non-blocking IO. OpenAPI docs auto-generated. Dependency injection for database sessions.",
    "redis.md":      "Redis caching strategy for high traffic applications. TTL-based expiry for session data. Pub/sub for real-time messaging between services. Pipeline batching for throughput. Avoiding cache stampede with locks.",
    "postgres.md":   "PostgreSQL query optimization with B-tree and GIN indexes. EXPLAIN ANALYZE to diagnose slow queries. Partial indexes for filtered queries. Connection pooling with PgBouncer. Vacuuming strategy for write-heavy tables.",
}

def run_benchmark(tmpdir):
    results = {}

    for mode, alpha in [("BM25 only", 1.0), ("Embeddings only", 0.0), ("Hybrid v2", 0.5)]:
        mem = SemanticMemory(str(tmpdir), alpha=alpha,
                             index_path=str(tmpdir / f".index_{mode.replace(' ','_')}.json"))
        mem.index()
        # warm up
        mem.query("test", top_k=1)

        hits_at_1, hits_at_3, hits_at_5 = 0, 0, 0
        latencies = []

        for query, expected_file in GROUND_TRUTH:
            t0 = time.time()
            top5 = mem.query(query, top_k=5, min_score=0.0)
            latencies.append((time.time() - t0) * 1000)
            sources = [Path(r.source).name for r in top5]
            if sources[:1] and sources[0] == expected_file: hits_at_1 += 1
            if expected_file in sources[:3]: hits_at_3 += 1
            if expected_file in sources[:5]: hits_at_5 += 1

        n = len(GROUND_TRUTH)
        results[mode] = {
            "recall@1": hits_at_1 / n,
            "recall@3": hits_at_3 / n,
            "recall@5": hits_at_5 / n,
            "avg_ms":   np.mean(latencies),
        }
        print(f"{mode}: R@1={hits_at_1/n:.0%} R@3={hits_at_3/n:.0%} R@5={hits_at_5/n:.0%} avg={np.mean(latencies):.0f}ms")

    return results

if __name__ == "__main__":
    tmpdir = Path(tempfile.mkdtemp())
    for fname, content in CORPUS.items():
        (tmpdir / fname).write_text(content)

    print("Running recall benchmark...\n")
    results = run_benchmark(tmpdir)

    print("\n--- Summary ---")
    print(f"{'Mode':<20} {'Recall@1':>9} {'Recall@3':>9} {'Recall@5':>9} {'Avg ms':>8}")
    print("-" * 60)
    for mode, r in results.items():
        print(f"{mode:<20} {r['recall@1']:>9.0%} {r['recall@3']:>9.0%} {r['recall@5']:>9.0%} {r['avg_ms']:>8.1f}")
