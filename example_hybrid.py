"""
Hybrid search demo — compare pure BM25 vs pure embeddings vs hybrid
"""
import tempfile
from pathlib import Path
from semantic_memory_v2 import SemanticMemory

# Create sample memory files
tmpdir = Path(tempfile.mkdtemp())
samples = {
    "stripe.md": "Set up Stripe webhook handler. Configured idempotency keys. Live keys added to Vercel env vars. Payment flow tested end-to-end.",
    "tailscale.md": "Installed Tailscale for remote access. VPN tunnel connects MacBook Air to work machine. SSH now works across networks.",
    "databricks.md": "Built PySpark ETL pipeline on Databricks. Bronze/silver/gold medallion architecture. Deployed on Azure with Unity Catalog.",
    "agents.md": "AI agent memory system. Semantic retrieval over daily notes. OpenClaw running as launchd daemon on macOS.",
    "homelab.md": "Mac Mini M4 32GB ordered. Planned rack: Lanberg 9U, TP-Link TL-SG108E switch, Pi 5 for AdGuard + Tailscale.",
}
for name, content in samples.items():
    (tmpdir / name).write_text(content)

mem = SemanticMemory(str(tmpdir))
mem.index()
print()

queries = ["payment setup", "remote network access", "data pipeline architecture"]

for q in queries:
    print(f"Query: '{q}'")
    print(f"  {'Mode':<20} {'Score':>6}  {'BM25':>6}  {'Embed':>6}  Text")
    print(f"  {'-'*70}")
    for mode, a in [("hybrid (α=0.5)", 0.5), ("pure BM25 (α=1.0)", 1.0), ("pure embed (α=0.0)", 0.0)]:
        r = mem.query(q, top_k=1, alpha=a)
        if r:
            print(f"  {mode:<20} {r[0].score:>6.3f}  {r[0].bm25_score:>6.3f}  {r[0].embedding_score:>6.3f}  {Path(r[0].source).name}: {r[0].text[:50]}...")
    print()
