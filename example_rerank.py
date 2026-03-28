"""
Reranking demo — hybrid retrieval + cross-encoder reranking
"""
import tempfile
from pathlib import Path
from semantic_memory_v2 import SemanticMemoryWithRerank

tmpdir = Path(tempfile.mkdtemp())
samples = {
    "stripe.md": "Set up Stripe webhook handler. Configured idempotency keys. Live keys added to Vercel env vars. Payment flow tested end-to-end with test card.",
    "tailscale.md": "Installed Tailscale for remote access. VPN tunnel connects MacBook Air to work machine. SSH now works across different networks without port forwarding.",
    "databricks.md": "Built PySpark ETL pipeline on Databricks. Bronze/silver/gold medallion architecture. Deployed on Azure with Unity Catalog and cluster policies.",
    "agents.md": "AI agent memory system using semantic retrieval over daily notes. OpenClaw running as launchd daemon on macOS with Telegram bot integration.",
    "homelab.md": "Mac Mini M4 32GB ordered from Fnac Portugal. Planned rack: Lanberg 9U, TP-Link TL-SG108E switch, Raspberry Pi 5 for AdGuard Home and Tailscale exit node.",
}
for name, content in samples.items():
    (tmpdir / name).write_text(content)

mem = SemanticMemoryWithRerank(str(tmpdir), rerank_top_n=5)
mem.index()
print()

query = "how to connect to my home server remotely"
print(f"Query: '{query}'\n")

print("Without reranking (hybrid only):")
for r in mem.query(query, top_k=3, rerank=False):
    print(f"  [{r.score:.3f}] {Path(r.source).name}: {r.text[:70]}...")

print("\nWith cross-encoder reranking:")
for r in mem.query(query, top_k=3, rerank=True):
    print(f"  [{r.score:.3f}] {Path(r.source).name}: {r.text[:70]}...")
