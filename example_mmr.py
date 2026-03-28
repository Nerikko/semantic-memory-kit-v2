"""
MMR + metadata filter demo
"""
import tempfile
from pathlib import Path
from semantic_memory_v2 import SemanticMemoryFull

tmpdir = Path(tempfile.mkdtemp())
(tmpdir / "memory").mkdir()

# Multiple files on similar topics (tests MMR diversity)
files = {
    "memory/stripe1.md": "Stripe webhook configured. Using idempotency keys for safety.",
    "memory/stripe2.md": "Stripe payment link created. DATIS10 promo code active, 20 redemptions max.",
    "memory/stripe3.md": "Stripe payout enabled. Bank account linked. Identity verification complete.",
    "memory/tailscale.md": "Tailscale installed for remote access. SSH across networks working.",
    "memory/homelab.md": "Mac Mini M4 32GB ordered. Pi 5 for AdGuard and Tailscale exit node.",
}
for name, content in files.items():
    (tmpdir / name).write_text(content)

mem = SemanticMemoryFull(str(tmpdir), rerank_top_n=10)
mem.index()
print()

query = "Stripe setup"
print(f"Query: '{query}'\n")

print("Without MMR (top 3 — may be redundant):")
for r in mem.query(query, top_k=3, rerank=False, mmr=False):
    print(f"  {Path(r.source).name}: {r.text[:60]}...")

print("\nWith MMR (top 3 — diverse results):")
for r in mem.query(query, top_k=3, rerank=False, mmr=True, mmr_lambda=0.5):
    print(f"  {Path(r.source).name}: {r.text[:60]}...")

print("\nWith source_filter='memory/' (only memory files):")
for r in mem.query(query, top_k=3, rerank=False, source_filter="memory/"):
    print(f"  {Path(r.source).name}: {r.text[:60]}...")
