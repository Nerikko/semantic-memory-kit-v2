"""
Multi-hop retrieval demo — parent docs + iterative retrieval
"""
import tempfile
from pathlib import Path
from semantic_memory_v2 import SemanticMemoryMultiHop

tmpdir = Path(tempfile.mkdtemp())

# Two related docs — multi-hop question requires both
docs = {
    "project_alpha.md": "Project Alpha is led by Sarah Chen. It uses a PySpark pipeline on Databricks. The team decided to use medallion architecture for the data lakehouse. Budget: €50,000.",
    "team_sarah.md": "Sarah Chen is a senior data engineer at Lenotis. She specializes in Azure Databricks and PySpark. She previously worked at a fintech company building real-time payment pipelines. Contact: sarah@lenotis.com",
    "budget_2026.md": "Q1 2026 budgets: Project Alpha €50k, Project Beta €30k, Infrastructure €20k. All projects require monthly reporting to CFO.",
    "stripe.md": "Stripe payment integration complete. Webhooks configured. Test mode verified with idempotency keys.",
}
for name, content in docs.items():
    (tmpdir / name).write_text(content)

mem = SemanticMemoryMultiHop(str(tmpdir))
mem.index()
print()

# This question requires connecting project_alpha.md + team_sarah.md
query = "What is the email of the person leading the Databricks project?"
print(f"Multi-hop query: '{query}'\n")

print("Single-hop (may miss the connection):")
for r in mem.query_with_parents(query, top_k=2, rerank=False):
    print(f"  [{r.score:.3f}] {Path(r.source).name}: {r.text[:80]}...")
    if r.parent_text != r.text:
        print(f"    (full doc attached: {len(r.parent_text)} chars)")

print("\nMulti-hop (2 rounds — finds Sarah's email):")
for r in mem.query_multihop(query, top_k=3, hops=2, rerank=False):
    print(f"  [{r.score:.3f}] {Path(r.source).name}: {r.text[:80]}...")
