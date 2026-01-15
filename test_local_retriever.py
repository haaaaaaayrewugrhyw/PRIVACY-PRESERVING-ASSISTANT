import os
import sys
from pathlib import Path

# ----------------------------------------------------
# 1️⃣ Ensure project root in PYTHONPATH
# ----------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ----------------------------------------------------
# 2️⃣ Import LocalRetriever
# ----------------------------------------------------
from retrieval_qa.retrieval.local_retriever import LocalRetriever

# ----------------------------------------------------
# 3️⃣ Initialize retriever
# ----------------------------------------------------
print("\n🔹 Initializing LocalRetriever...\n")
lr = LocalRetriever()

# ----------------------------------------------------
# 4️⃣ Inspect loaded indexes
# ----------------------------------------------------
print("\n🔹 Loaded FAISS Indexes:")
lr.preview_indexes()

# ----------------------------------------------------
# 5️⃣ Test queries
# ----------------------------------------------------
queries = [
    "project pdf",
    "resume",
    "integral applications",
    "my videos",
]

for q in queries:
    print("\n" + "=" * 70)
    print(f"🔍 QUERY: {q}")
    print("=" * 70)

    results = lr.retrieve(q, top_k=3)

    if not results:
        print("❌ No results found")
        continue

    for i, r in enumerate(results, 1):
        print(f"\nResult {i}:")
        print(f"  Title     : {r.get('title')}")
        print(f"  Doc Type  : {r.get('doc_type')}")
        print(f"  Score     : {r.get('score'):.4f}")
        print(f"  File Path : {r.get('file_path')}")
        snippet = (r.get('snippet') or "").replace("\n", " ")
        print(f"  Snippet   : {snippet[:300]}...")

print("\n✅ Manual LocalRetriever test completed.")
