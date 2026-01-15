# tests/test_fusion_flow.py
from retrieval_qa.orchestrator import Orchestrator

def test_fusion_weights():
    orch = Orchestrator()
    query = "blockchain healthcare privacy"
    
    local = orch.local_retriever.retrieve(query, top_k=3)
    global_res = orch.global_retriever.retrieve(query, num_results=3, summarize=True)
    global_docs = global_res.get("documents", [])

    local_norm, global_norm = orch.adapter.combine_retriever_outputs(local, global_docs)
    fused = orch.weighter.fuse(query, local_norm, global_norm)

    print("\n--- Fusion Debug ---")
    for d in fused[:5]:
        print(f"[{d.get('side')}] {d.get('title')} | local={d.get('local_score',0):.4f} "
              f"global={d.get('global_score',0):.4f} → final={d.get('final_score',0):.4f}")

    assert isinstance(fused, list)
    assert len(fused) > 0, "No fused documents produced"
