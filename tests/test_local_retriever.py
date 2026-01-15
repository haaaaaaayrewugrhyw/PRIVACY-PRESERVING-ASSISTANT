# # import pytest
# # from typing import List, Dict

# # from retrieval_qa.retrieval.local_retriever import LocalRetriever


# # @pytest.fixture(scope="module")
# # def retriever() -> LocalRetriever:
# #     """
# #     Single LocalRetriever instance for PART 2 tests.
# #     """
# #     return LocalRetriever()


# # # ---------------------------------------------------------
# # # Core hydration behavior
# # # ---------------------------------------------------------

# # def test_retrieve_with_metadata_returns_list(retriever: LocalRetriever):
# #     results = retriever.retrieve_with_metadata(
# #         query="test",
# #         top_k=3,
# #     )
# #     assert isinstance(results, list)


# # def test_hydrated_result_structure(retriever: LocalRetriever):
# #     results = retriever.retrieve_with_metadata(
# #         query="test",
# #         top_k=3,
# #     )

# #     if not results:
# #         pytest.skip("No ingestion data available for hydration test")

# #     r = results[0]

# #     required_keys = {
# #         "doc_id",
# #         "chunk_id",
# #         "chunk_text",
# #         "file_path",
# #         "file_name",
# #         "doc_type",
# #         "score",
# #         "source",
# #         "faiss_index",
# #         "vector_pos",
# #     }

# #     assert required_keys.issubset(r.keys())


# # def test_scores_are_numeric(retriever: LocalRetriever):
# #     results = retriever.retrieve_with_metadata(
# #         query="test",
# #         top_k=5,
# #     )

# #     for r in results:
# #         assert isinstance(r["score"], float)


# # def test_source_is_local(retriever: LocalRetriever):
# #     results = retriever.retrieve_with_metadata(
# #         query="test",
# #         top_k=5,
# #     )

# #     for r in results:
# #         assert r["source"] == "local"


# # # ---------------------------------------------------------
# # # Robustness
# # # ---------------------------------------------------------

# # def test_unlikely_query_does_not_crash(retriever: LocalRetriever):
# #     results = retriever.retrieve_with_metadata(
# #         query="asdkjasdkjasdklqweqweqwe",
# #         top_k=5,
# #     )
# #     assert isinstance(results, list)


# # def test_missing_metadata_is_handled_gracefully(retriever: LocalRetriever):
# #     """
# #     Ensures missing SQLite rows never raise exceptions.
# #     """
# #     try:
# #         retriever.retrieve_with_metadata(
# #             query="random unlikely query",
# #             top_k=10,
# #         )
# #     except Exception as e:
# #         pytest.fail(f"Metadata hydration raised exception: {e}")


# # # ---------------------------------------------------------
# # # Determinism
# # # ---------------------------------------------------------

# # def test_hydration_is_deterministic(retriever: LocalRetriever):
# #     r1 = retriever.retrieve_with_metadata("test", top_k=5)
# #     r2 = retriever.retrieve_with_metadata("test", top_k=5)

# #     assert r1 == r2
# import pytest
# from retrieval_qa.retrieval.local_retriever import LocalRetriever


# @pytest.fixture(scope="module")
# def retriever():
#     """
#     Create LocalRetriever once for all tests.
#     Must not crash even if data is missing.
#     """
#     return LocalRetriever()


# def test_retrieve_returns_list(retriever):
#     results = retriever.retrieve("test query", top_k=5)
#     assert isinstance(results, list)


# def test_retrieve_schema_keys(retriever):
#     results = retriever.retrieve("resume", top_k=5)

#     if not results:
#         pytest.skip("No ingestion data available")

#     r = results[0]

#     REQUIRED_KEYS = {
#         "doc_id",
#         "chunk_id",
#         "chunk_text",
#         "file_path",
#         "file_name",
#         "doc_type",
#         "score",
#         "source",
#         "faiss_index",
#         "vector_pos",
#     }

#     assert REQUIRED_KEYS.issubset(r.keys())


# def test_scores_are_numeric(retriever):
#     results = retriever.retrieve("AI", top_k=5)

#     for r in results:
#         assert isinstance(r["score"], float)


# def test_source_is_local(retriever):
#     results = retriever.retrieve("anything", top_k=3)

#     for r in results:
#         assert r["source"] == "local"


# def test_does_not_crash_on_gibberish(retriever):
#     results = retriever.retrieve("asdfghjklqwerty", top_k=5)
#     assert isinstance(results, list)


# def test_deterministic_output(retriever):
#     q = "machine learning"
#     r1 = retriever.retrieve(q, top_k=5)
#     r2 = retriever.retrieve(q, top_k=5)

#     assert r1 == r2


# def test_file_paths_exist_if_present(retriever):
#     results = retriever.retrieve("resume", top_k=5)

#     for r in results:
#         assert isinstance(r["file_path"], str)
import pytest
from retrieval_qa.retrieval.local_retriever import LocalRetriever


@pytest.fixture(scope="module")
def retriever():
    return LocalRetriever()


def test_returns_list(retriever):
    res = retriever.retrieve_with_metadata("test", total_budget=5)
    assert isinstance(res, list)


def test_schema_keys(retriever):
    res = retriever.retrieve_with_metadata("test", total_budget=3)
    if not res:
        pytest.skip("No data available")
    r = res[0]
    for k in ["file_name", "file_path", "doc_type", "score", "source"]:
        assert k in r


def test_scores_are_normalized(retriever):
    res = retriever.retrieve_with_metadata("test", total_budget=5)
    for r in res:
        assert 0.0 <= r["score"] <= 1.0


def test_source_is_local(retriever):
    res = retriever.retrieve_with_metadata("test", total_budget=5)
    for r in res:
        assert r["source"] == "local"


def test_deterministic(retriever):
    r1 = retriever.retrieve_with_metadata("transformer", total_budget=5)
    r2 = retriever.retrieve_with_metadata("transformer", total_budget=5)
    assert r1 == r2


def test_no_crash_on_gibberish(retriever):
    retriever.retrieve_with_metadata("asdfghjkl", total_budget=5)
