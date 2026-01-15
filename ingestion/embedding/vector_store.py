import os
import pickle
import faiss
import numpy as np
from typing import List, Dict

from ..logs.logger import get_logger

logger = get_logger()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_DIR = os.path.join(BASE_DIR, "faiss_indexes")
META_DIR = os.path.join(BASE_DIR, "faiss_metadata")

os.makedirs(FAISS_DIR, exist_ok=True)
os.makedirs(META_DIR, exist_ok=True)


# ----------------------------------------------------
# PATH HELPERS
# ----------------------------------------------------
def _index_path(doc_type: str) -> str:
    return os.path.join(FAISS_DIR, f"{doc_type}.index")


def _meta_path(doc_type: str) -> str:
    return os.path.join(META_DIR, f"{doc_type}.pkl")


def _safe_doc_type(doc_type):
    return doc_type if isinstance(doc_type, str) else "document"


# ----------------------------------------------------
# LOAD / SAVE (ATOMIC)
# ----------------------------------------------------
def _load_metadata(doc_type: str) -> List[Dict]:
    path = _meta_path(doc_type)
    if not os.path.exists(path):
        return []
    try:
        with open(path, "rb") as f:
            meta = pickle.load(f)
            return meta if isinstance(meta, list) else []
    except Exception as e:
        logger.error(f"❌ Metadata load failed ({doc_type}): {e}")
        return []


def _save_metadata(doc_type: str, metadata: List[Dict]):
    with open(_meta_path(doc_type), "wb") as f:
        pickle.dump(metadata, f)
    logger.info(f"💾 Saved {len(metadata)} metadata entries for '{doc_type}'")


# ----------------------------------------------------
# FAISS INDEX
# ----------------------------------------------------
def _create_index(dim: int) -> faiss.Index:
    return faiss.IndexFlatIP(dim)


def init_index_if_missing(dim: int, doc_type: str) -> faiss.Index:
    doc_type = _safe_doc_type(doc_type)
    idx_path = _index_path(doc_type)

    if os.path.exists(idx_path):
        index = faiss.read_index(idx_path)
        if index.d != dim:
            logger.warning(
                f"⚠️ Dim mismatch for '{doc_type}' "
                f"(expected {index.d}, got {dim}) — rebuilding"
            )
        else:
            return index

    logger.info(f"🆕 Creating fresh index for '{doc_type}'")
    return _create_index(dim)


# ----------------------------------------------------
# DEDUP CHECK (STABLE)
# ----------------------------------------------------
def is_file_already_indexed(file_path: str, doc_type: str) -> bool:
    metadata = _load_metadata(doc_type)
    return any(m.get("file_path") == file_path for m in metadata)


# ----------------------------------------------------
# SAFE REBUILD
# ----------------------------------------------------
def _rebuild_index(
    embeddings: np.ndarray,
    metadata: List[Dict],
    dim: int
) -> faiss.Index:
    index = _create_index(dim)
    if embeddings.size:
        index.add(embeddings.astype("float32"))
    return index


# ----------------------------------------------------
# ADD EMBEDDINGS
# ----------------------------------------------------
def add_embeddings_to_index(
    embeddings: np.ndarray,
    meta_entries: List[Dict],
):
    if embeddings.ndim != 2 or not meta_entries:
        return

    doc_type = _safe_doc_type(meta_entries[0].get("doc_type"))
    dim = embeddings.shape[1]

    index = init_index_if_missing(dim, doc_type)
    metadata = _load_metadata(doc_type)

    assert index.ntotal == len(metadata), (
        f"Index/metadata mismatch for '{doc_type}'"
    )

    file_path = meta_entries[0].get("file_path")

    keep_meta = []
    keep_vecs = []

    if metadata:
        xb = faiss.vector_to_array(index.reconstruct_n(0, index.ntotal))
        xb = xb.reshape(index.ntotal, dim)

        for i, m in enumerate(metadata):
            if m.get("file_path") != file_path:
                keep_meta.append(m)
                keep_vecs.append(xb[i])

    # rebuild index
    if keep_vecs:
        index = _rebuild_index(np.vstack(keep_vecs), keep_meta, dim)
    else:
        index = _create_index(dim)

    index.add(embeddings.astype("float32"))
    metadata = keep_meta + meta_entries

    faiss.write_index(index, _index_path(doc_type))
    _save_metadata(doc_type, metadata)

    logger.info(
        f"✅ Indexed {len(meta_entries)} chunks "
        f"(total={index.ntotal}) for '{doc_type}'"
    )


# ----------------------------------------------------
# SEARCH
# ----------------------------------------------------
def search(
    query_embedding: np.ndarray,
    top_k: int,
    doc_type: str,
) -> List[Dict]:

    doc_type = _safe_doc_type(doc_type)

    if query_embedding.ndim == 1:
        query_embedding = query_embedding.reshape(1, -1)

    index = init_index_if_missing(query_embedding.shape[1], doc_type)
    metadata = _load_metadata(doc_type)

    if index.ntotal == 0 or not metadata:
        return []

    assert index.ntotal == len(metadata), (
        f"Index/metadata mismatch during search ({doc_type})"
    )

    scores, indices = index.search(query_embedding.astype("float32"), top_k)

    results = []
    for idx, score in zip(indices[0], scores[0]):
        if idx < 0:
            continue
        entry = metadata[idx].copy()
        entry["score"] = float(score)
        entry["doc_type"] = doc_type
        results.append(entry)

    return results
