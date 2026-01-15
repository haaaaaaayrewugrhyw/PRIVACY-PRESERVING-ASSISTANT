"""
main.py
-------
Primary orchestration entry point for ingestion.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import traceback

from ingestion.drive.fetch import DriveFetcher
from ingestion.parsers.unified_parser import extract_text

from ingestion.semantic.analyzer import analyze_text
from ingestion.semantic.classifier import classify_analysis
from ingestion.gating.decision import decide_gating_tier

from ingestion.chunking.strategies import decide_chunking_strategy
from ingestion.chunking.chunker import chunk_text

from ingestion.embedding.router import route_embedding
from ingestion.embedding.embedder import Embedder

from ingestion.index.vector_index import VectorIndex
from ingestion.index.metadata_store import MetadataStore

from ingestion.manifest.state import IngestionState


# ---------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------

PIPELINE_VERSION = "v1-ingestion"
DEFAULT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SUPPORTED_EXTENSIONS = {
    ".txt", ".pdf", ".docx", ".csv",
    ".png", ".jpg", ".jpeg", ".tiff",
    ".mp3", ".wav",
    ".mp4", ".mov", ".mkv",
}


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def infer_modality(file_path: str) -> str:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in {".png", ".jpg", ".jpeg", ".tiff"}:
        return "image"
    if ext in {".mp3", ".wav"}:
        return "audio"
    if ext in {".mp4", ".mov", ".mkv"}:
        return "video"
    return "text"


def stable_doc_id(source_id: str) -> str:
    return hashlib.sha256(f"source::{source_id}".encode()).hexdigest()


# ---------------------------------------------------------------------
# Ingestion Pipeline
# ---------------------------------------------------------------------

class IngestionPipeline:
    def __init__(
        self,
        *,
        local_drive_root: str,
        db_path: str,
        faiss_dir: str,
        embedding_model: str = DEFAULT_EMBED_MODEL,
        drive_folder_id: str | None = None,
    ):
        self.local_drive_root = local_drive_root

        self.metadata = MetadataStore(db_path)
        self.vector_index = VectorIndex(base_dir=faiss_dir)
        self.embedder = Embedder(model_name=embedding_model)

        self.state = IngestionState(
            metadata_store=self.metadata,
            pipeline_version=PIPELINE_VERSION,
        )

        self.fetcher = None
        if drive_folder_id is not None:
            self.fetcher = DriveFetcher(
                local_root=local_drive_root,
                metadata_store=self.metadata,
                pipeline_version=PIPELINE_VERSION,
                supported_exts=SUPPORTED_EXTENSIONS,
                drive_folder_id=drive_folder_id,
            )

        self.metadata.set_ingestion_metadata("pipeline_version", PIPELINE_VERSION)
        self.metadata.set_ingestion_metadata("embedding_model", embedding_model)

    # -----------------------------------------------------------------

    def run(self):
        if self.fetcher:
            ingest_queue = self.fetcher.sync()
        else:
            ingest_queue = self._local_ingest_queue()

        for item in ingest_queue:
            try:
                self._ingest_file(
                    source_id=item["source_id"],
                    file_path=item["file_path"],
                )
            except Exception:
                traceback.print_exc()
                self.state.mark_failed(
                    source_id=item["source_id"],
                    content_hash=None,
                    error_message="ingestion_exception",
                )

    # -----------------------------------------------------------------

    def _local_ingest_queue(self):
        queue = []
        for root, _, files in os.walk(self.local_drive_root):
            for name in files:
                ext = os.path.splitext(name)[1].lower()
                if ext in SUPPORTED_EXTENSIONS:
                    path = os.path.join(root, name)
                    queue.append({
                        "source_id": path,
                        "file_path": path,
                    })
        return queue

    # -----------------------------------------------------------------

    def _ingest_file(self, *, source_id: str, file_path: str):
        modality = infer_modality(file_path)

        text = extract_text(file_path)
        if not text.strip():
            self.state.mark_failed(source_id, None, "empty_extraction")
            return

        content_hash = sha256_text(text)

        if not self.state.needs_ingestion(source_id, content_hash):
            return

        self.state.mark_pending(source_id, content_hash)

        analysis = analyze_text(text)
        classification = classify_analysis(analysis)
        gating_tier = decide_gating_tier(analysis, classification)

        strategy = decide_chunking_strategy(
            modality=modality,
            gating_tier=gating_tier,
            classification=classification,
        )

        chunks = chunk_text(text=text, strategy=strategy)
        if not chunks:
            self.state.mark_failed(source_id, content_hash, "no_chunks")
            return

        doc_id = stable_doc_id(source_id)

        self.metadata.delete_chunks_for_document(doc_id)

        self.metadata.upsert_document(
            doc_id=doc_id,
            file_path=file_path,
            file_name=os.path.basename(file_path),
            file_ext=os.path.splitext(file_path)[1],
            source="local",
            source_id=source_id,
            content_hash=content_hash,
            doc_type=modality,
            size_bytes=os.path.getsize(file_path),
            created_at=None,
            modified_at=None,
        )

        chunk_records = []
        embedding_records = []

        for i, chunk in enumerate(chunks):
            route = route_embedding(modality, gating_tier, classification)

            chunk_id = f"{doc_id}_c{i}"

            chunk_records.append({
                "chunk_id": chunk_id,
                "chunk_index": i,
                "chunk_text": chunk["chunk_text"],
                "token_count": chunk["token_count"],
                "chunk_hash": chunk["chunk_hash"],
            })

            if not route["embed"]:
                continue

            vector = self.embedder.embed_text(chunk["chunk_text"]).reshape(1, -1)
            pos = self.vector_index.add_vectors(
                index_name=route["index_name"],
                vectors=vector,
            )[0]

            embedding_records.append({
                "embedding_id": f"{chunk_id}_e",
                "chunk_id": chunk_id,
                "model_name": self.embedder.model_name,
                "embedding_dim": vector.shape[1],
                "faiss_index": route["index_name"],
                "vector_pos": pos,
            })

        self.metadata.insert_chunks(doc_id=doc_id, chunks=chunk_records)
        if embedding_records:
            self.metadata.insert_embeddings(embeddings=embedding_records)

        self.state.mark_embedded(source_id, content_hash)


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive-root", required=True)
    parser.add_argument("--db-path", required=True)
    parser.add_argument("--faiss-dir", required=True)
    parser.add_argument("--drive-folder-id", default=None)

    args = parser.parse_args()

    pipeline = IngestionPipeline(
        local_drive_root=args.drive_root,
        db_path=args.db_path,
        faiss_dir=args.faiss_dir,
        drive_folder_id=args.drive_folder_id,
    )

    pipeline.run()


if __name__ == "__main__":
    main()
