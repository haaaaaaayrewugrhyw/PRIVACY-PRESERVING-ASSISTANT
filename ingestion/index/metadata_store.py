"""
metadata_store.py
-----------------
SQLite-backed metadata store for ingestion.

SOURCE OF TRUTH for:
- documents
- chunks
- embeddings
- ingestion state

Design constraints:
- explicit transactions
- idempotent operations
- no FAISS logic
- no semantic logic
"""

from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional


# ---------------------------------------------------------------------
# MetadataStore
# ---------------------------------------------------------------------

class MetadataStore:
    """
    Thread-safe SQLite metadata store.

    One instance per process is recommended.
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self._lock = threading.RLock()
        self._ensure_parent_dir()
        self._init_db()
        self._init_schema()

    # -----------------------------------------------------------------
    # DB init helpers
    # -----------------------------------------------------------------

    def _ensure_parent_dir(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")

    @contextmanager
    def _get_connection(self):
        with self._lock:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # -----------------------------------------------------------------
    # Schema
    # -----------------------------------------------------------------

    def _init_schema(self):
        with self._get_connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS ingestion_metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    file_ext TEXT NOT NULL,
                    source TEXT NOT NULL,
                    source_id TEXT,
                    content_hash TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    size_bytes INTEGER,
                    created_at TIMESTAMP,
                    modified_at TIMESTAMP,
                    is_deleted INTEGER DEFAULT 0,
                    delete_reason TEXT,
                    UNIQUE(source, source_id)
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    token_count INTEGER,
                    chunk_hash TEXT NOT NULL,
                    FOREIGN KEY(doc_id) REFERENCES documents(doc_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS embeddings (
                    embedding_id TEXT PRIMARY KEY,
                    chunk_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    faiss_index TEXT NOT NULL,
                    vector_pos INTEGER NOT NULL,
                    FOREIGN KEY(chunk_id) REFERENCES chunks(chunk_id)
                        ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS ingestion_state (
                    source_id TEXT PRIMARY KEY,
                    last_seen_hash TEXT,
                    last_ingested_hash TEXT,
                    last_ingested_at TIMESTAMP,
                    pipeline_version TEXT,
                    embed_status TEXT CHECK (
                        embed_status IN ('pending','embedded','failed')
                    ),
                    error_message TEXT
                );
                """
            )

    # -----------------------------------------------------------------
    # Ingestion metadata (global KV)
    # -----------------------------------------------------------------

    def set_ingestion_metadata(self, key: str, value: str) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_metadata (key, value)
                VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (key, value),
            )

    def get_ingestion_metadata(self, key: str) -> Optional[str]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT value FROM ingestion_metadata WHERE key = ?",
                (key,),
            ).fetchone()
            return row["value"] if row else None

    # -----------------------------------------------------------------
    # Documents
    # -----------------------------------------------------------------

    def upsert_document(
        self,
        *,
        doc_id: str,
        file_path: str,
        file_name: str,
        file_ext: str,
        source: str,
        source_id: Optional[str],
        content_hash: str,
        doc_type: str,
        size_bytes: Optional[int],
        created_at: Optional[str],
        modified_at: Optional[str],
    ) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, file_path, file_name, file_ext,
                    source, source_id, content_hash, doc_type,
                    size_bytes, created_at, modified_at, is_deleted
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(source, source_id) DO UPDATE SET
                    file_path    = excluded.file_path,
                    file_name    = excluded.file_name,
                    file_ext     = excluded.file_ext,
                    content_hash = excluded.content_hash,
                    doc_type     = excluded.doc_type,
                    size_bytes   = excluded.size_bytes,
                    modified_at  = excluded.modified_at,
                    is_deleted   = 0
                """,
                (
                    doc_id,
                    file_path,
                    file_name,
                    file_ext,
                    source,
                    source_id,
                    content_hash,
                    doc_type,
                    size_bytes,
                    created_at,
                    modified_at,
                ),
            )

    def mark_document_deleted(
        self,
        *,
        source: str,
        source_id: str,
        reason: str = "source_deleted",
    ) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                UPDATE documents
                SET is_deleted = 1,
                    delete_reason = ?
                WHERE source = ? AND source_id = ?
                """,
                (reason, source, source_id),
            )

    # -----------------------------------------------------------------
    # Chunks
    # -----------------------------------------------------------------

    def delete_chunks_for_document(self, doc_id: str) -> None:
        with self._get_connection() as conn:
            conn.execute(
                "DELETE FROM chunks WHERE doc_id = ?",
                (doc_id,),
            )

    def insert_chunks(
        self,
        *,
        doc_id: str,
        chunks: List[Dict[str, Any]],
    ) -> None:
        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT INTO chunks (
                    chunk_id, doc_id, chunk_index,
                    chunk_text, token_count, chunk_hash
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    chunk_index = excluded.chunk_index,
                    chunk_text  = excluded.chunk_text,
                    token_count = excluded.token_count,
                    chunk_hash  = excluded.chunk_hash
                """,
                [
                    (
                        c["chunk_id"],
                        doc_id,
                        c["chunk_index"],
                        c["chunk_text"],
                        c.get("token_count"),
                        c["chunk_hash"],
                    )
                    for c in chunks
                ],
            )

    # -----------------------------------------------------------------
    # Embeddings
    # -----------------------------------------------------------------

    def insert_embeddings(
        self,
        *,
        embeddings: List[Dict[str, Any]],
    ) -> None:
        with self._get_connection() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (
                    embedding_id, chunk_id,
                    model_name, embedding_dim,
                    faiss_index, vector_pos
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        e["embedding_id"],
                        e["chunk_id"],
                        e["model_name"],
                        e["embedding_dim"],
                        e["faiss_index"],
                        e["vector_pos"],
                    )
                    for e in embeddings
                ],
            )

    # -----------------------------------------------------------------
    # Ingestion state
    # -----------------------------------------------------------------

    def update_ingestion_state(
        self,
        *,
        source_id: str,
        last_seen_hash: Optional[str],
        last_ingested_hash: Optional[str],
        pipeline_version: str,
        embed_status: str,
        error_message: Optional[str] = None,
    ) -> None:
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO ingestion_state (
                    source_id,
                    last_seen_hash,
                    last_ingested_hash,
                    last_ingested_at,
                    pipeline_version,
                    embed_status,
                    error_message
                )
                VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    last_seen_hash     = excluded.last_seen_hash,
                    last_ingested_hash = excluded.last_ingested_hash,
                    last_ingested_at   = CURRENT_TIMESTAMP,
                    pipeline_version   = excluded.pipeline_version,
                    embed_status       = excluded.embed_status,
                    error_message      = excluded.error_message
                """,
                (
                    source_id,
                    last_seen_hash,
                    last_ingested_hash,
                    pipeline_version,
                    embed_status,
                    error_message,
                ),
            )

    def get_ingestion_state(self, source_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM ingestion_state WHERE source_id = ?",
                (source_id,),
            ).fetchone()
            return dict(row) if row else None
