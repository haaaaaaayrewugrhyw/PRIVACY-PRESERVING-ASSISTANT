"""
state.py
--------
Ingestion manifest & state decision layer.

This module provides a thin abstraction over the metadata store
to decide:
- whether a source needs ingestion
- how to mark lifecycle transitions
- how to recover from failures

Design constraints:
- deterministic
- stateless (DB is the truth)
- no Drive / FAISS / embedding logic
"""

from __future__ import annotations

from typing import Dict, Optional

from ingestion.index.metadata_store import MetadataStore


# ---------------------------------------------------------------------
# IngestionState
# ---------------------------------------------------------------------

class IngestionState:
    """
    High-level ingestion state helper.

    Wraps MetadataStore to provide ingestion decision logic.
    """

    def __init__(
        self,
        *,
        metadata_store: MetadataStore,
        pipeline_version: str,
    ):
        self.metadata_store = metadata_store
        self.pipeline_version = pipeline_version

    # -----------------------------------------------------------------
    # Decision helpers
    # -----------------------------------------------------------------

    def needs_ingestion(
        self,
        *,
        source_id: str,
        content_hash: str,
    ) -> bool:
        """
        Determine whether a source needs ingestion.

        Conditions:
        - never ingested
        - previous failure
        - content hash changed
        - pipeline version changed
        """
        state = self.metadata_store.get_ingestion_state(source_id)

        if state is None:
            return True

        if state.get("embed_status") == "failed":
            return True

        if state.get("last_seen_hash") != content_hash:
            return True

        if state.get("pipeline_version") != self.pipeline_version:
            return True

        return False

    # -----------------------------------------------------------------
    # State transitions
    # -----------------------------------------------------------------

    def mark_pending(
        self,
        *,
        source_id: str,
        content_hash: str,
    ) -> None:
        """
        Mark a source as pending ingestion.
        """
        self.metadata_store.update_ingestion_state(
            source_id=source_id,
            last_seen_hash=content_hash,
            last_ingested_hash=None,
            pipeline_version=self.pipeline_version,
            embed_status="pending",
            error_message=None,
        )

    def mark_embedded(
        self,
        *,
        source_id: str,
        content_hash: str,
    ) -> None:
        """
        Mark a source as successfully ingested.
        """
        self.metadata_store.update_ingestion_state(
            source_id=source_id,
            last_seen_hash=content_hash,
            last_ingested_hash=content_hash,
            pipeline_version=self.pipeline_version,
            embed_status="embedded",
            error_message=None,
        )

    def mark_failed(
        self,
        *,
        source_id: str,
        content_hash: Optional[str],
        error_message: str,
    ) -> None:
        """
        Mark a source as failed.
        """
        self.metadata_store.update_ingestion_state(
            source_id=source_id,
            last_seen_hash=content_hash,
            last_ingested_hash=None,
            pipeline_version=self.pipeline_version,
            embed_status="failed",
            error_message=error_message,
        )

    # -----------------------------------------------------------------
    # Introspection
    # -----------------------------------------------------------------

    def get_state(self, source_id: str) -> Optional[Dict]:
        """
        Return raw ingestion_state row for inspection.
        """
        return self.metadata_store.get_ingestion_state(source_id)
