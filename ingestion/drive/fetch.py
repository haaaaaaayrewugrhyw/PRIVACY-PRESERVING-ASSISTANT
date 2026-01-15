"""
fetch.py
--------
Google Drive fetch & change-detection layer.

This module is responsible ONLY for:
- Listing Drive files (if enabled)
- Downloading files safely
- Detecting content changes
- Updating ingestion_state

This module does NOT:
- embed text
- chunk text
- touch FAISS
- store embeddings
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
from typing import Dict, Iterable, List, Optional

from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseDownload

from ingestion.drive.auth import get_drive_service
from ingestion.index.metadata_store import MetadataStore
from ingestion.logs.logger import get_logger

LOGGER = get_logger("ingestion.drive.fetch")


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------

def compute_file_hash(path: str) -> str:
    """
    Compute SHA256 hash of a local file.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------
# Drive Fetcher
# ---------------------------------------------------------------------

class DriveFetcher:
    """
    Google Drive incremental fetcher.

    One instance per ingestion pipeline.
    """

    def __init__(
        self,
        *,
        local_root: str,
        metadata_store: MetadataStore,
        pipeline_version: str,
        supported_exts: Iterable[str],
        drive_folder_id: Optional[str] = None,
        chunk_size_mb: int = 10,
    ):
        self.local_root = local_root
        self.metadata_store = metadata_store
        self.pipeline_version = pipeline_version

        if not supported_exts:
            raise ValueError(
                "DriveFetcher requires a non-empty supported_exts iterable"
            )

        self.supported_exts = {e.lower() for e in supported_exts}
        self.drive_folder_id = drive_folder_id
        self.chunk_size = chunk_size_mb * 1024 * 1024

        os.makedirs(self.local_root, exist_ok=True)

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def sync(self, *, force: bool = False) -> List[Dict[str, str]]:
        """
        Sync Drive → local directory.

        If Drive is disabled, this function becomes a NO-OP
        and returns an empty ingest queue.
        """
        if self.drive_folder_id is None:
            LOGGER.info("DriveFetcher disabled (drive_folder_id=None)")
            return []

        service = get_drive_service()
        drive_files = self._list_drive_files(service)

        seen_source_ids = set()
        ingest_queue: List[Dict[str, str]] = []

        for f in drive_files:
            source_id = f["id"]
            seen_source_ids.add(source_id)

            state = self.metadata_store.get_ingestion_state(source_id)

            local_path = self._download_if_needed(service, f)
            if not local_path:
                continue

            file_hash = compute_file_hash(local_path)

            if (
                not force
                and state
                and state["last_seen_hash"] == file_hash
                and state["pipeline_version"] == self.pipeline_version
                and state["embed_status"] == "embedded"
            ):
                continue

            needs_ingest = (
                force
                or state is None
                or state["last_seen_hash"] != file_hash
                or state["pipeline_version"] != self.pipeline_version
            )

            self.metadata_store.update_ingestion_state(
                source_id=source_id,
                last_seen_hash=file_hash,
                last_ingested_hash=(
                    state["last_ingested_hash"] if state else None
                ),
                pipeline_version=self.pipeline_version,
                embed_status="pending" if needs_ingest else state["embed_status"],
                error_message=None,
            )

            if needs_ingest:
                ingest_queue.append({
                    "source_id": source_id,
                    "file_path": local_path,
                })

        # Handle deletions ONLY if Drive is enabled
        self._handle_deleted_files(seen_source_ids)

        return ingest_queue

    # -----------------------------------------------------------------
    # Drive listing
    # -----------------------------------------------------------------

    def _list_drive_files(self, service) -> List[Dict]:
        """
        List supported Drive files.
        """
        q = "trashed=false"
        if self.drive_folder_id:
            q = f"'{self.drive_folder_id}' in parents and trashed=false"

        files: List[Dict] = []
        page_token = None

        while True:
            res = service.files().list(
                q=q,
                fields="nextPageToken, files(id, name, modifiedTime, size)",
                pageToken=page_token,
            ).execute()

            for f in res.get("files", []):
                ext = os.path.splitext(f["name"].lower())[1]
                if ext in self.supported_exts:
                    files.append(f)

            page_token = res.get("nextPageToken")
            if not page_token:
                break

        LOGGER.info("Drive scan complete: %d supported files", len(files))
        return files

    # -----------------------------------------------------------------
    # Download logic
    # -----------------------------------------------------------------

    def _download_if_needed(self, service, file_meta: Dict) -> Optional[str]:
        """
        Download a Drive file if missing or changed.
        """
        source_id = file_meta["id"]
        name = file_meta["name"]

        ext = os.path.splitext(name.lower())[1]
        if ext not in self.supported_exts:
            return None

        local_dir = os.path.join(self.local_root, source_id)
        os.makedirs(local_dir, exist_ok=True)
        local_path = os.path.join(local_dir, name)
        tmp_path = f"{local_path}.part"

        state = self.metadata_store.get_ingestion_state(source_id)
        if state and os.path.exists(local_path):
            return local_path

        try:
            request = service.files().get_media(fileId=source_id)
            with open(tmp_path, "wb") as fh:
                downloader = MediaIoBaseDownload(
                    fh,
                    request,
                    chunksize=self.chunk_size,
                )
                done = False
                while not done:
                    _, done = downloader.next_chunk()

            shutil.move(tmp_path, local_path)
            LOGGER.info("Downloaded: %s", name)
            return local_path

        except HttpError as e:
            LOGGER.error("Drive download failed for %s: %s", name, e)
            time.sleep(2)
            return None

        except Exception as e:
            LOGGER.exception("Unexpected download error for %s", name)
            self.metadata_store.update_ingestion_state(
                source_id=source_id,
                embed_status="failed",
                error_message=str(e),
            )
            return None

        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    # -----------------------------------------------------------------
    # Deletion handling
    # -----------------------------------------------------------------

    def _handle_deleted_files(self, seen_source_ids: set):
        known_ids = self.metadata_store.list_all_source_ids()
        deleted = known_ids - seen_source_ids

        for source_id in deleted:
            LOGGER.info("Drive file deleted: %s", source_id)
            self.metadata_store.mark_deleted(source_id)
