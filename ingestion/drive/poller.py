"""
poller.py
---------
Continuous Google Drive polling loop for ingestion.

Responsibilities:
- Periodically poll Google Drive
- Trigger incremental sync via DriveFetcher
- Gracefully handle shutdown
- NO ingestion logic inside (no parsing, chunking, embedding)

Design goals:
- Simple, predictable control flow
- Cooperative shutdown
- Safe for long-running background execution
"""

from __future__ import annotations

import threading
import time
from typing import Optional

from ingestion.drive.fetch import DriveFetcher
from ingestion.logs.logger import get_logger

LOGGER = get_logger("ingestion.drive.poller")


class DrivePoller:
    """
    Periodic Drive polling controller.
    """

    def __init__(
        self,
        *,
        fetcher: DriveFetcher,
        poll_interval_seconds: int = 60,
        stop_event: Optional[threading.Event] = None,
    ):
        self.fetcher = fetcher

        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")

        self.poll_interval_seconds = poll_interval_seconds
        self.stop_event = stop_event or threading.Event()

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def start(self):
        """
        Start polling loop (blocking).
        """
        LOGGER.info(
            "Starting Drive poller (interval=%ds)",
            self.poll_interval_seconds,
        )

        while not self.stop_event.is_set():
            try:
                self._poll_once()
            except Exception as e:
                LOGGER.error("Drive poller error: %s", e)
                # backoff on failure to avoid tight loop
                time.sleep(min(30, self.poll_interval_seconds))

            self._sleep_with_interrupt()

        LOGGER.info("Drive poller stopped")

    def stop(self):
        """
        Signal the poller to stop.
        """
        LOGGER.info("Stopping Drive poller")
        self.stop_event.set()

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _poll_once(self):
        """
        Execute a single poll cycle.

        NOTE:
        This method ONLY triggers fetch & state updates.
        Actual ingestion is handled by the ingestion orchestrator.
        """
        LOGGER.debug("Polling Drive for changes")

        ingest_queue = self.fetcher.sync()

        if ingest_queue:
            LOGGER.info(
                "Drive poll detected %d file(s) pending ingestion",
                len(ingest_queue),
            )
        else:
            LOGGER.debug("No Drive changes detected")

    def _sleep_with_interrupt(self):
        """
        Sleep in small increments to allow graceful shutdown.
        """
        slept = 0
        while slept < self.poll_interval_seconds:
            if self.stop_event.is_set():
                return
            time.sleep(1)
            slept += 1
