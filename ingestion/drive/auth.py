"""
auth.py
-------
Google Drive authentication helper for ingestion.

Responsibilities:
- Handle OAuth authentication
- Persist and refresh tokens safely
- Return an authenticated Drive API client

Design goals:
- Explicit scopes
- Token reuse & refresh
- No ingestion logic
- No side effects beyond auth
"""

from __future__ import annotations

import os
import pickle
from typing import Optional

from google.auth.transport.requests import Request
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

from ingestion.logs.logger import get_logger

LOGGER = get_logger("ingestion.drive.auth")


# ---------------------------------------------------------------------
# Scopes
# ---------------------------------------------------------------------

READ_ONLY_SCOPES = [
    "https://www.googleapis.com/auth/drive.metadata.readonly",
    "https://www.googleapis.com/auth/drive.readonly",
]

FULL_ACCESS_SCOPES = [
    "https://www.googleapis.com/auth/drive",
]

# Toggle if exporting Google Docs / Sheets is needed
USE_FULL_ACCESS = True
SCOPES = FULL_ACCESS_SCOPES if USE_FULL_ACCESS else READ_ONLY_SCOPES


# ---------------------------------------------------------------------
# Credential paths
# ---------------------------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CREDENTIALS_PATH = os.path.join(BASE_DIR, "credentials.json")
TOKEN_PATH = os.path.join(BASE_DIR, "token.pickle")


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def get_drive_service():
    """
    Authenticate and return a Google Drive service client.

    Handles:
    - first-time OAuth flow
    - token refresh
    - token persistence
    """
    creds: Optional[object] = None

    # Load cached token if present
    if os.path.exists(TOKEN_PATH):
        try:
            with open(TOKEN_PATH, "rb") as f:
                creds = pickle.load(f)
                LOGGER.debug("Loaded existing Drive token")
        except Exception:
            LOGGER.warning("Token file corrupted, re-auth required")
            creds = None

    # Refresh or re-authenticate if needed
    if not creds or not getattr(creds, "valid", False):
        if creds and creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                LOGGER.info("Refreshed Drive access token")
            except Exception as e:
                LOGGER.error("Token refresh failed: %s", e)
                creds = None

        if not creds:
            if not os.path.exists(CREDENTIALS_PATH):
                raise FileNotFoundError(
                    "Missing credentials.json. "
                    "Download OAuth client credentials from Google Cloud Console."
                )

            LOGGER.info("Starting OAuth browser flow for Google Drive")
            flow = InstalledAppFlow.from_client_secrets_file(
                CREDENTIALS_PATH,
                SCOPES,
            )
            creds = flow.run_local_server(port=0)
            LOGGER.info("OAuth flow completed successfully")

        # Save token for reuse
        with open(TOKEN_PATH, "wb") as f:
            pickle.dump(creds, f)
            LOGGER.debug("Saved Drive token to disk")

    # Build Drive API client
    service = build(
        "drive",
        "v3",
        credentials=creds,
        cache_discovery=False,
    )
    return service


def verify_auth() -> bool:
    """
    Verify Drive authentication by fetching account info.
    """
    try:
        service = get_drive_service()
        about = service.about().get(fields="user(emailAddress)").execute()
        LOGGER.info("Authenticated Drive user: %s", about["user"]["emailAddress"])
        return True
    except Exception as e:
        LOGGER.error("Drive authentication failed: %s", e)
        return False
