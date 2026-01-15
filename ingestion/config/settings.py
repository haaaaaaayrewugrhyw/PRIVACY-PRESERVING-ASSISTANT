# drive_embedder/config/settings.py

import os

# ==============================================================
# 🔧 GOOGLE DRIVE CONFIGURATION
# ==============================================================

# 🚀 If you want to sync your ENTIRE Google Drive, leave this as None.
# If you want to limit to one folder, put that folder's ID here.
DRIVE_FOLDER_ID = None  # None means full-drive mode (root + all subfolders)

# ==============================================================
# 📁 LOCAL DIRECTORIES
# ==============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# All downloaded files will be stored here for local embedding.
LOCAL_DRIVE_DIR = os.path.join(BASE_DIR, "synced_drive")

# Ensure directory exists
os.makedirs(LOCAL_DRIVE_DIR, exist_ok=True)

# ==============================================================
# ⏱️ POLLING SETTINGS
# ==============================================================

# Interval between consecutive Drive sync checks (in seconds)
POLL_INTERVAL_SECONDS = 60  # every 1 minute

# ==============================================================
# 📄 SUPPORTED FILE EXTENSIONS
# ==============================================================

# Add or remove extensions as needed
SUPPORTED_EXTENSIONS = [
    ".txt", ".csv", ".pdf", ".docx",
    ".png", ".jpg", ".jpeg", ".tiff",
    ".mp3", ".wav",
    ".mp4", ".mov", ".mkv"
]

# ==============================================================
# 🧠 EMBEDDING MODEL SETTINGS
# ==============================================================

# Model used for generating vector embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# ==============================================================
# 💾 VECTOR STORE (FAISS) CONFIGURATION
# ==============================================================

FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss_index.index")
META_PATH = os.path.join(BASE_DIR, "faiss_meta.pkl")

# ==============================================================
# 🗂️ MANIFEST (For tracking last-modified timestamps)
# ==============================================================

MANIFEST_PATH = os.path.join(BASE_DIR, "drive_manifest.pkl")
