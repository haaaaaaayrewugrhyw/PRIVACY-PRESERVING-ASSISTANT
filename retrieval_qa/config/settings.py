"""
retrieval_qa/config/settings.py
--------------------------------

Unified configuration manager for the retrieval_qa subsystem.

==========================
SINGLE SOURCE OF TRUTH
==========================

    global.data_path

This MUST point to the root directory produced by
the ingestion pipeline.

==========================
EXPECTED DIRECTORY LAYOUT
==========================

<data_path>/
├── faiss/
│   ├── document.faiss
│   ├── note.faiss
│   ├── media.faiss
│   └── ...
└── db/
    └── metadata.sqlite

==========================
DESIGN GUARANTEES
==========================

• FAISS stores vectors ONLY
• SQLite stores ALL metadata
• No JSON / PKL metadata files
• No index routing in config
• No ingestion logic in retrieval
"""

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, validator

from retrieval_qa.utils.logger import get_logger

logger = get_logger(__name__)


# ============================================================
# Logging
# ============================================================

class LoggingConfig(BaseModel):
    level: str = Field(default="INFO")
    log_file: Optional[str] = None


# ============================================================
# Retrieval Settings
# ============================================================

class RetrievalSettings(BaseModel):
    """
    Retrieval configuration.

    NOTE:
    -----
    index_path and metadata_path are LEGACY and unused.
    They exist only for backward compatibility.
    """

    # ---------- LEGACY (DO NOT USE) ----------
    index_path: Optional[str] = None
    metadata_path: Optional[str] = None

    # ---------- ACTIVE ----------
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )

    top_k_local: int = Field(default=5, ge=1)
    top_k_global: int = Field(default=5, ge=1)

    enable_cache: bool = Field(default=True)
    cache_dir: Optional[str] = Field(default="./cache")


# ============================================================
# Fusion Settings
# ============================================================

class FusionSettings(BaseModel):
    weight_local: float = Field(default=0.6, ge=0.0, le=1.0)
    weight_global: float = Field(default=0.4, ge=0.0, le=1.0)
    normalize_weights: bool = Field(default=True)


# ============================================================
# Global Config (CRITICAL)
# ============================================================

class GlobalConfig(BaseModel):
    """
    Global retrieval configuration.

    `data_path` MUST point to:

        data/
          ├── faiss/
          └── db/
    """

    logging: LoggingConfig
    retrieval: RetrievalSettings
    fusion: FusionSettings

    data_path: str = Field(
        default="data",
        description="Root directory for ingestion output"
    )

    @validator("data_path")
    def validate_data_path(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("global.data_path must not be empty")
        return v


# ============================================================
# Model Config
# ============================================================

class ModelSettings(BaseModel):
    model_name: str
    embedding_model: str

    max_context_tokens: int = Field(default=4096)
    temperature: float = Field(default=0.7)

    use_gpu: bool = Field(default=False)
    device: Optional[str] = Field(default="cpu")

    @validator("device", always=True)
    def resolve_device(cls, v, values):
        return "cuda" if values.get("use_gpu") else "cpu"


class ModelConfig(BaseModel):
    llm: ModelSettings


# ============================================================
# Config Loader (Singleton)
# ============================================================

class Config:
    """
    Central configuration singleton.
    """

    def __init__(self):
        self.root_dir = Path(__file__).resolve().parents[2]
        self.config_dir = self.root_dir / "config"

        self.global_cfg_path = self.config_dir / "global_config.yaml"
        self.model_cfg_path = self.config_dir / "model_config.yaml"

        self.global_config: Optional[GlobalConfig] = None
        self.model_config: Optional[ModelConfig] = None

        self.load_all()

    # --------------------------------------------------------
    def _load_yaml(self, path: Path) -> dict:
        if not path.exists():
            logger.warning("⚠️ Config file not found: %s", path)
            return {}

        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    # --------------------------------------------------------
    def load_all(self) -> None:
        global_raw = self._load_yaml(self.global_cfg_path)
        model_raw = self._load_yaml(self.model_cfg_path)

        self.global_config = GlobalConfig(**global_raw)
        self.model_config = ModelConfig(**model_raw)

        logger.info("✅ retrieval_qa configuration loaded")
        logger.info("📂 data_path: %s", self.global_config.data_path)

    # --------------------------------------------------------
    @property
    def global_(self) -> GlobalConfig:
        return self.global_config

    @property
    def model(self) -> ModelConfig:
        return self.model_config

    # --------------------------------------------------------
    def reload(self) -> None:
        logger.info("🔄 Reloading retrieval_qa configuration")
        self.load_all()


# ============================================================
# Singleton
# ============================================================

config = Config()
