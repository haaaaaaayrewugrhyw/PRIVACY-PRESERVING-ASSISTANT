-- ============================================================
-- Ingestion Schema (Source of Truth)
-- Database: SQLite
-- Purpose : Privacy-preserving ingestion metadata store
-- ============================================================

PRAGMA foreign_keys = ON;

-- ------------------------------------------------------------
-- Table: ingestion_metadata
-- Global key-value store for ingestion configuration
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ingestion_metadata (
    key             TEXT PRIMARY KEY,
    value           TEXT NOT NULL,
    updated_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Example keys:
-- pipeline_version
-- embedding_model
-- chunking_strategy


-- ------------------------------------------------------------
-- Table: documents
-- One row per logical document (source file)
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    doc_id          TEXT PRIMARY KEY,
    file_path       TEXT NOT NULL,
    file_name       TEXT NOT NULL,
    file_ext        TEXT NOT NULL,

    source          TEXT NOT NULL,        -- e.g. "google_drive"
    source_id       TEXT,                 -- external source ID

    content_hash    TEXT NOT NULL,
    doc_type        TEXT NOT NULL,        -- text, image, video, audio, code

    size_bytes      INTEGER,
    created_at      TIMESTAMP,
    modified_at     TIMESTAMP,

    is_deleted      INTEGER DEFAULT 0,
    delete_reason   TEXT,

    UNIQUE(source, source_id)
);

CREATE INDEX IF NOT EXISTS idx_documents_path
    ON documents(file_path);

CREATE INDEX IF NOT EXISTS idx_documents_hash
    ON documents(content_hash);

CREATE INDEX IF NOT EXISTS idx_documents_type
    ON documents(doc_type);


-- ------------------------------------------------------------
-- Table: chunks
-- One row per chunked representation
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id        TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL,

    chunk_index     INTEGER NOT NULL,
    chunk_text      TEXT NOT NULL,
    token_count     INTEGER,
    chunk_hash      TEXT NOT NULL,

    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (doc_id)
        REFERENCES documents(doc_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc
    ON chunks(doc_id);

CREATE INDEX IF NOT EXISTS idx_chunks_hash
    ON chunks(chunk_hash);


-- ------------------------------------------------------------
-- Table: embeddings
-- One row per embedding vector
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS embeddings (
    embedding_id    TEXT PRIMARY KEY,
    chunk_id        TEXT NOT NULL,

    model_name      TEXT NOT NULL,
    embedding_dim   INTEGER NOT NULL,

    faiss_index     TEXT NOT NULL,     -- logical index name
    vector_pos      INTEGER NOT NULL,  -- position inside FAISS index

    created_at      TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

    FOREIGN KEY (chunk_id)
        REFERENCES chunks(chunk_id)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_embeddings_chunk
    ON embeddings(chunk_id);

CREATE INDEX IF NOT EXISTS idx_embeddings_model
    ON embeddings(model_name);


-- ------------------------------------------------------------
-- Table: ingestion_state
-- Tracks per-source ingestion lifecycle
-- ------------------------------------------------------------
CREATE TABLE IF NOT EXISTS ingestion_state (
    source_id           TEXT PRIMARY KEY,

    last_seen_hash      TEXT,
    last_ingested_hash  TEXT,
    last_ingested_at    TIMESTAMP,

    pipeline_version    TEXT,
    embed_status        TEXT CHECK (
        embed_status IN ('pending', 'embedded', 'failed')
    ),

    error_message       TEXT
);
