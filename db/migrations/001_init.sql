-- Alpha Centurion — initial schema for InsForge Postgres (pgvector).
-- Adjust the vector dimension to match EMBEDDING_DIM (bge-m3 = 1024).

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id         TEXT PRIMARY KEY,
    text       TEXT NOT NULL,
    metadata   JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding  vector(1024),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ANN index for cosine similarity search.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Metadata lookups (delete-by-file on re-ingestion, tag filters).
CREATE INDEX IF NOT EXISTS chunks_file_name_idx
    ON chunks ((metadata->>'file_name'));
CREATE INDEX IF NOT EXISTS chunks_metadata_idx
    ON chunks USING gin (metadata);

-- Query/answer audit log: every answer, its citations and verification verdict.
CREATE TABLE IF NOT EXISTS query_log (
    id          BIGSERIAL PRIMARY KEY,
    query       TEXT NOT NULL,
    answer      TEXT,
    model_used  TEXT,
    plan        JSONB,
    citations   JSONB,
    verdict     TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
