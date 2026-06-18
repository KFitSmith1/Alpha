-- Alpha Centurion schema: vector index, query audit log, upload registry.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id         TEXT PRIMARY KEY,
    text       TEXT NOT NULL,
    metadata   JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding  vector(1024),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_file_name_idx
    ON chunks ((metadata->>'file_name'));

CREATE INDEX IF NOT EXISTS chunks_metadata_idx
    ON chunks USING gin (metadata);

CREATE TABLE IF NOT EXISTS query_log (
    id          BIGSERIAL PRIMARY KEY,
    user_id     UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    query       TEXT NOT NULL,
    answer      TEXT,
    model_used  TEXT,
    plan        JSONB,
    citations   JSONB,
    verdict     TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS query_log_user_id_idx ON query_log (user_id);
CREATE INDEX IF NOT EXISTS query_log_created_at_idx ON query_log (created_at DESC);

CREATE TABLE IF NOT EXISTS uploaded_files (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    file_name       TEXT NOT NULL,
    s3_url          TEXT NOT NULL,
    s3_key          TEXT NOT NULL,
    chunks_indexed  INTEGER NOT NULL DEFAULT 0,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS uploaded_files_user_id_idx ON uploaded_files (user_id);

ALTER TABLE query_log ENABLE ROW LEVEL SECURITY;
ALTER TABLE uploaded_files ENABLE ROW LEVEL SECURITY;

CREATE POLICY "users read own query log"
    ON query_log FOR SELECT TO authenticated
    USING (user_id = (SELECT auth.uid()));

CREATE POLICY "users insert own query log"
    ON query_log FOR INSERT TO authenticated
    WITH CHECK (user_id = (SELECT auth.uid()));

CREATE POLICY "users read own uploads"
    ON uploaded_files FOR SELECT TO authenticated
    USING (user_id = (SELECT auth.uid()));

CREATE POLICY "users insert own uploads"
    ON uploaded_files FOR INSERT TO authenticated
    WITH CHECK (user_id = (SELECT auth.uid()));

GRANT USAGE ON SCHEMA public TO anon, authenticated;
GRANT SELECT, INSERT ON query_log TO authenticated;
GRANT SELECT, INSERT ON uploaded_files TO authenticated;
GRANT USAGE, SELECT ON SEQUENCE query_log_id_seq TO authenticated;
