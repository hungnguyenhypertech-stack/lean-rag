-- 0001: core schema. One Postgres holds vectors, keywords, metadata, jobs and messages.
CREATE EXTENSION IF NOT EXISTS vector;    -- pgvector >= 0.8 (halfvec, hnsw.iterative_scan)
CREATE EXTENSION IF NOT EXISTS unaccent;  -- Phase 4 keyword search

CREATE TABLE knowledge_bases (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name            text NOT NULL,
    description     text NOT NULL DEFAULT '',
    -- Bound on first indexing. Changing the embedding model ⇒ re-index (harness rule 4).
    embedding_model text,
    embedding_dim   int,
    created_at      timestamptz NOT NULL DEFAULT now(),
    updated_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE documents (
    id            uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kb_id         uuid NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    filename      text NOT NULL,
    mime_type     text NOT NULL DEFAULT 'application/octet-stream',
    size_bytes    bigint NOT NULL DEFAULT 0,
    file_hash     text NOT NULL,
    storage_path  text NOT NULL,
    status        text NOT NULL DEFAULT 'queued'
                  CHECK (status IN ('queued', 'processing', 'ready', 'failed')),
    error_code    text,
    error_message text,
    chunk_count   int NOT NULL DEFAULT 0,
    char_count    int NOT NULL DEFAULT 0,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX documents_kb_idx ON documents (kb_id, created_at DESC);
CREATE INDEX documents_hash_idx ON documents (kb_id, file_hash);

CREATE TABLE chunks (
    id              uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kb_id           uuid NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    document_id     uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     int NOT NULL,
    content         text NOT NULL,          -- shown to the user / sent to the LLM
    index_text      text NOT NULL,          -- embedded & keyword-indexed (Phase 3 adds title + header path)
    start_at        int NOT NULL,           -- char offsets into the normalized document text
    end_at          int NOT NULL,
    parent_id       uuid REFERENCES chunks(id) ON DELETE CASCADE,
    chunk_type      text NOT NULL DEFAULT 'text',
    metadata        jsonb NOT NULL DEFAULT '{}'::jsonb,
    -- Unconstrained halfvec + dim; one partial HNSW index per dim is created on demand
    -- (app/store/db.py:ensure_hnsw_index), mirroring WeKnora migration 000059.
    embedding       halfvec,
    dim             int,
    embedding_model text,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (document_id, chunk_index)
);
CREATE INDEX chunks_kb_idx ON chunks (kb_id);

CREATE TABLE jobs (
    id            bigserial PRIMARY KEY,
    kind          text NOT NULL,            -- 'ingest'
    kb_id         uuid REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    document_id   uuid REFERENCES documents(id) ON DELETE CASCADE,
    status        text NOT NULL DEFAULT 'queued'
                  CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    stage         text,
    attempt       int NOT NULL DEFAULT 0,
    max_attempts  int NOT NULL DEFAULT 3,
    run_after     timestamptz NOT NULL DEFAULT now(),
    heartbeat_at  timestamptz,
    error_code    text,
    error_message text,
    payload       jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at    timestamptz NOT NULL DEFAULT now(),
    updated_at    timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX jobs_queue_idx ON jobs (run_after, id) WHERE status = 'queued';
CREATE INDEX jobs_running_idx ON jobs (heartbeat_at) WHERE status = 'running';

CREATE TABLE sessions (
    id         uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    kb_id      uuid NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    title      text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX sessions_kb_idx ON sessions (kb_id, updated_at DESC);

CREATE TABLE messages (
    id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id  uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role        text NOT NULL CHECK (role IN ('user', 'assistant')),
    content     text NOT NULL DEFAULT '',
    status      text NOT NULL DEFAULT 'done'
                CHECK (status IN ('streaming', 'done', 'stopped', 'failed')),
    is_fallback boolean NOT NULL DEFAULT false,
    truncated   boolean NOT NULL DEFAULT false,
    refs        jsonb NOT NULL DEFAULT '[]'::jsonb,   -- sources shown to the user
    cited       jsonb NOT NULL DEFAULT '[]'::jsonb,   -- source numbers actually cited
    usage       jsonb NOT NULL DEFAULT '{}'::jsonb,
    timeline    jsonb NOT NULL DEFAULT '[]'::jsonb,   -- persisted progress events
    request_id  text,
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX messages_session_idx ON messages (session_id, created_at);
CREATE INDEX messages_streaming_idx ON messages (session_id) WHERE status = 'streaming';
