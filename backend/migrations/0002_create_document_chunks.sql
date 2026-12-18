DO $check$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_catalog.pg_extension e
        JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace
        WHERE e.extname = 'vector' AND e.extversion = '1.0.0'
          AND n.nspname = 'km_extensions'
    ) THEN
        RAISE EXCEPTION 'Expected vector 1.0.0 in km_extensions';
    END IF;
    IF current_setting('server_encoding') <> 'UTF8' THEN
        RAISE EXCEPTION 'Expected UTF8';
    END IF;
END
$check$;

ALTER TABLE documents ADD COLUMN service_name TEXT COLLATE "C"
    CHECK (service_name ~ '^[a-z0-9][a-z0-9._-]{0,63}$');

CREATE TABLE document_indexes (
    document_id UUID PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL CHECK (content_hash COLLATE "C" ~ '^[a-f0-9]{64}$'),
    index_fingerprint TEXT NOT NULL CHECK (index_fingerprint COLLATE "C" ~ '^[a-f0-9]{64}$'),
    profile_hash TEXT NOT NULL CHECK (profile_hash COLLATE "C" ~ '^[a-f0-9]{64}$'),
    chunk_count INTEGER NOT NULL CHECK (chunk_count BETWEEN 1 AND 4096),
    indexed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES document_indexes(document_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK (ordinal BETWEEN 0 AND 4095),
    context_header TEXT NOT NULL CHECK (octet_length(context_header) <= 128),
    content TEXT NOT NULL CHECK (octet_length(content) BETWEEN 1 AND 768),
    content_hash TEXT NOT NULL CHECK (content_hash COLLATE "C" ~ '^[a-f0-9]{64}$'),
    embedding km_extensions.vector(1024) NOT NULL CHECK (km_extensions.vector_norm(embedding) > 0),
    search_vector TSVECTOR GENERATED ALWAYS AS (
        to_tsvector('pg_catalog.simple'::regconfig, context_header || E'\n' || content)
    ) STORED NOT NULL,
    UNIQUE (document_id, ordinal)
);

CREATE INDEX document_chunks_search_idx ON document_chunks USING gin (search_vector);

CREATE FUNCTION invalidate_document_index() RETURNS trigger
LANGUAGE plpgsql SECURITY INVOKER SET search_path = pg_catalog AS $trigger$
BEGIN
    EXECUTE format('DELETE FROM %I.document_indexes WHERE document_id = $1', TG_TABLE_SCHEMA)
        USING OLD.id;
    RETURN NEW;
END
$trigger$;

CREATE TRIGGER invalidate_document_index
AFTER UPDATE ON documents FOR EACH ROW
WHEN (OLD.title IS DISTINCT FROM NEW.title OR OLD.content IS DISTINCT FROM NEW.content)
EXECUTE FUNCTION invalidate_document_index();
