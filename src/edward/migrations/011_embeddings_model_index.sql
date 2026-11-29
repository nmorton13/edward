-- Composite index for vector similarity scans filtered by model (and optionally object_type).

CREATE INDEX IF NOT EXISTS idx_embeddings_model_type ON embeddings(model, object_type);
