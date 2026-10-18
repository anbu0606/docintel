-- Runs once, the first time the Postgres container starts with an empty volume.
-- Tables are created by the app (app/retrieval/vector_store.py) because the vector
-- column's dimension depends on the embedding model (384 MiniLM, 768 Gemini).
CREATE EXTENSION IF NOT EXISTS vector;
