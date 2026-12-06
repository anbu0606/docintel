"""
DocIntel - Vector stores: ChromaDB (embedded, local files) and PostgreSQL + pgvector.

Both implement the same two methods, so DenseRetriever does not care which is used:

    sync(chunks, vectors, model_name)   # make the store contain exactly these chunks
    search(query_vector, top_k)         # nearest neighbours by cosine similarity

Both use an HNSW index ("Hierarchical Navigable Small World" graph) for approximate
nearest-neighbour search, with cosine distance (distance = 1 - cosine similarity).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Protocol

from app.config import Settings


class VectorStore(Protocol):
    name: str

    def sync(self, chunks: List[Dict[str, Any]], vectors: List[List[float]], model_name: str) -> int: ...
    def search(self, query_vector: List[float], top_k: int) -> List[Dict[str, Any]]: ...
    def ids(self) -> set: ...


class ChromaStore:
    name = "chromadb"

    def __init__(self, persist_dir: Path, collection: str = "docintel_chunks"):
        import chromadb

        persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        # embedding_function=None: we always pass our own vectors.
        self._col = self._client.get_or_create_collection(
            name=collection, embedding_function=None, metadata={"hnsw:space": "cosine"}
        )

    def ids(self) -> set:
        return set(self._col.get(include=[])["ids"])

    def sync(self, chunks, vectors, model_name) -> int:
        wanted = {c["chunk_id"] for c in chunks}
        stale = list(self.ids() - wanted)
        if stale:                                   # chunks whose content changed or was removed
            self._col.delete(ids=stale)
        self._col.upsert(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=vectors,
            documents=[c["content"] for c in chunks],
            metadatas=[{"doc_id": c["doc_id"], "section_title": c["section_title"], "model": model_name}
                       for c in chunks],
        )
        return self._col.count()

    def search(self, query_vector, top_k):
        res = self._col.query(query_embeddings=[query_vector], n_results=top_k,
                              include=["distances", "documents", "metadatas"])
        out = []
        for cid, dist, doc, meta in zip(res["ids"][0], res["distances"][0], res["documents"][0], res["metadatas"][0]):
            out.append({"chunk_id": cid, "doc_id": meta["doc_id"], "section_title": meta["section_title"],
                        "content": doc, "dense_score": round(1.0 - float(dist), 4)})
        return out


class PgVectorStore:
    """PostgreSQL + pgvector. One table per embedding model, because a vector column
    has a fixed dimension (384 for MiniLM, 768 for Gemini)."""

    name = "pgvector"

    def __init__(self, database_url: str, table_suffix: str, dim: int):
        import psycopg
        from pgvector.psycopg import register_vector

        self.table = "chunks_" + re.sub(r"[^a-z0-9_]", "_", table_suffix.lower())
        self.dim = dim
        try:
            # connect_timeout: fail in seconds, not minutes, when the database isn't running
            self._conn = psycopg.connect(database_url, autocommit=True, connect_timeout=5)
        except psycopg.OperationalError as exc:
            raise ConnectionError(
                "Can't reach PostgreSQL (VECTOR_BACKEND=pgvector). Start it with "
                "`docker compose up -d db` (Docker Desktop must be running), "
                "or set VECTOR_BACKEND=chroma in .env."
            ) from exc
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self._conn)
        self._conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.table} (
                chunk_id      TEXT PRIMARY KEY,
                doc_id        TEXT NOT NULL,
                section_title TEXT NOT NULL,
                content       TEXT NOT NULL,
                model         TEXT NOT NULL,
                embedding     vector({dim}) NOT NULL
            )""")
        self._conn.execute(
            f"CREATE INDEX IF NOT EXISTS {self.table}_hnsw ON {self.table} "
            f"USING hnsw (embedding vector_cosine_ops)"
        )

    def ids(self) -> set:
        return {r[0] for r in self._conn.execute(f"SELECT chunk_id FROM {self.table}").fetchall()}

    def sync(self, chunks, vectors, model_name) -> int:
        import numpy as np

        wanted = [c["chunk_id"] for c in chunks]
        with self._conn.transaction():
            self._conn.execute(f"DELETE FROM {self.table} WHERE NOT (chunk_id = ANY(%s))", (wanted,))
            with self._conn.cursor() as cur:
                cur.executemany(
                    f"""INSERT INTO {self.table} (chunk_id, doc_id, section_title, content, model, embedding)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (chunk_id) DO UPDATE SET
                          content = EXCLUDED.content, section_title = EXCLUDED.section_title,
                          model = EXCLUDED.model, embedding = EXCLUDED.embedding""",
                    [(c["chunk_id"], c["doc_id"], c["section_title"], c["content"], model_name,
                      np.array(v, dtype=np.float32)) for c, v in zip(chunks, vectors)],
                )
        return self._conn.execute(f"SELECT count(*) FROM {self.table}").fetchone()[0]

    def search(self, query_vector, top_k):
        import numpy as np

        q = np.array(query_vector, dtype=np.float32)
        # <=> is pgvector's cosine DISTANCE operator; ORDER BY it uses the HNSW index.
        rows = self._conn.execute(
            f"""SELECT chunk_id, doc_id, section_title, content, 1 - (embedding <=> %s) AS sim
                FROM {self.table} ORDER BY embedding <=> %s LIMIT %s""",
            (q, q, top_k),
        ).fetchall()
        return [{"chunk_id": r[0], "doc_id": r[1], "section_title": r[2], "content": r[3],
                 "dense_score": round(float(r[4]), 4)} for r in rows]


def get_vector_store(settings: Settings, dim: int) -> VectorStore:
    if settings.vector_backend == "pgvector":
        return PgVectorStore(settings.database_url, settings.embedding_provider, dim)
    return ChromaStore(settings.chroma_dir())
