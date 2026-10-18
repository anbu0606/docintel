"""
DocIntel - Dense (semantic) retrieval.

DenseRetriever = an Embedder (text -> vector) + a VectorStore (Chroma or pgvector).
Indexing embeds every chunk once; searching embeds the question and asks the store
for the nearest chunk vectors by cosine similarity.

Run:  python -m app.retrieval.dense
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.retrieval.embeddings import Embedder, get_embedder
from app.retrieval.vector_store import VectorStore, get_vector_store


class DenseRetriever:
    def __init__(self, chunks: List[Dict[str, Any]], settings: Optional[Settings] = None,
                 embedder: Optional[Embedder] = None, store: Optional[VectorStore] = None):
        self.settings = settings or get_settings()
        self.embedder = embedder or get_embedder(self.settings)
        self.store = store or get_vector_store(self.settings, self.embedder.dim)
        self.chunks = chunks
        self.by_id = {c["chunk_id"]: c for c in chunks}

    def index(self, force: bool = False) -> int:
        """Embed + store chunks. Skips the (slow) embedding step if the store already
        holds exactly the current chunk IDs."""
        wanted = set(self.by_id)
        if not force and self.store.ids() == wanted:
            return len(wanted)
        vectors = self.embedder.embed_documents([c["index_text"] for c in self.chunks])
        return self.store.sync(self.chunks, vectors, self.embedder.name)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        hits = self.store.search(self.embedder.embed_query(query), top_k)
        results = []
        for rank, h in enumerate(hits, start=1):
            item = dict(self.by_id.get(h["chunk_id"], h))   # full chunk record (incl. index_text)
            item["dense_score"] = h["dense_score"]
            item["dense_rank"] = rank
            results.append(item)
        return results


if __name__ == "__main__":
    from app.ingestion.chunker import load_chunks

    s = get_settings()
    dr = DenseRetriever(load_chunks(s.chunks_path()), s)
    print(f"[*] {dr.index()} chunks indexed in {dr.store.name} with {dr.embedder.name}")
    q = "How long can a developer stay logged in?"
    print(f"\n--- {q}")
    for r in dr.search(q, top_k=3):
        print(f"  #{r['dense_rank']} cos={r['dense_score']:<7} {r['chunk_id']} {r['section_title'][-60:]}")
