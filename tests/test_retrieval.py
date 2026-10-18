import os

import pytest

from app.retrieval.embeddings import HashingEmbedder
from app.retrieval.hybrid import HybridRetriever


def test_modes_return_top_k(retriever):
    for mode in ("dense_only", "sparse_only", "hybrid"):
        out = retriever.search("What does ERR-KMS-009 indicate?", top_k=3, mode=mode)
        assert 1 <= len(out["results"]) <= 3
        assert out["retrieval_ms"] >= 0


def test_hybrid_finds_exact_code(retriever):
    ids = [r["chunk_id"] for r in retriever.search("ERR-KMS-009", top_k=3, mode="hybrid")["results"]]
    kms = [c["chunk_id"] for c in retriever.chunks if "ERR-KMS-009" in c["content"]]
    assert kms[0] in ids


def test_unknown_mode_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", mode="magic")


def test_rerank_mode_uses_injected_reranker(settings, chunks, retriever):
    class Reverse:
        name = "reverse"

        def rerank(self, query, candidates, top_n):
            return [dict(c, rerank_rank=i + 1) for i, c in enumerate(reversed(candidates))][:top_n]

    h = HybridRetriever(chunks, settings, dense=retriever.dense, reranker=Reverse())
    out = h.search("ERR-KMS-009", top_k=2, mode="hybrid_rerank")
    assert len(out["results"]) == 2 and out["results"][0]["rerank_rank"] == 1


def test_index_is_skipped_when_up_to_date(retriever):
    assert retriever.dense.index() == len(retriever.chunks)


def test_hashing_embedder_is_normalised():
    v = HashingEmbedder().embed_query("hello world")
    assert abs(sum(x * x for x in v) - 1.0) < 1e-9


@pytest.mark.skipif(not os.environ.get("DOCINTEL_TEST_DATABASE_URL"), reason="needs Postgres + pgvector")
def test_pgvector_store_round_trip(chunks):
    from app.retrieval.vector_store import PgVectorStore

    emb = HashingEmbedder()
    store = PgVectorStore(os.environ["DOCINTEL_TEST_DATABASE_URL"], "pytest", emb.dim)
    assert store.sync(chunks, emb.embed_documents([c["index_text"] for c in chunks]), emb.name) == len(chunks)
    target = chunks[3]
    hits = store.search(emb.embed_query(target["index_text"]), 1)
    assert hits[0]["chunk_id"] == target["chunk_id"] and hits[0]["dense_score"] > 0.99
    assert store.sync(chunks[:5], emb.embed_documents([c["index_text"] for c in chunks[:5]]), emb.name) == 5
