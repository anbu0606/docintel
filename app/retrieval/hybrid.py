"""
DocIntel - Hybrid retriever: one entry point for every retrieval strategy.

Modes
  dense_only     semantic vector search only (the baseline)
  sparse_only    BM25 keyword search only
  hybrid         dense top-N + sparse top-N fused with Reciprocal Rank Fusion
  hybrid_rerank  hybrid, then a cross-encoder re-orders the fused candidates

Run:  python -m app.retrieval.hybrid
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from app.config import Settings, get_settings
from app.retrieval.dense import DenseRetriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import CrossEncoderReranker, Reranker
from app.retrieval.sparse import SparseRetriever

MODES = ("dense_only", "sparse_only", "hybrid", "hybrid_rerank")


class HybridRetriever:
    def __init__(self, chunks: List[Dict[str, Any]], settings: Optional[Settings] = None,
                 dense: Optional[DenseRetriever] = None, reranker: Optional[Reranker] = None):
        self.settings = settings or get_settings()
        self.chunks = chunks
        self.sparse = SparseRetriever(chunks)
        self.dense = dense or DenseRetriever(chunks, self.settings)
        self.dense.index()
        self._reranker = reranker            # created lazily: heavy model, optional

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = CrossEncoderReranker(self.settings.reranker_model)
        return self._reranker

    def search(self, query: str, top_k: int = 3, mode: str = "hybrid") -> Dict[str, Any]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        t0 = time.perf_counter()
        pool = max(self.settings.candidate_pool, top_k)

        if mode == "dense_only":
            results = self.dense.search(query, top_k)
        elif mode == "sparse_only":
            results = self.sparse.search(query, top_k)
        else:
            dense_c = self.dense.search(query, pool)
            sparse_c = self.sparse.search(query, pool)
            fused_n = pool if mode == "hybrid_rerank" else top_k
            results = reciprocal_rank_fusion(dense_c, sparse_c, k_constant=self.settings.rrf_k, top_n=fused_n)
            if mode == "hybrid_rerank":
                results = self.reranker.rerank(query, results, top_k)

        return {
            "mode": mode,
            "query": query,
            "results": results,
            "retrieval_ms": round((time.perf_counter() - t0) * 1000, 2),
        }


if __name__ == "__main__":
    from app.ingestion.chunker import load_chunks

    s = get_settings()
    h = HybridRetriever(load_chunks(s.chunks_path()), s)
    q = "What happens if a caller receives SEC-AUTH-403?"
    for mode in ("dense_only", "sparse_only", "hybrid"):
        out = h.search(q, top_k=3, mode=mode)
        print(f"\n[{mode}] {out['retrieval_ms']} ms")
        for r in out["results"]:
            print(f"  {r['chunk_id']}  {r['section_title'][-55:]}  via={r.get('matched_sources', mode)}")
