"""
DocIntel - Cross-encoder re-ranking (optional stage after fusion).

Retrieval engines are "bi-encoders": the question and each chunk are turned into
vectors SEPARATELY, which is fast but loses detail. A cross-encoder reads the question
and one chunk TOGETHER and outputs a relevance score. It is far more accurate but too
slow to run over a whole corpus, so we use it only to re-order the ~10 fused candidates.

Default model: cross-encoder/ms-marco-MiniLM-L-6-v2 (downloaded from Hugging Face on
first use). Needs the optional extra:  pip install -r requirements-rerank.txt
"""

from __future__ import annotations

from typing import Any, Dict, List, Protocol


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, candidates: List[Dict[str, Any]], top_n: int) -> List[Dict[str, Any]]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "mode=hybrid_rerank needs sentence-transformers: pip install -r requirements-rerank.txt"
            ) from exc
        self._model = CrossEncoder(model_name)
        self.name = model_name

    def rerank(self, query, candidates, top_n):
        if not candidates:
            return []
        scores = self._model.predict([(query, c["index_text"]) for c in candidates])
        return _apply(candidates, [float(s) for s in scores], top_n)


def _apply(candidates, scores, top_n):
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)[:top_n]
    out = []
    for new_rank, i in enumerate(order, start=1):
        item = dict(candidates[i])
        item["rerank_score"] = round(scores[i], 4)
        item["rerank_rank"] = new_rank
        out.append(item)
    return out
