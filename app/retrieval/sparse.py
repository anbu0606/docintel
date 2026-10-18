"""
DocIntel - Sparse keyword search (BM25 Okapi).

BM25 scores a chunk higher when it contains the query's words, especially RARE words
(high IDF), with diminishing returns for repeating a word (k1) and a penalty for very
long chunks (b). It knows nothing about meaning, but it is excellent at exact tokens
such as ERR-KMS-009 or CB_FAIL_THRESHOLD that embeddings tend to blur.

Run:  python -m app.retrieval.sparse
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from rank_bm25 import BM25Okapi

# Small English stopword list: words so common they carry no signal for ranking.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "i", "in", "is", "it", "its", "long", "many", "me", "much", "of", "on", "or",
    "should", "that", "the", "their", "there", "this", "to", "was", "what", "when",
    "where", "which", "who", "why", "will", "with", "you", "your", "if", "must", "be",
    "please", "tell", "after", "into", "we", "our",
}

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.:/]*[a-z0-9]|[a-z0-9]")


def tokenize(text: str) -> List[str]:
    """Technical-friendly tokenizer.

    Keeps identifiers whole ("err-kms-009", "cb_fail_threshold=5" -> "cb_fail_threshold", "5"),
    never ends a token with punctuation ("minutes." -> "minutes"), and drops stopwords.
    For hyphen/underscore identifiers it ALSO emits the pieces, so "kms" in a question
    can still match "ERR-KMS-009" in a chunk.
    """
    tokens: List[str] = []
    for tok in TOKEN_RE.findall(text.lower()):
        if tok in STOPWORDS:
            continue
        tokens.append(tok)
        if re.search(r"[-_]", tok):
            tokens.extend(p for p in re.split(r"[-_]", tok) if p and p not in STOPWORDS)
    return tokens


class SparseRetriever:
    def __init__(self, chunks: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c["index_text"]) for c in chunks], k1=k1, b=b)

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        results: List[Dict[str, Any]] = []
        for idx in ranked:
            if len(results) == top_k or scores[idx] <= 0.0:   # zero = no shared keyword
                break
            item = dict(self.chunks[idx])
            item["sparse_score"] = round(float(scores[idx]), 4)
            item["sparse_rank"] = len(results) + 1
            results.append(item)
        return results


if __name__ == "__main__":
    from app.config import get_settings
    from app.ingestion.chunker import load_chunks

    retriever = SparseRetriever(load_chunks(get_settings().chunks_path()))
    for q in ["What causes error code ERR-KMS-009?", "What is CB_FAIL_THRESHOLD set to?"]:
        print(f"\n--- {q}  tokens={tokenize(q)}")
        for r in retriever.search(q, top_k=3):
            print(f"  #{r['sparse_rank']} bm25={r['sparse_score']:<7} {r['chunk_id']} {r['section_title'][-60:]}")
