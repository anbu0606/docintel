"""
DocIntel - Reciprocal Rank Fusion (RRF).

    RRF_score(chunk) = sum over result lists of  1 / (k + rank_in_that_list)

Only RANK POSITIONS are used, never raw scores. That matters because cosine similarity
(roughly 0..1) and BM25 (unbounded, depends on the corpus) are on different scales and
cannot be averaged fairly. k = 60 (Cormack et al., 2009) damps the difference between
neighbouring ranks so one engine's #1 cannot completely dominate.

Worked example (k = 60): a chunk ranked #1 by BM25 and #3 by dense scores
    1/61 + 1/63 = 0.016393 + 0.015873 = 0.032266
A chunk ranked #1 by only one engine scores 1/61 = 0.016393, so agreement wins.

Run:  python -m app.retrieval.fusion
"""

from collections import defaultdict
from typing import Any, Dict, List


def reciprocal_rank_fusion(dense_results: List[Dict[str, Any]], sparse_results: List[Dict[str, Any]],
                           k_constant: int = 60, top_n: int = 5) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = defaultdict(float)
    merged: Dict[str, Dict[str, Any]] = {}
    sources: Dict[str, List[str]] = defaultdict(list)
    ranks: Dict[str, Dict[str, int]] = defaultdict(dict)

    for label, results in (("dense", dense_results), ("sparse", sparse_results)):
        for pos, item in enumerate(results, start=1):
            cid = item["chunk_id"]
            scores[cid] += 1.0 / (k_constant + pos)
            sources[cid].append(label)
            ranks[cid][f"{label}_rank"] = pos
            merged.setdefault(cid, {}).update(item)      # keeps dense_score AND sparse_score

    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))   # tie-break on id => deterministic
    fused = []
    for final_rank, (cid, score) in enumerate(ordered[:top_n], start=1):
        doc = dict(merged[cid])
        doc.update(rrf_score=round(score, 6), fused_rank=final_rank, matched_sources=sources[cid],
                   dense_rank=ranks[cid].get("dense_rank"), sparse_rank=ranks[cid].get("sparse_rank"))
        fused.append(doc)
    return fused


if __name__ == "__main__":
    dense = [{"chunk_id": "A"}, {"chunk_id": "B"}, {"chunk_id": "C"}]
    sparse = [{"chunk_id": "B"}, {"chunk_id": "D"}, {"chunk_id": "A"}]
    for r in reciprocal_rank_fusion(dense, sparse, top_n=4):
        print(f"#{r['fused_rank']} {r['chunk_id']} rrf={r['rrf_score']} dense={r['dense_rank']} sparse={r['sparse_rank']}")
