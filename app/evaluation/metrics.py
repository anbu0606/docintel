"""
DocIntel - Evaluation metrics (pure functions, unit-tested).

Retrieval (did we FIND the right text?)
  hit@k      1 if at least one expected section is in the top k
  recall@k   share of expected sections found in the top k (matters for multi-hop)
  MRR        mean of 1/rank of the first relevant chunk (rewards ranking it high)

Answering (did we SAY the right thing?)
  answer_accuracy   all reference keywords appear in the answer (answerable questions)
  refusal_accuracy  refused when it should (unanswerable questions)
  false_refusal     refused when it should NOT (answerable questions)
  citation_pass     verifier PASS rate over the answers that were not refusals

Latency
  p50 / p95  50th / 95th percentile (95% of queries were faster than p95)
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Sequence


def resolve_sections(section_keys: Iterable[str], chunks: Sequence[Dict[str, Any]]) -> Dict[str, set]:
    """Map 'doc.md#3.1' -> {chunk ids}. Labels use stable section numbers, not hashes,
    so editing a document never silently invalidates the golden set."""
    out: Dict[str, set] = {}
    for key in section_keys:
        doc, num = key.split("#")
        ids = {c["chunk_id"] for c in chunks if c["doc_id"] == doc and c.get("section_number") == num}
        if not ids:
            raise ValueError(f"Golden set label {key!r} matches no chunk - fix the label or the chunker")
        out[key] = ids
    return out


def retrieval_scores(retrieved_ids: List[str], expected: Dict[str, set], match: str) -> Dict[str, float]:
    if not expected:
        return {}
    found = [key for key, ids in expected.items() if ids & set(retrieved_ids)]
    first = next((r for r, cid in enumerate(retrieved_ids, start=1)
                  if any(cid in ids for ids in expected.values())), None)
    recall = len(found) / len(expected)
    if match == "any":                 # any one acceptable source is enough
        recall = 1.0 if found else 0.0
    return {"hit": 1.0 if found else 0.0, "recall": recall, "rr": 1.0 / first if first else 0.0}


def _norm(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def keywords_present(answer: str, keywords: List[str]) -> bool:
    a = _norm(answer)
    return all(_norm(k) in a for k in keywords)


def percentile(values: List[float], pct: float) -> float:
    """Nearest-rank percentile."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(1, math.ceil(pct / 100 * len(ordered)))
    return round(ordered[rank - 1], 1)


def mean(values: List[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Retrieval metrics use every row. Answer metrics use only rows where the LLM ran
    (rows with generated=False come from retrieval-only modes); without any, they are "-"."""
    ans = [r for r in rows if r["is_answerable"]]
    gen = [r for r in rows if r.get("generated", True)]
    gen_ans = [r for r in gen if r["is_answerable"]]
    gen_unans = [r for r in gen if not r["is_answerable"]]
    answered = [r for r in gen if not r["refused"]]
    judged = [r for r in gen if r.get("judge")]
    pct = lambda xs: round(100 * mean(xs), 1)
    pct_or_dash = lambda xs: pct(xs) if xs else "-"
    out = {
        "n": len(rows),
        "hit_at_k": pct([r["hit"] for r in ans]),
        "recall_at_k": pct([r["recall"] for r in ans]),
        "mrr": round(mean([r["rr"] for r in ans]), 3),
        "answer_accuracy": pct_or_dash([1.0 if r["answer_correct"] else 0.0 for r in gen_ans]),
        "refusal_accuracy": pct_or_dash([1.0 if r["refused"] else 0.0 for r in gen_unans]),
        "false_refusal_rate": pct_or_dash([1.0 if r["refused"] else 0.0 for r in gen_ans]),
        "citation_pass_rate": pct_or_dash([1.0 if r["citation_status"] == "PASS" else 0.0 for r in answered]),
        "generation_errors": sum(1 for r in gen if r.get("generation_error")),
        "latency_ms": {
            "retrieval_p50": percentile([r["retrieval_ms"] for r in rows], 50),
            "retrieval_p95": percentile([r["retrieval_ms"] for r in rows], 95),
            "end_to_end_p50": percentile([r["total_ms"] for r in gen], 50) if gen else "-",
            "end_to_end_p95": percentile([r["total_ms"] for r in gen], 95) if gen else "-",
        },
    }
    if judged:
        out["judge"] = {
            "n": len(judged),
            "faithfulness_avg": round(mean([r["judge"]["faithfulness"] for r in judged]), 2),
            "answer_relevance_avg": round(mean([r["judge"]["answer_relevance"] for r in judged]), 2),
            "correct_pct": pct([1.0 if r["judge"]["correct"] else 0.0 for r in judged]),
        }
    return out
