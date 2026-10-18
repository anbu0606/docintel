"""
DocIntel - Citation verifier (deterministic, no LLM).

After generation we do not trust the model. For every claim we check:

  1. Provenance  - every cited chunk ID was actually retrieved for this question.
                   Otherwise: HALLUCINATED CITATION.
  2. Numbers     - every number in the claim (60, 7, 2,555, 99.95 ...) appears in the
                   cited chunk text. Wrong numbers are the most damaging RAG error in
                   policy documents. Otherwise: NUMERIC MISMATCH.
  3. Overlap     - at least `min_overlap` of the claim's content words appear in the
                   cited chunk(s). Otherwise: UNSUPPORTED CLAIM.

Limits (say these in interviews): this is lexical. A faithful paraphrase can be flagged,
and a claim can reuse the chunk's words yet still twist the meaning. The LLM-as-judge
in the evaluation harness is the semantic second opinion.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

from app.generation.prompts import GroundedAnswer
from app.retrieval.sparse import tokenize

NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
BRACKET_RE = re.compile(r"\[([0-9a-f]{12})\]")


def _numbers(text: str) -> set:
    return {n.replace(",", "") for n in NUMBER_RE.findall(text)}


def verify_citations(answer: GroundedAnswer, retrieved_chunks: List[Dict[str, Any]],
                     min_overlap: float = 0.35) -> Dict[str, Any]:
    chunk_text = {c["chunk_id"]: c["content"] for c in retrieved_chunks}

    if answer.confidence_level == "REFUSAL" or not answer.has_sufficient_context:
        return {"status": "REFUSAL", "is_verified": True, "citation_accuracy_pct": None,
                "total_claims": 0, "verified_claims_count": 0, "issues": []}

    issues: List[Dict[str, Any]] = []
    verified = 0

    # Citations written inline in the answer text must also be real.
    for cid in set(BRACKET_RE.findall(answer.direct_answer)) - set(chunk_text):
        issues.append({"type": "HALLUCINATED_CITATION", "chunk_id": cid, "where": "direct_answer"})

    if not answer.claims:
        issues.append({"type": "NO_CLAIMS", "detail": "Answer made without any cited claims."})

    for claim in answer.claims:
        problems = []
        cited = claim.supporting_chunk_ids
        if not cited:
            problems.append({"type": "UNCITED_CLAIM"})
        bad = [cid for cid in cited if cid not in chunk_text]
        problems += [{"type": "HALLUCINATED_CITATION", "chunk_id": cid} for cid in bad]

        evidence = " ".join(chunk_text[cid] for cid in cited if cid in chunk_text)
        if evidence:
            missing_nums = _numbers(claim.statement) - _numbers(evidence)
            if missing_nums:
                problems.append({"type": "NUMERIC_MISMATCH", "numbers": sorted(missing_nums)})
            words = {t for t in tokenize(claim.statement) if len(t) > 2}
            ev_words = set(tokenize(evidence))
            overlap = len(words & ev_words) / max(len(words), 1)
            if overlap < min_overlap:
                problems.append({"type": "UNSUPPORTED_CLAIM", "overlap": round(overlap, 2)})

        if problems:
            issues += [{**p, "statement": claim.statement} for p in problems]
        else:
            verified += 1

    total = len(answer.claims)
    ok = not issues
    return {
        "status": "PASS" if ok else "FLAGGED",
        "is_verified": ok,
        "citation_accuracy_pct": round(100.0 * verified / total, 1) if total else 0.0,
        "total_claims": total,
        "verified_claims_count": verified,
        "issues": issues,
    }


if __name__ == "__main__":
    import json

    from app.generation.prompts import GroundedClaim

    chunks = [{"chunk_id": "aaaaaaaaaaaa", "content": "Key rotation is enforced every 365 calendar days."}]
    good = GroundedAnswer(has_sufficient_context=True, direct_answer="Keys rotate every 365 days [aaaaaaaaaaaa].",
                          claims=[GroundedClaim(statement="Key rotation is enforced every 365 days.",
                                                supporting_chunk_ids=["aaaaaaaaaaaa"])], confidence_level="HIGH")
    bad = good.model_copy(deep=True)
    bad.claims[0].statement = "Key rotation is enforced every 90 days."
    bad.claims[0].supporting_chunk_ids.append("bbbbbbbbbbbb")
    print(json.dumps(verify_citations(good, chunks), indent=2))
    print(json.dumps(verify_citations(bad, chunks), indent=2))
