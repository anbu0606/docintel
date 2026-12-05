"""
DocIntel - Grounded answer generator.

    question + retrieved chunks  ->  GroundedAnswer (validated Pydantic object)

* With an LLM provider (Gemini or Claude): the model must return JSON matching the
  GroundedAnswer schema (claims + chunk citations + refusal fields).
* Offline: a transparent EXTRACTIVE BASELINE (no AI). It picks the single line in the
  retrieved chunks that best overlaps the question and cites it, and it REFUSES when
  no line covers enough of the question's keywords. It exists so the pipeline, tests
  and CI run with no API key; it is reported as "offline-extractive", never as an LLM.

Fail closed: if the LLM call errors, we return a REFUSAL that records the error,
instead of quietly switching to the baseline (which is what made the old benchmark
look perfect).

Run:  python -m app.generation.generator
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from app.config import Settings, get_settings
from app.generation.llm import DailyQuotaExceeded, LLMProvider, get_llm
from app.generation.prompts import (GROUNDED_SYSTEM_INSTRUCTION, GroundedAnswer, GroundedClaim,
                                    build_user_prompt)
from app.retrieval.sparse import tokenize

# Words that appear in many questions but say nothing about WHICH fact is wanted.
QUESTION_NOISE = {"maximum", "minimum", "default", "value", "set", "configured", "required",
                  "allowed", "number", "period", "time", "according", "policy", "standard",
                  "happens", "mean", "means", "indicate", "used", "use", "get", "need"}


def refusal(reason: str, answer: str = "I can't answer that from the available documents.") -> GroundedAnswer:
    return GroundedAnswer(has_sufficient_context=False, direct_answer=answer, claims=[],
                          confidence_level="REFUSAL", refusal_reason=reason)


class GroundedGenerator:
    def __init__(self, settings: Optional[Settings] = None, llm: Optional[LLMProvider] = None):
        self.settings = settings or get_settings()
        self.llm = llm if llm is not None else get_llm(self.settings)
        self.name = self.llm.name if self.llm else "offline-extractive"

    def generate(self, query: str, chunks: List[Dict[str, Any]]) -> Tuple[GroundedAnswer, Dict[str, Any]]:
        """Returns (answer, meta). meta = {"generator": ..., "error": str|None}."""
        meta: Dict[str, Any] = {"generator": self.name, "error": None}
        if not chunks:
            return refusal("No context chunks were retrieved."), meta
        if self.llm is None:
            return self._offline_extractive(query, chunks), meta
        try:
            ans = self.llm.structured(GROUNDED_SYSTEM_INSTRUCTION, build_user_prompt(query, chunks), GroundedAnswer)
            return _normalise(ans), meta
        except DailyQuotaExceeded:
            raise                                     # the caller must stop, not record 40 refusals
        except Exception as exc:                      # fail closed, and say why
            meta["error"] = f"{type(exc).__name__}: {exc}"[:500]
            return refusal(f"Generation failed: {meta['error']}"), meta

    # ------------------------------------------------------------------ offline
    def _offline_extractive(self, query: str, chunks: List[Dict[str, Any]]) -> GroundedAnswer:
        q_terms = {t for t in tokenize(query) if t not in QUESTION_NOISE}
        if not q_terms:
            return refusal("The question has no searchable keywords.")
        best: Tuple[float, str, str] = (0.0, "", "")
        for c in chunks:
            leaf = c.get("section_title", "").split(" > ")[-1]
            for line in c["content"].splitlines():
                line = line.strip().lstrip("-*0123456789. ").strip()
                if len(line) < 20:
                    continue
                terms = set(tokenize(line)) | set(tokenize(leaf))
                score = len(q_terms & terms) / len(q_terms)
                if score > best[0]:
                    best = (score, line, c["chunk_id"])
        score, line, cid = best
        if score < self.settings.offline_min_overlap:
            return refusal(f"Best evidence covers only {score:.0%} of the question's keywords "
                           f"(threshold {self.settings.offline_min_overlap:.0%}).")
        line = line.replace("**", "")
        return GroundedAnswer(
            has_sufficient_context=True,
            direct_answer=f"{line} [{cid}]",
            claims=[GroundedClaim(statement=line, supporting_chunk_ids=[cid])],
            confidence_level="MEDIUM" if score < 0.75 else "HIGH",
        )


def _normalise(ans: GroundedAnswer) -> GroundedAnswer:
    """Keep the two refusal signals consistent, whatever the model returned."""
    if ans.confidence_level == "REFUSAL" or not ans.has_sufficient_context:
        ans.has_sufficient_context = False
        ans.confidence_level = "REFUSAL"
    return ans


if __name__ == "__main__":
    gen = GroundedGenerator()
    chunk = {"chunk_id": "demo00000001", "doc_id": "demo.md", "section_title": "2.1 Least Privilege",
             "content": "- The maximum session duration for standard developer roles is 60 minutes."}
    for q in ["What is the session duration for developer roles?", "What is the Sydney Spot discount?"]:
        ans, meta = gen.generate(q, [chunk])
        print(meta["generator"], "|", q, "\n", ans.model_dump_json(indent=2), "\n")
