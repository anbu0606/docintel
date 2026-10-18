"""
DocIntel - Prompt templates and Pydantic output contracts.

The Pydantic models are the "contract" between our code and the LLM: the provider is
told to return JSON matching this schema, and Pydantic validates it on the way back.
PROMPT_VERSION is saved in every benchmark report, so a change in scores can be traced
to a prompt change.
"""

from typing import List, Literal

from pydantic import BaseModel, Field

PROMPT_VERSION = "grounded-v2"


class GroundedClaim(BaseModel):
    statement: str = Field(description="One atomic factual claim made in the answer.")
    supporting_chunk_ids: List[str] = Field(
        description="Exact CHUNK_ID values from the context that state this claim."
    )


class GroundedAnswer(BaseModel):
    has_sufficient_context: bool = Field(
        description="True only if the context fully answers the question; otherwise False."
    )
    direct_answer: str = Field(
        description="Concise answer with bracketed citations like [chunk_id], or a polite refusal."
    )
    claims: List[GroundedClaim] = Field(
        default_factory=list,
        description="Atomic breakdown of every factual claim with its supporting chunk IDs. Empty when refusing.",
    )
    confidence_level: Literal["HIGH", "MEDIUM", "LOW", "REFUSAL"] = Field(
        description="HIGH/MEDIUM/LOW based on how directly the context answers; REFUSAL when refusing."
    )
    refusal_reason: str = Field(
        default="", description="If refusing, what information is missing from the context."
    )


GROUNDED_SYSTEM_INSTRUCTION = """You are DocIntel, a question-answering assistant for internal engineering and compliance documents.

Answer the user's question using ONLY the context blocks provided. Each block starts with its CHUNK_ID.

RULES
1. Grounding: every fact in your answer must be stated in the context. Never use outside knowledge, never guess, never fill gaps.
2. Citations: split the answer into atomic claims. Each claim lists the CHUNK_ID(s) that state it. Only use CHUNK_IDs that appear in the context. Put the same IDs in brackets in direct_answer, e.g. "Keys rotate every 365 days [4ccd1d0a38f0]."
3. Copy numbers, units, codes and names exactly as written in the context.
4. Refusal: if the context does not contain the answer (or only part of it), set has_sufficient_context=false, confidence_level="REFUSAL", claims=[], write a short polite refusal in direct_answer and say what is missing in refusal_reason.
5. Return only JSON that matches the schema.
"""


def build_user_prompt(query: str, chunks: list) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        blocks.append(
            f"[CONTEXT BLOCK {i} | CHUNK_ID: {c['chunk_id']} | {c.get('doc_id', '')} > {c.get('section_title', '')}]\n"
            f"{c.get('content', '').strip()}"
        )
    return f"USER QUESTION: {query}\n\nRETRIEVED CONTEXT BLOCKS:\n\n" + "\n\n".join(blocks)


# ---------------- LLM-as-a-judge (evaluation only) ----------------

class JudgeVerdict(BaseModel):
    faithfulness: int = Field(ge=1, le=5, description="1 = contradicts or invents facts, 5 = every claim is supported by the context.")
    answer_relevance: int = Field(ge=1, le=5, description="1 = does not address the question, 5 = directly and completely answers it.")
    correct: bool = Field(description="True if the answer agrees with the reference answer (or correctly refuses when the reference is a refusal).")
    rationale: str = Field(description="One or two sentences explaining the scores.")


JUDGE_SYSTEM_INSTRUCTION = """You are a strict evaluator of a retrieval-augmented QA system.
You receive a question, the retrieved context, the system's answer, and a reference answer written by a human.

Score:
- faithfulness (1-5): are the answer's claims supported by the CONTEXT (not by your own knowledge)? A correct refusal scores 5.
- answer_relevance (1-5): does it directly answer the QUESTION?
- correct: does it agree with the REFERENCE answer? If the reference starts with REFUSAL, the system is correct only if it refused.
Be strict and consistent. Return only JSON matching the schema."""


def build_judge_prompt(question: str, context: str, answer: str, reference: str) -> str:
    return (
        f"QUESTION:\n{question}\n\nCONTEXT:\n{context}\n\n"
        f"SYSTEM ANSWER:\n{answer}\n\nREFERENCE ANSWER:\n{reference}"
    )
