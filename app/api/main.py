"""
DocIntel - FastAPI service.

Endpoints
  POST /v1/query            ask a question -> grounded answer + citations + audit
  GET  /v1/chunks/{id}      fetch one chunk (lets a UI show the cited source text)
  GET  /v1/eval/latest      latest saved benchmark summary
  GET  /v1/health           liveness + what the service is running with

Heavy objects (embedding model, vector store, BM25 index, LLM client) are built ONCE
in the lifespan handler at startup and kept on app.state, not rebuilt per request.

Run:  uvicorn app.api.main:app --port 8000      then open http://localhost:8000/docs
"""

from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from app.config import get_settings
from app.generation.generator import GroundedGenerator
from app.generation.verifier import verify_citations
from app.ingestion.chunker import load_chunks
from app.retrieval.hybrid import HybridRetriever


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    if not hasattr(app.state, "retriever"):          # tests may inject their own
        chunks = load_chunks(s.chunks_path())
        app.state.chunks = chunks
        app.state.retriever = HybridRetriever(chunks, s)
        app.state.generator = GroundedGenerator(s)
    yield


app = FastAPI(title="DocIntel - Hybrid RAG API", version="2.0.0", lifespan=lifespan,
              description="Hybrid retrieval (dense + BM25 + RRF), grounded generation and citation verification.")


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=1000,
                       examples=["What is CB_FAIL_THRESHOLD configured to?"])
    top_k: int = Field(default=3, ge=1, le=10)
    mode: Literal["dense_only", "sparse_only", "hybrid", "hybrid_rerank"] = "hybrid"


class Claim(BaseModel):
    statement: str
    supporting_chunk_ids: List[str]


class Source(BaseModel):
    chunk_id: str
    doc_id: str
    section_title: str
    content: str
    fused_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    dense_rank: Optional[int] = None
    sparse_rank: Optional[int] = None
    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rerank_score: Optional[float] = None


class QueryResponse(BaseModel):
    query: str
    mode: str
    direct_answer: str
    has_sufficient_context: bool
    confidence_level: str
    refusal_reason: str
    claims: List[Claim]
    sources: List[Source]
    citation_audit: Dict[str, Any]
    generator: str
    latency_ms: Dict[str, float]


def _answer(request: Request, req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    ret = request.app.state.retriever.search(req.query, top_k=req.top_k, mode=req.mode)
    chunks = ret["results"]
    t1 = time.perf_counter()
    answer, meta = request.app.state.generator.generate(req.query, chunks)
    audit = verify_citations(answer, chunks, get_settings().min_claim_overlap)
    t2 = time.perf_counter()
    return QueryResponse(
        query=req.query, mode=req.mode, direct_answer=answer.direct_answer,
        has_sufficient_context=answer.has_sufficient_context, confidence_level=answer.confidence_level,
        refusal_reason=answer.refusal_reason,
        claims=[Claim(**c.model_dump()) for c in answer.claims],
        sources=[Source(**{k: v for k, v in c.items() if k in Source.model_fields}) for c in chunks],
        citation_audit={**audit, "generation_error": meta["error"]},
        generator=meta["generator"],
        latency_ms={"retrieval": round((t1 - t0) * 1000, 1), "generation_and_audit": round((t2 - t1) * 1000, 1),
                    "total": round((t2 - t0) * 1000, 1)},
    )


@app.post("/v1/query", response_model=QueryResponse)
async def query(req: QueryRequest, request: Request):
    # Retrieval and LLM SDK calls are blocking; run them in a worker thread so the
    # event loop keeps serving other requests (e.g. /v1/health) meanwhile.
    try:
        return await run_in_threadpool(_answer, request, req)
    except RuntimeError as exc:                     # e.g. reranker extra not installed
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/v1/chunks/{chunk_id}")
async def get_chunk(chunk_id: str, request: Request):
    for c in request.app.state.chunks:
        if c["chunk_id"] == chunk_id:
            return {k: v for k, v in c.items() if k != "index_text"}
    raise HTTPException(status_code=404, detail="chunk not found")


@app.get("/v1/eval/latest")
async def eval_latest():
    path = get_settings().data_dir / "processed" / "benchmark_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No benchmark yet. Run: python -m app.evaluation.run_eval")
    report = json.loads(path.read_text(encoding="utf-8"))
    return {"metadata": report["metadata"], "summaries": {r["mode"]: r["summary"] for r in report["runs"]}}


@app.get("/v1/health")
async def health(request: Request):
    r = request.app.state.retriever
    return {"status": "ok", "indexed_chunks": len(request.app.state.chunks),
            "embedding_model": r.dense.embedder.name, "vector_backend": r.dense.store.name,
            "generator": request.app.state.generator.name,
            "modes": ["dense_only", "sparse_only", "hybrid", "hybrid_rerank"]}
