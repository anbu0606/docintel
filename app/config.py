"""
DocIntel - Central configuration.

Every setting lives here and is read from environment variables (or a `.env` file)
using pydantic-settings. The rest of the code imports `get_settings()` instead of
calling os.environ directly, so there is one place to see every knob.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---------- Paths ----------
    data_dir: Path = PROJECT_ROOT / "data"

    # ---------- LLM (answer generation + LLM-as-judge) ----------
    # gemini    -> Google Gemini (free tier key from Google AI Studio)
    # anthropic -> Claude (paid, prepaid credits)
    # offline   -> deterministic extractive baseline, no API, no cost
    llm_provider: Literal["gemini", "anthropic", "offline"] = "offline"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-haiku-4-5"
    llm_temperature: float = 0.0
    # Gemini 3.x models "think" before answering, which can take tens of seconds per call.
    # For short grounded answers, low thinking is plenty. Empty = don't send the setting
    # (needed for older models such as 2.5 that use a thinking budget instead).
    gemini_thinking_level: str = "low"      # minimal | low | medium | high | "" (model default)
    llm_timeout_s: int = 60                 # give up on a single LLM call after this many seconds
    # Free-tier quotas are counted PER MODEL, so judging with a different model than the
    # generator doubles what fits in a day, and also avoids a model grading its own answers.
    judge_model: str = ""                   # "" = same model as the generator
    # Save every successful LLM reply to data/llm_cache/ so a rerun never spends quota twice
    # (an interrupted benchmark simply resumes where it stopped).
    llm_cache: bool = True
    # Client-side pacing: never send more than this many requests per minute per model
    # (the free tier rejects anything faster with a 429). 0 = no pacing.
    llm_rpm: int = 0

    # ---------- Embeddings (dense retrieval) ----------
    # minilm  -> all-MiniLM-L6-v2 via Chroma's bundled ONNX runtime (384-dim, local, free)
    # gemini  -> gemini-embedding-001 (768-dim requested, needs GEMINI_API_KEY)
    # hashing -> feature-hashing bag of words (TEST ONLY: no semantics, no download)
    embedding_provider: Literal["minilm", "gemini", "hashing"] = "minilm"
    gemini_embedding_model: str = "gemini-embedding-001"  # supported until at least May 2028
    embedding_dim_gemini: int = 768

    # ---------- Vector store ----------
    vector_backend: Literal["chroma", "pgvector"] = "chroma"
    database_url: str = "postgresql://postgres:devpassword123@localhost:5432/docintel_db"

    # ---------- Retrieval ----------
    candidate_pool: int = 10        # how many results each engine returns before fusion
    rrf_k: int = 60                 # RRF smoothing constant
    default_top_k: int = 3
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # ---------- Guardrails ----------
    min_claim_overlap: float = 0.35   # verifier: share of claim keywords found in cited chunk
    offline_min_overlap: float = 0.5  # offline baseline refuses below this question/evidence overlap

    def chroma_dir(self) -> Path:
        # Separate folders per embedding model, so 384-dim and 768-dim vectors never mix.
        return self.data_dir / "chroma_db" / self.embedding_provider

    def chunks_path(self) -> Path:
        return self.data_dir / "processed" / "chunks.json"

    def raw_dir(self) -> Path:
        return self.data_dir / "raw"


@lru_cache
def get_settings() -> Settings:
    return Settings()
