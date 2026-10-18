"""
DocIntel - Embedding providers.

An *embedding* turns text into a list of numbers (a vector) so that texts with
similar meaning end up close together. Every provider here has the same small
interface, so the vector stores (Chroma or pgvector) never care which model is used:

    embed_documents(list[str]) -> list[list[float]]   # used at indexing time
    embed_query(str)           -> list[float]         # used at question time
    name, dim                                          # recorded in benchmark reports
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import List, Protocol

from app.config import Settings, get_settings


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: List[str]) -> List[List[float]]: ...
    def embed_query(self, text: str) -> List[float]: ...


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 run locally through ONNX Runtime (ships with chromadb).

    384 dimensions, free, CPU only. The first run downloads the ~80 MB model into
    ~/.cache/chroma. This is the default for honest, reproducible benchmarks.
    """

    name = "all-MiniLM-L6-v2 (local ONNX)"
    dim = 384

    def __init__(self) -> None:
        from chromadb.utils import embedding_functions

        self._fn = embedding_functions.DefaultEmbeddingFunction()

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [list(map(float, v)) for v in self._fn(texts)]

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]


class GeminiEmbedder:
    """Google gemini-embedding-001 through the google-genai SDK.

    Uses task types: RETRIEVAL_DOCUMENT for chunks and RETRIEVAL_QUERY for questions,
    which tells the model to optimise each side for search.
    """

    def __init__(self, settings: Settings) -> None:
        from google import genai

        if not settings.gemini_api_key:
            raise ValueError("EMBEDDING_PROVIDER=gemini needs GEMINI_API_KEY")
        self._client = genai.Client(api_key=settings.gemini_api_key)
        self._model = settings.gemini_embedding_model
        self.dim = settings.embedding_dim_gemini
        self.name = f"{self._model} ({self.dim}-dim)"

    def _embed(self, texts: List[str], task: str) -> List[List[float]]:
        from google.genai import types

        out: List[List[float]] = []
        for start in range(0, len(texts), 50):  # small batches stay under request limits
            resp = self._client.models.embed_content(
                model=self._model,
                contents=texts[start:start + 50],
                config=types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim),
            )
            out.extend(_l2_normalise(list(e.values)) for e in resp.embeddings)
        return out

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class HashingEmbedder:
    """TEST-ONLY embedder: feature hashing of words and word pairs.

    It has no understanding of meaning (it is really a keyword model squeezed into a
    vector), but it is deterministic and needs no download, so unit tests and CI can
    exercise the whole pipeline offline. Never report benchmark numbers from it.
    """

    name = "hashing-bow (test only, no semantics)"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _vec(self, text: str) -> List[float]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        feats = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        v = [0.0] * self.dim
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
        return _l2_normalise(v)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


def _l2_normalise(v: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def get_embedder(settings: Settings | None = None) -> Embedder:
    s = settings or get_settings()
    if s.embedding_provider == "gemini":
        return GeminiEmbedder(s)
    if s.embedding_provider == "hashing":
        return HashingEmbedder()
    return MiniLMEmbedder()
