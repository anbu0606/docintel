"""Shared fixtures. Every test runs offline: hashing embeddings, offline generator,
a temporary Chroma folder. No API keys, no model downloads, no network."""

import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("EMBEDDING_PROVIDER", "hashing")
os.environ.setdefault("LLM_PROVIDER", "offline")

from app.config import Settings  # noqa: E402
from app.ingestion.chunker import load_chunks, process_all_raw_documents  # noqa: E402


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    data = tmp_path_factory.mktemp("data")
    (data / "processed").mkdir()
    shutil.copytree(ROOT / "data" / "raw", data / "raw")   # copy, not symlink: works on Windows
    s = Settings(data_dir=data, embedding_provider="hashing", llm_provider="offline", vector_backend="chroma")
    process_all_raw_documents(s.raw_dir(), s.chunks_path())
    return s


@pytest.fixture(scope="session")
def chunks(settings):
    return load_chunks(settings.chunks_path())


@pytest.fixture(scope="session")
def retriever(settings, chunks):
    from app.retrieval.hybrid import HybridRetriever
    return HybridRetriever(chunks, settings)
