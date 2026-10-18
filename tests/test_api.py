import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.generation.generator import GroundedGenerator


@pytest.fixture(scope="module")
def client(settings, chunks, retriever):
    app.state.chunks = chunks
    app.state.retriever = retriever
    app.state.generator = GroundedGenerator(settings, llm=None)
    with TestClient(app) as c:
        yield c


def test_health(client):
    body = client.get("/v1/health").json()
    assert body["status"] == "ok" and body["indexed_chunks"] >= 25


def test_query_returns_answer_sources_and_audit(client):
    r = client.post("/v1/query", json={"query": "What does error code ERR-KMS-009 indicate?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert len(body["sources"]) == 3 and body["citation_audit"]["status"] in {"PASS", "FLAGGED", "REFUSAL"}
    assert set(body["latency_ms"]) == {"retrieval", "generation_and_audit", "total"}


def test_validation_errors(client):
    assert client.post("/v1/query", json={"query": "hi there", "mode": "magic"}).status_code == 422
    assert client.post("/v1/query", json={"query": "hi there", "top_k": 50}).status_code == 422


def test_chunk_lookup(client, chunks):
    assert client.get(f"/v1/chunks/{chunks[0]['chunk_id']}").status_code == 200
    assert client.get("/v1/chunks/000000000000").status_code == 404
