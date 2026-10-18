import pytest

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.sparse import SparseRetriever, tokenize


def test_tokenizer_keeps_identifiers_and_strips_trailing_punctuation():
    toks = tokenize("Error `ERR-KMS-009`: lasts 60 minutes. CB_FAIL_THRESHOLD=5")
    assert "err-kms-009" in toks and "kms" in toks
    assert "minutes" in toks and "minutes." not in toks
    assert "cb_fail_threshold" in toks and "5" in toks
    assert "the" not in tokenize("the error")


def test_bm25_puts_exact_error_code_first(chunks):
    top = SparseRetriever(chunks).search("What does ERR-KMS-009 mean?", top_k=1)[0]
    assert "ERR-KMS-009" in top["content"]


def test_bm25_returns_nothing_without_shared_terms(chunks):
    assert SparseRetriever(chunks).search("zzzz qqqq", top_k=3) == []


def test_rrf_matches_hand_calculation():
    dense = [{"chunk_id": "A"}, {"chunk_id": "B"}, {"chunk_id": "C"}]
    sparse = [{"chunk_id": "B"}, {"chunk_id": "D"}, {"chunk_id": "A"}]
    fused = reciprocal_rank_fusion(dense, sparse, k_constant=60, top_n=4)
    assert [f["chunk_id"] for f in fused] == ["B", "A", "D", "C"]
    assert fused[0]["rrf_score"] == pytest.approx(1 / 62 + 1 / 61, abs=1e-6)
    assert fused[0]["matched_sources"] == ["dense", "sparse"]
    assert fused[2]["dense_rank"] is None and fused[2]["sparse_rank"] == 2


def test_rrf_keeps_scores_from_both_engines():
    fused = reciprocal_rank_fusion([{"chunk_id": "A", "dense_score": 0.9}],
                                   [{"chunk_id": "A", "sparse_score": 7.0}], top_n=1)
    assert fused[0]["dense_score"] == 0.9 and fused[0]["sparse_score"] == 7.0
