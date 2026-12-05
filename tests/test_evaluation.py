import pytest

from app.evaluation.metrics import keywords_present, percentile, resolve_sections, retrieval_scores
from app.evaluation.run_eval import load_golden, main


def test_golden_set_shape():
    g = load_golden()
    assert len(g) == 40
    assert {t: sum(1 for x in g if x["tier"] == t) for t in ("single_hop", "multi_hop", "unanswerable")} == \
        {"single_hop": 15, "multi_hop": 15, "unanswerable": 10}
    assert len({x["id"] for x in g}) == 40


def test_every_label_resolves_and_keywords_exist_in_source(chunks):
    for tc in load_golden():
        expected = resolve_sections(tc["expected_sections"], chunks)
        ids = set().union(*expected.values()) if expected else set()
        text = " ".join(c["content"] for c in chunks if c["chunk_id"] in ids)
        assert keywords_present(text, tc["answer_keywords"]), tc["id"]


def test_bad_label_raises(chunks):
    with pytest.raises(ValueError):
        resolve_sections(["nope.md#9.9"], chunks)


def test_retrieval_scores():
    exp = {"a": {"1"}, "b": {"2"}}
    assert retrieval_scores(["x", "1", "y"], exp, "all") == {"hit": 1.0, "recall": 0.5, "rr": 0.5}
    assert retrieval_scores(["x", "1", "y"], exp, "any")["recall"] == 1.0
    assert retrieval_scores(["x"], exp, "all") == {"hit": 0.0, "recall": 0.0, "rr": 0.0}


def test_percentile_and_keywords():
    assert percentile(list(range(1, 101)), 95) == 95
    assert keywords_present("Retained for 2,555 days", ["2555 days"])


def test_eval_smoke(settings, retriever):
    rep = main(["--limit", "6", "--no-save", "--modes", "dense_only,hybrid"], settings=settings, retriever=retriever)
    assert [r["mode"] for r in rep["runs"]] == ["dense_only", "hybrid"]
    assert rep["metadata"]["golden_set_size"] == 6


def test_llm_modes_limits_generation_to_chosen_modes(settings, retriever):
    rep = main(["--limit", "4", "--no-save", "--modes", "dense_only,hybrid", "--llm-modes", "hybrid"],
               settings=settings, retriever=retriever)
    dense, hybrid = rep["runs"]
    assert dense["summary"]["answer_accuracy"] == "-" and dense["summary"]["recall_at_k"] >= 0
    assert hybrid["summary"]["answer_accuracy"] != "-"
    assert all(r["generated"] is False for r in dense["rows"])
