from app.generation.generator import GroundedGenerator
from app.generation.llm import inline_json_schema
from app.generation.prompts import GroundedAnswer, GroundedClaim
from app.generation.verifier import verify_citations

CHUNK = {"chunk_id": "aaaaaaaaaaaa", "doc_id": "d.md", "section_title": "3.1 Encryption at Rest",
         "content": "- Key rotation is enforced automatically every 365 calendar days."}


def answer(statement, ids):
    return GroundedAnswer(has_sufficient_context=True, direct_answer=f"{statement} [{ids[0]}]",
                          claims=[GroundedClaim(statement=statement, supporting_chunk_ids=ids)],
                          confidence_level="HIGH")


def test_verifier_passes_supported_claim():
    assert verify_citations(answer("Key rotation is enforced every 365 days.", ["aaaaaaaaaaaa"]), [CHUNK])["status"] == "PASS"


def test_verifier_flags_hallucinated_citation():
    rep = verify_citations(answer("Key rotation is enforced every 365 days.", ["ffffffffffff"]), [CHUNK])
    assert rep["status"] == "FLAGGED"
    assert "HALLUCINATED_CITATION" in {i["type"] for i in rep["issues"]}


def test_verifier_flags_wrong_number():
    rep = verify_citations(answer("Key rotation is enforced every 90 days.", ["aaaaaaaaaaaa"]), [CHUNK])
    assert "NUMERIC_MISMATCH" in {i["type"] for i in rep["issues"]}


def test_verifier_flags_unrelated_claim():
    rep = verify_citations(answer("Pagination uses opaque cursor tokens.", ["aaaaaaaaaaaa"]), [CHUNK])
    assert "UNSUPPORTED_CLAIM" in {i["type"] for i in rep["issues"]}


def test_refusal_is_not_scored_as_citation_failure():
    ref = GroundedAnswer(has_sufficient_context=False, direct_answer="No.", confidence_level="REFUSAL")
    assert verify_citations(ref, [CHUNK])["status"] == "REFUSAL"


def test_offline_answers_and_refuses(settings):
    gen = GroundedGenerator(settings, llm=None)
    ok, meta = gen.generate("How often is key rotation enforced?", [CHUNK])
    assert ok.confidence_level != "REFUSAL" and "365" in ok.direct_answer and meta["generator"] == "offline-extractive"
    no, _ = gen.generate("What is the Spot discount in Sydney?", [CHUNK])
    assert no.confidence_level == "REFUSAL"
    empty, _ = gen.generate("anything", [])
    assert empty.confidence_level == "REFUSAL"


def test_llm_failure_fails_closed(settings):
    class Broken:
        name = "broken"

        def structured(self, *a):
            raise ConnectionError("network down")

    ans, meta = GroundedGenerator(settings, llm=Broken()).generate("q?", [CHUNK])
    assert ans.confidence_level == "REFUSAL" and "network down" in meta["error"]


def test_llm_answer_is_normalised(settings):
    class Inconsistent:
        name = "fake"

        def structured(self, system, user, schema):
            assert "aaaaaaaaaaaa" in user                        # context reached the prompt
            return schema(has_sufficient_context=False, direct_answer="x", confidence_level="HIGH")

    ans, _ = GroundedGenerator(settings, llm=Inconsistent()).generate("q?", [CHUNK])
    assert ans.confidence_level == "REFUSAL"


def test_schema_for_providers_has_no_refs():
    assert "$ref" not in str(inline_json_schema(GroundedAnswer))


def test_anthropic_provider_parses_forced_tool_call(monkeypatch):
    """No network: replace the SDK client with a fake that returns a tool_use block."""
    from types import SimpleNamespace

    from app.config import Settings
    from app.generation import llm as llm_mod

    captured = {}

    class FakeMessages:
        def create(self, **kw):
            captured.update(kw)
            block = SimpleNamespace(type="tool_use", input={
                "has_sufficient_context": True, "direct_answer": "365 days [aaaaaaaaaaaa]",
                "claims": [{"statement": "Rotation every 365 days", "supporting_chunk_ids": ["aaaaaaaaaaaa"]}],
                "confidence_level": "HIGH", "refusal_reason": ""})
            return SimpleNamespace(content=[block])

    import anthropic
    monkeypatch.setattr(anthropic, "Anthropic", lambda api_key, **kw: SimpleNamespace(messages=FakeMessages()))
    prov = llm_mod.AnthropicProvider(Settings(llm_provider="anthropic", anthropic_api_key="test"))
    out = prov.structured("sys", "user", GroundedAnswer)
    assert out.claims[0].supporting_chunk_ids == ["aaaaaaaaaaaa"]
    assert captured["tool_choice"] == {"type": "tool", "name": "submit_answer"}


def test_gemini_schema_converts_offline():
    """google-genai converts the Pydantic model to its own Schema client-side."""
    from google import genai
    from google.genai import _transformers

    schema = _transformers.t_schema(genai.Client(api_key="test")._api_client, GroundedAnswer)
    assert "claims" in schema.properties


def test_retry_backoff_retries_transient_errors(monkeypatch):
    from app.generation import llm as llm_mod

    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("429 rate limit")
        return "ok"

    assert llm_mod._with_retries(flaky) == "ok" and calls["n"] == 3


def test_gemini_provider_sends_low_thinking_and_timeout(monkeypatch):
    """No network: capture what GeminiProvider would send to the SDK."""
    from types import SimpleNamespace

    from google import genai

    from app.config import Settings
    from app.generation import llm as llm_mod

    sent = {}

    class FakeModels:
        def generate_content(self, **kw):
            sent.update(kw)
            return SimpleNamespace(text='{"has_sufficient_context": false, "direct_answer": "no", '
                                        '"claims": [], "confidence_level": "REFUSAL", "refusal_reason": "x"}')

    def fake_client(api_key, http_options=None):
        sent["timeout"] = http_options.timeout
        return SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(genai, "Client", fake_client)
    prov = llm_mod.GeminiProvider(Settings(llm_provider="gemini", gemini_api_key="test", llm_timeout_s=30))
    out = prov.structured("sys", "user", GroundedAnswer)
    assert out.confidence_level == "REFUSAL"
    assert sent["timeout"] == 30000
    assert str(sent["config"].thinking_config.thinking_level).endswith("LOW")


def test_cached_llm_never_pays_twice(tmp_path):
    from app.generation.llm import CachedLLM

    calls = {"n": 0}

    class Inner:
        name = "fake:model"

        def structured(self, system, user, schema):
            calls["n"] += 1
            return schema(has_sufficient_context=False, direct_answer="no", confidence_level="REFUSAL")

    llm = CachedLLM(Inner(), tmp_path)
    a = llm.structured("s", "u", GroundedAnswer)
    b = llm.structured("s", "u", GroundedAnswer)
    llm.structured("s", "different question", GroundedAnswer)
    assert a == b and calls["n"] == 2 and llm.hits == 1


def test_daily_quota_is_not_retried(monkeypatch):
    import pytest

    from app.generation import llm as llm_mod

    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    calls = {"n": 0}

    def exhausted():
        calls["n"] += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier")

    with pytest.raises(llm_mod.DailyQuotaExceeded):
        llm_mod._with_retries(exhausted)
    assert calls["n"] == 1


def test_generator_lets_daily_quota_stop_the_run(settings):
    import pytest

    from app.generation.llm import DailyQuotaExceeded

    class OutOfQuota:
        name = "fake"

        def structured(self, *a):
            raise DailyQuotaExceeded("per day")

    with pytest.raises(DailyQuotaExceeded):
        GroundedGenerator(settings, llm=OutOfQuota()).generate("q?", [CHUNK])


def test_pacer_spaces_calls(monkeypatch):
    from app.generation import llm as llm_mod

    clock = {"t": 100.0}
    slept = []
    monkeypatch.setattr(llm_mod.time, "monotonic", lambda: clock["t"])
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: (slept.append(s), clock.__setitem__("t", clock["t"] + s)))
    p = llm_mod.Pacer(rpm=15)            # one call every 4 seconds
    p.wait(); p.wait()
    assert slept == [4.0]
    assert llm_mod.Pacer(rpm=0).interval == 0.0


def test_gemini_drops_thinking_when_model_rejects_it(monkeypatch):
    from types import SimpleNamespace

    from google import genai

    from app.config import Settings
    from app.generation import llm as llm_mod

    seen = []

    class FakeModels:
        def generate_content(self, **kw):
            seen.append(kw["config"].thinking_config)
            if kw["config"].thinking_config is not None:
                raise RuntimeError("400 INVALID_ARGUMENT: Thinking level is not supported for this model.")
            return SimpleNamespace(text='{"has_sufficient_context": false, "direct_answer": "no", '
                                        '"claims": [], "confidence_level": "REFUSAL", "refusal_reason": ""}')

    monkeypatch.setattr(genai, "Client", lambda api_key, http_options=None: SimpleNamespace(models=FakeModels()))
    prov = llm_mod.GeminiProvider(Settings(llm_provider="gemini", gemini_api_key="t"))
    assert prov.structured("s", "u", GroundedAnswer).confidence_level == "REFUSAL"
    prov.structured("s", "u2", GroundedAnswer)
    assert seen[0] is not None and seen[1] is None and seen[2] is None
