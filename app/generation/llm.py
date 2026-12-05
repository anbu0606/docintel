"""
DocIntel - Pluggable LLM providers.

The rest of the system only ever calls:

    llm.structured(system_prompt, user_prompt, SomePydanticModel) -> SomePydanticModel

Each provider turns that into its own "structured output" feature:
  * Gemini:  response_mime_type="application/json" + response_schema=<Pydantic model>
  * Claude:  a forced tool call whose input_schema is the Pydantic model's JSON Schema
Then the JSON is validated by Pydantic, so a malformed answer raises instead of
silently flowing downstream.

Swapping provider is a config change (LLM_PROVIDER), not a code change.
"""

from __future__ import annotations

import copy
import hashlib
import random
import time
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Type, TypeVar

from pydantic import BaseModel

from app.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMProvider(Protocol):
    name: str

    def structured(self, system: str, user: str, schema: Type[T]) -> T: ...


class Pacer:
    """Spaces calls out so we stay under a requests-per-minute limit instead of
    bumping into 429 errors and retrying."""

    def __init__(self, rpm: int) -> None:
        self.interval = 60.0 / rpm if rpm > 0 else 0.0
        self._last = 0.0

    def wait(self) -> None:
        if self.interval:
            delay = self._last + self.interval - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._last = time.monotonic()


class DailyQuotaExceeded(RuntimeError):
    """The provider's requests-per-day quota is used up; retrying today is pointless."""


def _with_retries(fn, max_retries: int = 4, base: float = 1.0, cap: float = 20.0):
    """Truncated exponential backoff with jitter for rate limits / transient errors.

    wait = min(cap, base * 2**attempt) * random(0.5, 1.5)
    (the same formula our sample API guide in data/raw recommends).
    """
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # SDKs raise different classes; check the message
            msg = str(exc).lower()
            if "perday" in msg or "per day" in msg:
                raise DailyQuotaExceeded(str(exc)) from exc       # waiting minutes won't help
            transient = any(s in msg for s in ("429", "rate", "quota", "503", "overloaded", "timeout", "unavailable"))
            if not transient or attempt == max_retries:
                raise
            wait = min(cap, base * 2 ** attempt) * random.uniform(0.5, 1.5)
            # Say so, otherwise a long run looks frozen while it waits out a rate limit.
            print(f"    [retry {attempt + 1}/{max_retries}] {str(exc)[:90]!r} -> waiting {wait:.0f}s", flush=True)
            time.sleep(wait)


class GeminiProvider:
    def __init__(self, settings: Settings, model: Optional[str] = None) -> None:
        from google import genai

        if not settings.gemini_api_key:
            raise ValueError("LLM_PROVIDER=gemini needs GEMINI_API_KEY in .env")
        from google.genai import types

        self._client = genai.Client(api_key=settings.gemini_api_key,
                                    http_options=types.HttpOptions(timeout=settings.llm_timeout_s * 1000))
        self._model = model or settings.gemini_model
        self._temperature = settings.llm_temperature
        self._thinking = settings.gemini_thinking_level.strip().upper()
        self._pacer = Pacer(settings.llm_rpm)
        self.name = f"gemini:{self._model}"

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        from google.genai import types

        def call():
            self._pacer.wait()
            return self._client.models.generate_content(
                model=self._model,
                contents=user,
                config=types.GenerateContentConfig(
                    system_instruction=system,
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=self._temperature,
                    thinking_config=(types.ThinkingConfig(thinking_level=self._thinking)
                                     if self._thinking else None),
                ),
            )

        try:
            resp = _with_retries(call)
        except Exception as exc:
            # Some models (e.g. older or Lite ones) reject the thinking setting.
            # Drop it once, remember that, and try again.
            if self._thinking and "thinking" in str(exc).lower() and "429" not in str(exc):
                print(f"    [info] {self._model} does not accept thinking_level; continuing without it", flush=True)
                self._thinking = ""
                resp = _with_retries(call)
            else:
                raise
        return schema.model_validate_json(resp.text)


class AnthropicProvider:
    def __init__(self, settings: Settings, model: Optional[str] = None) -> None:
        import anthropic

        if not settings.anthropic_api_key:
            raise ValueError("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY in .env")
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key, timeout=settings.llm_timeout_s)
        self._model = model or settings.anthropic_model
        self._temperature = settings.llm_temperature
        self._pacer = Pacer(settings.llm_rpm)
        self.name = f"anthropic:{self._model}"

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        tool = {
            "name": "submit_answer",
            "description": "Submit the final answer in the required structure.",
            "input_schema": inline_json_schema(schema),
        }

        def call():
            self._pacer.wait()
            return self._client.messages.create(
                model=self._model,
                max_tokens=1500,
                temperature=self._temperature,
                system=system,
                tools=[tool],
                tool_choice={"type": "tool", "name": "submit_answer"},
                messages=[{"role": "user", "content": user}],
            )

        resp = _with_retries(call)
        for block in resp.content:
            if block.type == "tool_use":
                return schema.model_validate(block.input)
        raise ValueError("Claude did not return the structured tool call")


def inline_json_schema(schema: Type[BaseModel]) -> Dict[str, Any]:
    """Pydantic puts nested models under $defs and points at them with $ref.
    Inlining them gives every provider one flat, self-contained schema."""
    raw = schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {k: resolve(v) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(x) for x in node]
        return node

    return resolve(raw)


class CachedLLM:
    """Wraps a provider and stores each successful reply on disk, keyed by a hash of
    (model, schema, prompts). Same question + same context + same prompt = no new API call.
    Failed calls are never cached, so they are retried on the next run."""

    def __init__(self, inner: LLMProvider, cache_dir: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.dir = cache_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.hits = 0

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        key = hashlib.sha256(f"{self.name}|{schema.__name__}|{system}|{user}".encode("utf-8")).hexdigest()[:24]
        path = self.dir / f"{key}.json"
        if path.exists():
            self.hits += 1
            return schema.model_validate_json(path.read_text(encoding="utf-8"))
        result = self.inner.structured(system, user, schema)
        path.write_text(result.model_dump_json(), encoding="utf-8")
        return result


def _build(s: Settings, model: Optional[str]) -> Optional[LLMProvider]:
    if s.llm_provider == "gemini":
        llm: LLMProvider = GeminiProvider(s, model)
    elif s.llm_provider == "anthropic":
        llm = AnthropicProvider(s, model)
    else:
        return None
    return CachedLLM(llm, s.data_dir / "llm_cache") if s.llm_cache else llm


def get_llm(settings: Optional[Settings] = None) -> Optional[LLMProvider]:
    """Returns the configured provider, or None for offline mode."""
    s = settings or get_settings()
    return _build(s, None)


def get_judge_llm(settings: Optional[Settings] = None) -> Optional[LLMProvider]:
    """The LLM used as judge: JUDGE_MODEL if set, otherwise the generator's model."""
    s = settings or get_settings()
    return _build(s, s.judge_model or None)
