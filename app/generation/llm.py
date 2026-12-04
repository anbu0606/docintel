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
import random
import time
from typing import Any, Dict, Optional, Protocol, Type, TypeVar

from pydantic import BaseModel

from app.config import Settings, get_settings

T = TypeVar("T", bound=BaseModel)


class LLMProvider(Protocol):
    name: str

    def structured(self, system: str, user: str, schema: Type[T]) -> T: ...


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
            transient = any(s in msg for s in ("429", "rate", "quota", "503", "overloaded", "timeout", "unavailable"))
            if not transient or attempt == max_retries:
                raise
            wait = min(cap, base * 2 ** attempt) * random.uniform(0.5, 1.5)
            # Say so, otherwise a long run looks frozen while it waits out a rate limit.
            print(f"    [retry {attempt + 1}/{max_retries}] {str(exc)[:90]!r} -> waiting {wait:.0f}s", flush=True)
            time.sleep(wait)


class GeminiProvider:
    def __init__(self, settings: Settings) -> None:
        from google import genai

        if not settings.gemini_api_key:
            raise ValueError("LLM_PROVIDER=gemini needs GEMINI_API_KEY in .env")
        from google.genai import types

        self._client = genai.Client(api_key=settings.gemini_api_key,
                                    http_options=types.HttpOptions(timeout=settings.llm_timeout_s * 1000))
        self._model = settings.gemini_model
        self._temperature = settings.llm_temperature
        self._thinking = settings.gemini_thinking_level.strip().upper()
        self.name = f"gemini:{self._model}"

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        from google.genai import types

        def call():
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

        resp = _with_retries(call)
        return schema.model_validate_json(resp.text)


class AnthropicProvider:
    def __init__(self, settings: Settings) -> None:
        import anthropic

        if not settings.anthropic_api_key:
            raise ValueError("LLM_PROVIDER=anthropic needs ANTHROPIC_API_KEY in .env")
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key, timeout=settings.llm_timeout_s)
        self._model = settings.anthropic_model
        self._temperature = settings.llm_temperature
        self.name = f"anthropic:{self._model}"

    def structured(self, system: str, user: str, schema: Type[T]) -> T:
        tool = {
            "name": "submit_answer",
            "description": "Submit the final answer in the required structure.",
            "input_schema": inline_json_schema(schema),
        }

        def call():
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


def get_llm(settings: Optional[Settings] = None) -> Optional[LLMProvider]:
    """Returns the configured provider, or None for offline mode."""
    s = settings or get_settings()
    if s.llm_provider == "gemini":
        return GeminiProvider(s)
    if s.llm_provider == "anthropic":
        return AnthropicProvider(s)
    return None
