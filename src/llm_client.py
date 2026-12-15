"""Free-tier-aware Gemini API client with pacing, retries, usage logging, and caching.

Designed specifically around Google AI Studio Free Tier constraints:
- Enforces minimum spacing between live requests (RPM pacing)
- Retries transient / 429 rate-limit errors with exponential backoff
- Caches embeddings and structured JSON responses in SQLite by content hash
- Tracks token usage, latency, retries, and cache hit counts
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from src.cache import SQLiteCache, sha256_text
from src.config import Settings, settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


@dataclass
class UsageMetrics:
    """Telemetry tracked across all Gemini calls in a session."""

    live_generation_calls: int = 0
    live_embedding_calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_latency_ms: float = 0.0


class RateLimiter:
    """Thread-safe minimum-interval rate limiter for RPM compliance."""

    def __init__(self, rpm_limit: int) -> None:
        self.min_interval = 60.0 / max(1, rpm_limit)
        self._lock = threading.Lock()
        self._last_call_ts = 0.0

    def wait_if_needed(self, sleep_fn: Callable[[float], None] = time.sleep) -> None:
        """Block briefly if the previous request was too recent."""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call_ts
            if self._last_call_ts > 0 and elapsed < self.min_interval:
                sleep_fn(self.min_interval - elapsed)
            self._last_call_ts = time.monotonic()


def _is_retryable_error(exc: Exception) -> bool:
    """Identify transient network or Gemini quota (429/503) exceptions."""
    msg = str(exc).lower()
    retry_signals = (
        "429",
        "resource_exhausted",
        "resource exhausted",
        "rate limit",
        "quota",
        "503",
        "unavailable",
        "timeout",
        "timed out",
        "connection",
    )
    return any(sig in msg for sig in retry_signals)


class GeminiClient:
    """Unified wrapper over `google.genai.Client` with structured output & caching."""

    def __init__(
        self,
        cfg: Settings = settings,
        cache: Optional[SQLiteCache] = None,
        client: Optional[Any] = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.cache = cache or SQLiteCache(cfg.cache_db_path)
        self._client = client
        self._sleep_fn = sleep_fn
        self._limiter = RateLimiter(cfg.rpm_limit)
        self.metrics = UsageMetrics()

    def _get_sdk_client(self) -> Any:
        if self._client is None:
            if not self.cfg.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is missing. Set it in your .env file before calling Gemini."
                )
            self._client = genai.Client(api_key=self.cfg.gemini_api_key)
        return self._client

    def _call_with_retry(self, operation_name: str, fn: Callable[[], Any]) -> Any:
        """Execute a Gemini API call with RPM pacing and exponential backoff."""
        delay = 2.0
        for attempt in range(self.cfg.max_retries + 1):
            self._limiter.wait_if_needed(self._sleep_fn)
            start = time.perf_counter()
            try:
                result = fn()
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                self.metrics.total_latency_ms += elapsed_ms
                logger.debug("%s succeeded in %.1f ms", operation_name, elapsed_ms)
                return result
            except Exception as exc:
                if attempt >= self.cfg.max_retries or not _is_retryable_error(exc):
                    raise
                self.metrics.retries += 1
                logger.warning(
                    "%s transient error (attempt %d/%d): %s. Retrying in %.1fs",
                    operation_name,
                    attempt + 1,
                    self.cfg.max_retries,
                    exc,
                    delay,
                )
                self._sleep_fn(delay)
                delay *= 2.0
        raise RuntimeError(f"{operation_name} exhausted retries unexpectedly.")

    def _record_usage(self, response: Any) -> None:
        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            return
        self.metrics.input_tokens += int(getattr(usage, "prompt_token_count", 0) or 0)
        self.metrics.output_tokens += int(
            getattr(usage, "candidates_token_count", 0) or 0
        )

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: str = "",
        temperature: float = 0.0,
        use_cache: bool = True,
    ) -> T:
        """Generate and validate a Pydantic-structured response with disk caching."""
        model = self.cfg.gemini_generation_model
        schema_name = response_schema.__name__
        cache_key = sha256_text(f"{system_instruction}\n---\n{prompt}\n---\n{temperature}")

        if use_cache:
            cached_json = self.cache.get_response(cache_key, model, schema_name)
            if cached_json is not None:
                self.metrics.cache_hits += 1
                return response_schema.model_validate_json(cached_json)

        sdk = self._get_sdk_client()
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=response_schema,
            system_instruction=system_instruction or None,
            temperature=temperature,
        )

        def _invoke() -> Any:
            return sdk.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )

        response = self._call_with_retry(f"generate_structured({schema_name})", _invoke)
        self.metrics.live_generation_calls += 1
        self._record_usage(response)

        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise ValueError(f"Empty response from Gemini for schema {schema_name}.")

        parsed = response_schema.model_validate_json(raw_text)
        if use_cache:
            self.cache.set_response(cache_key, model, schema_name, parsed.model_dump_json())
        return parsed

    def embed_texts(
        self,
        texts: list[str],
        batch_size: int = 32,
        use_cache: bool = True,
    ) -> list[list[float]]:
        """Embed a list of strings using cache-first lookup + batched API calls."""
        if not texts:
            return []

        model = self.cfg.gemini_embedding_model
        dims = self.cfg.embedding_dimensions
        results: list[Optional[list[float]]] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_hashes: list[str] = []

        for idx, text in enumerate(texts):
            h = sha256_text(text)
            if use_cache:
                cached_vec = self.cache.get_embedding(h, model, dims)
                if cached_vec is not None:
                    self.metrics.cache_hits += 1
                    results[idx] = cached_vec
                    continue
            missing_indices.append(idx)
            missing_hashes.append(h)

        if missing_indices:
            sdk = self._get_sdk_client()
            embed_cfg = types.EmbedContentConfig(output_dimensionality=dims)
            for start in range(0, len(missing_indices), batch_size):
                batch_idx = missing_indices[start : start + batch_size]
                batch_hashes = missing_hashes[start : start + batch_size]
                batch_texts = [texts[i] for i in batch_idx]

                def _invoke(contents: list[str] = batch_texts) -> Any:
                    return sdk.models.embed_content(
                        model=model,
                        contents=contents,
                        config=embed_cfg,
                    )

                response = self._call_with_retry(
                    f"embed_texts(batch={len(batch_texts)})", _invoke
                )
                self.metrics.live_embedding_calls += 1

                embeddings = getattr(response, "embeddings", None) or []
                if len(embeddings) != len(batch_texts):
                    raise ValueError(
                        f"Expected {len(batch_texts)} embeddings, received {len(embeddings)}."
                    )

                for i, h, emb_obj in zip(batch_idx, batch_hashes, embeddings):
                    vec = list(emb_obj.values)
                    results[i] = vec
                    if use_cache:
                        self.cache.set_embedding(h, model, dims, vec)

        return [vec for vec in results if vec is not None]
