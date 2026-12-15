"""Unit tests for SQLiteCache and rate-limited GeminiClient using offline fakes."""

from pathlib import Path
from types import SimpleNamespace

from pydantic import BaseModel

from src.cache import SQLiteCache, sha256_text
from src.config import Settings
from src.llm_client import GeminiClient


class _DummyOutput(BaseModel):
    topic: str
    summary: str


class _FakeModels:
    def __init__(self, fail_once_on_generate: bool = False) -> None:
        self.generate_calls = 0
        self.embed_calls = 0
        self.embed_batches: list[list[str]] = []
        self._fail_once = fail_once_on_generate

    def generate_content(self, model: str, contents: str, config: object) -> object:
        self.generate_calls += 1
        if self._fail_once and self.generate_calls == 1:
            raise RuntimeError("429 RESOURCE_EXHAUSTED: free tier quota hit")
        return SimpleNamespace(
            text='{"topic": "pto_policy", "summary": "15 days PTO for US FTEs."}',
            usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=15),
        )

    def embed_content(self, model: str, contents: list[str], config: object) -> object:
        self.embed_calls += 1
        self.embed_batches.append(list(contents))
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[float(len(text)), 0.5, 0.25]) for text in contents
            ]
        )


class _FakeSDK:
    def __init__(self, fail_once_on_generate: bool = False) -> None:
        self.models = _FakeModels(fail_once_on_generate=fail_once_on_generate)


def test_sqlite_cache_roundtrip(tmp_path: Path) -> None:
    """Verify embedding and JSON response persistence and hit/miss counters."""
    cache = SQLiteCache(tmp_path / "cache.sqlite3")
    h = sha256_text("Meal allowance is $50/day.")

    assert cache.get_embedding(h, "gemini-embedding-001", 768) is None
    cache.set_embedding(h, "gemini-embedding-001", 768, [0.1, 0.2, 0.3])
    assert cache.get_embedding(h, "gemini-embedding-001", 768) == [0.1, 0.2, 0.3]
    assert cache.stats.embedding_misses == 1
    assert cache.stats.embedding_hits == 1

    cache.set_response("k1", "gemini-2.5-flash", "_DummyOutput", '{"topic":"a","summary":"b"}')
    assert cache.get_response("k1", "gemini-2.5-flash", "_DummyOutput") is not None
    assert cache.count_entries() == {"embeddings": 1, "responses": 1}

    cache.clear()
    assert cache.count_entries() == {"embeddings": 0, "responses": 0}
    cache.close()


def test_gemini_client_caches_and_retries(tmp_path: Path) -> None:
    """Verify 429 retry backoff, usage telemetry, and cache reuse on repeat calls."""
    cfg = Settings(
        gemini_api_key="test-key",
        rpm_limit=120,
        max_retries=2,
        cache_db_path=tmp_path / "llm.sqlite3",
    )
    fake_sdk = _FakeSDK(fail_once_on_generate=True)
    client = GeminiClient(cfg=cfg, client=fake_sdk, sleep_fn=lambda _s: None)

    out1 = client.generate_structured("Extract PTO rule", _DummyOutput)
    out2 = client.generate_structured("Extract PTO rule", _DummyOutput)

    assert out1 == out2
    assert out1.topic == "pto_policy"
    assert client.metrics.retries == 1
    assert client.metrics.live_generation_calls == 1
    assert client.metrics.cache_hits == 1
    assert client.metrics.input_tokens == 40
    assert client.metrics.output_tokens == 15
    client.cache.close()


def test_gemini_client_batched_embedding_cache(tmp_path: Path) -> None:
    """Verify embed_texts only sends uncached texts to the API."""
    cfg = Settings(
        gemini_api_key="test-key",
        rpm_limit=120,
        cache_db_path=tmp_path / "emb.sqlite3",
    )
    fake_sdk = _FakeSDK()
    client = GeminiClient(cfg=cfg, client=fake_sdk, sleep_fn=lambda _s: None)

    vecs1 = client.embed_texts(["alpha", "beta"])
    vecs2 = client.embed_texts(["beta", "gamma"])

    assert len(vecs1) == 2
    assert len(vecs2) == 2
    assert vecs1[1] == vecs2[0]  # 'beta' came from cache
    assert fake_sdk.models.embed_batches == [["alpha", "beta"], ["gamma"]]
    assert client.metrics.live_embedding_calls == 2
    assert client.metrics.cache_hits == 1
    client.cache.close()
