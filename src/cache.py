"""SQLite-backed disk cache for embeddings and structured Gemini responses.

Keyed by SHA-256 content hashes so unchanged policy documents and prompts
consume zero Gemini API free-tier quota across repeated runs.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def sha256_text(text: str) -> str:
    """Return a deterministic SHA-256 hex digest for a string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class CacheStats:
    """Runtime counters for cache efficiency reporting."""

    embedding_hits: int = 0
    embedding_misses: int = 0
    llm_hits: int = 0
    llm_misses: int = 0

    @property
    def total_hits(self) -> int:
        return self.embedding_hits + self.llm_hits

    @property
    def total_misses(self) -> int:
        return self.embedding_misses + self.llm_misses


class SQLiteCache:
    """Thread-safe local SQLite cache for vectors and JSON LLM outputs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.stats = CacheStats()
        self._init_tables()

    def _init_tables(self) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    content_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    vector_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (content_hash, model, dimensions)
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT NOT NULL,
                    model TEXT NOT NULL,
                    schema_name TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    PRIMARY KEY (cache_key, model, schema_name)
                )
                """
            )

    def get_embedding(
        self, content_hash: str, model: str, dimensions: int
    ) -> Optional[list[float]]:
        """Retrieve a cached embedding vector if present."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT vector_json FROM embeddings
                WHERE content_hash = ? AND model = ? AND dimensions = ?
                """,
                (content_hash, model, dimensions),
            ).fetchone()
        if row is None:
            self.stats.embedding_misses += 1
            return None
        self.stats.embedding_hits += 1
        return json.loads(row[0])

    def set_embedding(
        self, content_hash: str, model: str, dimensions: int, vector: list[float]
    ) -> None:
        """Store an embedding vector on disk."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO embeddings
                (content_hash, model, dimensions, vector_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (content_hash, model, dimensions, json.dumps(vector), time.time()),
            )

    def get_response(
        self, cache_key: str, model: str, schema_name: str
    ) -> Optional[str]:
        """Retrieve a cached structured JSON response string if present."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT payload_json FROM responses
                WHERE cache_key = ? AND model = ? AND schema_name = ?
                """,
                (cache_key, model, schema_name),
            ).fetchone()
        if row is None:
            self.stats.llm_misses += 1
            return None
        self.stats.llm_hits += 1
        return row[0]

    def set_response(
        self, cache_key: str, model: str, schema_name: str, payload_json: str
    ) -> None:
        """Persist a structured JSON response string on disk."""
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO responses
                (cache_key, model, schema_name, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (cache_key, model, schema_name, payload_json, time.time()),
            )

    def count_entries(self) -> dict[str, int]:
        """Return total cached embedding and response row counts."""
        with self._lock:
            emb_count = self._conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
            res_count = self._conn.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
        return {"embeddings": int(emb_count), "responses": int(res_count)}

    def clear(self) -> None:
        """Remove all cached entries (useful in tests or forced refresh)."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM embeddings")
            self._conn.execute("DELETE FROM responses")

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()
