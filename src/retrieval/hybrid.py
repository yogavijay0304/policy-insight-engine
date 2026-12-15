"""Hybrid retriever combining dense Gemini embeddings, BM25, RRF, and per-doc diversity."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import Settings, settings
from src.schemas import DocumentChunk, RetrievalHit

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-/.][a-z0-9]+)*")


class Embedder(Protocol):
    """Minimal protocol satisfied by GeminiClient and offline test doubles."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...


def tokenize_policy_text(text: str) -> list[str]:
    """Tokenize policy text while preserving numbers, codes (AES-256), and terms."""
    return _TOKEN_RE.findall(text.lower())


def _l2_normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalization guarding against zero-norm vectors."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def _l2_normalize_vector(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0.0 else vec


class HybridRetriever:
    """Hybrid dense + sparse retriever with Reciprocal Rank Fusion and doc diversity.

    Why per-document diversity matters for contradiction detection:
    A 50-page handbook can easily capture all top-k global slots for a query,
    hiding a 1-page memo that contradicts it. Enforcing a per-doc cap ensures
    evidence from competing policy documents surfaces side-by-side.
    """

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embedder: Embedder,
        cfg: Settings = settings,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder = embedder
        self.cfg = cfg

        self._bm25: BM25Okapi | None = None
        self._dense_matrix: np.ndarray | None = None

        if self.chunks:
            self._build_index()

    def _build_index(self) -> None:
        corpus_texts = [f"{c.section}\n{c.text}" for c in self.chunks]
        tokenized_corpus = [tokenize_policy_text(t) for t in corpus_texts]
        self._bm25 = BM25Okapi(tokenized_corpus)

        raw_vectors = self.embedder.embed_texts(corpus_texts)
        matrix = np.asarray(raw_vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(self.chunks):
            raise ValueError(
                f"Expected embedding matrix of shape ({len(self.chunks)}, D), got {matrix.shape}."
            )
        self._dense_matrix = _l2_normalize_matrix(matrix)

    def search(
        self,
        query: str,
        top_k_per_doc: int | None = None,
        max_total: int | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        allow_backfill: bool = True,
    ) -> list[RetrievalHit]:
        """Retrieve relevant chunks via BM25 + dense cosine RRF with per-doc caps."""
        if not self.chunks or not query.strip():
            return []

        assert self._bm25 is not None and self._dense_matrix is not None

        per_doc_cap = top_k_per_doc if top_k_per_doc is not None else self.cfg.top_k_per_doc
        total_cap = max_total if max_total is not None else self.cfg.max_total_chunks

        # 1. Sparse BM25 scores
        query_tokens = tokenize_policy_text(query)
        bm25_scores = (
            np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float32)
            if query_tokens
            else np.zeros(len(self.chunks), dtype=np.float32)
        )

        # 2. Dense cosine similarity
        q_vecs = self.embedder.embed_texts([query])
        q_norm = _l2_normalize_vector(np.asarray(q_vecs[0], dtype=np.float32))
        vector_scores = self._dense_matrix @ q_norm

        # 3. Rank lists -> Reciprocal Rank Fusion
        # Only assign BM25 rank credit to chunks with positive lexical overlap.
        bm25_positive_indices = [
            int(i)
            for i in np.argsort(-bm25_scores, kind="stable")
            if float(bm25_scores[i]) > 0.0
        ]
        bm25_ranks = {idx: rank + 1 for rank, idx in enumerate(bm25_positive_indices)}

        vector_order = [int(i) for i in np.argsort(-vector_scores, kind="stable")]
        vector_ranks = {idx: rank + 1 for rank, idx in enumerate(vector_order)}

        scored_indices: list[tuple[int, float]] = []
        for idx in range(len(self.chunks)):
            rrf = 0.0
            if idx in bm25_ranks:
                rrf += bm25_weight / (rrf_k + bm25_ranks[idx])
            rrf += vector_weight / (rrf_k + vector_ranks[idx])
            scored_indices.append((idx, rrf))

        scored_indices.sort(key=lambda item: item[1], reverse=True)

        # 4. Per-document diversity selection
        selected_indices: list[int] = []
        selected_set: set[int] = set()
        doc_counts: dict[str, int] = defaultdict(int)

        for idx, _score in scored_indices:
            if len(selected_indices) >= total_cap:
                break
            doc_id = self.chunks[idx].doc_id
            if doc_counts[doc_id] < per_doc_cap:
                selected_indices.append(idx)
                selected_set.add(idx)
                doc_counts[doc_id] += 1

        # Optional backfill if fewer than max_total diverse hits exist
        if allow_backfill and len(selected_indices) < total_cap:
            for idx, _score in scored_indices:
                if len(selected_indices) >= total_cap:
                    break
                if idx not in selected_set:
                    selected_indices.append(idx)
                    selected_set.add(idx)

        rrf_lookup = dict(scored_indices)
        return [
            RetrievalHit(
                chunk=self.chunks[idx],
                bm25_score=float(bm25_scores[idx]),
                vector_score=float(vector_scores[idx]),
                rrf_score=float(rrf_lookup[idx]),
            )
            for idx in selected_indices
        ]
