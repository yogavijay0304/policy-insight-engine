"""Unit tests for HybridRetriever (BM25 + dense vectors + RRF + per-doc diversity)."""

import hashlib

from src.cache import sha256_text
from src.config import settings
from src.ingest import ingest_directory
from src.retrieval import HybridRetriever, tokenize_policy_text
from src.schemas import DocumentChunk


class _KeywordHashEmbedder:
    """Deterministic offline embedder projecting policy tokens into 64 dims."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            for tok in tokenize_policy_text(text):
                digest = hashlib.md5(tok.encode("utf-8")).digest()
                bucket = int.from_bytes(digest[:2], "little") % self.dims
                vec[bucket] += 1.0
            vectors.append(vec)
        return vectors


def _make_chunk(doc_id: str, idx: int, section: str, text: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=f"{doc_id}_c{idx:03d}",
        doc_id=doc_id,
        filename=f"{doc_id}.md",
        section=section,
        page_number=1,
        text=text,
        content_hash=sha256_text(text),
    )


def test_tokenize_policy_text_preserves_codes_and_numbers() -> None:
    """Verify policy terms like AES-256, W-9, and numbers survive tokenization."""
    tokens = tokenize_policy_text("Contractors must use AES-256 USB drives and Form W-9 within 24 hours.")
    assert "aes-256" in tokens
    assert "w-9" in tokens
    assert "24" in tokens
    assert "usb" in tokens


def test_hybrid_rrf_combines_bm25_and_dense_signals() -> None:
    """Verify exact + semantic matches outrank single-dimension matches."""
    chunks = [
        _make_chunk("doc_a", 1, "Meals", "Daily meal reimbursement limit is $50 per day during travel."),
        _make_chunk("doc_b", 1, "PTO", "Full-time employees accrue 15 days of paid time off annually."),
        _make_chunk("doc_c", 1, "MFA", "Multi-factor authentication is mandatory for all SSO logins."),
    ]
    retriever = HybridRetriever(chunks=chunks, embedder=_KeywordHashEmbedder())
    hits = retriever.search("meal reimbursement $50", top_k_per_doc=1, max_total=3)

    assert len(hits) == 3
    assert hits[0].chunk.doc_id == "doc_a"
    assert hits[0].bm25_score > 0.0
    assert hits[0].vector_score > 0.0
    assert hits[0].rrf_score > hits[1].rrf_score


def test_per_document_diversity_prevents_large_doc_monopoly() -> None:
    """Verify per-doc cap keeps a shorter memo visible alongside a dominant handbook."""
    chunks = [
        _make_chunk(
            "doc_handbook",
            i,
            "Travel Meals",
            f"Section {i}: Travel meal reimbursement policy allows $50 daily meals.",
        )
        for i in range(1, 7)
    ]
    chunks.append(
        _make_chunk(
            "doc_memo",
            1,
            "Meal Cap Update",
            "Travel meal reimbursement allowance is $75 daily for all staff.",
        )
    )

    retriever = HybridRetriever(chunks=chunks, embedder=_KeywordHashEmbedder())
    hits = retriever.search(
        "travel meal reimbursement daily",
        top_k_per_doc=2,
        max_total=4,
        allow_backfill=False,
    )

    doc_ids = [h.chunk.doc_id for h in hits]
    assert doc_ids.count("doc_handbook") <= 2
    assert "doc_memo" in doc_ids


def test_sample_policy_corpus_surfaces_competing_documents() -> None:
    """Verify real sample corpus retrieves both sides of planted policy conflicts."""
    _docs, chunks = ingest_directory(settings.policies_dir)
    retriever = HybridRetriever(chunks=chunks, embedder=_KeywordHashEmbedder())

    meal_hits = retriever.search(
        "daily meal allowance reimbursement alcohol",
        top_k_per_doc=2,
        max_total=6,
    )
    meal_files = {h.chunk.filename for h in meal_hits}
    assert "01_employee_handbook_2024.md" in meal_files
    assert "03_travel_and_expense_policy.md" in meal_files

    usb_hits = retriever.search(
        "USB flash drives removable storage media encrypted",
        top_k_per_doc=2,
        max_total=6,
    )
    usb_files = {h.chunk.filename for h in usb_hits}
    assert "05_contractor_security_and_byod_memo.md" in usb_files
    assert "06_infosec_acceptable_use_policy.md" in usb_files


def test_empty_corpus_and_blank_query() -> None:
    """Verify graceful empty returns on empty index or blank query."""
    empty_retriever = HybridRetriever(chunks=[], embedder=_KeywordHashEmbedder())
    assert empty_retriever.search("remote work") == []

    chunks = [_make_chunk("doc_a", 1, "PTO", "15 days PTO")]
    retriever = HybridRetriever(chunks=chunks, embedder=_KeywordHashEmbedder())
    assert retriever.search("   ") == []
