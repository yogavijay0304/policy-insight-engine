"""End-to-end pipeline orchestrator decoupled from the Streamlit UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from src.analysis import (
    PolicyQAEngine,
    build_executive_brief,
    detect_conflicts,
    extract_claims_corpus,
)
from src.config import Settings, settings
from src.ingest import ingest_directory, ingest_files
from src.llm_client import GeminiClient
from src.retrieval import HybridRetriever
from src.schemas import (
    ConflictReport,
    DocumentChunk,
    DocumentMetadata,
    ExecutiveBrief,
    PolicyClaim,
)


@dataclass
class EngineState:
    """In-memory state produced by a full multi-document analysis run."""

    docs: list[DocumentMetadata]
    chunks: list[DocumentChunk]
    claims: list[PolicyClaim]
    reports: list[ConflictReport]
    brief: ExecutiveBrief
    retriever: HybridRetriever
    qa_engine: PolicyQAEngine
    client: GeminiClient


def run_full_pipeline(
    paths: Optional[list[Path]] = None,
    directory: Optional[Path] = None,
    cfg: Settings = settings,
    client: Optional[GeminiClient] = None,
) -> EngineState:
    """Ingest policies, build hybrid index, extract claims, detect conflicts, and init Q&A."""
    llm_client = client or GeminiClient(cfg=cfg)

    if paths is not None:
        docs, chunks = ingest_files(paths, cfg=cfg)
    else:
        docs, chunks = ingest_directory(directory=directory, cfg=cfg)

    retriever = HybridRetriever(chunks=chunks, embedder=llm_client, cfg=cfg)
    claims = extract_claims_corpus(docs=docs, chunks=chunks, llm_client=llm_client)
    reports = detect_conflicts(claims=claims, llm_client=llm_client)
    brief = build_executive_brief(docs=docs, claims=claims, reports=reports)
    qa_engine = PolicyQAEngine(
        retriever=retriever,
        llm_client=llm_client,
        conflict_reports=reports,
    )

    return EngineState(
        docs=docs,
        chunks=chunks,
        claims=claims,
        reports=reports,
        brief=brief,
        retriever=retriever,
        qa_engine=qa_engine,
        client=llm_client,
    )
