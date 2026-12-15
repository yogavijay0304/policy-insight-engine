"""End-to-end pipeline integration tests and Streamlit app import verification."""

import ast
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

from src.config import PROJECT_ROOT, Settings
from src.llm_client import GeminiClient
from src.pipeline import run_full_pipeline
from src.retrieval import tokenize_policy_text
from src.schemas import ConflictStatus


class _EndToEndFakeModels:
    """Offline Gemini SDK double handling embeddings, extraction, conflicts, and Q&A."""

    def embed_content(self, model: str, contents: list[str], config: object) -> object:
        embeddings = []
        for text in contents:
            vec = [0.0] * 64
            for tok in tokenize_policy_text(text):
                digest = hashlib.md5(tok.encode("utf-8")).digest()
                vec[int.from_bytes(digest[:2], "little") % 64] += 1.0
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)

    def generate_content(self, model: str, contents: str, config: object) -> object:
        schema_name = getattr(config, "response_schema", None).__name__
        lower = contents.lower()

        if schema_name == "PolicyClaimExtractionBatch":
            claims = []
            if "expense up to **$50 per day** for meals" in lower:
                claims.append(
                    {
                        "topic": "meal_reimbursement_limit",
                        "rule_statement": "Employees may expense up to $50/day for meals.",
                        "subject_scope": "All full-time US employees",
                        "effective_date": "2024-01-15",
                        "modality": "NUMERIC_LIMIT",
                        "numeric_value": "$50/day",
                        "verbatim_quote": "Employees traveling on approved company business may expense up to $50 per day for meals",
                    }
                )
            elif "daily meal per diem of up to **$75 per day**" in lower:
                claims.append(
                    {
                        "topic": "meal_reimbursement_limit",
                        "rule_statement": "Full-time employees are eligible for up to $75/day for meals.",
                        "subject_scope": "All full-time employees",
                        "effective_date": "2024-06-01",
                        "modality": "NUMERIC_LIMIT",
                        "numeric_value": "$75/day",
                        "verbatim_quote": "full-time employees are eligible for a daily meal per diem of up to $75 per day",
                    }
                )
            elif "reported to infosec within **24 hours**" in lower:
                claims.append(
                    {
                        "topic": "security_incident_reporting",
                        "rule_statement": "Report suspected security incidents to InfoSec within 24 hours.",
                        "subject_scope": "All personnel",
                        "effective_date": None,
                        "modality": "REQUIRED",
                        "numeric_value": "24 hours",
                        "verbatim_quote": "reported to InfoSec within 24 hours",
                    }
                )
            payload = {"claims": claims}

        elif schema_name == "ConflictJudgmentDraft":
            if "meal_reimbursement_limit" in lower:
                payload = {
                    "status": "CONTRADICTION",
                    "severity": "HIGH",
                    "summary": "2024 Handbook sets $50/day vs Travel Policy setting $75/day.",
                    "reasoning": "Overlapping FTE scope without explicit superseding clause.",
                    "recommended_resolution": "Update the 2024 Handbook to $75/day.",
                }
            else:
                payload = {
                    "status": "CONSENSUS",
                    "severity": "NONE",
                    "summary": "Policies agree on 24-hour incident reporting.",
                    "reasoning": "Consistent reporting window across documents.",
                    "recommended_resolution": None,
                }

        elif schema_name == "_GroundedAnswerDraft":
            payload = {
                "answer": "Policies disagree: 2024 Handbook lists $50/day while Travel Policy lists $75/day.",
                "citations": [
                    {
                        "filename": "01_employee_handbook_2024.md",
                        "page_or_section": "3. Business Travel & Meal Reimbursements (p. 1)",
                        "verbatim_quote": "may expense up to $50 per day for meals",
                    },
                    {
                        "filename": "03_travel_and_expense_policy.md",
                        "page_or_section": "1. Daily Meal Allowances (p. 1)",
                        "verbatim_quote": "daily meal per diem of up to $75 per day",
                    },
                ],
            }
        else:
            raise AssertionError(f"Unexpected schema: {schema_name}")

        return SimpleNamespace(
            text=json.dumps(payload),
            usage_metadata=SimpleNamespace(prompt_token_count=25, candidates_token_count=15),
        )


class _EndToEndFakeSDK:
    def __init__(self) -> None:
        self.models = _EndToEndFakeModels()


def test_run_full_pipeline_end_to_end_and_cache_reuse(tmp_path: Path) -> None:
    """Verify full pipeline over sample corpus and zero live calls on cached rerun."""
    cfg = Settings(
        gemini_api_key="test-key",
        rpm_limit=120,
        cache_db_path=tmp_path / "e2e_cache.sqlite3",
    )
    client = GeminiClient(cfg=cfg, client=_EndToEndFakeSDK(), sleep_fn=lambda _s: None)

    state1 = run_full_pipeline(cfg=cfg, client=client)
    assert len(state1.docs) == 6
    assert len(state1.chunks) == 26
    assert len(state1.claims) >= 4
    assert all(c.quote_verified for c in state1.claims)
    assert any(r.status == ConflictStatus.CONTRADICTION for r in state1.reports)
    assert state1.brief.total_documents == 6

    answer = state1.qa_engine.answer_question("What is the daily meal allowance?")
    assert answer.has_unresolved_conflict is True
    assert len(answer.citations) == 2
    assert all(cit.quote_verified for cit in answer.citations)

    live_gen_after_first = client.metrics.live_generation_calls
    live_emb_after_first = client.metrics.live_embedding_calls

    # Second run over unchanged corpus should hit SQLite cache exclusively
    _state2 = run_full_pipeline(cfg=cfg, client=client)
    assert client.metrics.live_generation_calls == live_gen_after_first
    assert client.metrics.live_embedding_calls == live_emb_after_first
    assert client.metrics.cache_hits > 0
    client.cache.close()


def test_streamlit_app_parses_and_imports_cleanly() -> None:
    """Verify app/streamlit_app.py has valid syntax and imports cleanly."""
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    source = app_path.read_text(encoding="utf-8")
    ast.parse(source)

    module = importlib.import_module("app.streamlit_app")
    assert hasattr(module, "main")
