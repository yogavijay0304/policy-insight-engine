# Multi-Document Policy Insight Engine with Contradiction Detection

A modular, pure-Python GenAI engineering project built on the **Gemini API (Free Tier)** and **Streamlit** to analyze collections of company policies, detect cross-document contradictions, distinguish true conflicts from scope differences or temporal overrides, and answer questions with verified verbatim citations.

## Why This Architecture?

Most naive RAG demos treat every disagreement between retrieved chunks as a conflict—or worse, silently average conflicting rules. Real-world company policies fail on **scope** (e.g., *US vs. EU employees*, *FTEs vs. Contractors*) and **effective dates** (*2024 handbook* superseded by *2025 addendum*).

This project solves that with:
1. **Pure Python (`google-genai` + `pydantic` v2):** Zero hidden framework abstractions; explicit structured outputs and deterministic validation.
2. **Gemini Free-Tier Engineering:** Content-hashed SQLite disk caching, batched embeddings, RPM pacing, exponential backoff retries, and topic clustering before comparison (avoiding $O(N^2)$ API calls).
3. **Hybrid Retrieval + Per-Document Diversity:** Dense Gemini embeddings + BM25 fused via Reciprocal Rank Fusion (RRF), ensuring shorter policy memos aren't drowned out by long handbooks.
4. **Scope-Aware Conflict Classification:** Classifies cross-document claim clusters into `CONTRADICTION`, `TEMPORAL_UPDATE`, `SCOPE_DIFFERENCE`, `AMBIGUOUS_OVERLAP`, or `CONSENSUS`.
5. **Programmatic Citation Verification + 24-Case Golden Eval Suite:** Verifies verbatim quotes exist in source chunks and measures Contradiction Precision/Recall/F1, Scope False-Positive Rate, and Citation Faithfulness.

## Project Structure

```text
policy-insight-engine/
├── app/
│   └── streamlit_app.py        # 4-tab Streamlit dashboard
├── data/
│   ├── eval/
│   │   └── golden_cases.json   # 24-case labeled policy conflict benchmark
│   └── policies/               # 6-document sample corporate policy pack
├── src/
│   ├── cache.py                # SHA-256 SQLite cache for vectors & JSON outputs
│   ├── config.py               # Central settings & free-tier limits
│   ├── llm_client.py           # Rate-limited, retrying Gemini SDK wrapper
│   ├── pipeline.py             # End-to-end orchestration service
│   ├── schemas.py              # Pydantic v2 contracts for the full pipeline
│   ├── ingest/                 # .md, .txt, .pdf parsers & section chunker
│   ├── retrieval/              # Hybrid (Embeddings + BM25) RRF + doc diversity
│   ├── analysis/               # Claim extractor, topic clustering, conflict & Q&A
│   └── eval/                   # Metrics & CLI benchmark runner
├── tests/                      # Offline unit & end-to-end pipeline tests
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Quickstart (Local Setup)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Use `python -m ...` on Windows if Application Control blocks .exe shims in .venv\Scripts\
python -m pip install -r requirements.txt
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### Run Unit & Integration Tests (Offline)

```powershell
python -m pytest -v
```

### Run the Golden Evaluation Benchmark (Live Gemini API)

```powershell
# Quick 6-case smoke run (cached in SQLite after first run)
python -m src.eval.run_eval --limit 6

# Full 24-case benchmark
python -m src.eval.run_eval --json-out data/eval/latest_results.json
```

### Launch the Streamlit Prototype UI

```powershell
python -m streamlit run app/streamlit_app.py
```
