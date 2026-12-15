"""Streamlit prototype UI for the Multi-Document Policy Insight Engine."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cache import SQLiteCache
from src.config import Settings, settings
from src.pipeline import EngineState, run_full_pipeline
from src.schemas import ConflictReport, ConflictSeverity, ConflictStatus

_STATUS_BADGE = {
    ConflictStatus.CONTRADICTION: "🔴 CONTRADICTION",
    ConflictStatus.AMBIGUOUS_OVERLAP: "🟠 AMBIGUOUS OVERLAP",
    ConflictStatus.TEMPORAL_UPDATE: "🔵 TEMPORAL UPDATE",
    ConflictStatus.SCOPE_DIFFERENCE: "🟣 SCOPE DIFFERENCE",
    ConflictStatus.CONSENSUS: "🟢 CONSENSUS",
}

_SEVERITY_BADGE = {
    ConflictSeverity.HIGH: "🔥 HIGH",
    ConflictSeverity.MEDIUM: "⚠️ MEDIUM",
    ConflictSeverity.LOW: "ℹ️ LOW",
    ConflictSeverity.NONE: "— NONE",
}


def _save_uploaded_files(uploaded_files: list) -> list[Path]:
    upload_dir = PROJECT_ROOT / ".cache" / "uploaded_policies"
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for uf in uploaded_files:
        dest = upload_dir / Path(uf.name).name
        dest.write_bytes(uf.getbuffer())
        saved_paths.append(dest)
    return saved_paths


def _render_sidebar() -> tuple[str, list, int]:
    st.sidebar.title("⚙️ Policy Engine Controls")

    api_key_input = st.sidebar.text_input(
        "Gemini API Key",
        value="",
        type="password",
        placeholder="Uses .env by default (or paste AIza...)",
        help="Optional session override. Otherwise loaded from GEMINI_API_KEY in .env.",
    )

    source_mode = st.sidebar.radio(
        "Policy Corpus Source",
        options=["Built-in Sample Policies (6 docs)", "Upload Custom Files (.md, .txt, .pdf)"],
        index=0,
    )

    uploaded_files = []
    if source_mode.startswith("Upload"):
        uploaded_files = st.sidebar.file_uploader(
            "Upload policy documents",
            type=["md", "txt", "pdf"],
            accept_multiple_files=True,
        )

    rpm_limit = st.sidebar.slider(
        "Gemini Free-Tier RPM Limit",
        min_value=2,
        max_value=30,
        value=settings.rpm_limit,
        help="Lower values add gentle pacing to avoid 429 rate-limit errors.",
    )

    generation_model = st.sidebar.text_input(
        "Generation Model ID",
        value=Settings().gemini_generation_model,
        help="Free-tier recommended model: gemini-3.5-flash-lite",
    )

    analyze_clicked = st.sidebar.button("🚀 Analyze Policies", type="primary", use_container_width=True)

    if st.sidebar.button("🗑️ Clear SQLite Disk Cache", use_container_width=True):
        cache = SQLiteCache(settings.cache_db_path)
        cache.clear()
        cache.close()
        st.session_state.pop("engine_state", None)
        st.sidebar.success("Disk cache cleared.")

    if analyze_clicked:
        effective_cfg = (
            Settings(
                gemini_api_key=api_key_input,
                gemini_generation_model=generation_model,
                rpm_limit=rpm_limit,
            )
            if api_key_input.strip()
            else Settings(
                gemini_generation_model=generation_model,
                rpm_limit=rpm_limit,
            )
        )
        if not effective_cfg.gemini_api_key:
            st.sidebar.error(
                "No valid `GEMINI_API_KEY` found. Paste your Google AI Studio key above "
                "or replace the placeholder inside `.env`."
            )
        elif source_mode.startswith("Upload") and not uploaded_files:
            st.sidebar.warning("Please upload at least one `.md`, `.txt`, or `.pdf` file.")
        else:
            try:
                with st.spinner("Running ingestion, embeddings, claim extraction & conflict audit..."):
                    paths = _save_uploaded_files(uploaded_files) if uploaded_files else None
                    state = run_full_pipeline(paths=paths, cfg=effective_cfg)
                    st.session_state["engine_state"] = state
                    st.session_state["qa_history"] = []
                st.sidebar.success("Analysis complete!")
            except Exception as exc:
                err_msg = str(exc)
                if "API_KEY_INVALID" in err_msg or "API key not valid" in err_msg:
                    st.error(
                        "❌ **Invalid Gemini API Key.** Check that your Google AI Studio key in "
                        "`.env` (or pasted in the sidebar) starts with `AIza...` and has no extra spaces."
                    )
                else:
                    st.error(f"❌ Pipeline failed: {err_msg}")

    st.sidebar.divider()
    st.sidebar.subheader("📊 Free-Tier & Cache Telemetry")
    state: EngineState | None = st.session_state.get("engine_state")
    if state is not None:
        m = state.client.metrics
        counts = state.client.cache.count_entries()
        c1, c2 = st.sidebar.columns(2)
        c1.metric("Cache Hits", m.cache_hits)
        c2.metric("Live LLM Calls", m.live_generation_calls)
        c3, c4 = st.sidebar.columns(2)
        c3.metric("Embed Batches", m.live_embedding_calls)
        c4.metric("Retries", m.retries)
        st.sidebar.caption(
            f"Tokens: {m.input_tokens:,} in / {m.output_tokens:,} out | "
            f"SQLite entries: {counts['embeddings']} vecs, {counts['responses']} JSON"
        )
    else:
        cache = SQLiteCache(settings.cache_db_path)
        counts = cache.count_entries()
        cache.close()
        st.sidebar.caption(
            f"Model: `{settings.gemini_generation_model}`\n\n"
            f"Cached SQLite entries: {counts['embeddings']} vecs, {counts['responses']} JSON"
        )

    return source_mode, uploaded_files, rpm_limit


def _render_corpus_tab(state: EngineState) -> None:
    st.subheader("Ingested Policy Documents")
    chunk_counts = Counter(c.doc_id for c in state.chunks)
    doc_rows = [
        {
            "Filename": d.filename,
            "Title": d.title,
            "Effective Date": d.effective_date.isoformat() if d.effective_date else "—",
            "Version": d.version or "—",
            "Department": d.department or "—",
            "Chunks": chunk_counts.get(d.doc_id, 0),
        }
        for d in state.docs
    ]
    st.dataframe(doc_rows, use_container_width=True, hide_index=True)

    st.subheader(f"Extracted Atomic Policy Claims ({len(state.claims)})")
    col1, col2 = st.columns([2, 1])
    selected_file = col1.selectbox(
        "Filter by Document",
        options=["All Documents"] + [d.filename for d in state.docs],
    )
    only_verified = col2.checkbox("Show only verified verbatim quotes", value=False)

    filtered_claims = [
        c
        for c in state.claims
        if (selected_file == "All Documents" or c.filename == selected_file)
        and (not only_verified or c.quote_verified)
    ]

    claim_rows = [
        {
            "Topic": c.topic,
            "Document": c.filename,
            "Scope": c.subject_scope,
            "Date": c.effective_date or "—",
            "Modality": c.modality.value,
            "Rule": c.rule_statement,
            "Verified": "✅" if c.quote_verified else "⚠️",
        }
        for c in filtered_claims
    ]
    st.dataframe(claim_rows, use_container_width=True, hide_index=True)


def _render_conflict_card(report: ConflictReport) -> None:
    badge = _STATUS_BADGE.get(report.status, report.status.value)
    sev = _SEVERITY_BADGE.get(report.severity, report.severity.value)
    header = f"{badge} | {sev} — `{report.topic}`: {report.summary}"
    expanded = report.status in {ConflictStatus.CONTRADICTION, ConflictStatus.AMBIGUOUS_OVERLAP}

    with st.expander(header, expanded=expanded):
        st.markdown(f"**Audit Reasoning:** {report.reasoning}")
        if report.recommended_resolution:
            st.info(f"**Recommended Resolution:** {report.recommended_resolution}")

        if report.evidence:
            cols = st.columns(min(2, len(report.evidence)))
            for idx, ev in enumerate(report.evidence):
                col = cols[idx % len(cols)]
                with col:
                    verified_tag = "✅ Verbatim Verified" if ev.quote_verified else "⚠️ Unverified Quote"
                    st.markdown(f"**{ev.filename}** · `{ev.page_or_section}`")
                    st.caption(
                        f"Scope: {ev.subject_scope} | Date: {ev.effective_date or 'Unknown'} | {verified_tag}"
                    )
                    st.markdown(f"> {ev.verbatim_quote}")


def _render_conflicts_tab(state: EngineState) -> None:
    counts = Counter(r.status for r in state.reports)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Contradictions", counts[ConflictStatus.CONTRADICTION])
    m2.metric("Ambiguous Overlaps", counts[ConflictStatus.AMBIGUOUS_OVERLAP])
    m3.metric("Temporal Updates", counts[ConflictStatus.TEMPORAL_UPDATE])
    m4.metric("Scope Differences", counts[ConflictStatus.SCOPE_DIFFERENCE])
    m5.metric("Consensus", counts[ConflictStatus.CONSENSUS])

    f1, f2 = st.columns(2)
    status_filter = f1.multiselect(
        "Filter by Classification",
        options=[s.value for s in ConflictStatus],
        default=[s.value for s in ConflictStatus],
    )
    severity_filter = f2.multiselect(
        "Filter by Severity",
        options=[s.value for s in ConflictSeverity],
        default=[s.value for s in ConflictSeverity],
    )

    matching = [
        r
        for r in state.reports
        if r.status.value in status_filter and r.severity.value in severity_filter
    ]
    if not matching:
        st.info("No topic clusters match the selected filters.")
        return

    for report in matching:
        _render_conflict_card(report)


def _render_brief_tab(state: EngineState) -> None:
    brief = state.brief
    c1, c2 = st.columns(2)
    c1.metric("Documents Analyzed", brief.total_documents)
    c2.metric("Total Extracted Claims", brief.total_claims)

    if brief.critical_contradictions:
        st.subheader("🔴 Critical Contradictions & Ambiguities")
        for item in brief.critical_contradictions:
            st.error(item)

    if brief.temporal_updates:
        st.subheader("🔵 Temporal Updates (Superseded Rules)")
        for item in brief.temporal_updates:
            st.info(item)

    if brief.scope_variations:
        st.subheader("🟣 Valid Scope Variations (Non-Conflicts)")
        for item in brief.scope_variations:
            st.markdown(f"- {item}")

    if brief.consensus_points:
        st.subheader("🟢 Cross-Document Consensus")
        for item in brief.consensus_points:
            st.success(item)

    if brief.policy_gaps:
        st.subheader("⚠️ Governance & Verification Gaps")
        for item in brief.policy_gaps:
            st.warning(item)

    export_payload = json.dumps(
        {
            "executive_brief": brief.model_dump(),
            "conflict_reports": [r.model_dump() for r in state.reports],
        },
        indent=2,
    )
    st.download_button(
        "⬇️ Download Full Audit Report (JSON)",
        data=export_payload,
        file_name="policy_audit_report.json",
        mime="application/json",
    )


def _render_qa_tab(state: EngineState) -> None:
    st.subheader("Conflict-Aware Policy Q&A")
    st.caption(
        "Answers retrieve diverse chunks across all documents, verify verbatim citations, "
        "and warn automatically if policies disagree."
    )

    sample_questions = [
        "What is the daily meal reimbursement limit during travel?",
        "Are contractors allowed to use encrypted USB drives?",
        "How many days per week must employees work on-site?",
        "How many PTO days do US vs EU employees receive?",
    ]
    q_cols = st.columns(len(sample_questions))
    chosen_sample = None
    for idx, q in enumerate(sample_questions):
        if q_cols[idx].button(q, use_container_width=True):
            chosen_sample = q

    user_question = st.chat_input("Ask a question across your company policies...")
    active_question = chosen_sample or user_question

    if active_question:
        try:
            with st.spinner("Retrieving across policies and checking conflicts..."):
                ans = state.qa_engine.answer_question(active_question)
            st.session_state.setdefault("qa_history", []).append(ans)
        except Exception as exc:
            st.error(f"❌ Q&A request failed: {exc}")

    for ans in reversed(st.session_state.get("qa_history", [])):
        with st.container(border=True):
            st.markdown(f"**Q:** {ans.question}")
            if ans.has_unresolved_conflict:
                st.warning(
                    "⚠️ **Policy Conflict Alert:** Relevant documents contain an unresolved "
                    "contradiction or ambiguity on this topic."
                )
            st.markdown(ans.answer)

            if ans.citations:
                with st.expander(f"Verified Citations ({len(ans.citations)})"):
                    for cit in ans.citations:
                        badge = "✅ Verified" if cit.quote_verified else "⚠️ Unverified"
                        st.markdown(f"- **{cit.filename}** (`{cit.page_or_section}`) · {badge}")
                        st.markdown(f"  > {cit.verbatim_quote}")

            if ans.related_conflicts:
                with st.expander(f"Related Cross-Document Findings ({len(ans.related_conflicts)})"):
                    for rep in ans.related_conflicts:
                        st.markdown(
                            f"- `{rep.status.value}` (`{rep.topic}`): {rep.summary}"
                        )


def main() -> None:
    st.set_page_config(
        page_title="Multi-Document Policy Insight Engine",
        page_icon="📑",
        layout="wide",
    )
    st.title("📑 Multi-Document Policy Insight Engine")
    st.caption(
        "Scope-aware contradiction detection, temporal override tracking, and citation-verified Q&A powered by Gemini."
    )

    _render_sidebar()

    state: EngineState | None = st.session_state.get("engine_state")
    if state is None:
        st.info(
            "👈 Click **Analyze Policies** in the sidebar to run the pipeline on the built-in "
            "6-document company policy pack (or upload your own `.md`, `.txt`, or `.pdf` files)."
        )
        return

    tab_corpus, tab_conflicts, tab_brief, tab_qa = st.tabs(
        [
            "📄 Corpus & Claims",
            "⚖️ Contradiction Explorer",
            "📋 Executive Brief",
            "💬 Conflict-Aware Q&A",
        ]
    )
    with tab_corpus:
        _render_corpus_tab(state)
    with tab_conflicts:
        _render_conflicts_tab(state)
    with tab_brief:
        _render_brief_tab(state)
    with tab_qa:
        _render_qa_tab(state)


if __name__ == "__main__":
    main()
