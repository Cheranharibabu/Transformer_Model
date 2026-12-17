"""Important Information Extraction & Summarization Result UI views."""

from __future__ import annotations

from textwrap import dedent
from typing import Callable, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.document_processor import DocumentData
from backend.importance_extractor import ImportantInfoResult
from backend.summarization_service import SummaryResult
from components.dashboard import render_hero


def render_important_information(
    doc_data: Optional[DocumentData],
    importance_result: Optional[ImportantInfoResult],
    top_k: int,
    on_recompute: Callable[[int], None],
) -> None:
    """PAGE 6: Topics, ranked sentences (separate from attention), keywords, terms, definitions, facts & conclusions."""
    render_hero(
        "Important Information Extraction",
        "Rank key sentences and extract topics, technical terms, definitions, facts, and conclusions using Transformer embeddings + lexical salience.",
    )

    if doc_data is None:
        st.info("Please load and process a document first on the Home Dashboard or Document Analyzer page.")
        return

    max_sents = max(1, len(doc_data.sentences))
    col_slider, col_btn = st.columns([2, 1])
    with col_slider:
        selected_k = st.slider(
            "Number of Important Sentences to Rank",
            min_value=1,
            max_value=min(15, max_sents),
            value=min(top_k, max_sents),
        )
    with col_btn:
        st.write("")
        if st.button("Update Important Information", type="primary"):
            on_recompute(selected_k)
            return

    if importance_result is None or len(importance_result.ranked_sentences) != min(selected_k, max_sents):
        on_recompute(selected_k)
        return

    st.info(importance_result.scoring_methodology)

    # Topics & Technical Terms badges
    col_top, col_tech = st.columns(2)
    with col_top:
        st.subheader("Main Topics")
        if importance_result.main_topics:
            badges = "".join(
                f'<span class="tail-badge">{t}</span>' for t in importance_result.main_topics
            )
            st.markdown(badges, unsafe_allow_html=True)
        else:
            st.write("No prominent multi-word topics detected.")

    with col_tech:
        st.subheader("Technical Terms")
        if importance_result.technical_terms:
            badges = "".join(
                f'<span class="tail-badge-soft">{t}</span>' for t in importance_result.technical_terms
            )
            st.markdown(badges, unsafe_allow_html=True)
        else:
            st.write("No distinct technical terms detected.")

    st.divider()
    st.subheader(f"Top {len(importance_result.ranked_sentences)} Ranked Sentences (Position-Independent Score)")

    for item in importance_result.ranked_sentences:
        st.markdown(
            dedent(
                f"""
                <div class="tail-card">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                        <strong>Rank #{item.rank} (Original Sentence #{item.original_index + 1})</strong>
                        <span class="tail-badge">Importance: {item.importance_score:.3f}</span>
                    </div>
                    <p style="margin-bottom:0.45rem;">{item.sentence}</p>
                    <small style="color:#475569;">
                        Semantic Centrality: <strong>{item.semantic_centrality:.3f}</strong> |
                        Keyword Relevance: <strong>{item.keyword_relevance:.3f}</strong> |
                        Concept Density: <strong>{item.concept_density:.3f}</strong>
                    </small>
                </div>
                """
            ).strip(),
            unsafe_allow_html=True,
        )

    col_kw, col_struct = st.columns([1.0, 1.2], gap="large")
    with col_kw:
        st.subheader("Important Keywords (TF-IDF Salience)")
        if importance_result.keywords:
            kws = [k for k, _ in importance_result.keywords[:12]][::-1]
            vals = [v for _, v in importance_result.keywords[:12]][::-1]
            fig = go.Figure(
                go.Bar(x=vals, y=kws, orientation="h", marker=dict(color="#1C2541"))
            )
            fig.update_layout(
                height=370,
                margin=dict(l=20, r=20, t=20, b=30),
                xaxis_title="Normalized Keyword Score",
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_struct:
        st.subheader("Extracted Knowledge Categories")
        t_def, t_con, t_fact, t_conc = st.tabs(
            ["Definitions", "Key Concepts", "Important Facts", "Main Conclusions"]
        )
        with t_def:
            if importance_result.definitions:
                for s in importance_result.definitions:
                    st.markdown(f"- {s}")
            else:
                st.caption("No explicit definitional sentences matched.")
        with t_con:
            for s in importance_result.key_concepts:
                st.markdown(f"- {s}")
        with t_fact:
            if importance_result.important_facts:
                for s in importance_result.important_facts:
                    st.markdown(f"- {s}")
            else:
                st.caption("No quantitative/empirical facts matched.")
        with t_conc:
            if importance_result.main_conclusions:
                for s in importance_result.main_conclusions:
                    st.markdown(f"- {s}")
            else:
                st.caption("No explicit conclusion cue sentences matched.")


def render_summary_view(
    doc_data: Optional[DocumentData],
    summary_cache: dict[str, SummaryResult],
    summarizer_model_id: str,
    on_generate_summary: Callable[[str], Optional[SummaryResult]],
) -> None:
    """PAGE 7: Short, Detailed, and Bullet-Point Summarization + TXT download."""
    render_hero(
        "Intelligent Summarization (Map-Reduce Seq2Seq)",
        "Generate abstractive Short, Detailed, or Bullet-Point summaries across arbitrarily long documents by consolidating per-chunk summaries.",
    )

    if doc_data is None:
        st.info("Please load and process a document first on the Home Dashboard or Document Analyzer page.")
        return

    col_mode, col_btn = st.columns([2, 1])
    with col_mode:
        mode = st.radio(
            "Select Summary Mode",
            options=["Short Summary", "Detailed Summary", "Bullet-Point Summary"],
            horizontal=True,
        )
    with col_btn:
        generate_clicked = st.button("Generate Summary", type="primary", use_container_width=True)

    cache_key = f"{doc_data.source_name}_{doc_data.total_chars}_{summarizer_model_id}_{mode}"
    if generate_clicked:
        result = on_generate_summary(mode)
        if result is not None:
            summary_cache[cache_key] = result

    result = summary_cache.get(cache_key)
    if result is None:
        st.info(
            f"Click **Generate Summary** to run `{summarizer_model_id}` across the complete document in **{mode}** mode."
        )
        return

    st.markdown(
        dedent(
            f"""
            <div class="tail-card-accent">
                <span class="tail-badge">{result.method_label}</span>
                <span class="tail-badge-soft">{result.mode}</span>
                <p style="margin-top:0.5rem;margin-bottom:0;">{result.coverage_note}</p>
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source Tokens", f"{result.total_source_tokens:,}")
    c2.metric("Chunks Summarized", f"{result.num_chunks_processed}")
    c3.metric("Processed Tokens", f"{result.processed_source_tokens:,}")
    c4.metric("Consolidation Rounds", f"{result.consolidation_rounds}")

    st.subheader(result.mode)
    summary_html = result.summary_text.replace("\n", "<br/>")
    st.markdown(
        dedent(
            f"""
            <div class="tail-card">
                {summary_html}
            </div>
            """
        ).strip(),
        unsafe_allow_html=True,
    )

    download_payload = (
        f"Transformer Attention Intelligence Lab (TAIL) — {result.mode}\n"
        f"Source Document: {doc_data.source_name}\n"
        f"Method: {result.method_label}\n"
        f"Coverage: {result.coverage_note}\n"
        f"{'-' * 60}\n\n"
        f"{result.summary_text}\n"
    )
    st.download_button(
        label="Download Summary as TXT",
        data=download_payload,
        file_name=f"tail_{mode.lower().replace(' ', '_')}.txt",
        mime="text/plain",
    )

    if result.chunk_traces:
        with st.expander(f"Inspect Per-Chunk Summaries ({len(result.chunk_traces)} chunks)", expanded=False):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Chunk #": tr.chunk_index + 1,
                            "Chunk Tokens": tr.source_token_count,
                            "Chunk Summary": tr.chunk_summary,
                        }
                        for tr in result.chunk_traces
                    ]
                ),
                use_container_width=True,
            )
