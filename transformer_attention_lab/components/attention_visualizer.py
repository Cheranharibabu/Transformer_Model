"""Interactive Self-Attention Explorer: Top Attended Words, Multi-Head Controls, and Plotly Heatmaps."""

from __future__ import annotations

import html
from textwrap import dedent
from typing import Callable, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.attention_service import (
    ParagraphAttentionCache,
    TopAttendedWordsResult,
    analyze_query_token,
    build_attention_slice,
    build_paragraph_attention_views,
    extract_top_attended_words,
)
from backend.educational_transformer import EducationalForwardResult
from backend.tokenizer_service import TokenizedDocument
from backend.transformer_service import LoadedEncoderBundle, run_single_chunk_with_attention
from components.dashboard import render_hero
from config import CONFIG


def _plot_top_attended_words(result: TopAttendedWordsResult) -> go.Figure:
    """Plot horizontal bar chart of the highest-attended words extracted from actual model weights."""
    display_items = result.words[:25][::-1]
    labels = [f"#{item.rank} {item.word} ({item.occurrences}x)" for item in display_items]
    scores = [item.attention_score for item in display_items]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker=dict(color="#1C2541"),
            text=[f"{s:.4f}" for s in scores],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=f"Top Attended Words — {result.scope_label} | {result.layer_label} | {result.head_label}",
        xaxis_title="Mean Incoming Attention Weight (Softmax Probability)",
        yaxis_title="Word (Rank & Occurrences)",
        height=max(320, min(640, 26 * len(display_items) + 110)),
        margin=dict(l=20, r=20, t=50, b=40),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
    )
    return fig


def _plot_attention_heatmap(
    matrix: np.ndarray,
    tokens: list[str],
    layer_idx: int,
    head_label: str,
    query_idx: int,
) -> go.Figure:
    """Create a dark-blue/white themed interactive Plotly attention heatmap."""
    axis_labels = [f"{i}:{t}" for i, t in enumerate(tokens)]

    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=axis_labels,
            y=axis_labels,
            colorscale=[
                [0.0, "#FFFFFF"],
                [0.25, "#DBEAFE"],
                [0.55, "#60A5FA"],
                [0.8, "#1D4ED8"],
                [1.0, "#0B132B"],
            ],
            zmin=0.0,
            zmax=float(max(0.05, matrix.max())),
            hovertemplate=(
                "Query (Row): %{y}<br>"
                "Key (Col): %{x}<br>"
                "Attention Weight: %{z:.4f}<extra></extra>"
            ),
            colorbar=dict(title="Weight"),
        )
    )

    fig.add_shape(
        type="rect",
        x0=-0.5,
        x1=len(tokens) - 0.5,
        y0=query_idx - 0.5,
        y1=query_idx + 0.5,
        line=dict(color="#2563EB", width=2.5),
        fillcolor="rgba(37, 99, 235, 0.08)",
    )

    fig.update_layout(
        title=f"Self-Attention Matrix — Layer {layer_idx + 1} | {head_label}",
        xaxis_title="Key Tokens (Attended To)",
        yaxis_title="Query Tokens (Attending From)",
        yaxis=dict(autorange="reversed"),
        height=560,
        margin=dict(l=40, r=20, t=55, b=60),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
    )
    return fig


def _plot_query_bar(top_targets: list[dict[str, object]], query_token: str) -> go.Figure:
    """Plot horizontal bar chart of highest-attention target tokens for the selected query."""
    labels = [f"pos {t['position']}: {t['token']}" for t in top_targets][::-1]
    weights = [float(t["weight"]) for t in top_targets][::-1]

    fig = go.Figure(
        go.Bar(
            x=weights,
            y=labels,
            orientation="h",
            marker=dict(color="#1C2541"),
            text=[f"{w * 100:.1f}%" for w in weights],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=f"Highest Attention Targets from Query '{query_token}'",
        xaxis_title="Normalized Attention Weight (Softmax Probability)",
        yaxis_title="Target Key Token",
        height=340,
        margin=dict(l=20, r=20, t=45, b=35),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
    )
    return fig


def _render_top_attended_words_section(
    tokenized_doc: TokenizedDocument,
    chunk_attention_profiles: Optional[List[np.ndarray]],
    selected_chunk_idx: int,
    selected_layer_idx: int,
    selected_head_idx: Optional[int],
    doc_name: Optional[str],
) -> None:
    """Render the dedicated Top Attended Words section backed by real encoder attention tensors."""
    st.subheader("Top Attended Words")

    if not chunk_attention_profiles or len(chunk_attention_profiles) != tokenized_doc.num_chunks:
        st.warning(
            "Per-chunk attention profiles are not available for the current document state. "
            "Re-process the document on the Home Dashboard or Document Analyzer to compute them."
        )
        return

    c1, c2, c3, c4 = st.columns([1.2, 1.0, 1.1, 1.0])
    with c1:
        scope_choice = st.radio(
            "Aggregation Scope",
            options=["Entire Document (All Chunks)", "Selected Chunk Only"],
            horizontal=False,
            key="att_words_scope",
        )
    with c2:
        top_n = st.selectbox(
            "Words to Display",
            options=[10, 20, 50],
            index=1,
            format_func=lambda n: f"Top {n}",
            key="att_words_top_n",
        )
    with c3:
        agg_all_layers = st.checkbox(
            "Aggregate Across All Layers",
            value=True,
            help="Uncheck to rank words using only the currently selected Transformer Layer.",
            key="att_words_all_layers",
        )
    with c4:
        hide_stopwords = st.checkbox(
            "Exclude Common Stopwords",
            value=False,
            help="Optional display filter to focus on content words.",
            key="att_words_hide_stop",
        )

    layer_arg = None if agg_all_layers else selected_layer_idx
    chunk_arg = None if scope_choice.startswith("Entire Document") else selected_chunk_idx

    top_words_res = extract_top_attended_words(
        chunks=tokenized_doc.chunks,
        chunk_attention_profiles=chunk_attention_profiles,
        layer_idx=layer_arg,
        head_idx=selected_head_idx,
        chunk_idx=chunk_arg,
        top_k=top_n,
        exclude_stopwords=hide_stopwords,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Document", doc_name or "Uploaded Document")
    m2.metric("Unique Readable Words", f"{top_words_res.total_unique_words:,}")
    m3.metric("Layer Scope", top_words_res.layer_label)
    m4.metric("Head Scope", top_words_res.head_label)

    st.info(top_words_res.calculation_explanation)

    if not top_words_res.words:
        st.warning("No non-special alphanumeric words matched the current filter.")
        return

    col_chart, col_table = st.columns([1.1, 1.15], gap="large")
    with col_chart:
        st.plotly_chart(_plot_top_attended_words(top_words_res), use_container_width=True)
    with col_table:
        df_words = pd.DataFrame(
            [
                {
                    "Rank": item.rank,
                    "Word": item.word,
                    "Attention Score": round(item.attention_score, 5),
                    "Peak Weight": round(item.max_attention_score, 5),
                    "Occurrences": item.occurrences,
                    "Source Chunk": item.source_chunk,
                }
                for item in top_words_res.words
            ]
        )
        st.dataframe(df_words, use_container_width=True, height=440, hide_index=True)


def render_attention_visualization(
    tokenized_doc: Optional[TokenizedDocument],
    encoder_bundle: Optional[LoadedEncoderBundle],
    edu_result: Optional[EducationalForwardResult],
    chunk_attention_profiles: Optional[List[np.ndarray]] = None,
    doc_name: Optional[str] = None,
) -> None:
    """PAGE 5: Self-Attention Explorer — Top Attended Words + Interactive Multi-Head Heatmap."""
    render_hero(
        "Self-Attention Explorer",
        "Inspect actual BERT/DistilBERT attention words across your uploaded document, plus multi-layer, multi-head token-to-token attention heatmaps.",
    )

    with st.expander("How to Read Query, Key, Value & Attention Weights", expanded=False):
        st.markdown(
            """
            - **Rows (Query $Q$):** The token asking *"which context tokens are relevant to me?"*
            - **Columns (Key $K$):** Each candidate token advertising what information it holds.
            - **Cell $(i, j)$:** Normalized weight $\\text{softmax}(QK^T / \\sqrt{d_k})_{i,j}$ showing how much Value $V_j$ is blended into token $i$'s updated vector. Every row sums to **1.00**.
            - **Important Caveat:** Attention weights show intermediate Value-mixing inside attention heads; they are **not** universal word-importance scores or complete explanations of model decisions.
            """
        )

    source_options = ["Mode B: Pretrained Transformer (Uploaded Document)"]
    if edu_result is not None:
        source_options.append("Mode A: Educational Transformer (From Scratch)")
    else:
        source_options.append("Mode A: Educational Transformer (Run in Architecture Page)")

    selected_source = st.radio("Attention Source", source_options, horizontal=True)

    attentions_per_layer = None
    tokens: list[str] = []
    special_mask: list[int] = []
    attn_mask: list[int] = []
    chunk_idx = 0

    if selected_source.startswith("Mode B"):
        if tokenized_doc is None or encoder_bundle is None:
            st.info(
                "Please upload and process a PDF/TXT document on the **Home Dashboard** or "
                "**Document Analyzer** page first to inspect actual model-extracted attention."
            )
            return

        if tokenized_doc.model_id != encoder_bundle.model_id:
            st.warning(
                f"Active chunks were tokenized with `{tokenized_doc.model_id}`, whereas the loaded "
                f"encoder is `{encoder_bundle.model_id}`. Re-process the document if you want weights "
                "from the newly selected encoder."
            )
            return

        c_ctrl1, c_ctrl2 = st.columns([2, 1])
        with c_ctrl1:
            chunk_idx = st.selectbox(
                "Select Input Chunk",
                range(tokenized_doc.num_chunks),
                format_func=lambda i: (
                    f"Chunk {i + 1} (Tokens {tokenized_doc.chunks[i].content_token_start}"
                    f"–{tokenized_doc.chunks[i].content_token_end}, "
                    f"len={tokenized_doc.chunks[i].total_model_tokens})"
                ),
                key="attn_chunk_select",
            )
        with c_ctrl2:
            vis_limit = st.slider(
                "Heatmap Token Limit",
                min_value=16,
                max_value=CONFIG.max_vis_token_limit,
                value=CONFIG.default_vis_token_limit,
                step=8,
                help="Bounds 2D heatmap matrix size in memory and Plotly UI for fast rendering.",
                key="attn_vis_limit",
            )

        selected_chunk = tokenized_doc.chunks[chunk_idx]

        # Extract full 4D attention tensor on demand for the selected chunk only (memory-efficient)
        cache_key = f"attn_cache_{encoder_bundle.model_id}_{doc_name}_{chunk_idx}_{selected_chunk.total_model_tokens}"
        if st.session_state.get("last_attn_cache_key") != cache_key:
            with st.spinner(f"Extracting full attention tensor for Chunk {chunk_idx + 1}..."):
                attns, _ = run_single_chunk_with_attention(encoder_bundle, selected_chunk)
                st.session_state["last_attn_cache_key"] = cache_key
                st.session_state["last_attn_tensors"] = attns

        attentions_per_layer = st.session_state["last_attn_tensors"]
        tokens = selected_chunk.model_tokens
        special_mask = selected_chunk.special_tokens_mask
        attn_mask = selected_chunk.model_attention_mask
    else:
        if edu_result is None:
            st.warning(
                "No Mode A forward pass found yet. Visit **Transformer Architecture** and click "
                "**Run Educational Forward Pass** to inspect from-scratch attention."
            )
            return
        vis_limit = CONFIG.max_vis_token_limit
        attentions_per_layer = [tr["attention_weights"] for tr in edu_result.layer_traces]
        tokens = edu_result.tokens
        special_mask = [1 if t in {"<PAD>", "<CLS>", "<SEP>"} else 0 for t in tokens]
        attn_mask = edu_result.attention_mask

    num_layers = len(attentions_per_layer)
    num_heads = attentions_per_layer[0].shape[0]
    seq_len = len(tokens)

    st.markdown("#### Multi-Head Attention Controls")
    col_l, col_h, col_w = st.columns(3)
    with col_l:
        layer_idx = st.selectbox(
            "Transformer Layer",
            range(num_layers),
            format_func=lambda i: f"Layer {i + 1}",
            key="attn_layer_select",
        )
    with col_h:
        head_choices = ["Mean (All Heads)"] + [f"Head {h}" for h in range(num_heads)]
        head_sel = st.selectbox(
            "Attention Head",
            head_choices,
            index=1 if num_heads > 0 else 0,
            key="attn_head_select",
        )
        head_idx = None if head_sel == "Mean (All Heads)" else int(head_sel.split(" ")[1])
    with col_w:
        if seq_len > vis_limit:
            window_start = st.slider(
                "Token Window Offset",
                min_value=0,
                max_value=seq_len - vis_limit,
                value=0,
                help=f"Chunk has {seq_len} tokens; viewing {vis_limit}-token heatmap slice.",
                key="attn_window_offset",
            )
        else:
            window_start = 0
            st.metric("Chunk Sequence Length", f"{seq_len} tokens")

    # Dedicated Top Attended Words section (Mode B)
    if selected_source.startswith("Mode B") and tokenized_doc is not None:
        st.divider()
        _render_top_attended_words_section(
            tokenized_doc=tokenized_doc,
            chunk_attention_profiles=chunk_attention_profiles,
            selected_chunk_idx=chunk_idx,
            selected_layer_idx=layer_idx,
            selected_head_idx=head_idx,
            doc_name=doc_name,
        )

    st.divider()
    st.subheader("Token-to-Token Attention")

    slice_view = build_attention_slice(
        attentions_per_layer=attentions_per_layer,
        tokens=tokens,
        special_tokens_mask=special_mask,
        attention_mask=attn_mask,
        layer_idx=layer_idx,
        head_idx=head_idx,
        max_vis_tokens=vis_limit,
        window_start=window_start,
    )

    col_q, col_f = st.columns([2, 1])
    with col_q:
        default_q = 1 if len(slice_view.tokens) > 2 else 0
        query_local_idx = st.selectbox(
            "Select Query Token (Highlights Highest-Attention Targets)",
            range(len(slice_view.tokens)),
            index=default_q,
            format_func=lambda i: f"Pos {slice_view.window_start + i}: {slice_view.tokens[i]}",
            key="attn_query_token_select",
        )
    with col_f:
        exclude_special = st.checkbox(
            "Exclude Special Tokens from Top-K Highlight",
            value=False,
            key="attn_exclude_special",
        )

    analysis = analyze_query_token(
        slice_view,
        query_idx=query_local_idx,
        top_k=8,
        exclude_special_in_ranking=exclude_special,
    )

    fig_heatmap = _plot_attention_heatmap(
        slice_view.attention_matrix,
        slice_view.tokens,
        layer_idx=slice_view.layer_index,
        head_label=slice_view.head_label,
        query_idx=query_local_idx,
    )
    st.plotly_chart(fig_heatmap, use_container_width=True)

    col_bar, col_exp = st.columns([1.2, 1.0], gap="large")
    with col_bar:
        if analysis.top_targets:
            st.plotly_chart(
                _plot_query_bar(analysis.top_targets, analysis.query_token),
                use_container_width=True,
            )

    with col_exp:
        st.markdown(
            dedent(
                f"""
                <div class="tail-card-accent">
                    <h4>Token Relationship Analysis</h4>
                    <p>{analysis.explanation_text}</p>
                </div>
                """
            ).strip(),
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.metric("Peak Attention Weight", f"{analysis.max_attention_weight * 100:.1f}%")
        m2.metric("Head Distribution Entropy", f"{analysis.head_entropy:.2f}")

        if analysis.top_targets:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Pos": t["position"],
                            "Target Token": t["token"],
                            "Weight": round(float(t["weight"]), 4),
                            "Share (%)": f"{float(t['percentage']):.1f}%",
                            "Role": t["role"],
                        }
                        for t in analysis.top_targets
                    ]
                ),
                use_container_width=True,
                height=210,
                hide_index=True,
            )


def render_paragraph_attention_analysis(
    paragraph_cache: Optional[ParagraphAttentionCache],
    doc_name: Optional[str] = None,
    on_enhance_with_summarizer: Optional[Callable[[], None]] = None,
) -> None:
    """Dedicated single-page Paragraph-wise Attention Analysis view."""
    render_hero(
        "Paragraph-wise Attention Analysis",
        "Inspect every paragraph or text segment in order with real encoder attention words, scores, main topics, simple explanations, and key takeaways.",
    )

    if paragraph_cache is None or not paragraph_cache.paragraphs:
        st.info(
            "No paragraph analysis available yet. Upload a PDF/TXT document or paste text on the "
            "**Home Dashboard** or **Document Analyzer** and click Process to analyze all paragraphs."
        )
        return

    st.info(
        "Separation Notice: **Attention Words & Scores** come directly from actual Transformer encoder "
        "`output_attentions=True` weights (mean incoming attention per word). **Semantic Importance**, "
        "**Main Topic**, **Simple Explanation**, and **Important Takeaway** come from sentence/paragraph "
        "representations and NLP analysis — attention weights are NOT claimed as causal model explanations."
    )

    c1, c2, c3, c4, c5 = st.columns([1.2, 0.9, 1.0, 1.0, 1.0])
    with c1:
        filter_mode = st.selectbox(
            "Paragraph Filter",
            options=["All Paragraphs", "Highest Attention", "Important Paragraphs"],
            key="para_filter_mode",
        )
    with c2:
        top_k_words = st.selectbox(
            "Attention Words",
            options=[5, 10],
            index=0,
            format_func=lambda n: f"Top {n}",
            key="para_top_k",
        )
    with c3:
        layer_choices = ["All Layers (Mean)"] + [
            f"Layer {i + 1}" for i in range(paragraph_cache.num_layers)
        ]
        layer_sel = st.selectbox("Transformer Layer", layer_choices, key="para_layer_sel")
        layer_idx = None if layer_sel.startswith("All") else int(layer_sel.split(" ")[1]) - 1
    with c4:
        head_choices = ["All Heads (Mean)"] + [
            f"Head {h}" for h in range(paragraph_cache.num_heads)
        ]
        head_sel = st.selectbox("Attention Head", head_choices, key="para_head_sel")
        head_idx = None if head_sel.startswith("All") else int(head_sel.split(" ")[1])
    with c5:
        exclude_stop = st.checkbox(
            "Exclude Stopwords",
            value=False,
            key="para_exclude_stop",
        )

    all_items = build_paragraph_attention_views(
        cache=paragraph_cache,
        layer_idx=layer_idx,
        head_idx=head_idx,
        top_k=top_k_words,
        exclude_stopwords=exclude_stop,
    )

    if filter_mode == "Highest Attention":
        displayed_items = sorted(
            all_items, key=lambda x: x.peak_attention_score, reverse=True
        )
    elif filter_mode == "Important Paragraphs":
        median_imp = float(np.median([x.semantic_importance for x in all_items]))
        important_subset = [x for x in all_items if x.semantic_importance >= median_imp]
        displayed_items = sorted(
            important_subset, key=lambda x: x.semantic_importance, reverse=True
        )
    else:
        displayed_items = all_items

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Document", doc_name or "Active Document")
    m2.metric("Total Paragraphs", f"{len(all_items)}")
    m3.metric("Displayed Paragraphs", f"{len(displayed_items)}")
    m4.metric("Active Slice", f"{layer_sel} | {head_sel}")

    if on_enhance_with_summarizer is not None:
        col_btn, col_note = st.columns([1.2, 2.0])
        with col_btn:
            if st.button(
                "Enhance Explanations with Seq2Seq Summarizer"
                if not paragraph_cache.seq2seq_enhanced
                else "Re-run Seq2Seq Paragraph Explanations",
                key="para_enhance_seq2seq_btn",
            ):
                on_enhance_with_summarizer()
                return
        with col_note:
            st.caption(
                "Status: "
                + (
                    "Abstractive Seq2Seq explanations active."
                    if paragraph_cache.seq2seq_enhanced
                    else "Using fast Transformer-embedding + NLP explanations (click button to run Seq2Seq per paragraph)."
                )
            )

    st.divider()

    # Render all paragraphs together on one scrollable page
    for item in displayed_items:
        page_badge = (
            f'<span class="tail-badge-soft">Page {item.page_number}</span>'
            if item.page_number is not None
            else ""
        )
        chunk_label = ", ".join(f"Chunk {c + 1}" for c in item.chunk_indices)
        chunk_badge = f'<span class="tail-badge-soft">{html.escape(chunk_label)}</span>' if chunk_label else ""
        imp_badge = f'<span class="tail-badge-soft">Semantic Importance: {item.semantic_importance:.3f}</span>'

        word_pills = "".join(
            f'<span class="tail-token-pill"><strong>{html.escape(w)}</strong> '
            f'<small style="color:#1D4ED8;">({sc:.4f})</small></span>'
            for w, sc in zip(item.attention_words, item.attention_scores)
        )
        words_str = ", ".join(item.attention_words) if item.attention_words else "N/A"
        scores_str = ", ".join(f"{s:.5f}" for s in item.attention_scores) if item.attention_scores else "N/A"

        safe_text = html.escape(item.paragraph_text)
        safe_topic = html.escape(item.main_topic)
        safe_expl = html.escape(item.explanation)
        safe_takeaway = html.escape(item.important_takeaway)

        card_html = dedent(
            f"""
            <div class="tail-card">
                <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                    <div>
                        <span class="tail-badge">Paragraph #{item.paragraph_id}</span>
                        {page_badge}
                        {chunk_badge}
                    </div>
                    <div>{imp_badge}</div>
                </div>
                <p style="margin-bottom:0.55rem;"><strong>Paragraph Number:</strong> {item.paragraph_id}</p>
                <p style="margin-bottom:0.65rem;line-height:1.55;"><strong>Paragraph Text:</strong> {safe_text}</p>
                <p style="margin-bottom:0.35rem;"><strong>Attention Words (Top {len(item.attention_words)} — {html.escape(item.selected_layer)}, {html.escape(item.selected_head)}):</strong> {html.escape(words_str)}</p>
                <div style="margin-bottom:0.55rem;">{word_pills}</div>
                <p style="margin-bottom:0.45rem;font-family:monospace;font-size:0.88rem;"><strong>Attention Scores:</strong> [{scores_str}]</p>
                <p style="margin-bottom:0.45rem;"><strong>Main Topic:</strong> {safe_topic}</p>
                <p style="margin-bottom:0.45rem;"><strong>Simple Explanation:</strong> {safe_expl}</p>
                <p style="margin-bottom:0;background:#EFF6FF;padding:0.5rem 0.75rem;border-radius:6px;border-left:3px solid #2563EB;">
                    <strong>Important Takeaway:</strong> {safe_takeaway}
                </p>
            </div>
            """
        ).strip()
        st.markdown(card_html, unsafe_allow_html=True)
