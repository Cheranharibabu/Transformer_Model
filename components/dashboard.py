"""Dashboard, Document Analyzer, and Tokenization Explorer UI components."""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent
from typing import Callable, Optional

import pandas as pd
import streamlit as st

from backend.document_processor import (
    DocumentData,
    DocumentProcessingError,
    process_pasted_text,
    process_uploaded_file,
)
from backend.tokenizer_service import TokenizedDocument, tokenize_with_special_details
from backend.transformer_service import ModelCacheInfo
from config import ASSETS_DIR, CONFIG, ENCODER_MODELS, SUMMARIZATION_MODELS


def render_hero(title: str, subtitle: str) -> None:
    """Render the dark-blue gradient header banner."""
    html = dedent(
        f"""
        <div class="tail-hero">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """
    ).strip()
    st.markdown(html, unsafe_allow_html=True)


def _load_sample_document_text() -> str:
    sample_path = Path(ASSETS_DIR) / "sample_document.txt"
    if sample_path.exists():
        return sample_path.read_text(encoding="utf-8")
    return (
        "Transformers process sequence tokens in parallel using self-attention. "
        "Long documents are split into overlapping token chunks so no text is silently truncated."
    )


def render_home_dashboard(
    doc_data: Optional[DocumentData],
    tokenized_doc: Optional[TokenizedDocument],
    selected_encoder_id: str,
    selected_summarizer_id: str,
    encoder_status: str,
    summarizer_status: str,
    encoder_cache: ModelCacheInfo,
    summarizer_cache: ModelCacheInfo,
    on_init_encoder: Callable[[], None],
    on_run_pipeline: Callable[[DocumentData], None],
) -> None:
    """PAGE 1: Home Dashboard with overview, model specs, lazy status, quick upload, and stats."""
    render_hero(
        "Transformer Attention Intelligence Lab (TAIL)",
        "End-to-End Document Intelligence, Real Self-Attention Inspection, and From-Scratch PyTorch Transformer Architecture",
    )

    col1, col2 = st.columns([1.35, 1.0], gap="large")
    with col1:
        st.markdown(
            dedent(
                """
                <div class="tail-card">
                    <h4>Project Vision & Dual-Mode Architecture</h4>
                    <p>
                        <strong>TAIL</strong> demonstrates how modern Transformer models tokenize, chunk, encode,
                        rank, and summarize long documents without exceeding model context limits.
                    </p>
                    <ul>
                        <li><strong>Mode A (From-Scratch PyTorch):</strong> Educational Encoder built from first principles
                        with inspectable Token Embeddings, Sinusoidal Positional Encoding, Q/K/V projections,
                        Scaled Dot-Product Attention, Multi-Head Attention, FFN, Residuals, and LayerNorm.</li>
                        <li><strong>Mode B (Pretrained Hugging Face):</strong> Lazy-loaded CPU inference using
                        <code>output_attentions=True</code> for encoder attention inspection, Transformer-based
                        importance extraction, and map-reduce Seq2Seq summarization.</li>
                    </ul>
                </div>
                """
            ).strip(),
            unsafe_allow_html=True,
        )

        st.subheader("Quick Start: Upload or Load Sample Document")
        quick_tab1, quick_tab2 = st.tabs(["Upload PDF / TXT", "Load Built-in Technical Sample"])

        with quick_tab1:
            uploaded = st.file_uploader(
                "Upload a PDF or TXT document",
                type=["pdf", "txt"],
                key="home_uploader",
                help=f"Maximum supported file size: {CONFIG.max_file_size_mb} MB",
            )
            if uploaded is not None:
                if st.button("Process Uploaded Document", type="primary", key="home_process_btn"):
                    try:
                        parsed = process_uploaded_file(
                            uploaded, uploaded.name, max_size_mb=CONFIG.max_file_size_mb
                        )
                        on_run_pipeline(parsed)
                    except DocumentProcessingError as exc:
                        st.error(str(exc))

        with quick_tab2:
            st.caption("Loads a multi-section technical essay on Transformer architecture (500+ words, multi-chunk).")
            if st.button("Load & Process Sample Document", type="primary", key="home_sample_btn"):
                try:
                    parsed = process_pasted_text(
                        _load_sample_document_text(),
                        source_name="sample_document.txt",
                    )
                    on_run_pipeline(parsed)
                except DocumentProcessingError as exc:
                    st.error(str(exc))

    with col2:
        enc_spec = ENCODER_MODELS.get(selected_encoder_id)
        sum_spec = SUMMARIZATION_MODELS.get(selected_summarizer_id)
        enc_arch = enc_spec.architecture if enc_spec else "Custom HF Encoder"
        sum_arch = sum_spec.architecture if sum_spec else "Custom HF Seq2Seq"
        enc_cache_label = (
            f"Cached locally ({encoder_cache.size_mb} MB)"
            if encoder_cache.is_cached
            else "Not cached locally (will download when initialized)"
        )
        sum_cache_label = (
            f"Cached locally ({summarizer_cache.size_mb} MB)"
            if summarizer_cache.is_cached
            else "Not cached locally (will download when initialized)"
        )

        st.markdown(
            dedent(
                f"""
                <div class="tail-card-accent">
                    <h4>Active Model Configuration (CPU — Lazy Initialization)</h4>
                    <p><strong>Encoder:</strong> <code>{selected_encoder_id}</code><br/>
                    <span class="tail-badge">{encoder_status}</span>
                    <span class="tail-badge-soft">{enc_cache_label}</span><br/>
                    <span style="font-size:0.85rem;color:#334155;">{enc_arch}</span></p>
                    <p><strong>Summarizer:</strong> <code>{selected_summarizer_id}</code><br/>
                    <span class="tail-badge">{summarizer_status}</span>
                    <span class="tail-badge-soft">{sum_cache_label}</span><br/>
                    <span style="font-size:0.85rem;color:#334155;">{sum_arch}</span></p>
                    <p style="font-size:0.85rem;margin-bottom:0;">
                        Models initialize on demand in <code>torch.inference_mode()</code> using local cache first.
                    </p>
                </div>
                """
            ).strip(),
            unsafe_allow_html=True,
        )

        if encoder_status != "Model Ready":
            if st.button("Initialize Encoder Model Now", key="home_init_enc_btn"):
                on_init_encoder()

        st.subheader("Quick Document Statistics")
        if doc_data is not None and tokenized_doc is not None:
            m1, m2 = st.columns(2)
            m1.metric("Total Characters", f"{doc_data.total_chars:,}")
            m2.metric("Total Words", f"{doc_data.total_words:,}")
            m3, m4 = st.columns(2)
            m3.metric("Total Content Tokens", f"{tokenized_doc.total_content_tokens:,}")
            m4.metric("Document Chunks", f"{tokenized_doc.num_chunks}")
            m5, m6 = st.columns(2)
            m5.metric("Model Max Length", f"{tokenized_doc.model_max_length}")
            m6.metric("Processed Tokens", f"{tokenized_doc.total_processed_tokens:,}")
            st.success(f"Active document: **{doc_data.source_name}**")
        else:
            st.info("No document loaded yet. Upload a PDF/TXT file or load the sample document to inspect statistics.")


def render_document_analyzer(
    doc_data: Optional[DocumentData],
    tokenized_doc: Optional[TokenizedDocument],
    on_run_pipeline: Callable[[DocumentData], None],
) -> None:
    """PAGE 2: Document upload/paste, preview, token counts, and per-chunk processing status."""
    render_hero(
        "Document Analyzer & Chunking Pipeline",
        "Upload PDF/TXT files or paste long text. Oversized inputs are tokenized and split into overlapping context-safe chunks.",
    )

    tab_upload, tab_paste = st.tabs(["Upload PDF / TXT File", "Paste Long Text"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Choose a .pdf or .txt file",
            type=["pdf", "txt"],
            key="analyzer_uploader",
        )
        if st.button("Analyze Uploaded File", type="primary", key="analyzer_upload_btn"):
            if uploaded is None:
                st.warning("Please select a PDF or TXT file before clicking Analyze.")
            else:
                try:
                    parsed = process_uploaded_file(
                        uploaded, uploaded.name, max_size_mb=CONFIG.max_file_size_mb
                    )
                    on_run_pipeline(parsed)
                except DocumentProcessingError as exc:
                    st.error(str(exc))

    with tab_paste:
        default_text = doc_data.cleaned_text if doc_data else ""
        pasted = st.text_area(
            "Paste a long paragraph or multi-page text",
            value=default_text,
            height=220,
            placeholder="Paste your article, research abstract, or technical document here...",
            key="analyzer_paste_area",
        )
        col_a, col_b = st.columns([1, 1])
        with col_a:
            if st.button("Analyze Pasted Text", type="primary", key="analyzer_paste_btn"):
                try:
                    parsed = process_pasted_text(pasted, source_name="Pasted Document")
                    on_run_pipeline(parsed)
                except DocumentProcessingError as exc:
                    st.error(str(exc))
        with col_b:
            if st.button("Load Built-in Sample Text", key="analyzer_sample_btn"):
                parsed = process_pasted_text(
                    _load_sample_document_text(), source_name="sample_document.txt"
                )
                on_run_pipeline(parsed)

    if doc_data is None or tokenized_doc is None:
        st.info("Process a document above to view full tokenization and chunking diagnostics.")
        return

    st.divider()
    st.subheader("Document & Context-Window Metrics")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Total Characters", f"{doc_data.total_chars:,}")
    c2.metric("Total Words", f"{doc_data.total_words:,}")
    c3.metric("Total Tokens", f"{tokenized_doc.total_content_tokens:,}")
    c4.metric("Number of Chunks", f"{tokenized_doc.num_chunks}")
    c5.metric("Max Sequence Len", f"{tokenized_doc.model_max_length}")
    c6.metric("Processed Tokens", f"{tokenized_doc.total_processed_tokens:,}")

    st.caption(
        f"Chunking settings: chunk size = {tokenized_doc.chunk_size_setting} tokens (including special tokens), "
        f"overlap = {tokenized_doc.chunk_overlap_setting} tokens. "
        f"No silent truncation was applied — 100% of {tokenized_doc.total_content_tokens:,} document tokens are covered."
    )

    col_prev, col_chunks = st.columns([1.0, 1.2], gap="large")
    with col_prev:
        st.subheader("Cleaned Document Preview")
        preview_limit = 4000
        preview_text = doc_data.cleaned_text[:preview_limit]
        if len(doc_data.cleaned_text) > preview_limit:
            preview_text += "\n\n... [Preview truncated in UI; full document is processed in backend]"
        st.text_area("Document Text", value=preview_text, height=340, disabled=True)

    with col_chunks:
        st.subheader("Per-Chunk Processing Status")
        rows = []
        for ch in tokenized_doc.chunks:
            rows.append(
                {
                    "Chunk #": ch.chunk_index + 1,
                    "Status": ch.status.upper(),
                    "Content Tokens": ch.content_token_count,
                    "Model Input Len": ch.total_model_tokens,
                    "Token Span": f"{ch.content_token_start}–{ch.content_token_end}",
                    "Preview": ch.decoded_text[:80] + ("..." if len(ch.decoded_text) > 80 else ""),
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, height=340)


def render_tokenization_explorer(
    doc_data: Optional[DocumentData],
    tokenized_doc: Optional[TokenizedDocument],
    tokenizer: object,
) -> None:
    """PAGE 3: Tokenized words, token IDs, special tokens, positions, and token count."""
    render_hero(
        "Tokenization Explorer",
        "Inspect how Hugging Face subword tokenizers split text into tokens, integer IDs, positions, and special boundary tokens.",
    )

    mode = st.radio(
        "Inspection Source",
        options=["Active Document Chunk", "Custom Sentence Playground"],
        horizontal=True,
    )

    if mode == "Active Document Chunk":
        if tokenized_doc is None or not tokenized_doc.chunks:
            st.info("No processed document available. Go to Home Dashboard or Document Analyzer first, or switch to Custom Sentence Playground.")
            return

        chunk_options = [
            f"Chunk {c.chunk_index + 1} (Tokens {c.content_token_start}–{c.content_token_end}, len={c.total_model_tokens})"
            for c in tokenized_doc.chunks
        ]
        selected_idx = st.selectbox(
            "Select Document Chunk",
            range(len(tokenized_doc.chunks)),
            format_func=lambda i: chunk_options[i],
        )
        chunk = tokenized_doc.chunks[selected_idx]
        tokens = chunk.model_tokens
        ids = chunk.model_input_ids
        special_mask = chunk.special_tokens_mask

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Document Total Tokens", f"{tokenized_doc.total_content_tokens:,}")
        c2.metric("Chunk Model Tokens", f"{chunk.total_model_tokens}")
        c3.metric("Content Tokens in Chunk", f"{chunk.content_token_count}")
        c4.metric("Special Tokens in Chunk", f"{sum(special_mask)}")

    else:
        sample = (
            "Self-attention computes QK^T / sqrt(d_k) across subword tokens like tokenization."
        )
        custom_text = st.text_area("Enter text to tokenize", value=sample, height=110)
        if not custom_text.strip():
            st.warning("Enter non-empty text to inspect tokens.")
            return
        details = tokenize_with_special_details(tokenizer, custom_text)
        tokens = [d.token for d in details]
        ids = [d.token_id for d in details]
        special_mask = [1 if d.is_special else 0 for d in details]

        c1, c2 = st.columns(2)
        c1.metric("Total Tokens (with Special Tokens)", len(tokens))
        c2.metric("Special Tokens Count", sum(special_mask))

    st.subheader("Visual Token Stream (Dark Blue = Special Tokens)")
    pills_html = []
    max_pills = 180
    for pos, (tok, tid, is_sp) in enumerate(zip(tokens[:max_pills], ids[:max_pills], special_mask[:max_pills])):
        cls = "tail-token-pill tail-token-special" if is_sp else "tail-token-pill"
        safe_tok = tok.replace("<", "&lt;").replace(">", "&gt;")
        pills_html.append(
            f'<span class="{cls}" title="Pos {pos} | ID {tid}">{safe_tok} <small style="opacity:0.7;">#{tid}</small></span>'
        )
    if len(tokens) > max_pills:
        pills_html.append(f'<span class="tail-badge-soft">+{len(tokens) - max_pills} more tokens in table below</span>')
    st.markdown("".join(pills_html), unsafe_allow_html=True)

    st.subheader("Token Table (Positions, Subwords, IDs & Special Flags)")
    df = pd.DataFrame(
        {
            "Position": list(range(len(tokens))),
            "Token": tokens,
            "Token ID": ids,
            "Special Token": ["Yes" if s else "No" for s in special_mask],
            "Subword Continuation": ["Yes" if t.startswith("##") else "No" for t in tokens],
        }
    )
    st.dataframe(df, use_container_width=True, height=340)
