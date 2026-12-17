"""Main Streamlit entry point for Transformer Attention Intelligence Lab (TAIL)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import streamlit as st

from backend.attention_service import (
    build_paragraph_attention_cache,
    enhance_paragraph_explanations_with_summarizer,
)
from backend.document_processor import DocumentData
from backend.importance_extractor import extract_important_information
from backend.summarization_service import SummaryResult, generate_summary
from backend.tokenizer_service import tokenize_and_chunk_document
from backend.transformer_service import (
    MODEL_STATUS_DOWNLOADING,
    MODEL_STATUS_ERROR,
    MODEL_STATUS_LOADING,
    MODEL_STATUS_NOT_INITIALIZED,
    MODEL_STATUS_PROCESSING,
    MODEL_STATUS_READY,
    LoadedEncoderBundle,
    LoadedSummarizerBundle,
    ModelCacheInfo,
    ModelLoadError,
    is_model_cached_locally,
    load_encoder_bundle,
    load_summarizer_bundle,
    process_chunks_with_encoder,
)
from components.architecture_view import (
    render_interview_learning_mode,
    render_transformer_architecture,
)
from components.attention_visualizer import (
    render_attention_visualization,
    render_paragraph_attention_analysis,
)
from components.dashboard import (
    render_document_analyzer,
    render_home_dashboard,
    render_tokenization_explorer,
)
from components.result_view import render_important_information, render_summary_view
from config import ASSETS_DIR, CONFIG, ENCODER_MODELS, SUMMARIZATION_MODELS


st.set_page_config(
    page_title="TAIL — Transformer Attention Intelligence Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _compact_css(css_text: str) -> str:
    """Strip CSS comments and blank lines so CommonMark never parses CSS as page text."""
    no_comments = re.sub(r"/\*.*?\*/", "", css_text, flags=re.DOTALL)
    lines = [line.strip() for line in no_comments.splitlines() if line.strip()]
    return " ".join(lines)


def _inject_theme_css() -> None:
    css_path = Path(ASSETS_DIR) / "style.css"
    base_css = css_path.read_text(encoding="utf-8") if css_path.exists() else ""
    layout_css = """
    .stApp { background-color: #F8FAFC; color: #0F172A; }
    [data-testid="stSidebar"] { background-color: #0B132B; color: #FFFFFF; }
    [data-testid="stSidebar"] * { color: #F8FAFC; }
    [data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * { color: #0F172A !important; }
    [data-testid="stSidebar"] input { color: #0F172A !important; }
    div.stButton > button[kind="primary"] {
        background-color: #1C2541; border-color: #1C2541; color: #FFFFFF;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #2563EB; border-color: #2563EB;
    }
    """
    combined = _compact_css(layout_css + "\n" + base_css)
    # Single-line <style> tag starting at column 0 prevents CommonMark indented code blocks.
    st.markdown(f"<style>{combined}</style>", unsafe_allow_html=True)


@st.cache_data(ttl=15, show_spinner=False)
def cached_check_model_cache(model_id: str) -> ModelCacheInfo:
    """Briefly cache local HF cache inspection so reruns stay instantaneous."""
    return is_model_cached_locally(model_id)


@st.cache_resource(show_spinner=False)
def cached_load_encoder(model_id: str, device: str = CONFIG.device) -> LoadedEncoderBundle:
    """Pure resource loader: caches pretrained encoder & tokenizer with zero UI side effects."""
    return load_encoder_bundle(model_id=model_id, device=device)


@st.cache_resource(show_spinner=False)
def cached_load_summarizer(model_id: str, device: str = CONFIG.device) -> LoadedSummarizerBundle:
    """Pure resource loader: caches pretrained Seq2Seq model & tokenizer with zero UI side effects."""
    return load_summarizer_bundle(model_id=model_id, device=device)


def _init_session_state() -> None:
    defaults = {
        "doc_data": None,
        "tokenized_doc": None,
        "chunk_embeddings": None,
        "chunk_attention_profiles": None,
        "paragraph_attention_cache": None,
        "importance_result": None,
        "importance_top_k": 5,
        "summary_cache": {},
        "edu_forward_result": None,
        "last_attn_cache_key": None,
        "last_attn_tensors": None,
        "encoder_bundle": None,
        "loaded_encoder_id": None,
        "encoder_status": MODEL_STATUS_NOT_INITIALIZED,
        "encoder_error": None,
        "summarizer_bundle": None,
        "loaded_summarizer_id": None,
        "summarizer_status": MODEL_STATUS_NOT_INITIALIZED,
        "summarizer_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _status_badge_color(status: str) -> str:
    colors = {
        MODEL_STATUS_NOT_INITIALIZED: "#64748B",
        MODEL_STATUS_DOWNLOADING: "#D97706",
        MODEL_STATUS_LOADING: "#2563EB",
        MODEL_STATUS_READY: "#059669",
        MODEL_STATUS_PROCESSING: "#1D4ED8",
        MODEL_STATUS_ERROR: "#DC2626",
    }
    return colors.get(status, "#64748B")


def main() -> None:
    _inject_theme_css()
    _init_session_state()

    with st.sidebar:
        st.markdown("## TAIL Lab")
        st.caption("Transformer Attention Intelligence Lab")

        page = st.radio(
            "Navigation",
            options=[
                "1. Home Dashboard",
                "2. Document Analyzer",
                "3. Tokenization Explorer",
                "4. Transformer Architecture",
                "5. Attention Visualization",
                "6. Important Information",
                "7. Summary",
                "8. Interview Learning Mode",
                "9. Paragraph-wise Attention Analysis",
            ],
        )

        st.divider()
        st.markdown("### Model Configuration (CPU)")

        enc_options = list(ENCODER_MODELS.keys()) + ["Custom Hugging Face ID..."]
        enc_choice = st.selectbox(
            "Encoder Model (Mode B)",
            options=enc_options,
            index=0,
            format_func=lambda k: ENCODER_MODELS[k].display_name if k in ENCODER_MODELS else k,
        )
        if enc_choice == "Custom Hugging Face ID...":
            selected_encoder_id = st.text_input(
                "Custom Encoder Model ID",
                value=CONFIG.default_encoder_model,
            ).strip()
        else:
            selected_encoder_id = enc_choice

        sum_options = list(SUMMARIZATION_MODELS.keys()) + ["Custom Hugging Face ID..."]
        sum_choice = st.selectbox(
            "Summarization Model",
            options=sum_options,
            index=0,
            format_func=lambda k: SUMMARIZATION_MODELS[k].display_name if k in SUMMARIZATION_MODELS else k,
        )
        if sum_choice == "Custom Hugging Face ID...":
            selected_summarizer_id = st.text_input(
                "Custom Summarizer Model ID",
                value=CONFIG.default_summarizer_model,
            ).strip()
        else:
            selected_summarizer_id = sum_choice

        # Reset status accurately if user switches to a different uninitialized model
        if st.session_state["loaded_encoder_id"] != selected_encoder_id:
            st.session_state["encoder_bundle"] = None
            st.session_state["loaded_encoder_id"] = None
            if st.session_state["encoder_status"] != MODEL_STATUS_ERROR or (
                st.session_state.get("last_failed_encoder_id") != selected_encoder_id
            ):
                st.session_state["encoder_status"] = MODEL_STATUS_NOT_INITIALIZED
                st.session_state["encoder_error"] = None

        if st.session_state["loaded_summarizer_id"] != selected_summarizer_id:
            st.session_state["summarizer_bundle"] = None
            st.session_state["loaded_summarizer_id"] = None
            if st.session_state["summarizer_status"] != MODEL_STATUS_ERROR or (
                st.session_state.get("last_failed_summarizer_id") != selected_summarizer_id
            ):
                st.session_state["summarizer_status"] = MODEL_STATUS_NOT_INITIALIZED
                st.session_state["summarizer_error"] = None

        encoder_cache = cached_check_model_cache(selected_encoder_id)
        summarizer_cache = cached_check_model_cache(selected_summarizer_id)

        st.divider()
        st.markdown("### Model Status")
        enc_status_slot = st.empty()
        enc_btn_slot = st.empty()
        sum_status_slot = st.empty()
        sum_btn_slot = st.empty()

        def _render_sidebar_badges_only() -> None:
            enc_st = st.session_state["encoder_status"]
            sum_st = st.session_state["summarizer_status"]
            enc_cache_txt = (
                f"Cached ({encoder_cache.size_mb} MB)"
                if encoder_cache.is_cached
                else "Download required"
            )
            sum_cache_txt = (
                f"Cached ({summarizer_cache.size_mb} MB)"
                if summarizer_cache.is_cached
                else "Download required"
            )
            enc_status_slot.markdown(
                f"<div style='font-size:0.86rem;margin-bottom:0.5rem;'>"
                f"<strong>Encoder:</strong> <span style='background:{_status_badge_color(enc_st)};color:#fff;"
                f"padding:2px 8px;border-radius:999px;font-weight:600;'>{enc_st}</span><br/>"
                f"<span style='opacity:0.85;'>Cache: {enc_cache_txt}</span></div>",
                unsafe_allow_html=True,
            )
            sum_status_slot.markdown(
                f"<div style='font-size:0.86rem;margin-top:0.6rem;margin-bottom:0.5rem;'>"
                f"<strong>Summarizer:</strong> <span style='background:{_status_badge_color(sum_st)};color:#fff;"
                f"padding:2px 8px;border-radius:999px;font-weight:600;'>{sum_st}</span><br/>"
                f"<span style='opacity:0.85;'>Cache: {sum_cache_txt}</span></div>",
                unsafe_allow_html=True,
            )

        _render_sidebar_badges_only()
        init_enc_clicked = enc_btn_slot.button(
            "Initialize Encoder" if st.session_state["encoder_status"] != MODEL_STATUS_READY else "Encoder Ready",
            disabled=(st.session_state["encoder_status"] == MODEL_STATUS_READY),
            key="sidebar_init_enc",
            use_container_width=True,
        )
        init_sum_clicked = sum_btn_slot.button(
            "Initialize Summarizer" if st.session_state["summarizer_status"] != MODEL_STATUS_READY else "Summarizer Ready",
            disabled=(st.session_state["summarizer_status"] == MODEL_STATUS_READY),
            key="sidebar_init_sum",
            use_container_width=True,
        )

        st.divider()
        st.markdown("### Chunking Settings")
        chunk_size = st.slider(
            "Chunk Size (Tokens)",
            min_value=CONFIG.min_chunk_size,
            max_value=CONFIG.max_chunk_size,
            value=CONFIG.default_chunk_size,
            step=32,
        )
        chunk_overlap = st.slider(
            "Chunk Overlap (Tokens)",
            min_value=0,
            max_value=min(128, chunk_size // 2),
            value=min(CONFIG.default_chunk_overlap, chunk_size // 2),
            step=8,
        )

    def ensure_encoder_loaded() -> Optional[LoadedEncoderBundle]:
        if (
            st.session_state["encoder_bundle"] is not None
            and st.session_state["loaded_encoder_id"] == selected_encoder_id
        ):
            return st.session_state["encoder_bundle"]

        if not selected_encoder_id:
            st.session_state["encoder_status"] = MODEL_STATUS_ERROR
            st.session_state["encoder_error"] = "Encoder model ID cannot be empty."
            st.error(st.session_state["encoder_error"])
            return None

        initial_phase = (
            MODEL_STATUS_LOADING if encoder_cache.is_cached else MODEL_STATUS_DOWNLOADING
        )
        st.session_state["encoder_status"] = initial_phase
        st.session_state["encoder_error"] = None
        _render_sidebar_badges_only()

        status_panel = st.status(
            f"{initial_phase}: `{selected_encoder_id}`...",
            expanded=True,
        )
        status_msg = (
            f"Loading '{selected_encoder_id}' from local Hugging Face cache ({encoder_cache.size_mb} MB) on CPU..."
            if encoder_cache.is_cached
            else f"Downloading and initializing '{selected_encoder_id}' from Hugging Face Hub on CPU..."
        )
        progress_bar = status_panel.progress(25, text=status_msg)

        try:
            with st.spinner(status_msg):
                bundle = cached_load_encoder(selected_encoder_id, CONFIG.device)
            st.session_state["encoder_bundle"] = bundle
            st.session_state["loaded_encoder_id"] = selected_encoder_id
            st.session_state["encoder_status"] = MODEL_STATUS_READY
            st.session_state["encoder_error"] = None
            _render_sidebar_badges_only()
            source_note = "local cache" if bundle.loaded_from_cache else "Hugging Face Hub"
            progress_bar.progress(100, text=f"Loaded from {source_note} on CPU.")
            status_panel.update(
                label=f"{MODEL_STATUS_READY}: `{selected_encoder_id}` ({source_note})",
                state="complete",
                expanded=False,
            )
            cached_check_model_cache.clear()
            return bundle
        except ModelLoadError as exc:
            st.session_state["encoder_bundle"] = None
            st.session_state["loaded_encoder_id"] = None
            st.session_state["encoder_status"] = MODEL_STATUS_ERROR
            st.session_state["last_failed_encoder_id"] = selected_encoder_id
            st.session_state["encoder_error"] = str(exc)
            _render_sidebar_badges_only()
            progress_bar.empty()
            status_panel.update(label=f"{MODEL_STATUS_ERROR}: {selected_encoder_id}", state="error")
            st.error(str(exc))
            return None

    def ensure_summarizer_loaded() -> Optional[LoadedSummarizerBundle]:
        if (
            st.session_state["summarizer_bundle"] is not None
            and st.session_state["loaded_summarizer_id"] == selected_summarizer_id
        ):
            return st.session_state["summarizer_bundle"]

        if not selected_summarizer_id:
            st.session_state["summarizer_status"] = MODEL_STATUS_ERROR
            st.session_state["summarizer_error"] = "Summarizer model ID cannot be empty."
            st.error(st.session_state["summarizer_error"])
            return None

        initial_phase = (
            MODEL_STATUS_LOADING if summarizer_cache.is_cached else MODEL_STATUS_DOWNLOADING
        )
        st.session_state["summarizer_status"] = initial_phase
        st.session_state["summarizer_error"] = None
        _render_sidebar_badges_only()

        status_panel = st.status(
            f"{initial_phase}: `{selected_summarizer_id}`...",
            expanded=True,
        )
        status_msg = (
            f"Loading '{selected_summarizer_id}' from local Hugging Face cache ({summarizer_cache.size_mb} MB) on CPU..."
            if summarizer_cache.is_cached
            else f"Downloading and initializing '{selected_summarizer_id}' from Hugging Face Hub on CPU..."
        )
        progress_bar = status_panel.progress(25, text=status_msg)

        try:
            with st.spinner(status_msg):
                bundle = cached_load_summarizer(selected_summarizer_id, CONFIG.device)
            st.session_state["summarizer_bundle"] = bundle
            st.session_state["loaded_summarizer_id"] = selected_summarizer_id
            st.session_state["summarizer_status"] = MODEL_STATUS_READY
            st.session_state["summarizer_error"] = None
            _render_sidebar_badges_only()
            source_note = "local cache" if bundle.loaded_from_cache else "Hugging Face Hub"
            progress_bar.progress(100, text=f"Loaded from {source_note} on CPU.")
            status_panel.update(
                label=f"{MODEL_STATUS_READY}: `{selected_summarizer_id}` ({source_note})",
                state="complete",
                expanded=False,
            )
            cached_check_model_cache.clear()
            return bundle
        except ModelLoadError as exc:
            st.session_state["summarizer_bundle"] = None
            st.session_state["loaded_summarizer_id"] = None
            st.session_state["summarizer_status"] = MODEL_STATUS_ERROR
            st.session_state["last_failed_summarizer_id"] = selected_summarizer_id
            st.session_state["summarizer_error"] = str(exc)
            _render_sidebar_badges_only()
            progress_bar.empty()
            status_panel.update(label=f"{MODEL_STATUS_ERROR}: {selected_summarizer_id}", state="error")
            st.error(str(exc))
            return None

    # Handle explicit sidebar initialization clicks
    if init_enc_clicked:
        ensure_encoder_loaded()
        st.rerun()
    if init_sum_clicked:
        ensure_summarizer_loaded()
        st.rerun()

    # Show persistent error banner if the active model is in Error state
    if st.session_state["encoder_status"] == MODEL_STATUS_ERROR and st.session_state["encoder_error"]:
        st.error(f"Encoder Error: {st.session_state['encoder_error']}")
    if st.session_state["summarizer_status"] == MODEL_STATUS_ERROR and st.session_state["summarizer_error"]:
        st.error(f"Summarizer Error: {st.session_state['summarizer_error']}")

    def run_document_pipeline(doc_data: DocumentData) -> None:
        encoder_bundle = ensure_encoder_loaded()
        if encoder_bundle is None:
            return

        st.session_state["encoder_status"] = MODEL_STATUS_PROCESSING
        _render_sidebar_badges_only()
        progress_bar = st.progress(0, text="Tokenizing and chunking document...")
        try:
            tokenized_doc = tokenize_and_chunk_document(
                text=doc_data.cleaned_text,
                tokenizer=encoder_bundle.tokenizer,
                model_id=encoder_bundle.model_id,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

            def _on_chunk(done: int, total: int, _chunk) -> None:
                pct = int(10 + (done / max(1, total)) * 35)
                progress_bar.progress(pct, text=f"Running Transformer inference: chunk {done}/{total}...")

            chunk_result = process_chunks_with_encoder(
                bundle=encoder_bundle,
                chunks=tokenized_doc.chunks,
                batch_size=4,
                progress_callback=_on_chunk,
            )

            def _on_para(done: int, total: int, msg: str) -> None:
                pct = int(45 + (done / max(1, total)) * 40)
                progress_bar.progress(pct, text=msg)

            paragraph_cache = build_paragraph_attention_cache(
                doc_data=doc_data,
                tokenized_doc=tokenized_doc,
                encoder_bundle=encoder_bundle,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                progress_callback=_on_para,
            )

            progress_bar.progress(88, text="Extracting important sentences, topics, and key concepts...")
            importance = extract_important_information(
                cleaned_text=doc_data.cleaned_text,
                sentences=doc_data.sentences,
                encoder_bundle=encoder_bundle,
                top_k_sentences=st.session_state["importance_top_k"],
            )

            st.session_state["doc_data"] = doc_data
            st.session_state["tokenized_doc"] = tokenized_doc
            st.session_state["chunk_embeddings"] = chunk_result.embeddings
            st.session_state["chunk_attention_profiles"] = chunk_result.chunk_attention_profiles
            st.session_state["paragraph_attention_cache"] = paragraph_cache
            st.session_state["importance_result"] = importance
            st.session_state["summary_cache"] = {}
            st.session_state["last_attn_cache_key"] = None
            st.session_state["last_attn_tensors"] = None
            st.session_state["encoder_status"] = MODEL_STATUS_READY
            _render_sidebar_badges_only()

            progress_bar.progress(100, text="Processing complete!")
            st.success(
                f"Processed '{doc_data.source_name}': {tokenized_doc.total_content_tokens:,} tokens across "
                f"{tokenized_doc.num_chunks} chunk(s)."
            )
        except Exception as exc:
            st.session_state["encoder_status"] = MODEL_STATUS_ERROR
            st.session_state["encoder_error"] = str(exc)
            _render_sidebar_badges_only()
            progress_bar.empty()
            st.error(f"Pipeline failed: {exc}")

    def recompute_importance(new_k: int) -> None:
        doc = st.session_state.get("doc_data")
        if doc is None:
            return
        encoder_bundle = ensure_encoder_loaded()
        if encoder_bundle is None:
            return
        st.session_state["importance_top_k"] = new_k
        st.session_state["encoder_status"] = MODEL_STATUS_PROCESSING
        try:
            with st.spinner("Ranking sentences and extracting knowledge..."):
                st.session_state["importance_result"] = extract_important_information(
                    cleaned_text=doc.cleaned_text,
                    sentences=doc.sentences,
                    encoder_bundle=encoder_bundle,
                    top_k_sentences=new_k,
                )
            st.session_state["encoder_status"] = MODEL_STATUS_READY
        except Exception as exc:
            st.session_state["encoder_status"] = MODEL_STATUS_ERROR
            st.session_state["encoder_error"] = str(exc)
            st.error(f"Importance extraction failed: {exc}")

    def run_summarization(mode: str) -> Optional[SummaryResult]:
        doc: DocumentData = st.session_state["doc_data"]
        summarizer_bundle = ensure_summarizer_loaded()
        if summarizer_bundle is None:
            # Never silently switch models when loading fails.
            return None

        st.session_state["summarizer_status"] = MODEL_STATUS_PROCESSING
        prog = st.progress(0, text="Preparing document chunks for summarization...")

        def _on_sum(done: int, total: int, msg: str) -> None:
            prog.progress(int((done / max(1, total)) * 90), text=msg)

        try:
            res = generate_summary(
                text=doc.cleaned_text,
                mode=mode,
                summarizer_bundle=summarizer_bundle,
                chunk_token_budget=min(380, max(160, chunk_size + 120)),
                chunk_overlap=chunk_overlap,
                progress_callback=_on_sum,
            )
            st.session_state["summarizer_status"] = MODEL_STATUS_READY
            prog.progress(100, text="Summary ready!")
            return res
        except Exception as exc:
            st.session_state["summarizer_status"] = MODEL_STATUS_ERROR
            st.session_state["summarizer_error"] = str(exc)
            prog.empty()
            st.error(f"Summarization failed: {exc}")
            return None

    doc_data = st.session_state.get("doc_data")
    tokenized_doc = st.session_state.get("tokenized_doc")
    importance_result = st.session_state.get("importance_result")
    edu_result = st.session_state.get("edu_forward_result")
    encoder_bundle = st.session_state.get("encoder_bundle")

    def _init_encoder_and_refresh() -> None:
        if ensure_encoder_loaded() is not None:
            st.rerun()

    def enhance_paragraph_explanations() -> None:
        p_cache = st.session_state.get("paragraph_attention_cache")
        if p_cache is None or not p_cache.paragraphs:
            return
        summarizer_bundle = ensure_summarizer_loaded()
        if summarizer_bundle is None:
            return
        st.session_state["summarizer_status"] = MODEL_STATUS_PROCESSING
        prog = st.progress(0, text="Generating Seq2Seq explanations for paragraphs...")

        def _on_para_sum(done: int, total: int, msg: str) -> None:
            prog.progress(int((done / max(1, total)) * 95), text=msg)

        try:
            enhance_paragraph_explanations_with_summarizer(
                cache=p_cache,
                summarizer_bundle=summarizer_bundle,
                progress_callback=_on_para_sum,
            )
            st.session_state["summarizer_status"] = MODEL_STATUS_READY
            prog.progress(100, text="Paragraph explanations enhanced!")
            st.rerun()
        except Exception as exc:
            st.session_state["summarizer_status"] = MODEL_STATUS_ERROR
            st.session_state["summarizer_error"] = str(exc)
            prog.empty()
            st.error(f"Paragraph explanation enhancement failed: {exc}")

    if page == "1. Home Dashboard":
        render_home_dashboard(
            doc_data=doc_data,
            tokenized_doc=tokenized_doc,
            selected_encoder_id=selected_encoder_id,
            selected_summarizer_id=selected_summarizer_id,
            encoder_status=st.session_state["encoder_status"],
            summarizer_status=st.session_state["summarizer_status"],
            encoder_cache=encoder_cache,
            summarizer_cache=summarizer_cache,
            on_init_encoder=_init_encoder_and_refresh,
            on_run_pipeline=run_document_pipeline,
        )
    elif page == "2. Document Analyzer":
        render_document_analyzer(
            doc_data=doc_data,
            tokenized_doc=tokenized_doc,
            on_run_pipeline=run_document_pipeline,
        )
    elif page == "3. Tokenization Explorer":
        if encoder_bundle is None:
            st.info(
                f"Encoder `{selected_encoder_id}` is currently **{st.session_state['encoder_status']}**. "
                "Initialize it below to inspect subword tokenization."
            )
            if st.button("Initialize Encoder for Tokenization Explorer", type="primary"):
                encoder_bundle = ensure_encoder_loaded()
                if encoder_bundle is not None:
                    st.rerun()
        else:
            render_tokenization_explorer(
                doc_data=doc_data,
                tokenized_doc=tokenized_doc,
                tokenizer=encoder_bundle.tokenizer,
            )
    elif page == "4. Transformer Architecture":
        render_transformer_architecture()
    elif page == "5. Attention Visualization":
        render_attention_visualization(
            tokenized_doc=tokenized_doc,
            encoder_bundle=encoder_bundle,
            edu_result=edu_result,
            chunk_attention_profiles=st.session_state.get("chunk_attention_profiles"),
            doc_name=doc_data.source_name if doc_data is not None else None,
        )
    elif page == "6. Important Information":
        render_important_information(
            doc_data=doc_data,
            importance_result=importance_result,
            top_k=st.session_state["importance_top_k"],
            on_recompute=recompute_importance,
        )
    elif page == "7. Summary":
        render_summary_view(
            doc_data=doc_data,
            summary_cache=st.session_state["summary_cache"],
            summarizer_model_id=selected_summarizer_id,
            on_generate_summary=run_summarization,
        )
    elif page == "8. Interview Learning Mode":
        render_interview_learning_mode()
    elif page == "9. Paragraph-wise Attention Analysis":
        render_paragraph_attention_analysis(
            paragraph_cache=st.session_state.get("paragraph_attention_cache"),
            doc_name=doc_data.source_name if doc_data is not None else None,
            on_enhance_with_summarizer=enhance_paragraph_explanations,
        )


if __name__ == "__main__":
    main()
