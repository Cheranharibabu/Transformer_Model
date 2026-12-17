"""Intelligent multi-mode summarization service with map-reduce chunk aggregation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import torch

from backend.document_processor import split_sentences
from backend.tokenizer_service import get_model_max_length
from backend.transformer_service import LoadedSummarizerBundle


@dataclass
class ChunkSummaryTrace:
    """Record of one chunk summarized during map-reduce aggregation."""

    chunk_index: int
    source_token_count: int
    chunk_summary: str


@dataclass
class SummaryResult:
    """Structured output for Short, Detailed, or Bullet-Point summarization."""

    mode: str  # "Short Summary" | "Detailed Summary" | "Bullet-Point Summary"
    method_label: str  # Clearly indicates Abstractive vs Extractive
    summary_text: str
    model_id: str
    total_source_tokens: int
    processed_source_tokens: int
    num_chunks_processed: int
    consolidation_rounds: int
    chunk_traces: List[ChunkSummaryTrace] = field(default_factory=list)
    coverage_note: str = ""


def _chunk_token_ids(
    token_ids: List[int],
    max_content_tokens: int,
    overlap: int,
) -> List[List[int]]:
    """Split token IDs into overlapping windows strictly within max_content_tokens."""
    if not token_ids:
        return []
    stride = max(1, max_content_tokens - overlap)
    windows: List[List[int]] = []
    start = 0
    while start < len(token_ids):
        end = min(start + max_content_tokens, len(token_ids))
        windows.append(token_ids[start:end])
        if end >= len(token_ids):
            break
        start += stride
    return windows


@torch.inference_mode()
def _generate_seq2seq_text(
    bundle: LoadedSummarizerBundle,
    prompt_text: str,
    max_new_tokens: int,
    min_new_tokens: int,
    max_input_length: int,
) -> str:
    """Run deterministic beam search Seq2Seq generation on CPU."""
    inputs = bundle.tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_length,
    )
    output_ids = bundle.model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        num_beams=3,
        no_repeat_ngram_size=3,
        repetition_penalty=1.2,
        early_stopping=True,
    )
    text_out = bundle.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    for prefix in ("summary:", "summarize:", "Summary:", "Summarize:"):
        if text_out.startswith(prefix):
            text_out = text_out[len(prefix) :].strip()
    return text_out


def _format_as_bullets(text: str, fallback_traces: List[ChunkSummaryTrace]) -> str:
    """Convert generated sentences or chunk summaries into clean Markdown bullets."""
    def _clean_bullet_sentence(sent: str) -> str:
        s = sent.strip()
        for prefix in ("summary:", "summarize:", "Summary:", "Summarize:"):
            if s.startswith(prefix):
                s = s[len(prefix) :].strip()
        return s

    sentences = [_clean_bullet_sentence(s) for s in split_sentences(text)]
    sentences = [s for s in sentences if len(s.split()) >= 5]

    bullets: List[str] = []
    seen = set()
    for s in sentences:
        norm = s.lower()
        if norm not in seen:
            bullets.append(f"- {s}")
            seen.add(norm)

    if len(bullets) < 3:
        for trace in fallback_traces:
            for sent in split_sentences(trace.chunk_summary):
                cleaned = _clean_bullet_sentence(sent)
                norm = cleaned.lower()
                if len(cleaned.split()) >= 5 and norm not in seen and len(bullets) < 8:
                    bullets.append(f"- {cleaned}")
                    seen.add(norm)

    return "\n".join(bullets) if bullets else f"- {text.strip()}"


def generate_summary(
    text: str,
    mode: str,
    summarizer_bundle: Optional[LoadedSummarizerBundle],
    chunk_token_budget: int = 380,
    chunk_overlap: int = 32,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> SummaryResult:
    """Summarize full documents using hierarchical map-reduce Seq2Seq inference.

    1. Tokenize full text without truncation.
    2. Split into token-bounded chunks within the model's context window.
    3. Summarize every chunk individually.
    4. Recursively aggregate chunk summaries until they fit the context window.
    5. Synthesize the final Short, Detailed, or Bullet-Point summary.
    """
    if not text or not text.strip():
        raise ValueError("Cannot summarize empty text.")

    if summarizer_bundle is None:
        # Honest extractive fallback when no Seq2Seq model is available
        sentences = split_sentences(text)
        count = 3 if mode == "Short Summary" else (7 if mode == "Detailed Summary" else 5)
        selected = sentences[:count]
        formatted = (
            "\n".join(f"- {s}" for s in selected)
            if mode == "Bullet-Point Summary"
            else " ".join(selected)
        )
        return SummaryResult(
            mode=mode,
            method_label="Extractive Fallback (Seq2Seq Model Not Loaded)",
            summary_text=formatted,
            model_id="N/A (Extractive Fallback)",
            total_source_tokens=len(text.split()),
            processed_source_tokens=len(text.split()),
            num_chunks_processed=1,
            consolidation_rounds=0,
            chunk_traces=[],
            coverage_note="Fallback used leading document sentences because the pretrained summarizer could not be loaded.",
        )

    tokenizer = summarizer_bundle.tokenizer
    model_max = get_model_max_length(tokenizer, fallback=512)
    # Reserve room for prompt instruction prefix and EOS token
    safe_content_budget = min(max(128, chunk_token_budget), max(128, model_max - 48))
    safe_overlap = min(max(0, chunk_overlap), safe_content_budget // 3)

    # Tokenize the full document without truncation solely to partition into model-safe chunks.
    orig_max_len = tokenizer.model_max_length
    try:
        tokenizer.model_max_length = 10_000_000
        full_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    finally:
        tokenizer.model_max_length = orig_max_len
    total_source_tokens = len(full_ids)
    chunk_windows = _chunk_token_ids(full_ids, safe_content_budget, safe_overlap)

    chunk_traces: List[ChunkSummaryTrace] = []
    total_chunks = len(chunk_windows)
    processed_tokens = 0

    for idx, window_ids in enumerate(chunk_windows):
        chunk_text = tokenizer.decode(window_ids, skip_special_tokens=True).strip()
        prompt = f"summarize: {chunk_text}"
        chunk_max_out = 90 if total_chunks > 1 else (75 if mode == "Short Summary" else 150)
        chunk_min_out = 25 if len(window_ids) > 40 else 10

        chunk_sum = _generate_seq2seq_text(
            summarizer_bundle,
            prompt_text=prompt,
            max_new_tokens=chunk_max_out,
            min_new_tokens=chunk_min_out,
            max_input_length=model_max,
        )
        processed_tokens += len(window_ids)
        chunk_traces.append(
            ChunkSummaryTrace(
                chunk_index=idx,
                source_token_count=len(window_ids),
                chunk_summary=chunk_sum,
            )
        )
        if progress_callback:
            progress_callback(idx + 1, total_chunks, f"Summarized chunk {idx + 1}/{total_chunks}")

    # Map-Reduce consolidation if multiple chunks were produced
    combined_summary_text = " ".join(t.chunk_summary for t in chunk_traces).strip()
    consolidation_rounds = 0

    if total_chunks > 1:
        current_text = combined_summary_text
        while True:
            orig_max_len = tokenizer.model_max_length
            try:
                tokenizer.model_max_length = 10_000_000
                cur_ids = tokenizer(current_text, add_special_tokens=False, truncation=False)["input_ids"]
            finally:
                tokenizer.model_max_length = orig_max_len
            if len(cur_ids) <= safe_content_budget:
                break
            consolidation_rounds += 1
            sub_windows = _chunk_token_ids(cur_ids, safe_content_budget, overlap=16)
            reduced_parts: List[str] = []
            for sub_ids in sub_windows:
                sub_text = tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
                reduced = _generate_seq2seq_text(
                    summarizer_bundle,
                    prompt_text=f"summarize: {sub_text}",
                    max_new_tokens=110,
                    min_new_tokens=30,
                    max_input_length=model_max,
                )
                reduced_parts.append(reduced)
            current_text = " ".join(reduced_parts).strip()
            if consolidation_rounds >= 3:
                break
        combined_summary_text = current_text

    # Final mode-specific synthesis
    if mode == "Short Summary":
        final_text = _generate_seq2seq_text(
            summarizer_bundle,
            prompt_text=f"Summarize the overall core ideas concisely: {combined_summary_text}",
            max_new_tokens=90,
            min_new_tokens=28,
            max_input_length=model_max,
        )
    elif mode == "Detailed Summary":
        if total_chunks == 1:
            final_text = _generate_seq2seq_text(
                summarizer_bundle,
                prompt_text=f"Write a detailed summary covering all key facts: {combined_summary_text}",
                max_new_tokens=180,
                min_new_tokens=60,
                max_input_length=model_max,
            )
        else:
            overview = _generate_seq2seq_text(
                summarizer_bundle,
                prompt_text=f"Write a comprehensive summary preserving key concepts and facts: {combined_summary_text}",
                max_new_tokens=180,
                min_new_tokens=50,
                max_input_length=model_max,
            )
            section_lines = "\n".join(
                f"Chunk {t.chunk_index + 1}: {t.chunk_summary}" for t in chunk_traces
            )
            final_text = f"{overview}\n\nChunk-by-Chunk Synthesis:\n{section_lines}"
    else:  # Bullet-Point Summary
        synthesized = _generate_seq2seq_text(
            summarizer_bundle,
            prompt_text=f"List the main points from this text: {combined_summary_text}",
            max_new_tokens=150,
            min_new_tokens=45,
            max_input_length=model_max,
        )
        final_text = _format_as_bullets(synthesized, chunk_traces)

    coverage_note = (
        f"Processed all {total_chunks} chunk(s) covering 100% of the {total_source_tokens} source tokens "
        f"({processed_tokens} total chunked tokens with {safe_overlap}-token overlap, {consolidation_rounds} map-reduce round(s))."
    )

    return SummaryResult(
        mode=mode,
        method_label=f"Abstractive (Transformer Seq2Seq: {summarizer_bundle.model_id})",
        summary_text=final_text,
        model_id=summarizer_bundle.model_id,
        total_source_tokens=total_source_tokens,
        processed_source_tokens=processed_tokens,
        num_chunks_processed=total_chunks,
        consolidation_rounds=consolidation_rounds,
        chunk_traces=chunk_traces,
        coverage_note=coverage_note,
    )
