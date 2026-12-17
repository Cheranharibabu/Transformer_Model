"""Attention extraction, slicing, and interpretability analysis service."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import re
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.document_processor import DocumentData, ParagraphRecord, split_sentences
from backend.importance_extractor import (
    CONCLUSION_PATTERNS,
    DEFINITION_PATTERNS,
    FACT_PATTERN,
    STOPWORDS,
)
from backend.tokenizer_service import (
    DocumentChunk,
    TokenizedDocument,
    tokenize_and_chunk_document,
)
from backend.transformer_service import (
    LoadedEncoderBundle,
    LoadedSummarizerBundle,
    encode_texts_to_embeddings,
    process_chunks_with_encoder,
)


@dataclass
class AttentionSliceView:
    """Memory-bounded attention slice ready for interactive visualization."""

    layer_index: int
    head_label: str  # e.g. "Head 0" or "Mean (All Heads)"
    tokens: List[str]
    special_tokens_mask: List[int]
    attention_mask: List[int]
    attention_matrix: np.ndarray  # (vis_len, vis_len)
    full_seq_len: int
    window_start: int
    window_end: int
    is_windowed: bool
    num_layers: int
    num_heads: int


@dataclass
class QueryTokenAnalysis:
    """Detailed attention breakdown for a single selected query token."""

    query_index: int
    query_token: str
    top_targets: List[Dict[str, object]]
    head_entropy: float
    max_attention_weight: float
    explanation_text: str


@dataclass
class AttendedWordItem:
    """Aggregated word-level attention statistic derived from actual encoder attention weights."""

    rank: int
    word: str
    attention_score: float
    max_attention_score: float
    occurrences: int
    source_chunk: str
    chunk_indices: List[int]


@dataclass
class TopAttendedWordsResult:
    """Collection of top attended words and metadata explaining how scores were computed."""

    words: List[AttendedWordItem]
    layer_label: str
    head_label: str
    scope_label: str
    total_unique_words: int
    calculation_explanation: str


@dataclass
class ParagraphAttentionItem:
    """Structured per-paragraph attention and NLP explanation result."""

    paragraph_id: int
    page_number: Optional[int]
    paragraph_text: str
    chunk_indices: List[int]
    attention_words: List[str]
    attention_scores: List[float]
    selected_layer: str
    selected_head: str
    main_topic: str
    explanation: str
    important_takeaway: str
    semantic_importance: float
    peak_attention_score: float


@dataclass
class ParagraphAttentionCache:
    """Cached per-paragraph encoder outputs (attention profiles + semantic analyses)."""

    model_id: str
    num_layers: int
    num_heads: int
    paragraphs: List[ParagraphRecord]
    paragraph_to_doc_chunks: List[List[int]]
    paragraph_subchunks: List[List[DocumentChunk]]
    paragraph_subchunk_profiles: List[List[np.ndarray]]
    paragraph_semantic_scores: List[float]
    paragraph_topics: List[str]
    paragraph_explanations: List[str]
    paragraph_takeaways: List[str]
    seq2seq_enhanced: bool = False


def _reconstruct_words_from_tokens(
    tokens: List[str],
    special_tokens_mask: List[int],
    attention_mask: List[int],
    token_scores: np.ndarray,
) -> List[Tuple[str, float]]:
    """Merge subword tokens (WordPiece ##, SentencePiece _, BPE G) into readable words.

    Excludes padding tokens, special tokens ([CLS], [SEP], [PAD]), and pure punctuation.
    Each word occurrence receives the mean incoming attention score across its subwords.
    """
    words_with_scores: List[Tuple[str, float]] = []
    current_pieces: List[str] = []
    current_scores: List[float] = []

    def _flush_current() -> None:
        if not current_pieces:
            return
        merged = "".join(current_pieces).strip().lower()
        # Strip leading/trailing punctuation while preserving internal hyphens/alphanumerics
        merged = merged.strip(".,!?;:\"'()[]{}<>-_/\\")
        if len(merged) >= 2 and any(ch.isalpha() for ch in merged):
            words_with_scores.append((merged, float(np.mean(current_scores))))
        current_pieces.clear()
        current_scores.clear()

    is_sentencepiece = any(t.startswith("▁") for t in tokens)
    is_gpt_bpe = any(t.startswith("Ġ") for t in tokens)

    for idx, tok in enumerate(tokens):
        if idx >= len(token_scores):
            break
        if attention_mask[idx] == 0 or special_tokens_mask[idx] == 1:
            _flush_current()
            continue

        score = float(token_scores[idx])

        # Pure punctuation or non-alphanumeric symbol breaks the current word
        stripped_check = tok.lstrip("#▁Ġ")
        if not stripped_check or not any(ch.isalnum() for ch in stripped_check):
            _flush_current()
            continue

        if tok.startswith("##"):
            # WordPiece continuation
            current_pieces.append(tok[2:])
            current_scores.append(score)
        elif is_sentencepiece:
            if tok.startswith("▁"):
                _flush_current()
                current_pieces.append(tok[1:])
                current_scores.append(score)
            else:
                current_pieces.append(tok)
                current_scores.append(score)
        elif is_gpt_bpe:
            if tok.startswith("Ġ"):
                _flush_current()
                current_pieces.append(tok[1:])
                current_scores.append(score)
            else:
                current_pieces.append(tok)
                current_scores.append(score)
        else:
            # Standard WordPiece start token
            _flush_current()
            current_pieces.append(tok)
            current_scores.append(score)

    _flush_current()
    return words_with_scores


def extract_top_attended_words(
    chunks: List[DocumentChunk],
    chunk_attention_profiles: List[np.ndarray],
    layer_idx: Optional[int] = None,
    head_idx: Optional[int] = None,
    chunk_idx: Optional[int] = None,
    top_k: int = 20,
    exclude_stopwords: bool = False,
) -> TopAttendedWordsResult:
    """Aggregate real Transformer attention weights into ranked document words.

    Args:
        chunks: Processed document chunks.
        chunk_attention_profiles: List of arrays (num_layers, num_heads, seq_len), where each
            entry is the mean attention weight received by token k across valid query rows.
        layer_idx: Specific 0-based layer, or None to average across all layers.
        head_idx: Specific 0-based head, or None to average across all heads.
        chunk_idx: Specific 0-based chunk, or None to aggregate across all chunks.
        top_k: Number of top words to return (e.g., 10, 20, 50).
        exclude_stopwords: Optionally hide common English function words.
    """
    if not chunks or not chunk_attention_profiles:
        return TopAttendedWordsResult(
            words=[],
            layer_label="N/A",
            head_label="N/A",
            scope_label="No Chunks",
            total_unique_words=0,
            calculation_explanation="No processed chunks with attention profiles are available.",
        )

    target_indices = (
        [chunk_idx]
        if chunk_idx is not None and 0 <= chunk_idx < len(chunks)
        else list(range(len(chunks)))
    )

    sample_prof = chunk_attention_profiles[target_indices[0]]
    num_layers, num_heads, _ = sample_prof.shape

    layer_label = (
        f"Layer {layer_idx + 1}"
        if layer_idx is not None and 0 <= layer_idx < num_layers
        else f"All {num_layers} Layers (Mean)"
    )
    head_label = (
        f"Head {head_idx}"
        if head_idx is not None and 0 <= head_idx < num_heads
        else f"All {num_heads} Heads (Mean)"
    )
    scope_label = (
        f"Chunk {chunk_idx + 1}"
        if chunk_idx is not None and 0 <= chunk_idx < len(chunks)
        else f"Entire Document ({len(target_indices)} chunks)"
    )

    word_scores: Dict[str, List[float]] = defaultdict(list)
    word_chunk_best: Dict[str, Tuple[int, float]] = {}
    word_chunks_seen: Dict[str, set[int]] = defaultdict(set)

    for c_idx in target_indices:
        if c_idx >= len(chunk_attention_profiles):
            continue
        chunk = chunks[c_idx]
        profile = chunk_attention_profiles[c_idx]  # (L, H, S)

        if layer_idx is not None and 0 <= layer_idx < profile.shape[0]:
            layer_slice = profile[layer_idx]  # (H, S)
        else:
            layer_slice = profile.mean(axis=0)  # (H, S)

        if head_idx is not None and 0 <= head_idx < layer_slice.shape[0]:
            token_scores = layer_slice[head_idx]  # (S,)
        else:
            token_scores = layer_slice.mean(axis=0)  # (S,)

        word_pairs = _reconstruct_words_from_tokens(
            tokens=chunk.model_tokens,
            special_tokens_mask=chunk.special_tokens_mask,
            attention_mask=chunk.model_attention_mask,
            token_scores=token_scores,
        )

        for word, w_score in word_pairs:
            if exclude_stopwords and word in STOPWORDS:
                continue
            word_scores[word].append(w_score)
            word_chunks_seen[word].add(c_idx)
            prev_best = word_chunk_best.get(word)
            if prev_best is None or w_score > prev_best[1]:
                word_chunk_best[word] = (c_idx, w_score)

    aggregated: List[AttendedWordItem] = []
    for word, scores in word_scores.items():
        mean_score = float(np.mean(scores))
        max_score = float(np.max(scores))
        best_chunk_idx = word_chunk_best[word][0]
        chunks_sorted = sorted(word_chunks_seen[word])
        if len(chunks_sorted) == 1:
            source_label = f"Chunk {best_chunk_idx + 1}"
        else:
            source_label = f"Chunk {best_chunk_idx + 1} ({len(chunks_sorted)} chunks)"
        aggregated.append(
            AttendedWordItem(
                rank=0,
                word=word,
                attention_score=mean_score,
                max_attention_score=max_score,
                occurrences=len(scores),
                source_chunk=source_label,
                chunk_indices=chunks_sorted,
            )
        )

    aggregated.sort(key=lambda item: (item.attention_score, item.occurrences), reverse=True)
    for rank_idx, item in enumerate(aggregated[:top_k], start=1):
        item.rank = rank_idx

    explanation = (
        f"Computed from actual BERT encoder self-attention weights (`output_attentions=True`) across "
        f"{scope_label}, {layer_label}, and {head_label}. For each chunk, every token k's incoming "
        "attention score is the mean softmax weight directed to k across all valid (non-padding) query tokens. "
        "Subword tokens (e.g., '##...') are merged into whole words by averaging subword scores, while padding, "
        "[CLS]/[SEP], and pure punctuation are excluded. Note: Raw attention weights reflect internal token "
        "routing inside attention heads and are NOT universal word-importance scores."
    )

    return TopAttendedWordsResult(
        words=aggregated[:top_k],
        layer_label=layer_label,
        head_label=head_label,
        scope_label=scope_label,
        total_unique_words=len(aggregated),
        calculation_explanation=explanation,
    )


def build_attention_slice(
    attentions_per_layer: List[np.ndarray],
    tokens: List[str],
    special_tokens_mask: List[int],
    attention_mask: List[int],
    layer_idx: int = 0,
    head_idx: Optional[int] = 0,
    max_vis_tokens: int = 64,
    window_start: int = 0,
) -> AttentionSliceView:
    """Extract a safe, memory-bounded (vis_len x vis_len) attention matrix.

    Args:
        attentions_per_layer: List of arrays (num_heads, seq_len, seq_len).
        tokens: Token labels for the sequence.
        special_tokens_mask: 1 for special tokens ([CLS], [SEP], etc.), 0 otherwise.
        attention_mask: 1 for real tokens, 0 for padding.
        layer_idx: Selected Transformer layer (0-indexed).
        head_idx: Selected attention head (0-indexed), or None to average across heads.
        max_vis_tokens: Maximum matrix dimension for visualization performance.
        window_start: Start index inside the sequence when seq_len > max_vis_tokens.
    """
    num_layers = len(attentions_per_layer)
    safe_layer = max(0, min(layer_idx, num_layers - 1))
    layer_tensor = attentions_per_layer[safe_layer]  # (num_heads, seq_len, seq_len)
    num_heads, seq_len, _ = layer_tensor.shape

    if head_idx is None:
        matrix_full = layer_tensor.mean(axis=0)
        head_label = "Mean (All Heads)"
    else:
        safe_head = max(0, min(int(head_idx), num_heads - 1))
        matrix_full = layer_tensor[safe_head]
        head_label = f"Head {safe_head}"

    # Determine visualization token window
    vis_limit = max(4, min(max_vis_tokens, seq_len))
    max_start = max(0, seq_len - vis_limit)
    safe_start = max(0, min(window_start, max_start))
    safe_end = min(seq_len, safe_start + vis_limit)
    is_windowed = (safe_start > 0) or (safe_end < seq_len)

    sliced_matrix = matrix_full[safe_start:safe_end, safe_start:safe_end].copy()
    sliced_tokens = tokens[safe_start:safe_end]
    sliced_special = special_tokens_mask[safe_start:safe_end]
    sliced_mask = attention_mask[safe_start:safe_end]

    return AttentionSliceView(
        layer_index=safe_layer,
        head_label=head_label,
        tokens=sliced_tokens,
        special_tokens_mask=sliced_special,
        attention_mask=sliced_mask,
        attention_matrix=sliced_matrix,
        full_seq_len=seq_len,
        window_start=safe_start,
        window_end=safe_end,
        is_windowed=is_windowed,
        num_layers=num_layers,
        num_heads=num_heads,
    )


def analyze_query_token(
    slice_view: AttentionSliceView,
    query_idx: int,
    top_k: int = 8,
    exclude_special_in_ranking: bool = False,
) -> QueryTokenAnalysis:
    """Analyze what target tokens receive the highest attention from a selected query token."""
    vis_len = len(slice_view.tokens)
    safe_q = max(0, min(query_idx, vis_len - 1))
    query_token = slice_view.tokens[safe_q]
    weights = slice_view.attention_matrix[safe_q]

    # Compute Shannon entropy of the query's attention distribution
    clipped = np.clip(weights, 1e-12, 1.0)
    entropy = float(-np.sum(clipped * np.log(clipped)))
    max_entropy = float(np.log(max(2, vis_len)))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    candidates: List[Tuple[int, float]] = []
    for idx, w in enumerate(weights):
        if slice_view.attention_mask[idx] == 0:
            continue
        if exclude_special_in_ranking and slice_view.special_tokens_mask[idx] == 1:
            continue
        candidates.append((idx, float(w)))

    candidates.sort(key=lambda item: item[1], reverse=True)
    top_items = candidates[:top_k]

    top_targets: List[Dict[str, object]] = []
    for idx, weight in top_items:
        tok = slice_view.tokens[idx]
        is_self = idx == safe_q
        is_special = slice_view.special_tokens_mask[idx] == 1
        role = "Self" if is_self else ("Special Token" if is_special else "Context Token")
        top_targets.append(
            {
                "position": slice_view.window_start + idx,
                "local_index": idx,
                "token": tok,
                "weight": weight,
                "percentage": weight * 100.0,
                "role": role,
            }
        )

    max_w = float(top_items[0][1]) if top_items else 0.0
    focus_style = (
        "highly focused (sharp)"
        if norm_entropy < 0.45
        else ("moderately distributed" if norm_entropy < 0.75 else "broadly dispersed")
    )

    if top_targets:
        top_desc = ", ".join(
            f"'{t['token']}' ({t['percentage']:.1f}%)" for t in top_targets[:3]
        )
        explanation = (
            f"In Layer {slice_view.layer_index + 1} ({slice_view.head_label}), query token "
            f"'{query_token}' (position {slice_view.window_start + safe_q}) shows a {focus_style} "
            f"attention pattern (entropy = {entropy:.2f}). Its strongest connections go to {top_desc}. "
        )
    else:
        explanation = (
            f"Query token '{query_token}' has no non-special target tokens in the current filter."
        )

    if slice_view.is_windowed:
        explanation += (
            f" Note: Viewing token window [{slice_view.window_start}:{slice_view.window_end}] of "
            f"{slice_view.full_seq_len} chunk tokens; weights outside this window are not shown."
        )

    explanation += (
        " Reminder: Attention weights reflect how Value vectors are mixed in this specific head, "
        "which is NOT a complete causal explanation of the model's final representation."
    )

    return QueryTokenAnalysis(
        query_index=safe_q,
        query_token=query_token,
        top_targets=top_targets,
        head_entropy=entropy,
        max_attention_weight=max_w,
        explanation_text=explanation,
    )


def _map_paragraphs_to_doc_chunks(
    paragraphs: List[ParagraphRecord],
    tokenized_doc: TokenizedDocument,
    tokenizer: object,
) -> List[List[int]]:
    """Map each paragraph in original order to overlapping document chunks (0-based indices)."""
    if not paragraphs or not tokenized_doc.chunks:
        return [[] for _ in paragraphs]

    orig_max_len = getattr(tokenizer, "model_max_length", 512)
    mapped: List[List[int]] = []
    cursor = 0
    try:
        tokenizer.model_max_length = 10_000_000
        for para in paragraphs:
            para_ids = tokenizer(para.paragraph_text, add_special_tokens=False, truncation=False)["input_ids"]
            p_start = cursor
            p_end = max(cursor + 1, cursor + len(para_ids))
            cursor += len(para_ids)

            overlapping = [
                ch.chunk_index
                for ch in tokenized_doc.chunks
                if ch.content_token_start < p_end and ch.content_token_end > p_start
            ]
            if not overlapping:
                # Fallback by proportional position if token boundary counts shift slightly across newlines
                approx_idx = min(
                    len(tokenized_doc.chunks) - 1,
                    int((p_start / max(1, tokenized_doc.total_content_tokens)) * len(tokenized_doc.chunks)),
                )
                overlapping = [approx_idx]
            mapped.append(overlapping)
    finally:
        tokenizer.model_max_length = orig_max_len

    return mapped


def _extract_paragraph_topic_and_keywords(text: str) -> Tuple[str, List[str]]:
    """Derive a concise main topic and content keywords for one paragraph."""
    # Check capitalized technical phrases first (e.g., "Self-Attention", "Layer Normalization")
    cap_phrases = re.findall(r"\b(?:[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)+)\b", text)
    clean_words = [
        w
        for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", text.lower())
        if w not in STOPWORDS
    ]

    bigrams: Counter[str] = Counter()
    for i in range(len(clean_words) - 1):
        bigrams[f"{clean_words[i]} {clean_words[i + 1]}"] += 1

    word_counts = Counter(clean_words)
    top_keywords = [w for w, _ in word_counts.most_common(4)]

    if cap_phrases:
        main_topic = cap_phrases[0].strip()
    elif bigrams:
        main_topic = bigrams.most_common(1)[0][0].title()
    elif top_keywords:
        main_topic = top_keywords[0].title()
    else:
        main_topic = "General Concept"

    return main_topic, top_keywords


def _select_paragraph_takeaway(
    paragraph_text: str,
    encoder_bundle: Optional[LoadedEncoderBundle],
) -> Tuple[str, List[str]]:
    """Select the core takeaway sentence inside a paragraph without using attention weights."""
    sents = split_sentences(paragraph_text)
    if not sents:
        return paragraph_text.strip(), []
    if len(sents) == 1:
        return sents[0], sents

    # Score sentences by semantic centrality to the paragraph + definitional/factual/conclusion cues
    if encoder_bundle is not None and len(sents) >= 2:
        sent_vecs = encode_texts_to_embeddings(encoder_bundle, sents, batch_size=16)
        centroid = sent_vecs.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 1e-9:
            centroid = centroid / norm
        sims = sent_vecs @ centroid
    else:
        sims = np.zeros(len(sents), dtype=np.float32)

    best_idx = 0
    best_score = -1.0
    for idx, s in enumerate(sents):
        s_low = s.lower()
        bonus = 0.0
        if any(re.search(pat, s_low) for pat in DEFINITION_PATTERNS):
            bonus += 0.18
        if any(re.search(pat, s_low) for pat in CONCLUSION_PATTERNS):
            bonus += 0.15
        if FACT_PATTERN.search(s):
            bonus += 0.12
        score = float(sims[idx]) + bonus
        if score > best_score:
            best_score = score
            best_idx = idx

    return sents[best_idx], sents


def _compose_paragraph_explanation(
    paragraph_text: str,
    main_topic: str,
    keywords: List[str],
    takeaway: str,
    sentences: List[str],
) -> str:
    """Create a clear, grounded NLP explanation of the paragraph separate from attention weights."""
    lead = sentences[0] if sentences else paragraph_text
    kw_str = ", ".join(f"'{k}'" for k in keywords[:3]) if keywords else f"'{main_topic}'"

    if len(sentences) <= 1 or lead == takeaway:
        return (
            f"This paragraph focuses on **{main_topic}**. "
            f"Its core terms ({kw_str}) reflect the technical subject being explained. "
            f"The key idea for the reader is: {takeaway}"
        )

    return (
        f"This paragraph discusses **{main_topic}**, opening with: \"{lead}\" "
        f"Domain terms such as {kw_str} are central here because they capture the main mechanism or concept described. "
        f"Most importantly, the reader should understand that: {takeaway}"
    )


def build_paragraph_attention_cache(
    doc_data: DocumentData,
    tokenized_doc: TokenizedDocument,
    encoder_bundle: LoadedEncoderBundle,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> ParagraphAttentionCache:
    """Process all document paragraphs in batches, extracting real encoder attention profiles and explanations."""
    paragraphs = doc_data.paragraphs
    if not paragraphs:
        return ParagraphAttentionCache(
            model_id=encoder_bundle.model_id,
            num_layers=encoder_bundle.num_layers,
            num_heads=encoder_bundle.num_heads,
            paragraphs=[],
            paragraph_to_doc_chunks=[],
            paragraph_subchunks=[],
            paragraph_subchunk_profiles=[],
            paragraph_semantic_scores=[],
            paragraph_topics=[],
            paragraph_explanations=[],
            paragraph_takeaways=[],
        )

    if progress_callback:
        progress_callback(5, 100, f"Mapping {len(paragraphs)} paragraphs to document chunks...")

    para_to_doc_chunks = _map_paragraphs_to_doc_chunks(
        paragraphs, tokenized_doc, encoder_bundle.tokenizer
    )

    # Tokenize every paragraph into context-safe sub-chunks (no silent truncation)
    para_subchunks: List[List[DocumentChunk]] = []
    flat_chunks: List[DocumentChunk] = []
    flat_counts: List[int] = []

    for p in paragraphs:
        tok_para = tokenize_and_chunk_document(
            text=p.paragraph_text,
            tokenizer=encoder_bundle.tokenizer,
            model_id=encoder_bundle.model_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        para_subchunks.append(tok_para.chunks)
        flat_chunks.extend(tok_para.chunks)
        flat_counts.append(len(tok_para.chunks))

    def _on_subchunk(done: int, total: int, _ch: DocumentChunk) -> None:
        if progress_callback:
            pct = 15 + int((done / max(1, total)) * 65)
            progress_callback(pct, 100, f"Extracting paragraph attention tensors: segment {done}/{total}...")

    # Single batched CPU pass with output_attentions=True & immediate reduction
    proc_result = process_chunks_with_encoder(
        bundle=encoder_bundle,
        chunks=flat_chunks,
        batch_size=8,
        progress_callback=_on_subchunk,
    )

    # Unflatten sub-chunk profiles and compute paragraph embeddings by averaging sub-chunk vectors
    para_profiles: List[List[np.ndarray]] = []
    para_vecs: List[np.ndarray] = []
    offset = 0
    for count in flat_counts:
        para_profiles.append(proc_result.chunk_attention_profiles[offset : offset + count])
        sub_embs = proc_result.embeddings[offset : offset + count]
        vec = sub_embs.mean(axis=0)
        norm = np.linalg.norm(vec)
        if norm > 1e-9:
            vec = vec / norm
        para_vecs.append(vec)
        offset += count

    # Position-independent semantic importance relative to document centroid (separate from attention)
    para_matrix = np.vstack(para_vecs)
    doc_centroid = para_matrix.mean(axis=0)
    c_norm = np.linalg.norm(doc_centroid)
    if c_norm > 1e-9:
        doc_centroid = doc_centroid / c_norm
    raw_sims = para_matrix @ doc_centroid
    min_s, max_s = float(raw_sims.min()), float(raw_sims.max())
    if max_s - min_s > 1e-6:
        semantic_scores = [round(float((s - min_s) / (max_s - min_s)), 4) for s in raw_sims]
    else:
        semantic_scores = [0.5 for _ in raw_sims]

    if progress_callback:
        progress_callback(85, 100, "Generating paragraph topics, takeaways, and explanations...")

    topics: List[str] = []
    takeaways: List[str] = []
    explanations: List[str] = []

    for idx, para in enumerate(paragraphs):
        topic, kws = _extract_paragraph_topic_and_keywords(para.paragraph_text)
        takeaway, sents = _select_paragraph_takeaway(para.paragraph_text, encoder_bundle)
        explanation = _compose_paragraph_explanation(
            para.paragraph_text, topic, kws, takeaway, sents
        )
        topics.append(topic)
        takeaways.append(takeaway)
        explanations.append(explanation)

    if progress_callback:
        progress_callback(100, 100, f"Completed paragraph-wise analysis for {len(paragraphs)} paragraphs.")

    return ParagraphAttentionCache(
        model_id=encoder_bundle.model_id,
        num_layers=encoder_bundle.num_layers,
        num_heads=encoder_bundle.num_heads,
        paragraphs=paragraphs,
        paragraph_to_doc_chunks=para_to_doc_chunks,
        paragraph_subchunks=para_subchunks,
        paragraph_subchunk_profiles=para_profiles,
        paragraph_semantic_scores=semantic_scores,
        paragraph_topics=topics,
        paragraph_explanations=explanations,
        paragraph_takeaways=takeaways,
    )


def enhance_paragraph_explanations_with_summarizer(
    cache: ParagraphAttentionCache,
    summarizer_bundle: LoadedSummarizerBundle,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> ParagraphAttentionCache:
    """Optionally enrich each paragraph's explanation using the loaded Seq2Seq summarization model."""
    from backend.summarization_service import _generate_seq2seq_text
    from backend.tokenizer_service import get_model_max_length

    model_max = get_model_max_length(summarizer_bundle.tokenizer, fallback=512)
    total = len(cache.paragraphs)
    new_explanations: List[str] = []

    for idx, para in enumerate(cache.paragraphs):
        topic = cache.paragraph_topics[idx]
        takeaway = cache.paragraph_takeaways[idx]
        prompt = f"Explain the main concept of this paragraph simply: {para.paragraph_text}"
        try:
            gen = _generate_seq2seq_text(
                summarizer_bundle,
                prompt_text=prompt,
                max_new_tokens=90,
                min_new_tokens=20,
                max_input_length=model_max,
            )
            combined = (
                f"{gen} (Main concept: {topic}. Key takeaway: {takeaway})"
            )
        except Exception:
            combined = cache.paragraph_explanations[idx]
        new_explanations.append(combined)
        if progress_callback:
            progress_callback(idx + 1, total, f"Explained paragraph {idx + 1}/{total}")

    cache.paragraph_explanations = new_explanations
    cache.seq2seq_enhanced = True
    return cache


def build_paragraph_attention_views(
    cache: ParagraphAttentionCache,
    layer_idx: Optional[int] = None,
    head_idx: Optional[int] = None,
    top_k: int = 5,
    exclude_stopwords: bool = False,
) -> List[ParagraphAttentionItem]:
    """Compute Top-K attended words per paragraph for any layer/head selection in milliseconds."""
    if not cache.paragraphs:
        return []

    layer_label = (
        f"Layer {layer_idx + 1}"
        if layer_idx is not None and 0 <= layer_idx < cache.num_layers
        else f"All {cache.num_layers} Layers (Mean)"
    )
    head_label = (
        f"Head {head_idx}"
        if head_idx is not None and 0 <= head_idx < cache.num_heads
        else f"All {cache.num_heads} Heads (Mean)"
    )

    items: List[ParagraphAttentionItem] = []
    for idx, para in enumerate(cache.paragraphs):
        sub_chunks = cache.paragraph_subchunks[idx]
        sub_profiles = cache.paragraph_subchunk_profiles[idx]

        word_scores: Dict[str, List[float]] = defaultdict(list)
        for ch, prof in zip(sub_chunks, sub_profiles):
            layer_slice = (
                prof[layer_idx]
                if layer_idx is not None and 0 <= layer_idx < prof.shape[0]
                else prof.mean(axis=0)
            )
            token_scores = (
                layer_slice[head_idx]
                if head_idx is not None and 0 <= head_idx < layer_slice.shape[0]
                else layer_slice.mean(axis=0)
            )
            pairs = _reconstruct_words_from_tokens(
                tokens=ch.model_tokens,
                special_tokens_mask=ch.special_tokens_mask,
                attention_mask=ch.model_attention_mask,
                token_scores=token_scores,
            )
            for word, sc in pairs:
                if exclude_stopwords and word in STOPWORDS:
                    continue
                word_scores[word].append(sc)

        ranked_words = sorted(
            ((w, float(np.mean(scores))) for w, scores in word_scores.items()),
            key=lambda x: x[1],
            reverse=True,
        )[:top_k]

        att_words = [w for w, _ in ranked_words]
        att_scores = [round(s, 5) for _, s in ranked_words]
        peak_att = att_scores[0] if att_scores else 0.0

        items.append(
            ParagraphAttentionItem(
                paragraph_id=para.paragraph_id,
                page_number=para.page_number,
                paragraph_text=para.paragraph_text,
                chunk_indices=cache.paragraph_to_doc_chunks[idx],
                attention_words=att_words,
                attention_scores=att_scores,
                selected_layer=layer_label,
                selected_head=head_label,
                main_topic=cache.paragraph_topics[idx],
                explanation=cache.paragraph_explanations[idx],
                important_takeaway=cache.paragraph_takeaways[idx],
                semantic_importance=cache.paragraph_semantic_scores[idx],
                peak_attention_score=peak_att,
            )
        )

    return items
