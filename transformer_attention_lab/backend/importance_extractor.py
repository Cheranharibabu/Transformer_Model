"""Important information extraction using Transformer representations and lexical salience.

Deliberately separates sentence-importance ranking from Self-Attention weights and
uses position-independent scoring so later sections are weighted fairly alongside early sections.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.transformer_service import LoadedEncoderBundle, encode_texts_to_embeddings


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "done", "for", "from", "had", "has", "have", "having", "he",
    "her", "here", "hers", "him", "his", "how", "i", "if", "in", "into", "is", "it",
    "its", "may", "might", "more", "most", "must", "no", "not", "of", "on", "or",
    "other", "our", "out", "over", "same", "shall", "she", "should", "since", "so",
    "some", "such", "than", "that", "the", "their", "them", "then", "there", "these",
    "they", "this", "those", "through", "to", "too", "under", "up", "use", "used",
    "using", "very", "was", "we", "were", "what", "when", "where", "which", "while",
    "who", "will", "with", "would", "you", "your", "also", "each", "many", "between",
}

DEFINITION_PATTERNS = [
    r"\bis defined as\b",
    r"\bdefined as\b",
    r"\brefers to\b",
    r"\bmeans\b",
    r"\bis a mechanism\b",
    r"\bconsists of\b",
    r"\bknown as\b",
    r"\brepresents\b",
]

CONCLUSION_PATTERNS = [
    r"\bin conclusion\b",
    r"\bto summarize\b",
    r"\btherefore\b",
    r"\bthus\b",
    r"\boverall\b",
    r"\bconsequently\b",
    r"\bessential\b",
    r"\bdemonstrates\b",
    r"\bin summary\b",
]

FACT_PATTERN = re.compile(r"\b\d+(?:\.\d+)?%?|\bO\([^)]+\)")


@dataclass
class RankedSentence:
    """A document sentence scored independently of its positional index."""

    original_index: int
    rank: int
    sentence: str
    importance_score: float
    semantic_centrality: float
    keyword_relevance: float
    concept_density: float


@dataclass
class ImportantInfoResult:
    """Complete structured output from Important Information Extraction."""

    main_topics: List[str]
    ranked_sentences: List[RankedSentence]
    keywords: List[Tuple[str, float]]
    technical_terms: List[str]
    definitions: List[str]
    key_concepts: List[str]
    important_facts: List[str]
    main_conclusions: List[str]
    scoring_methodology: str


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9\-]{1,}", text.lower())


def _extract_keywords(sentences: List[str], top_n: int = 15) -> tuple[List[Tuple[str, float]], Dict[str, float]]:
    """Compute position-independent TF-IDF keyword salience across sentences."""
    if not sentences:
        return [], {}

    num_docs = len(sentences)
    tf_global: Counter[str] = Counter()
    df_counts: Counter[str] = Counter()

    for sent in sentences:
        tokens = [t for t in _tokenize_words(sent) if t not in STOPWORDS and len(t) > 2]
        tf_global.update(tokens)
        df_counts.update(set(tokens))

    if not tf_global:
        return [], {}

    max_tf = max(tf_global.values())
    scores: Dict[str, float] = {}
    for term, tf in tf_global.items():
        idf = math.log((1.0 + num_docs) / (1.0 + df_counts[term])) + 1.0
        scores[term] = (tf / max_tf) * idf

    max_score = max(scores.values()) or 1.0
    norm_scores = {k: v / max_score for k, v in scores.items()}
    ranked = sorted(norm_scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    return ranked, norm_scores


def _extract_technical_terms(text: str, keywords: List[Tuple[str, float]]) -> List[str]:
    """Identify acronyms, hyphenated technical phrases, and capitalized multi-word concepts."""
    candidates: Counter[str] = Counter()

    # Acronyms like NLP, RNN, LSTM, FFN, BERT, GPT, CPU
    for acr in re.findall(r"\b[A-Z]{2,}[A-Za-z0-9\-]*\b", text):
        if acr not in {"IN", "OF", "TO", "IS", "THE", "AND", "FOR"}:
            candidates[acr] += 2

    # Capitalized multi-word technical terms (e.g., "Self-Attention", "Layer Normalization")
    for phrase in re.findall(r"\b(?:[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)+)\b", text):
        cleaned = phrase.strip()
        if len(cleaned) > 4:
            candidates[cleaned] += 2

    # Hyphenated domain terms (e.g., "multi-head", "dot-product", "position-wise")
    for hyph in re.findall(r"\b[A-Za-z]+-[A-Za-z]+(?:-[A-Za-z]+)?\b", text):
        if len(hyph) > 5:
            candidates[hyph.lower()] += 1

    # Top salient single-word terms as backup
    for kw, _ in keywords[:8]:
        if kw not in candidates:
            candidates[kw] += 1

    ordered = [term for term, _ in candidates.most_common(15)]
    return ordered


def _extract_topics(sentences: List[str], keywords: List[Tuple[str, float]]) -> List[str]:
    """Derive main topics from frequent multi-word noun/technical bigrams and top keywords."""
    bigram_counts: Counter[str] = Counter()
    for sent in sentences:
        words = [w for w in _tokenize_words(sent) if w not in STOPWORDS and len(w) > 2]
        for i in range(len(words) - 1):
            bigram_counts[f"{words[i]} {words[i + 1]}"] += 1

    topics: List[str] = []
    for phrase, count in bigram_counts.most_common(8):
        if count >= 2 or len(topics) < 4:
            topics.append(phrase.title())

    for kw, _ in keywords[:6]:
        if len(topics) >= 6:
            break
        if not any(kw in t.lower() for t in topics):
            topics.append(kw.title())

    return topics[:6]


def extract_important_information(
    cleaned_text: str,
    sentences: List[str],
    encoder_bundle: Optional[LoadedEncoderBundle] = None,
    top_k_sentences: int = 5,
) -> ImportantInfoResult:
    """Rank sentences and extract structured knowledge without positional bias."""
    if not sentences:
        return ImportantInfoResult(
            main_topics=[],
            ranked_sentences=[],
            keywords=[],
            technical_terms=[],
            definitions=[],
            key_concepts=[],
            important_facts=[],
            main_conclusions=[],
            scoring_methodology="No sentences available.",
        )

    keywords, kw_scores = _extract_keywords(sentences, top_n=15)
    technical_terms = _extract_technical_terms(cleaned_text, keywords)
    main_topics = _extract_topics(sentences, keywords)

    # 1. Transformer Semantic Centrality (position-independent)
    if encoder_bundle is not None:
        sent_embeddings = encode_texts_to_embeddings(encoder_bundle, sentences)
        doc_centroid = sent_embeddings.mean(axis=0)
        norm = np.linalg.norm(doc_centroid)
        if norm > 1e-9:
            doc_centroid = doc_centroid / norm
        raw_sim = sent_embeddings @ doc_centroid
        # Rescale cosine similarities cleanly to [0, 1]
        min_s, max_s = float(raw_sim.min()), float(raw_sim.max())
        if max_s - min_s > 1e-6:
            semantic_scores = (raw_sim - min_s) / (max_s - min_s)
        else:
            semantic_scores = np.ones_like(raw_sim) * 0.5
        rep_note = f"Transformer sentence embeddings ({encoder_bundle.model_id})"
    else:
        semantic_scores = np.zeros(len(sentences), dtype=np.float32)
        rep_note = "Lexical salience only (no encoder loaded)"

    # 2. Keyword relevance & 3. Concept/information density (both position-independent)
    ranked_items: List[RankedSentence] = []
    tech_lower = [t.lower() for t in technical_terms]

    for idx, sent in enumerate(sentences):
        words = [w for w in _tokenize_words(sent) if w not in STOPWORDS]
        if words:
            kw_rel = float(np.mean([kw_scores.get(w, 0.0) for w in words]))
        else:
            kw_rel = 0.0

        sent_lower = sent.lower()
        tech_hits = sum(1 for t in tech_lower if t in sent_lower)
        has_def = any(re.search(pat, sent_lower) for pat in DEFINITION_PATTERNS)
        has_fact = bool(FACT_PATTERN.search(sent))
        concept_score = min(1.0, 0.25 * tech_hits + (0.25 if has_def else 0.0) + (0.20 if has_fact else 0.0))

        # Balanced length guard (penalize ultra-short fragments < 5 words without rewarding position)
        length_factor = 1.0 if len(words) >= 5 else 0.6

        if encoder_bundle is not None:
            combined = length_factor * (
                0.45 * float(semantic_scores[idx]) + 0.30 * kw_rel + 0.25 * concept_score
            )
        else:
            combined = length_factor * (0.55 * kw_rel + 0.45 * concept_score)

        ranked_items.append(
            RankedSentence(
                original_index=idx,
                rank=0,
                sentence=sent,
                importance_score=round(float(combined), 4),
                semantic_centrality=round(float(semantic_scores[idx]), 4),
                keyword_relevance=round(float(kw_rel), 4),
                concept_density=round(float(concept_score), 4),
            )
        )

    ranked_items.sort(key=lambda item: item.importance_score, reverse=True)
    for r, item in enumerate(ranked_items, start=1):
        item.rank = r

    top_ranked = ranked_items[: max(1, min(top_k_sentences, len(ranked_items)))]

    # Category extractions (content-driven, position-independent)
    definitions: List[str] = []
    important_facts: List[str] = []
    main_conclusions: List[str] = []
    key_concepts: List[str] = []

    for item in ranked_items:
        s_low = item.sentence.lower()
        if any(re.search(pat, s_low) for pat in DEFINITION_PATTERNS) and len(definitions) < 5:
            definitions.append(item.sentence)
        if FACT_PATTERN.search(item.sentence) and len(important_facts) < 5:
            important_facts.append(item.sentence)
        if any(re.search(pat, s_low) for pat in CONCLUSION_PATTERNS) and len(main_conclusions) < 4:
            main_conclusions.append(item.sentence)
        if item.concept_density >= 0.45 and len(key_concepts) < 5:
            key_concepts.append(item.sentence)

    if not key_concepts:
        key_concepts = [item.sentence for item in top_ranked[:3]]

    methodology = (
        f"Position-independent composite score = 0.45 × Semantic Centrality ({rep_note}) "
        "+ 0.30 × Corpus TF-IDF Keyword Relevance + 0.25 × Concept/Fact Density. "
        "Note: This importance score is separate from raw Self-Attention weights."
    )

    return ImportantInfoResult(
        main_topics=main_topics,
        ranked_sentences=top_ranked,
        keywords=keywords,
        technical_terms=technical_terms,
        definitions=definitions,
        key_concepts=key_concepts,
        important_facts=important_facts,
        main_conclusions=main_conclusions,
        scoring_methodology=methodology,
    )
