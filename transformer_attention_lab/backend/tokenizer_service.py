"""Tokenization and token-based chunking service using Hugging Face Tokenizers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from transformers import AutoTokenizer


class TokenizerLoadError(Exception):
    """Raised when a Hugging Face tokenizer cannot be loaded."""


@dataclass
class TokenDetail:
    """Metadata for a single token in a tokenized sequence."""

    position: int
    token: str
    token_id: int
    is_special: bool


@dataclass
class DocumentChunk:
    """A single token-bounded chunk prepared for Transformer inference."""

    chunk_index: int
    content_token_start: int
    content_token_end: int
    content_token_count: int
    model_input_ids: List[int]
    model_attention_mask: List[int]
    model_tokens: List[str]
    special_tokens_mask: List[int]
    decoded_text: str
    status: str = "pending"  # "pending" | "processing" | "completed" | "error"
    error_message: Optional[str] = None

    @property
    def total_model_tokens(self) -> int:
        return len(self.model_input_ids)


@dataclass
class TokenizedDocument:
    """Complete tokenization and chunking result for a document."""

    model_id: str
    model_max_length: int
    chunk_size_setting: int
    chunk_overlap_setting: int
    total_content_tokens: int
    total_processed_tokens: int
    special_tokens_map: Dict[str, Any]
    full_content_tokens: List[str]
    full_content_ids: List[int]
    chunks: List[DocumentChunk] = field(default_factory=list)

    @property
    def num_chunks(self) -> int:
        return len(self.chunks)


def load_hf_tokenizer(model_id: str, local_files_only: bool = False) -> AutoTokenizer:
    """Load a Hugging Face tokenizer cleanly with descriptive errors."""
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            use_fast=True,
            local_files_only=local_files_only,
        )
        return tokenizer
    except Exception as exc:
        raise TokenizerLoadError(
            f"Failed to load tokenizer for '{model_id}'. "
            f"If the model is not cached locally, check your internet connection. Details: {exc}"
        ) from exc


def get_model_max_length(tokenizer: Any, fallback: int = 512) -> int:
    """Determine a reliable maximum sequence length for the tokenizer."""
    max_len = getattr(tokenizer, "model_max_length", fallback)
    # Some HF tokenizers set model_max_length to huge sentinel ints (e.g., 1e30)
    if not isinstance(max_len, int) or max_len <= 0 or max_len > 16384:
        return fallback
    return max_len


def tokenize_with_special_details(
    tokenizer: Any,
    text: str,
    max_length: Optional[int] = None,
) -> List[TokenDetail]:
    """Tokenize a text snippet WITH special tokens for inspection in the Tokenization Explorer."""
    if not text.strip():
        return []

    max_len = max_length or get_model_max_length(tokenizer)
    encoded = tokenizer(
        text,
        add_special_tokens=True,
        truncation=True,
        max_length=max_len,
        return_special_tokens_mask=True,
    )
    input_ids = encoded["input_ids"]
    special_mask = encoded["special_tokens_mask"]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    return [
        TokenDetail(
            position=idx,
            token=tok,
            token_id=int(tid),
            is_special=bool(sp),
        )
        for idx, (tok, tid, sp) in enumerate(zip(tokens, input_ids, special_mask))
    ]


def tokenize_and_chunk_document(
    text: str,
    tokenizer: Any,
    model_id: str,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
) -> TokenizedDocument:
    """Tokenize the entire document without silent truncation and split into overlapping token chunks.

    Guarantees that every chunk (including special tokens like [CLS]/[SEP] or </s>)
    fits strictly inside `model_max_length`.
    """
    if not text or not text.strip():
        raise ValueError("Cannot tokenize empty text.")

    model_max_length = get_model_max_length(tokenizer)
    num_special = tokenizer.num_special_tokens_to_add(pair=False)
    max_content_allowed = max(16, model_max_length - num_special)

    # Clamp requested chunk_size so chunk + special tokens never exceeds model_max_length
    effective_content_chunk = min(max(16, chunk_size - num_special), max_content_allowed)
    effective_overlap = min(max(0, chunk_overlap), effective_content_chunk - 1)
    stride = max(1, effective_content_chunk - effective_overlap)

    # Encode full document WITHOUT truncation to count exact content tokens
    orig_max_len = tokenizer.model_max_length
    try:
        tokenizer.model_max_length = 10_000_000
        encoded_full = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            verbose=False,
        )
    finally:
        tokenizer.model_max_length = orig_max_len
    full_ids: List[int] = [int(x) for x in encoded_full["input_ids"]]
    full_tokens: List[str] = tokenizer.convert_ids_to_tokens(full_ids)
    total_content_tokens = len(full_ids)

    if total_content_tokens == 0:
        raise ValueError("Document produced 0 tokens after tokenization.")

    chunks: List[DocumentChunk] = []
    start = 0
    chunk_idx = 0

    while start < total_content_tokens:
        end = min(start + effective_content_chunk, total_content_tokens)
        slice_ids = full_ids[start:end]

        # Build valid model inputs with special tokens via build_inputs_with_special_tokens
        model_input_ids = tokenizer.build_inputs_with_special_tokens(slice_ids)
        # Safety check: guarantee length <= model_max_length
        if len(model_input_ids) > model_max_length:
            excess = len(model_input_ids) - model_max_length
            slice_ids = slice_ids[:-excess]
            end = start + len(slice_ids)
            model_input_ids = tokenizer.build_inputs_with_special_tokens(slice_ids)

        model_attention_mask = [1] * len(model_input_ids)
        model_tokens = tokenizer.convert_ids_to_tokens(model_input_ids)
        special_mask = tokenizer.get_special_tokens_mask(
            model_input_ids, already_has_special_tokens=True
        )
        decoded_text = tokenizer.decode(slice_ids, skip_special_tokens=True).strip()

        chunks.append(
            DocumentChunk(
                chunk_index=chunk_idx,
                content_token_start=start,
                content_token_end=end,
                content_token_count=len(slice_ids),
                model_input_ids=[int(x) for x in model_input_ids],
                model_attention_mask=model_attention_mask,
                model_tokens=model_tokens,
                special_tokens_mask=[int(x) for x in special_mask],
                decoded_text=decoded_text,
                status="pending",
            )
        )

        if end >= total_content_tokens:
            break
        start += stride
        chunk_idx += 1

    total_processed_tokens = sum(c.total_model_tokens for c in chunks)

    special_map = {
        k: v
        for k, v in getattr(tokenizer, "special_tokens_map", {}).items()
        if isinstance(v, str)
    }

    return TokenizedDocument(
        model_id=model_id,
        model_max_length=model_max_length,
        chunk_size_setting=effective_content_chunk + num_special,
        chunk_overlap_setting=effective_overlap,
        total_content_tokens=total_content_tokens,
        total_processed_tokens=total_processed_tokens,
        special_tokens_map=special_map,
        full_content_tokens=full_tokens,
        full_content_ids=full_ids,
        chunks=chunks,
    )
