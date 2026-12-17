"""Mode B: Pretrained Hugging Face Transformer loading and CPU inference service."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from huggingface_hub import HfApi, scan_cache_dir
from transformers import AutoConfig, AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

from backend.tokenizer_service import DocumentChunk, load_hf_tokenizer


# Valid lifecycle statuses for UI reporting
MODEL_STATUS_NOT_INITIALIZED = "Not Initialized"
MODEL_STATUS_DOWNLOADING = "Downloading Model"
MODEL_STATUS_LOADING = "Loading Model"
MODEL_STATUS_READY = "Model Ready"
MODEL_STATUS_PROCESSING = "Processing Document"
MODEL_STATUS_ERROR = "Error"


class ModelLoadError(Exception):
    """Raised when a pretrained Transformer fails to load or download."""


@dataclass(frozen=True)
class ModelCacheInfo:
    """Result of inspecting whether a Hugging Face model exists locally."""

    model_id: str
    is_cached: bool
    size_mb: float
    details: str


@dataclass
class LoadedEncoderBundle:
    """Container holding a pretrained encoder model, tokenizer, and architecture metadata."""

    model_id: str
    model: Any
    tokenizer: Any
    num_layers: int
    num_heads: int
    hidden_size: int
    max_position_embeddings: int
    loaded_from_cache: bool = False


@dataclass
class LoadedSummarizerBundle:
    """Container holding a pretrained Seq2Seq summarization model and tokenizer."""

    model_id: str
    model: Any
    tokenizer: Any
    max_position_embeddings: int
    loaded_from_cache: bool = False


@dataclass
class ChunkProcessingResult:
    """Outputs produced during single-pass chunk inference over a document."""

    embeddings: np.ndarray  # (num_chunks, hidden_size)
    chunk_attention_profiles: List[np.ndarray]  # Each (num_layers, num_heads, chunk_seq_len)


def is_model_cached_locally(model_id: str) -> ModelCacheInfo:
    """Check whether a model exists in a local directory or the Hugging Face cache."""
    if not model_id or not model_id.strip():
        return ModelCacheInfo(model_id=model_id, is_cached=False, size_mb=0.0, details="Empty model ID.")

    local_path = Path(model_id)
    if local_path.exists() and local_path.is_dir():
        size_bytes = sum(f.stat().st_size for f in local_path.rglob("*") if f.is_file())
        return ModelCacheInfo(
            model_id=model_id,
            is_cached=True,
            size_mb=round(size_bytes / (1024 * 1024), 1),
            details="Local directory found.",
        )

    try:
        cache_info = scan_cache_dir()
        for repo in cache_info.repos:
            if repo.repo_id == model_id and len(repo.revisions) > 0:
                # Verify config & tokenizer can actually resolve from local cache without network
                try:
                    AutoConfig.from_pretrained(model_id, local_files_only=True)
                    AutoTokenizer.from_pretrained(model_id, local_files_only=True)
                    return ModelCacheInfo(
                        model_id=model_id,
                        is_cached=True,
                        size_mb=round(repo.size_on_disk / (1024 * 1024), 1),
                        details="Cached locally in Hugging Face Hub cache.",
                    )
                except Exception:
                    return ModelCacheInfo(
                        model_id=model_id,
                        is_cached=False,
                        size_mb=round(repo.size_on_disk / (1024 * 1024), 1),
                        details="Partial cache entry found; download required.",
                    )
    except Exception:
        pass

    return ModelCacheInfo(
        model_id=model_id,
        is_cached=False,
        size_mb=0.0,
        details="Not found in local cache; download required on initialization.",
    )


def verify_hub_connectivity(model_id: str, timeout_sec: float = 10.0) -> None:
    """Verify Hugging Face Hub reachability and model existence with a strict finite timeout."""
    try:
        api = HfApi()
        api.model_info(repo_id=model_id, timeout=timeout_sec)
    except Exception as exc:
        raise ModelLoadError(
            f"Model '{model_id}' is not cached locally and could not be reached on Hugging Face Hub "
            f"(timeout={timeout_sec:.0f}s). Check your internet connection, proxy settings, or model ID. "
            f"Details: {exc}"
        ) from exc


def load_encoder_bundle(
    model_id: str,
    device: str = "cpu",
    status_callback: Optional[Callable[[str, str, int], None]] = None,
) -> LoadedEncoderBundle:
    """Load an encoder Transformer configured for eager attention extraction on CPU.

    Checks local Hugging Face cache first so cached models load offline in <1s
    without hanging on network calls. Uses strict timeouts if downloading is needed.
    """
    def _notify(status: str, msg: str, pct: int) -> None:
        if status_callback:
            status_callback(status, msg, pct)

    try:
        cache_check = is_model_cached_locally(model_id)
        use_local_only = cache_check.is_cached

        if use_local_only:
            _notify(
                MODEL_STATUS_LOADING,
                f"Found '{model_id}' in local cache ({cache_check.size_mb} MB). Loading tokenizer...",
                20,
            )
        else:
            _notify(
                MODEL_STATUS_DOWNLOADING,
                f"'{model_id}' not in local cache. Checking Hugging Face Hub connectivity...",
                10,
            )
            verify_hub_connectivity(model_id, timeout_sec=10.0)
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
            _notify(
                MODEL_STATUS_DOWNLOADING,
                f"Downloading '{model_id}' tokenizer & configuration...",
                30,
            )

        tokenizer = load_hf_tokenizer(model_id, local_files_only=use_local_only)
        _notify(
            MODEL_STATUS_LOADING if use_local_only else MODEL_STATUS_DOWNLOADING,
            f"Loading configuration for '{model_id}'...",
            45,
        )
        hf_config = AutoConfig.from_pretrained(model_id, local_files_only=use_local_only)
        hf_config.output_attentions = True

        _notify(
            MODEL_STATUS_LOADING if use_local_only else MODEL_STATUS_DOWNLOADING,
            f"Loading PyTorch weights for '{model_id}' (eager attention)...",
            65,
        )
        # Request eager attention so output_attentions=True returns full attention matrices
        # cleanly across transformers>=4.36 (SDPA disables attention weights by default).
        try:
            model = AutoModel.from_pretrained(
                model_id,
                config=hf_config,
                attn_implementation="eager",
                local_files_only=use_local_only,
            )
        except (TypeError, ValueError):
            model = AutoModel.from_pretrained(
                model_id,
                config=hf_config,
                local_files_only=use_local_only,
            )

        _notify(MODEL_STATUS_LOADING, f"Moving '{model_id}' to {device.upper()} in eval mode...", 90)
        model.to(device)
        model.eval()

        num_layers = int(
            getattr(hf_config, "num_hidden_layers", getattr(hf_config, "n_layers", 6))
        )
        num_heads = int(
            getattr(hf_config, "num_attention_heads", getattr(hf_config, "n_heads", 12))
        )
        hidden_size = int(
            getattr(hf_config, "hidden_size", getattr(hf_config, "dim", 768))
        )
        max_pos = int(getattr(hf_config, "max_position_embeddings", 512))

        _notify(MODEL_STATUS_READY, f"'{model_id}' is ready on {device.upper()}.", 100)
        return LoadedEncoderBundle(
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            num_layers=num_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            max_position_embeddings=max_pos,
            loaded_from_cache=use_local_only,
        )
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"Unable to load pretrained encoder '{model_id}'. "
            f"Verify the model name or internet/cache availability. Details: {exc}"
        ) from exc


def load_summarizer_bundle(
    model_id: str,
    device: str = "cpu",
    status_callback: Optional[Callable[[str, str, int], None]] = None,
) -> LoadedSummarizerBundle:
    """Load a Seq2Seq pretrained Transformer for abstractive summarization on CPU."""
    def _notify(status: str, msg: str, pct: int) -> None:
        if status_callback:
            status_callback(status, msg, pct)

    try:
        cache_check = is_model_cached_locally(model_id)
        use_local_only = cache_check.is_cached

        if use_local_only:
            _notify(
                MODEL_STATUS_LOADING,
                f"Found '{model_id}' in local cache ({cache_check.size_mb} MB). Loading tokenizer...",
                20,
            )
        else:
            _notify(
                MODEL_STATUS_DOWNLOADING,
                f"'{model_id}' not in local cache. Checking Hugging Face Hub connectivity...",
                10,
            )
            verify_hub_connectivity(model_id, timeout_sec=10.0)
            os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
            _notify(
                MODEL_STATUS_DOWNLOADING,
                f"Downloading '{model_id}' tokenizer & Seq2Seq weights...",
                35,
            )

        tokenizer = load_hf_tokenizer(model_id, local_files_only=use_local_only)
        _notify(
            MODEL_STATUS_LOADING if use_local_only else MODEL_STATUS_DOWNLOADING,
            f"Loading Seq2Seq weights for '{model_id}'...",
            65,
        )
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id,
            local_files_only=use_local_only,
        )
        _notify(MODEL_STATUS_LOADING, f"Moving '{model_id}' to {device.upper()} in eval mode...", 90)
        model.to(device)
        model.eval()

        max_pos = int(getattr(model.config, "n_positions", 512))
        _notify(MODEL_STATUS_READY, f"'{model_id}' is ready on {device.upper()}.", 100)
        return LoadedSummarizerBundle(
            model_id=model_id,
            model=model,
            tokenizer=tokenizer,
            max_position_embeddings=max_pos,
            loaded_from_cache=use_local_only,
        )
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"Unable to load summarization model '{model_id}'. "
            f"Verify the model name or internet/cache availability. Details: {exc}"
        ) from exc


def mean_pool_hidden_states(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute attention-mask-weighted mean pooling over sequence tokens."""
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
    summed = torch.sum(last_hidden_state * mask_expanded, dim=1)
    counts = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
    pooled = summed / counts
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


@torch.inference_mode()
def process_chunks_with_encoder(
    bundle: LoadedEncoderBundle,
    chunks: List[DocumentChunk],
    batch_size: int = 4,
    progress_callback: Optional[Callable[[int, int, DocumentChunk], None]] = None,
) -> ChunkProcessingResult:
    """Run single-pass CPU inference across all chunks, extracting embeddings and token-level attention profiles.

    For each chunk, runs output_attentions=True, immediately reduces the 4D attention tensor
    across valid query rows to shape (num_layers, num_heads, chunk_seq_len), and discards
    the full 4D matrix to keep RAM usage minimal even for 10+ page documents.
    """
    if not chunks:
        return ChunkProcessingResult(
            embeddings=np.zeros((0, bundle.hidden_size), dtype=np.float32),
            chunk_attention_profiles=[],
        )

    pad_id = bundle.tokenizer.pad_token_id if bundle.tokenizer.pad_token_id is not None else 0
    chunk_embeddings: List[np.ndarray] = []
    chunk_profiles: List[np.ndarray] = []
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        max_len = max(len(c.model_input_ids) for c in batch)

        padded_ids = []
        padded_masks = []
        for chunk in batch:
            chunk.status = "processing"
            pad_len = max_len - len(chunk.model_input_ids)
            padded_ids.append(chunk.model_input_ids + [pad_id] * pad_len)
            padded_masks.append(chunk.model_attention_mask + [0] * pad_len)

        input_tensor = torch.tensor(padded_ids, dtype=torch.long)
        mask_tensor = torch.tensor(padded_masks, dtype=torch.long)

        try:
            outputs = bundle.model(
                input_ids=input_tensor,
                attention_mask=mask_tensor,
                output_attentions=True,
            )
            pooled = mean_pool_hidden_states(outputs.last_hidden_state, mask_tensor)
            pooled_np = pooled.cpu().numpy().astype(np.float32)

            # Reduce (B, L, H, S, S) -> (B, L, H, S) immediately over valid query rows
            attentions = getattr(outputs, "attentions", None)
            if attentions:
                stacked = torch.stack(attentions, dim=1)  # (B, L, H, S, S)
                q_mask = mask_tensor.unsqueeze(1).unsqueeze(2).unsqueeze(-1).float()
                col_sum = (stacked * q_mask).sum(dim=-2)
                col_mean = col_sum / torch.clamp(q_mask.sum(dim=-2), min=1.0)
                col_mean_np = col_mean.cpu().numpy().astype(np.float32)
            else:
                col_mean_np = None

            for idx, chunk in enumerate(batch):
                chunk.status = "completed"
                chunk_embeddings.append(pooled_np[idx])
                seq_len = len(chunk.model_input_ids)
                if col_mean_np is not None:
                    chunk_profiles.append(col_mean_np[idx, :, :, :seq_len].copy())
                else:
                    chunk_profiles.append(
                        np.zeros((bundle.num_layers, bundle.num_heads, seq_len), dtype=np.float32)
                    )
                if progress_callback:
                    progress_callback(start + idx + 1, total, chunk)
        except Exception as exc:
            for idx, chunk in enumerate(batch):
                chunk.status = "error"
                chunk.error_message = str(exc)
                chunk_embeddings.append(np.zeros((bundle.hidden_size,), dtype=np.float32))
                chunk_profiles.append(
                    np.zeros(
                        (bundle.num_layers, bundle.num_heads, len(chunk.model_input_ids)),
                        dtype=np.float32,
                    )
                )
                if progress_callback:
                    progress_callback(start + idx + 1, total, chunk)

    return ChunkProcessingResult(
        embeddings=np.vstack(chunk_embeddings),
        chunk_attention_profiles=chunk_profiles,
    )


@torch.inference_mode()
def encode_texts_to_embeddings(
    bundle: LoadedEncoderBundle,
    texts: List[str],
    batch_size: int = 16,
) -> np.ndarray:
    """Encode arbitrary short texts (e.g. sentences) into L2-normalized Transformer embeddings."""
    if not texts:
        return np.zeros((0, bundle.hidden_size), dtype=np.float32)

    max_len = min(bundle.max_position_embeddings, 256)
    all_vecs: List[np.ndarray] = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        encoded = bundle.tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        outputs = bundle.model(
            input_ids=encoded["input_ids"],
            attention_mask=encoded["attention_mask"],
            output_attentions=False,
        )
        pooled = mean_pool_hidden_states(outputs.last_hidden_state, encoded["attention_mask"])
        all_vecs.append(pooled.cpu().numpy().astype(np.float32))

    return np.vstack(all_vecs)


@torch.inference_mode()
def run_single_chunk_with_attention(
    bundle: LoadedEncoderBundle,
    chunk: DocumentChunk,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Run one chunk with output_attentions=True and return actual per-layer attention tensors.

    Returns:
        attentions_per_layer: List of numpy arrays, each of shape (num_heads, seq_len, seq_len)
        metadata: Dictionary with token details and mask verification
    """
    input_ids = torch.tensor([chunk.model_input_ids], dtype=torch.long)
    attention_mask = torch.tensor([chunk.model_attention_mask], dtype=torch.long)

    outputs = bundle.model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_attentions=True,
    )

    if not getattr(outputs, "attentions", None):
        raise RuntimeError(
            f"Model '{bundle.model_id}' did not return attention weights with output_attentions=True."
        )

    attentions_per_layer: List[np.ndarray] = [
        layer_attn.squeeze(0).cpu().numpy().astype(np.float32)
        for layer_attn in outputs.attentions
    ]

    metadata = {
        "model_id": bundle.model_id,
        "chunk_index": chunk.chunk_index,
        "num_layers": len(attentions_per_layer),
        "num_heads": attentions_per_layer[0].shape[0],
        "seq_len": attentions_per_layer[0].shape[1],
        "tokens": chunk.model_tokens,
        "special_tokens_mask": chunk.special_tokens_mask,
        "attention_mask": chunk.model_attention_mask,
    }
    return attentions_per_layer, metadata
