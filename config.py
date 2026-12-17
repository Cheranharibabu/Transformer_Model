"""Configuration settings for Transformer Attention Intelligence Lab (TAIL)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a supported Hugging Face Transformer model."""

    model_id: str
    display_name: str
    category: str  # "encoder" or "summarizer"
    architecture: str
    default_max_length: int
    description: str


# CPU-compatible pretrained models. Default entries use compact, fast models
# that work reliably on CPU and support attention extraction or summarization.
ENCODER_MODELS: Dict[str, ModelSpec] = {
    "sentence-transformers/all-MiniLM-L6-v2": ModelSpec(
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        display_name="MiniLM-L6-v2 (BERT Encoder, Fast CPU)",
        category="encoder",
        architecture="BERT (6 layers, 12 heads, 384-d)",
        default_max_length=512,
        description="Lightweight 6-layer BERT encoder ideal for fast CPU attention extraction and semantic sentence embeddings.",
    ),
    "distilbert/distilbert-base-uncased-finetuned-sst-2-english": ModelSpec(
        model_id="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        display_name="DistilBERT (6 layers, 12 heads)",
        category="encoder",
        architecture="DistilBERT (6 layers, 12 heads, 768-d)",
        default_max_length=512,
        description="Distilled BERT encoder supporting fast self-attention inspection across 6 layers.",
    ),
    "distilbert-base-uncased": ModelSpec(
        model_id="distilbert-base-uncased",
        display_name="DistilBERT Base Uncased",
        category="encoder",
        architecture="DistilBERT (6 layers, 12 heads, 768-d)",
        default_max_length=512,
        description="General-purpose DistilBERT base uncased model (requires internet if not cached locally).",
    ),
    "bert-base-uncased": ModelSpec(
        model_id="bert-base-uncased",
        display_name="BERT Base Uncased (12 layers, 12 heads)",
        category="encoder",
        architecture="BERT (12 layers, 12 heads, 768-d)",
        default_max_length=512,
        description="Standard 12-layer BERT encoder (larger memory footprint; requires internet if not cached locally).",
    ),
}

SUMMARIZATION_MODELS: Dict[str, ModelSpec] = {
    "google/flan-t5-small": ModelSpec(
        model_id="google/flan-t5-small",
        display_name="FLAN-T5 Small (Instruction-Tuned Seq2Seq)",
        category="summarizer",
        architecture="T5 Encoder-Decoder (80M params)",
        default_max_length=512,
        description="Compact instruction-tuned T5 model suitable for CPU abstractive summarization.",
    ),
    "t5-small": ModelSpec(
        model_id="t5-small",
        display_name="T5 Small (Seq2Seq)",
        category="summarizer",
        architecture="T5 Encoder-Decoder (60M params)",
        default_max_length=512,
        description="Classic T5 small sequence-to-sequence model (requires internet if not cached locally).",
    ),
}


@dataclass
class AppConfig:
    """Central runtime configuration for TAIL."""

    app_name: str = "Transformer Attention Intelligence Lab (TAIL)"
    short_name: str = "TAIL"
    device: str = "cpu"

    # Default models
    default_encoder_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    default_summarizer_model: str = "google/flan-t5-small"

    # Document & chunking defaults
    default_chunk_size: int = 256
    min_chunk_size: int = 64
    max_chunk_size: int = 500
    default_chunk_overlap: int = 32
    max_file_size_mb: int = 25

    # Visualization memory guardrails
    default_vis_token_limit: int = 64
    max_vis_token_limit: int = 128

    # Educational Transformer defaults
    edu_d_model: int = 32
    edu_num_heads: int = 4
    edu_d_ff: int = 64
    edu_num_layers: int = 2
    edu_max_seq_len: int = 32
    edu_dropout: float = 0.0

    # UI Palette (Minimal Dark-Blue & White)
    theme_colors: Dict[str, str] = field(
        default_factory=lambda: {
            "primary_dark": "#0B132B",
            "secondary_dark": "#1C2541",
            "accent_blue": "#3A506B",
            "highlight_blue": "#2563EB",
            "light_blue": "#DBEAFE",
            "surface_white": "#FFFFFF",
            "muted_bg": "#F8FAFC",
            "border": "#E2E8F0",
            "text_dark": "#0F172A",
            "text_muted": "#475569",
        }
    )


CONFIG = AppConfig()
