"""Document ingestion, validation, cleaning, and sentence segmentation."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import BinaryIO, List, Optional, Tuple

from pypdf import PdfReader


class DocumentProcessingError(Exception):
    """Raised when uploaded or pasted document input is invalid or unreadable."""


@dataclass
class ParagraphRecord:
    """Single extracted paragraph or logical sentence-bounded text segment."""

    paragraph_id: int
    page_number: Optional[int]
    paragraph_text: str
    word_count: int


@dataclass
class DocumentData:
    """Cleaned document content and basic structural statistics."""

    raw_text: str
    cleaned_text: str
    source_name: str
    file_type: str  # "pdf", "txt", or "pasted"
    page_count: Optional[int]
    total_chars: int
    total_words: int
    total_paragraphs: int
    sentences: List[str]
    paragraphs: List[ParagraphRecord] = field(default_factory=list)


def clean_text(text: str) -> str:
    """Normalize line endings, remove control characters, and tidy whitespace."""
    if not text:
        return ""

    # Normalize line endings
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove non-printable control characters except newline and tab
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", normalized)
    # Collapse spaces/tabs within lines
    normalized = re.sub(r"[ \t]+", " ", normalized)
    # Strip trailing spaces on each line
    lines = [line.strip() for line in normalized.split("\n")]
    normalized = "\n".join(lines)
    # Collapse 3+ newlines into double newline (paragraph boundary)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def split_sentences(text: str) -> List[str]:
    """Split cleaned text into meaningful sentences without breaking common abbreviations."""
    if not text or not text.strip():
        return []

    # Temporarily protect common abbreviations and decimal numbers
    protected = text
    abbreviations = [
        r"\bet al\.",
        r"\be\.g\.",
        r"\bi\.e\.",
        r"\bvs\.",
        r"\bDr\.",
        r"\bProf\.",
        r"\bMr\.",
        r"\bMrs\.",
        r"\bMs\.",
        r"\bFig\.",
        r"\bEq\.",
        r"\bSec\.",
        r"\bNo\.",
    ]
    placeholders = {}
    for idx, pattern in enumerate(abbreviations):
        token = f"__ABBR_{idx}__"
        matches = re.findall(pattern, protected)
        if matches:
            # Replace case-exact occurrences using re.sub
            placeholders[token] = matches[0]
            protected = re.sub(pattern, token, protected)

    # Protect decimals like 3.14 or 0.95
    protected = re.sub(r"(\d)\.(\d)", r"\1__DEC__\2", protected)

    # Split on sentence-ending punctuation followed by whitespace/newline, or double newlines
    raw_parts = re.split(r"(?<=[.!?])\s+|\n{2,}", protected)

    sentences: List[str] = []
    for part in raw_parts:
        restored = part.replace("__DEC__", ".")
        for token, original in placeholders.items():
            restored = restored.replace(token, original)
        restored = re.sub(r"\s+", " ", restored).strip()
        if len(restored) >= 3:
            sentences.append(restored)

    return sentences


def _segment_long_block_by_sentences(
    block: str,
    max_words_per_segment: int = 160,
) -> List[str]:
    """Split continuous text without paragraph breaks into logical sentence-bounded segments."""
    words = block.split()
    if len(words) <= max_words_per_segment:
        return [re.sub(r"\s+", " ", block).strip()]

    # First check if single-newline sentence breaks exist inside PDF/TXT blocks
    line_blocks = [b.strip() for b in re.split(r"(?<=[.!?])\n+", block) if b.strip()]
    if len(line_blocks) > 1 and all(len(b.split()) <= max_words_per_segment for b in line_blocks):
        return [re.sub(r"\s+", " ", b).strip() for b in line_blocks]

    sents = split_sentences(block)
    if len(sents) <= 1:
        # Hard word-window fallback only if there is literally no sentence punctuation
        segments: List[str] = []
        for start in range(0, len(words), max_words_per_segment):
            segments.append(" ".join(words[start : start + max_words_per_segment]))
        return segments

    segments = []
    current_sents: List[str] = []
    current_word_count = 0
    for sent in sents:
        sent_words = len(sent.split())
        if current_sents and (current_word_count + sent_words > max_words_per_segment):
            segments.append(" ".join(current_sents).strip())
            current_sents = [sent]
            current_word_count = sent_words
        else:
            current_sents.append(sent)
            current_word_count += sent_words
    if current_sents:
        segments.append(" ".join(current_sents).strip())
    return segments


def extract_paragraphs_from_pages(
    page_items: List[Tuple[Optional[int], str]],
    max_words_per_segment: int = 160,
) -> List[ParagraphRecord]:
    """Extract ordered paragraphs across pages, segmenting continuous text without skipping content."""
    records: List[ParagraphRecord] = []
    para_id = 1

    for page_num, page_raw in page_items:
        cleaned_page = clean_text(page_raw)
        if not cleaned_page:
            continue
        raw_blocks = [b.strip() for b in cleaned_page.split("\n\n") if b.strip()]
        for block in raw_blocks:
            for segment in _segment_long_block_by_sentences(
                block, max_words_per_segment=max_words_per_segment
            ):
                if segment:
                    records.append(
                        ParagraphRecord(
                            paragraph_id=para_id,
                            page_number=page_num,
                            paragraph_text=segment,
                            word_count=len(segment.split()),
                        )
                    )
                    para_id += 1
    return records


def extract_pages_from_pdf(
    file_bytes: bytes, filename: str = "document.pdf"
) -> Tuple[List[Tuple[int, str]], int]:
    """Extract (1-based page_number, text) pairs page-by-page from a PDF byte payload."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DocumentProcessingError(
            f"Unable to open PDF '{filename}'. The file may be corrupted or invalid. ({exc})"
        ) from exc

    if getattr(reader, "is_encrypted", False):
        try:
            decrypt_status = reader.decrypt("")
            if decrypt_status == 0:
                raise DocumentProcessingError(
                    f"PDF '{filename}' is password-protected and cannot be read."
                )
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"PDF '{filename}' is encrypted and could not be decrypted. ({exc})"
            ) from exc

    page_items: List[Tuple[int, str]] = []
    num_pages = len(reader.pages)
    if num_pages == 0:
        raise DocumentProcessingError(f"PDF '{filename}' contains 0 pages.")

    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            extracted = page.extract_text() or ""
        except Exception:
            extracted = ""
        if extracted.strip():
            page_items.append((page_idx, extracted))

    if not page_items:
        raise DocumentProcessingError(
            f"No selectable text was found in '{filename}' ({num_pages} pages). "
            "Scanned image-only PDFs require OCR before text extraction."
        )

    return page_items, num_pages


def extract_text_from_pdf(file_bytes: bytes, filename: str = "document.pdf") -> tuple[str, int]:
    """Extract text page-by-page from a PDF byte payload."""
    page_items, num_pages = extract_pages_from_pdf(file_bytes, filename=filename)
    combined = "\n\n".join(text for _, text in page_items).strip()
    return combined, num_pages


def extract_text_from_txt(file_bytes: bytes, filename: str = "document.txt") -> str:
    """Decode TXT bytes using UTF-8 with latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            if text.strip():
                return text
        except UnicodeDecodeError:
            continue
    raise DocumentProcessingError(
        f"Text file '{filename}' is empty or uses an unsupported character encoding."
    )


def process_uploaded_file(
    uploaded_file: BinaryIO,
    filename: str,
    max_size_mb: int = 25,
) -> DocumentData:
    """Validate and parse an uploaded PDF or TXT file into DocumentData."""
    lower_name = filename.lower()
    if not (lower_name.endswith(".pdf") or lower_name.endswith(".txt")):
        raise DocumentProcessingError(
            f"Unsupported file format for '{filename}'. Please upload a .pdf or .txt file."
        )

    raw_bytes = uploaded_file.read()
    if not raw_bytes:
        raise DocumentProcessingError(f"Uploaded file '{filename}' is empty.")

    size_mb = len(raw_bytes) / (1024 * 1024)
    if size_mb > max_size_mb:
        raise DocumentProcessingError(
            f"File '{filename}' ({size_mb:.2f} MB) exceeds the {max_size_mb} MB limit."
        )

    page_count: Optional[int] = None
    page_items: Optional[List[Tuple[Optional[int], str]]] = None
    if lower_name.endswith(".pdf"):
        pdf_pages, page_count = extract_pages_from_pdf(raw_bytes, filename=filename)
        raw_text = "\n\n".join(text for _, text in pdf_pages).strip()
        page_items = [(p_num, txt) for p_num, txt in pdf_pages]
        file_type = "pdf"
    else:
        raw_text = extract_text_from_txt(raw_bytes, filename=filename)
        file_type = "txt"

    return build_document_data(
        raw_text=raw_text,
        source_name=filename,
        file_type=file_type,
        page_count=page_count,
        page_items=page_items,
    )


def process_pasted_text(text: str, source_name: str = "Pasted Text") -> DocumentData:
    """Validate and structure user-pasted text into DocumentData."""
    if not text or not text.strip():
        raise DocumentProcessingError("Input text is empty. Please upload a file or paste text.")
    return build_document_data(
        raw_text=text,
        source_name=source_name,
        file_type="pasted",
        page_count=None,
    )


def build_document_data(
    raw_text: str,
    source_name: str,
    file_type: str,
    page_count: Optional[int] = None,
    page_items: Optional[List[Tuple[Optional[int], str]]] = None,
) -> DocumentData:
    """Clean text and compute structural statistics including ordered paragraphs."""
    cleaned = clean_text(raw_text)
    if not cleaned:
        raise DocumentProcessingError("Document contains no readable text after cleaning.")

    words = re.findall(r"\S+", cleaned)
    source_pages = page_items if page_items is not None else [(None, cleaned)]
    paragraphs = extract_paragraphs_from_pages(source_pages)
    sentences = split_sentences(cleaned)
    if not sentences:
        sentences = [cleaned]

    return DocumentData(
        raw_text=raw_text,
        cleaned_text=cleaned,
        source_name=source_name,
        file_type=file_type,
        page_count=page_count,
        total_chars=len(cleaned),
        total_words=len(words),
        total_paragraphs=len(paragraphs),
        sentences=sentences,
        paragraphs=paragraphs,
    )
