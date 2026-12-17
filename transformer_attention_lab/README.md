# Transformer Attention Intelligence Lab (TAIL)

An end-to-end, CPU-compatible NLP and Deep Learning application built with **PyTorch**, **Hugging Face Transformers**, **Streamlit**, and **Plotly** to demonstrate how Transformer architectures tokenize, chunk, encode, rank, summarize, and attend over long documents.

---

## Key Capabilities

### Mode A — Educational Transformer From Scratch (`backend/educational_transformer.py`)
- Implements every core Transformer Encoder component from first principles in PyTorch:
  1. **Token Embeddings** (scaled by $\sqrt{d_{\text{model}}}$)
  2. **Sinusoidal Positional Encoding**
  3. **Query ($Q$), Key ($K$), Value ($V$) Linear Projections**
  4. **Scaled Dot-Product Attention**: $\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
  5. **Multi-Head Attention**
  6. **Position-Wise Feed-Forward Network (FFN)**
  7. **Residual Connections**
  8. **Layer Normalization**
  9. **Stacked Transformer Encoder Blocks**
- Includes a small built-in demonstration corpus and configurable vocabulary/sequence length so learners can inspect exact matrix shapes and intermediate tensors without downloading pretrained weights.
- **Note:** Randomly initialized educational weights demonstrate architecture and math only; they do not generate meaningful summaries.

### Mode B — Pretrained Transformers (`backend/transformer_service.py`)
- Configurable CPU-friendly Hugging Face models:
  - **Encoders (for real `output_attentions=True` and embeddings):**
    - `sentence-transformers/all-MiniLM-L6-v2` (Default, 6 layers, 12 heads)
    - `distilbert/distilbert-base-uncased-finetuned-sst-2-english` (6 layers, 12 heads)
    - `distilbert-base-uncased`
    - `bert-base-uncased`
  - **Summarizers (Abstractive Seq2Seq):**
    - `google/flan-t5-small` (Default)
    - `t5-small`

### Large Document Processing (`backend/document_processor.py`, `backend/tokenizer_service.py`)
- Supports `.pdf` (via `pypdf`), `.txt`, and pasted long paragraphs.
- **No silent truncation:** Full text is tokenized, counted, and split into overlapping token chunks strictly bounded by `model_max_length` (accounting for special tokens like `[CLS]` / `[SEP]`).
- Tracks total characters, words, content tokens, chunk count, model max length, processed tokens, and per-chunk processing status.

### Self-Attention Explorer (`backend/attention_service.py`, `components/attention_visualizer.py`)
- Interactive Plotly heatmaps for both Mode B document chunks and Mode A educational runs.
- Select Transformer layer, individual head or mean-across-heads, input chunk, visualization token window, and query token.
- Highlights top attended target tokens with entropy metrics and plain-language interpretation, while distinguishing attention weights from complete model explanations.

### Important Information Extraction (`backend/importance_extractor.py`)
- **Position-independent** composite ranking separate from raw attention weights:
  - `0.45 × Transformer Semantic Centrality` (cosine similarity to document centroid)
  - `0.30 × Corpus TF-IDF Keyword Relevance`
  - `0.25 × Concept & Fact Density`
- Extracts Main Topics, Ranked Sentences, Important Keywords, Technical Terms, Definitions, Key Concepts, Important Facts, and Main Conclusions.

### Intelligent Map-Reduce Summarization (`backend/summarization_service.py`)
- Three modes: **Short Summary**, **Detailed Summary**, and **Bullet-Point Summary**.
- Summarizes every token-bounded chunk individually, recursively consolidates chunk summaries if needed, and synthesizes the final output.
- Clearly labels **Abstractive (Transformer Seq2Seq)** vs **Extractive Fallback** and supports `.txt` export.

### Interview Learning Mode (`components/architecture_view.py`)
- Component-by-component explanations in **Simple English** and **Tamil + English (Tanglish)**, mathematical formulas, practical examples, why each component is required, and what happens if removed.
- **26 curated Transformer Interview Q&As** searchable by keyword and topic.

---

## Project Structure

```text
transformer_attention_lab/
│
├── app.py                          # Main Streamlit app, caching, routing, sidebar config
├── config.py                       # Configurable model registry, chunking & theme settings
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation & PowerShell run guide
│
├── backend/
│   ├── document_processor.py       # PDF/TXT ingestion, validation, cleaning, sentence splitting
│   ├── tokenizer_service.py        # Full tokenization & context-safe overlapping chunking
│   ├── transformer_service.py      # Pretrained HF encoder & Seq2Seq CPU inference
│   ├── attention_service.py        # Attention tensor slicing & query-token analysis
│   ├── importance_extractor.py     # Position-independent sentence & knowledge extraction
│   ├── summarization_service.py    # Hierarchical map-reduce Seq2Seq summarization
│   └── educational_transformer.py  # Mode A PyTorch Transformer implemented from scratch
│
├── components/
│   ├── dashboard.py                # Home Dashboard, Document Analyzer, Tokenization Explorer
│   ├── attention_visualizer.py     # Plotly Self-Attention Explorer UI
│   ├── architecture_view.py        # Mode A PyTorch Lab & Interview Learning Mode UI
│   └── result_view.py              # Important Information & Summarization UI
│
└── assets/
    ├── style.css                   # Dark-blue & white UI theme styling
    └── sample_document.txt         # Built-in multi-chunk technical sample document
```

---

## Complete Execution Flow

1. **Input Ingestion:** User uploads a `.pdf`/`.txt` file or pastes text -> `document_processor.py` validates size/format, extracts text, cleans control chars, and splits sentences.
2. **Tokenization & Chunking:** `tokenizer_service.py` tokenizes the full document without truncation and partitions token IDs into overlapping chunks within `model_max_length`.
3. **Encoder Inference:** `transformer_service.py` runs each chunk through the pretrained encoder under `torch.inference_mode()` on CPU, updating per-chunk statuses and extracting normalized chunk embeddings.
4. **On-Demand Attention Extraction:** When inspecting a chunk in Page 5, `transformer_service.py` executes `output_attentions=True` with `attn_implementation="eager"` for that chunk only (keeping CPU RAM low) and `attention_service.py` slices the `(vis_len × vis_len)` matrix.
5. **Importance Ranking:** `importance_extractor.py` encodes sentences with the Transformer encoder and scores them using position-independent semantic centrality + TF-IDF relevance + concept density.
6. **Map-Reduce Summarization:** `summarization_service.py` chunks the text within the Seq2Seq model's context window, summarizes all chunks, recursively reduces if needed, and generates Short / Detailed / Bullet outputs.

---

## Running Locally on Windows (PowerShell / VS Code)

1. Navigate to the project folder:
```powershell
cd "c:\Users\Welcome\Desktop\Transformer Model\transformer_attention_lab"
```

2. (Optional) Create and activate a virtual environment:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:
```powershell
pip install -r requirements.txt
```

4. Launch the Streamlit dashboard:
```powershell
streamlit run app.py
```

5. Open the local URL shown in the terminal (typically `http://localhost:8501`).
