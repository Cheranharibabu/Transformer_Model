"""Mode A: Educational Transformer Implemented From Scratch in PyTorch.

This module implements every core building block of a Transformer Encoder from
first principles using PyTorch, exposing intermediate tensors (token embeddings,
positional encodings, Q/K/V projections, raw scaled dot-product scores, softmax
attention weights, FFN activations, residual outputs, and layer-normalized tensors)
so learners can inspect exact matrix shapes and mathematical behavior.

Note: A randomly initialized educational Transformer demonstrates architectural
mechanics and self-attention math; it is NOT trained for text summarization.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


DEMO_CORPUS: List[str] = [
    "Transformers process tokens in parallel using self attention mechanisms.",
    "Query key and value vectors compute pairwise token relevance scores.",
    "Positional encoding injects word order information into token embeddings.",
    "Multi head attention learns syntactic and semantic relationships simultaneously.",
    "Layer normalization and residual connections stabilize deep neural network training.",
    "Long documents require token chunking to respect model context windows.",
]


class EducationalTokenizer:
    """Simple configurable word-level tokenizer for Mode A educational experiments."""

    SPECIAL_TOKENS = ["<PAD>", "<CLS>", "<SEP>", "<UNK>"]

    def __init__(
        self,
        corpus: Optional[List[str]] = None,
        max_vocab_size: int = 512,
        include_custom_words: bool = True,
    ) -> None:
        self.max_vocab_size = max_vocab_size
        self.include_custom_words = include_custom_words
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self._build_vocab(corpus or DEMO_CORPUS)

    @staticmethod
    def basic_tokenize(text: str) -> List[str]:
        return re.findall(r"[A-Za-z0-9']+|[.,!?;:\-]", text.lower())

    def _build_vocab(self, corpus: List[str]) -> None:
        for tok in self.SPECIAL_TOKENS:
            idx = len(self.token_to_id)
            self.token_to_id[tok] = idx
            self.id_to_token[idx] = tok

        for sentence in corpus:
            for word in self.basic_tokenize(sentence):
                if word not in self.token_to_id and len(self.token_to_id) < self.max_vocab_size:
                    idx = len(self.token_to_id)
                    self.token_to_id[word] = idx
                    self.id_to_token[idx] = word

    def extend_vocab(self, text: str, max_vocab_cap: Optional[int] = None) -> None:
        """Optionally register unseen words from user text up to vocabulary capacity."""
        if not self.include_custom_words:
            return
        cap = min(self.max_vocab_size, max_vocab_cap) if max_vocab_cap is not None else self.max_vocab_size
        for word in self.basic_tokenize(text):
            if word not in self.token_to_id and len(self.token_to_id) < cap:
                idx = len(self.token_to_id)
                self.token_to_id[word] = idx
                self.id_to_token[idx] = word

    @property
    def pad_id(self) -> int:
        return self.token_to_id["<PAD>"]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def encode(
        self,
        text: str,
        max_seq_len: int = 32,
        pad_to_max: bool = False,
        max_vocab_cap: Optional[int] = None,
    ) -> Tuple[List[int], List[str], List[int]]:
        """Tokenize text into IDs, token strings, and attention mask (1=real, 0=pad)."""
        self.extend_vocab(text, max_vocab_cap=max_vocab_cap)
        raw_tokens = self.basic_tokenize(text)
        max_content = max(1, max_seq_len - 2)
        truncated_tokens = raw_tokens[:max_content]
        tokens = ["<CLS>"] + truncated_tokens + ["<SEP>"]

        unk_id = self.token_to_id["<UNK>"]
        cap = max_vocab_cap if max_vocab_cap is not None else self.max_vocab_size
        ids = []
        for tok in tokens:
            tid = self.token_to_id.get(tok, unk_id)
            ids.append(tid if tid < cap else unk_id)
        mask = [1] * len(ids)

        if pad_to_max and len(ids) < max_seq_len:
            pad_count = max_seq_len - len(ids)
            ids.extend([self.pad_id] * pad_count)
            tokens.extend(["<PAD>"] * pad_count)
            mask.extend([0] * pad_count)

        return ids, tokens, mask


class TokenEmbedding(nn.Module):
    """Maps discrete token IDs to dense vectors scaled by sqrt(d_model)."""

    def __init__(self, vocab_size: int, d_model: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Scale by sqrt(d_model) as in Vaswani et al. (2017) so embedding magnitude
        # balances sinusoidal positional encodings in [-1, 1].
        return self.embedding(token_ids) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding injected into token embeddings."""

    def __init__(self, d_model: int, max_seq_len: int = 512, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_seq_len, d_model)
        position = torch.arange(0, max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(position * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(position * div_term)

        # Register as non-trainable buffer of shape (1, max_seq_len, d_model)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        seq_len = x.size(1)
        pos_slice = self.pe[:, :seq_len, :]
        encoded = self.dropout(x + pos_slice)
        return encoded, pos_slice


class ScaledDotProductAttention(nn.Module):
    """Computes Attention(Q, K, V) = softmax((Q K^T) / sqrt(d_k)) V."""

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # q, k, v: (batch, heads, seq_len, d_k)
        d_k = q.size(-1)

        # Step 1: Similarity dot products (Q @ K^T)
        # Step 2: Scale by 1 / sqrt(d_k) to prevent large dot products pushing softmax into saturation
        raw_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)

        # Step 3: Mask out padding positions before softmax using large negative value
        if mask is not None:
            raw_scores = raw_scores.masked_fill(mask == 0, -1e9)

        # Step 4: Normalize across keys into a probability distribution summing to 1
        attention_weights = F.softmax(raw_scores, dim=-1)
        dropped_weights = self.dropout(attention_weights)

        # Step 5: Weighted sum of Value vectors
        context = torch.matmul(dropped_weights, v)
        return context, raw_scores, attention_weights


class MultiHeadAttention(nn.Module):
    """Multi-Head Self-Attention with explicit Q, K, V, and Output linear projections."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections for Query, Key, Value, and final output mixing
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.attention = ScaledDotProductAttention(dropout=dropout)

    def _split_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        # (batch, seq_len, d_model) -> (batch, num_heads, seq_len, d_k)
        batch_size, seq_len, _ = tensor.size()
        return tensor.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

    def _combine_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        # (batch, num_heads, seq_len, d_k) -> (batch, seq_len, d_model)
        batch_size, _, seq_len, _ = tensor.size()
        return tensor.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        q_proj = self.w_q(x)
        k_proj = self.w_k(x)
        v_proj = self.w_v(x)

        q_heads = self._split_heads(q_proj)
        k_heads = self._split_heads(k_proj)
        v_heads = self._split_heads(v_proj)

        # Expand mask from (batch, seq_len) -> (batch, 1, 1, seq_len) for broadcasting across heads & queries
        expanded_mask = None
        if mask is not None:
            expanded_mask = mask.unsqueeze(1).unsqueeze(2)

        context_heads, raw_scores, attn_weights = self.attention(
            q_heads, k_heads, v_heads, mask=expanded_mask
        )
        concat_context = self._combine_heads(context_heads)
        output = self.w_o(concat_context)

        traces = {
            "q": q_heads.detach(),
            "k": k_heads.detach(),
            "v": v_heads.detach(),
            "raw_scores": raw_scores.detach(),
            "attention_weights": attn_weights.detach(),
        }
        return output, traces


class PositionWiseFeedForward(nn.Module):
    """Two-layer MLP applied independently to each token position."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear_1 = nn.Linear(d_model, d_ff)
        self.linear_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        hidden = F.relu(self.linear_1(x))
        out = self.linear_2(self.dropout(hidden))
        return out, hidden.detach()


class TransformerEncoderBlock(nn.Module):
    """Single Transformer Encoder layer: MHA + Residual + LayerNorm -> FFN + Residual + LayerNorm."""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = PositionWiseFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        # Sub-layer 1: Multi-Head Self-Attention + Residual Connection + LayerNorm
        attn_out, attn_traces = self.mha(x, mask=mask)
        residual_1 = x + self.dropout(attn_out)
        normed_1 = self.norm1(residual_1)

        # Sub-layer 2: Feed-Forward Network + Residual Connection + LayerNorm
        ffn_out, ffn_hidden = self.ffn(normed_1)
        residual_2 = normed_1 + self.dropout(ffn_out)
        normed_2 = self.norm2(residual_2)

        layer_traces = {
            **attn_traces,
            "attn_out": attn_out.detach(),
            "residual_1": residual_1.detach(),
            "normed_1": normed_1.detach(),
            "ffn_hidden": ffn_hidden,
            "ffn_out": ffn_out.detach(),
            "output": normed_2.detach(),
        }
        return normed_2, layer_traces


@dataclass
class EducationalForwardResult:
    """Structured output from EducationalTransformer forward inspection."""

    tokens: List[str]
    token_ids: List[int]
    attention_mask: List[int]
    token_embeddings: np.ndarray  # (seq_len, d_model)
    positional_encodings: np.ndarray  # (seq_len, d_model)
    encoder_input: np.ndarray  # (seq_len, d_model)
    final_hidden_states: np.ndarray  # (seq_len, d_model)
    layer_traces: List[Dict[str, np.ndarray]]
    num_layers: int
    num_heads: int
    d_model: int
    d_k: int
    d_ff: int
    vocab_size: int


class EducationalTransformer(nn.Module):
    """Complete Educational Transformer Encoder assembled from scratch in PyTorch."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        num_heads: int = 4,
        d_ff: int = 64,
        num_layers: int = 2,
        max_seq_len: int = 32,
        dropout: float = 0.0,
        padding_idx: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_ff = d_ff
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len

        self.token_embedding = TokenEmbedding(vocab_size, d_model, padding_idx=padding_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len=max_seq_len, dropout=dropout)
        self.layers = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    @torch.inference_mode()
    def inspect_text(
        self,
        text: str,
        tokenizer: EducationalTokenizer,
        pad_to_max: bool = False,
    ) -> EducationalForwardResult:
        """Run deterministic forward pass on input text and capture all intermediate matrices."""
        self.eval()
        ids, tokens, mask = tokenizer.encode(
            text,
            max_seq_len=self.max_seq_len,
            pad_to_max=pad_to_max,
            max_vocab_cap=self.vocab_size,
        )
        token_tensor = torch.tensor([ids], dtype=torch.long)
        mask_tensor = torch.tensor([mask], dtype=torch.long)

        tok_emb = self.token_embedding(token_tensor)
        enc_in, pos_slice = self.positional_encoding(tok_emb)

        x = enc_in
        collected_traces: List[Dict[str, np.ndarray]] = []
        for layer in self.layers:
            x, traces = layer(x, mask=mask_tensor)
            np_traces = {k: v.squeeze(0).cpu().numpy() for k, v in traces.items()}
            collected_traces.append(np_traces)

        return EducationalForwardResult(
            tokens=tokens,
            token_ids=ids,
            attention_mask=mask,
            token_embeddings=tok_emb.squeeze(0).cpu().numpy(),
            positional_encodings=pos_slice.squeeze(0).cpu().numpy(),
            encoder_input=enc_in.squeeze(0).cpu().numpy(),
            final_hidden_states=x.squeeze(0).cpu().numpy(),
            layer_traces=collected_traces,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            d_model=self.d_model,
            d_k=self.d_k,
            d_ff=self.d_ff,
            vocab_size=self.vocab_size,
        )


COMPONENT_SPECS: List[Dict[str, str]] = [
    {
        "id": "token_embeddings",
        "title": "1. Token Embeddings",
        "purpose": "Convert discrete integer token IDs into continuous dense vectors representing semantic features.",
        "input": "Token IDs tensor of shape (batch_size, seq_len)",
        "output": "Dense embedding matrix of shape (batch_size, seq_len, d_model)",
        "math": r"E(x) = W_{\text{emb}}[x] \cdot \sqrt{d_{\text{model}}}",
        "example": "Token ID 14 ('attention') maps to a 32-dim vector scaled by sqrt(32) ≈ 5.66.",
        "why_required": "Neural networks cannot differentiate discrete IDs; embeddings place related tokens closer in vector space.",
        "if_removed": "The model cannot map words into continuous differentiable representations or learn token similarity.",
        "english_simple": "Token embeddings act like a learned lookup dictionary that turns every word or subword into a rich coordinate vector in semantic space.",
        "tanglish_simple": "Token ID oru வெறும் number dhaan (e.g., 14). Adha neural network purinjika, oru vector-aa (numbers list-aa) mathanum. Adhu dhaan Token Embedding — ore maari meaning ulla words pakkathula irukkum.",
    },
    {
        "id": "positional_encoding",
        "title": "2. Positional Encoding",
        "purpose": "Inject token order and relative distance information into embeddings because self-attention has no recurrence.",
        "input": "Token embeddings of shape (batch_size, seq_len, d_model)",
        "output": "Order-aware tensor X + PE of shape (batch_size, seq_len, d_model)",
        "math": r"PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)",
        "example": "'Dog bites man' and 'Man bites dog' share identical token embeddings, so PE distinguishes position 0 from position 2.",
        "why_required": "Pure self-attention is permutation-equivariant and treats sequences as unordered sets without PE.",
        "if_removed": "The model becomes a bag-of-words network and loses sensitivity to grammar and word order.",
        "english_simple": "Since Transformers read all tokens simultaneously instead of left-to-right, positional encoding stamps a unique wave signature onto each slot so the model knows which token came first.",
        "tanglish_simple": "RNN maari Transformer one-by-one word padikkaadhu, ellaam ore nerathula paakkum. So 'Dog bites man' vs 'Man bites dog' difference theriya, ovvoru position-kkum sine/cosine wave add pannuvom. Idhu dhaan Positional Encoding.",
    },
    {
        "id": "qkv_projections",
        "title": "3. Query (Q), Key (K), and Value (V)",
        "purpose": "Project each token vector into three specialized roles: what it seeks (Q), what it advertises (K), and what content it passes forward (V).",
        "input": "Hidden states X of shape (batch_size, seq_len, d_model)",
        "output": "Q, K, V tensors split into heads: (batch_size, num_heads, seq_len, d_k)",
        "math": r"Q = XW_Q, \quad K = XW_K, \quad V = XW_V",
        "example": "A pronoun token 'it' uses Q to search for a noun, while 'transformer' exposes a noun-like K and rich semantic V.",
        "why_required": "Using separate projections allows asymmetric relationships (token A attending to B need not equal B attending to A).",
        "if_removed": "Direct dot products X·X^T force symmetric similarity and collapse search criteria with stored information.",
        "english_simple": "Think of a library search: Query is your search question, Key is each book's index label, and Value is the actual chapter content you retrieve once a label matches.",
        "tanglish_simple": "YouTube search maari yosinga: neenga type panra search text 'Query (Q)', video title/tags 'Key (K)', match aana apram paakkura video content 'Value (V)'. Moonu separate weight matrix use panni Q, K, V create pannuvom.",
    },
    {
        "id": "scaled_dot_product_attention",
        "title": "4. Scaled Dot-Product Attention",
        "purpose": "Compute dynamic contextual weights between all token pairs and aggregate Value vectors accordingly.",
        "input": "Q, K, V of shape (batch_size, num_heads, seq_len, d_k) and optional padding mask",
        "output": "Contextualized vectors (..., seq_len, d_k) and attention weights (..., seq_len, seq_len)",
        "math": r"\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V",
        "example": "When d_k=64, dividing dot products by sqrt(64)=8 keeps variance near 1 before softmax.",
        "why_required": "Enables direct O(1)-path interaction between distant tokens and avoids softmax gradient vanishing via 1/sqrt(d_k).",
        "if_removed": "Without scaling, large d_k produces extreme logits and near-zero gradients; without attention, tokens cannot contextualize.",
        "english_simple": "Every token compares its Query against every other token's Key, divides by sqrt(d_k) for numerical stability, turns scores into percentages via softmax, and blends Value vectors using those percentages.",
        "tanglish_simple": "Ovvoru token-um matha ellaa tokens kooda dot product pottu compatibility check pannum. Value perusa aagama irukka sqrt(d_k)-aala divide pannuvom. Softmax pottu percentage (sum=1) aakki, adha Value kooda multiply panni context edukkum.",
    },
    {
        "id": "multi_head_attention",
        "title": "5. Multi-Head Attention",
        "purpose": "Run multiple independent attention projections in parallel so different heads capture different linguistic patterns.",
        "input": "Hidden states X of shape (batch_size, seq_len, d_model)",
        "output": "Mixed contextual representation of shape (batch_size, seq_len, d_model)",
        "math": r"\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W_O, \quad \text{head}_i = \text{Attention}(XW_Q^i, XW_K^i, XW_V^i)",
        "example": "Head 1 may link verbs to subjects while Head 2 tracks adjacent punctuation or pronoun antecedents.",
        "why_required": "A single softmax distribution averages competing signals and struggles to attend to multiple relationships at once.",
        "if_removed": "The model collapses to a single attention pattern per layer, reducing syntactic and semantic expressiveness.",
        "english_simple": "Instead of one person reading a paragraph for everything, Multi-Head Attention assigns multiple specialists in parallel — one tracks grammar, another tracks pronouns, another tracks topic — and merges their notes.",
        "tanglish_simple": "Ore head mattum irundhaa, oru time-la ore relationship dhaan paakka mudiyum. Multi-Head na multiple experts ore nerathula work panra maari: Head 1 grammar paakkum, Head 2 pronoun reference paakkum, ellathayum kadaisila merge pannuvom.",
    },
    {
        "id": "feed_forward_network",
        "title": "6. Position-Wise Feed-Forward Network (FFN)",
        "purpose": "Apply non-linear feature transformation independently to each token representation after attention mixing.",
        "input": "Normalized hidden states of shape (batch_size, seq_len, d_model)",
        "output": "Transformed hidden states of shape (batch_size, seq_len, d_model)",
        "math": r"\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2",
        "example": "Expands each token vector from d_model=32 to d_ff=64 (or 4*d_model), applies ReLU/GELU, and projects back to 32.",
        "why_required": "Attention is purely a weighted linear combination of Value vectors; FFN supplies non-linearity and per-token capacity.",
        "if_removed": "Stacking attention layers without non-linear FFN reduces capacity to mostly linear token re-weightings.",
        "english_simple": "After attention gathers context from neighbors, the FFN gives each token a private thinking step to refine and transform its features non-linearly.",
        "tanglish_simple": "Attention ellaa words-kitta irundhum information collect pannum. Adhukku apram FFN ovvoru word-kum separate-aa oru non-linear neural network (expand -> ReLU -> compress) apply panni deeper meaning extract pannum.",
    },
    {
        "id": "residual_connections",
        "title": "7. Residual Connections (Skip Connections)",
        "purpose": "Add the sub-layer input directly to its output so gradients and original features flow unimpeded across deep stacks.",
        "input": "Sub-layer input x and sub-layer output Sublayer(x)",
        "output": "x + Sublayer(x) of shape (batch_size, seq_len, d_model)",
        "math": r"y = x + \text{Dropout}(\text{Sublayer}(x))",
        "example": "If an attention sub-layer initially outputs noisy updates, x + update preserves token identity.",
        "why_required": "Prevents vanishing gradients and feature degradation as Transformers scale to 6, 12, or 96 layers.",
        "if_removed": "Deep Transformer stacks fail to optimize cleanly and lose lower-level token identity.",
        "english_simple": "Residual connections act like an express highway bypassing each processing block, letting original information and training gradients travel straight through without fading.",
        "tanglish_simple": "Deep layers pogumbodhu gradient vanish aagalam, illa original word identity miss aagalam. Residual connection (x + output) oru bypass highway maari original signal-ai safe-aa forward kondu pogum.",
    },
    {
        "id": "layer_normalization",
        "title": "8. Layer Normalization",
        "purpose": "Normalize each token's feature vector across its d_model dimensions to have zero mean and unit variance.",
        "input": "Tensor of shape (batch_size, seq_len, d_model)",
        "output": "Stabilized tensor of shape (batch_size, seq_len, d_model) with learnable scale γ and shift β",
        "math": r"\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta",
        "example": "For a token vector of 32 numbers, mean and variance are computed across those 32 features independently of batch size.",
        "why_required": "Works consistently with variable sequence lengths and batch size 1 (unlike BatchNorm) and stabilizes training.",
        "if_removed": "Activation magnitudes drift or explode across layers, destabilizing attention logits and optimization.",
        "english_simple": "LayerNorm re-centers and re-scales every single token's numbers independently so values stay in a healthy numerical range regardless of how many sentences are in the batch.",
        "tanglish_simple": "BatchNorm batch-la irukkura matha sentences-ai depend pannum, aana NLP-la sentence length maarum. LayerNorm ovvoru token vector-kullaye mean=0, variance=1-nu scale pannum, so training stable-aa irukkum.",
    },
    {
        "id": "encoder_block",
        "title": "9. Complete Transformer Encoder Block",
        "purpose": "Combine Multi-Head Self-Attention and FFN with residual connections and LayerNorm into one repeatable layer.",
        "input": "Tensor of shape (batch_size, seq_len, d_model) + padding mask",
        "output": "Contextualized hidden states of shape (batch_size, seq_len, d_model)",
        "math": r"H = \text{LN}(X + \text{MHA}(X)), \quad Z = \text{LN}(H + \text{FFN}(H))",
        "example": "BERT-base stacks 12 Encoder blocks; MiniLM-L6 stacks 6 Encoder blocks.",
        "why_required": "Stacking blocks iteratively refines representations from lexical features in early layers to semantic abstractions in deeper layers.",
        "if_removed": "Without repeating encoder blocks, the model has only single-hop attention interaction.",
        "english_simple": "One Encoder Block is one full round of communication (attention) followed by reflection (FFN), wrapped with safety rails (residuals + LayerNorm). Stacking blocks deepens understanding.",
        "tanglish_simple": "Oru Encoder Block na: Multi-Head Attention + Add & Norm + Feed Forward + Add & Norm. Idhe block-ai 6 or 12 thadava stack pannaa dhaan BERT maari powerful Transformer uruvaagum.",
    },
]
