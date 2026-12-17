"""Transformer Architecture (Mode A From Scratch) & Interview Learning Mode UI."""

from __future__ import annotations

from textwrap import dedent

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.educational_transformer import (
    COMPONENT_SPECS,
    DEMO_CORPUS,
    EducationalTokenizer,
    EducationalTransformer,
)
from components.dashboard import render_hero
from config import CONFIG


INTERVIEW_QA: list[dict[str, str]] = [
    {
        "topic": "What is a Transformer?",
        "q": "1. What is a Transformer and why did it replace RNNs/LSTMs?",
        "a": "Introduced in 'Attention Is All You Need' (Vaswani et al., 2017), a Transformer is a sequence modeling architecture that relies purely on Self-Attention and Feed-Forward Networks rather than recurrence. Unlike RNNs that process tokens sequentially (O(n) sequential steps), Transformers process all tokens in parallel, enabling massive GPU/CPU vectorization and O(1) path length between distant tokens.",
    },
    {
        "topic": "What is Self-Attention?",
        "q": "2. What is Self-Attention?",
        "a": "Self-Attention computes contextual representations by allowing every token in a sequence to attend to every other token in the same sequence. Each token generates a Query, Key, and Value vector, computes compatibility scores between its Query and all Keys, normalizes them with softmax, and sums the Value vectors using those weights.",
    },
    {
        "topic": "Why Query, Key and Value?",
        "q": "3. Why do we project inputs into separate Query (Q), Key (K), and Value (V) matrices?",
        "a": "Separate learned projections (W_Q, W_K, W_V) allow asymmetric relationships. If we computed X·X^T directly, similarity would be strictly symmetric (token A's weight on B would mirror B on A). Separating Q (what I seek), K (what I advertise), and V (what information I supply) lets the model decouple matching logic from stored content.",
    },
    {
        "topic": "Why divide by square root of d_k?",
        "q": "4. Why do we divide QK^T by sqrt(d_k) in Scaled Dot-Product Attention?",
        "a": "If components of Q and K have mean 0 and variance 1, their dot product has mean 0 and variance d_k. For large d_k (e.g. 64 or 128), dot products grow large in magnitude, pushing softmax into extreme saturation regions where gradients become near zero. Dividing by sqrt(d_k) restores unit variance (variance = 1) and keeps gradients healthy.",
    },
    {
        "topic": "What is Multi-Head Attention?",
        "q": "5. What is Multi-Head Attention and why is it better than single-head attention?",
        "a": "Multi-Head Attention splits d_model into h parallel subspaces of dimension d_k = d_model / h, computing independent attention weights per head before concatenating and projecting via W_O. A single softmax distribution tends to average conflicting signals, whereas multiple heads can simultaneously track syntax, coreference, punctuation, and long-range semantics.",
    },
    {
        "topic": "What is Positional Encoding?",
        "q": "6. Why is Positional Encoding required in Transformers?",
        "a": "Self-Attention is permutation-equivariant: permuting input tokens permutes output tokens identically without changing pairwise scores. Positional Encoding adds a position-dependent vector (sinusoidal waves or learned embeddings) to token embeddings so the model distinguishes word order and relative distances.",
    },
    {
        "topic": "What is Positional Encoding?",
        "q": "7. Why do sinusoidal positional encodings use sine and cosine at geometric frequencies?",
        "a": "Sinusoidal encodings allow any relative offset k to be represented as a linear rotation matrix transforming PE(pos) into PE(pos+k), making relative distance easy for linear Q/K projections to learn. They also require zero extra parameters and can extrapolate smoothly to unseen lengths.",
    },
    {
        "topic": "What is an Encoder?",
        "q": "8. What is the Transformer Encoder and how does it work?",
        "a": "The Encoder maps an input sequence into rich bidirectional contextual embeddings. Each Encoder block contains Multi-Head Self-Attention (with no causal masking, so every token sees both left and right context) followed by a position-wise Feed-Forward Network, with Residual connections and Layer Normalization around each sub-layer.",
    },
    {
        "topic": "What is a Decoder?",
        "q": "9. What is the Transformer Decoder and how does it differ from the Encoder?",
        "a": "A Transformer Decoder generates output tokens autoregressively. In an Encoder-Decoder model (like T5), each Decoder block has (1) Masked/Causal Self-Attention (preventing tokens from seeing future positions), (2) Cross-Attention (Decoder Queries attending to Encoder Keys/Values), and (3) a Feed-Forward Network.",
    },
    {
        "topic": "What is Layer Normalization?",
        "q": "10. Why do Transformers use Layer Normalization instead of Batch Normalization?",
        "a": "NLP sequences have variable lengths and small inference batch sizes (even batch size 1). BatchNorm normalizes across the batch dimension and fails when batch statistics vary wildly across sequence lengths. LayerNorm normalizes across the d_model features of each individual token independently, making training and inference consistent.",
    },
    {
        "topic": "What is Layer Normalization?",
        "q": "11. What is the difference between Post-LN and Pre-LN Transformers?",
        "a": "Post-LN (original 2017 paper) applies LayerNorm after the residual addition: LN(x + Sublayer(x)). Pre-LN normalizes before the sub-layer: x + Sublayer(LN(x)). Pre-LN keeps an uninterrupted identity path for gradients and is much easier to train in deep LLMs without fragile learning-rate warmup.",
    },
    {
        "topic": "What is Feed Forward Network?",
        "q": "12. What role does the Position-Wise Feed-Forward Network (FFN) play?",
        "a": "Self-Attention only computes linear weighted averages of Value vectors. The FFN applies two linear layers with a non-linearity (ReLU, GELU, or SwiGLU) independently at each token position, typically expanding d_model to 4*d_model and projecting back. It provides non-linear capacity and acts as factual/pattern memory.",
    },
    {
        "topic": "What are Attention Masks?",
        "q": "13. What are Padding Masks vs Causal (Look-Ahead) Masks?",
        "a": "Padding masks hide <PAD> tokens in batched inputs by adding -infinity (or -1e9) to their attention logits before softmax so padding receives 0 probability weight. Causal masks are upper-triangular matrices used in Decoders/GPT to prevent position i from attending to future positions j > i during autoregressive training.",
    },
    {
        "topic": "What is Tokenization?",
        "q": "14. Why do modern Transformers use Subword Tokenization (BPE, WordPiece, SentencePiece) instead of word-level tokenization?",
        "a": "Word-level vocabularies explode in size and suffer from out-of-vocabulary (<UNK>) failures on rare words, typos, or morphology. Character-level sequences become too long for O(n^2) attention. Subword algorithms (WordPiece in BERT, SentencePiece in T5, BPE in GPT) keep common words intact while splitting rare words into meaningful pieces.",
    },
    {
        "topic": "What is Context Length?",
        "q": "15. What is Context Length (Context Window) and why is Self-Attention O(n^2)?",
        "a": "Context length is the maximum number of tokens a model can process in one forward pass (e.g., 512 for BERT/T5-small). Because Self-Attention computes an n×n pairwise matrix QK^T across all n tokens, both compute and memory grow quadratically O(n^2) with sequence length n.",
    },
    {
        "topic": "What are Attention Heads?",
        "q": "16. Are all Attention Heads equally important, and what do heads specialize in?",
        "a": "No. Research shows early heads often track local positional offsets and syntax (determiners, verb-object pairs), middle heads capture semantic coreference, and some heads act as redundant 'no-op' heads attending heavily to [CLS] or [SEP] tokens.",
    },
    {
        "topic": "Difference between BERT and GPT",
        "q": "17. What are the architectural and training differences between BERT, GPT, and T5?",
        "a": "BERT is Encoder-only with bidirectional attention trained on Masked Language Modeling (MLM) — ideal for embeddings, classification, and understanding. GPT is Decoder-only with causal masking trained on Next-Token Prediction — ideal for generation. T5 is Encoder-Decoder trained on span corruption — ideal for Seq2Seq tasks like summarization.",
    },
    {
        "topic": "What is Self-Attention?",
        "q": "18. Why is Residual Connection (x + Sublayer(x)) critical in Transformers?",
        "a": "Residual connections provide direct gradient highways during backpropagation, preventing vanishing gradients across deep stacks of layers, while preserving lower-level token identity when an attention head updates only subtly.",
    },
    {
        "topic": "What is Self-Attention?",
        "q": "19. Are Transformer attention weights a complete explanation of model predictions?",
        "a": "No. Attention weights only show how Value vectors are linearly weighted in a specific head/layer. The final output also depends on Value magnitudes, W_O mixing, residual bypass streams, non-linear FFN transformations, and interactions across all layers.",
    },
    {
        "topic": "What is Context Length?",
        "q": "20. How do you handle documents longer than a Transformer's 512-token context limit?",
        "a": "Never silently truncate! Use token-aware chunking with configurable overlap so boundary context isn't severed, run per-chunk encoder/summarizer inference, and aggregate outputs via pooling (for embeddings/ranking) or hierarchical map-reduce consolidation (for summarization).",
    },
    {
        "topic": "What is Tokenization?",
        "q": "21. What are [CLS], [SEP], and [PAD] tokens in BERT-family encoders?",
        "a": "[CLS] is placed at position 0 as an aggregate sequence representation slot; [SEP] marks sentence or chunk boundaries; [PAD] pads shorter sequences in a batch to equal length and is masked out via attention_mask=0.",
    },
    {
        "topic": "What is a Transformer?",
        "q": "22. What is the difference between Cross-Attention and Self-Attention?",
        "a": "In Self-Attention, Q, K, and V all come from the same sequence. In Cross-Attention (used in Encoder-Decoder models like T5), Queries come from the Decoder's hidden states while Keys and Values come from the Encoder's output representations.",
    },
    {
        "topic": "What is a Transformer?",
        "q": "23. Why do Token Embeddings get multiplied by sqrt(d_model) in the original Transformer?",
        "a": "Because embedding weights are often initialized with variance 1/d_model (small values), multiplying by sqrt(d_model) raises embedding magnitudes so they aren't drowned out when added to sinusoidal Positional Encodings whose values lie in [-1, 1].",
    },
    {
        "topic": "What is Context Length?",
        "q": "24. How do modern long-context Transformers reduce O(n^2) memory bottlenecks?",
        "a": "Techniques include FlashAttention (IO-aware exact tiling reducing HBM memory from O(n^2) to O(n)), Grouped-Query Attention (GQA) for smaller KV caches, RoPE (Rotary Position Embeddings) with context scaling, and sliding-window or sparse attention.",
    },
    {
        "topic": "Difference between BERT and GPT",
        "q": "25. Why is Mean Pooling of last_hidden_state often preferred over raw [CLS] for semantic similarity?",
        "a": "Unless a BERT model is explicitly fine-tuned on sentence-pair classification (like NLI), the raw [CLS] vector isn't directly optimized as a cosine-similarity embedding. Mean pooling across all non-padding token embeddings (weighted by attention_mask) produces stronger semantic sentence representations.",
    },
    {
        "topic": "What is a Transformer?",
        "q": "26. What happens during autoregressive decoding in Seq2Seq summarization models like FLAN-T5?",
        "a": "The Encoder processes the source chunk once in parallel. Then the Decoder generates summary tokens one by one, feeding each previously generated token back in while attending to Encoder Keys/Values via Cross-Attention, using beam search and n-gram repetition penalties to produce fluent abstractive text.",
    },
]


def render_transformer_architecture() -> None:
    """PAGE 4: Mode A From-Scratch PyTorch Transformer Lab + Full Architecture Walkthrough."""
    render_hero(
        "Transformer Architecture — Mode A (From Scratch in PyTorch)",
        "Explore every mathematical building block and run a live PyTorch Encoder built from scratch with inspectable intermediate tensors.",
    )

    st.warning(
        "Educational Scope Notice: Mode A initializes a compact PyTorch Transformer from scratch "
        "to demonstrate matrix shapes, embeddings, positional waves, Q/K/V math, and attention weights. "
        "Because its weights are randomly initialized (untrained), it does NOT generate meaningful summaries."
    )

    st.subheader("Interactive From-Scratch PyTorch Laboratory")
    cfg_col1, cfg_col2, cfg_col3, cfg_col4, cfg_col5 = st.columns(5)
    with cfg_col1:
        d_model = st.selectbox("d_model", [16, 32, 64], index=1)
    with cfg_col2:
        valid_heads = [h for h in [1, 2, 4, 8] if d_model % h == 0]
        num_heads = st.selectbox("num_heads", valid_heads, index=min(2, len(valid_heads) - 1))
    with cfg_col3:
        d_ff = st.selectbox("d_ff (FFN)", [32, 64, 128], index=1)
    with cfg_col4:
        num_layers = st.selectbox("num_layers", [1, 2, 3, 4], index=1)
    with cfg_col5:
        max_seq_len = st.selectbox("max_seq_len", [16, 24, 32, 48], index=2)

    sample_choice = st.selectbox(
        "Demonstration Dataset Sentence (or customize below)",
        options=DEMO_CORPUS,
    )
    input_sentence = st.text_input(
        "Input Text for Mode A Forward Pass",
        value=sample_choice,
    )

    if st.button("Run Educational Forward Pass (PyTorch)", type="primary"):
        if not input_sentence.strip():
            st.error("Please enter a non-empty sentence for Mode A.")
        else:
            tokenizer = EducationalTokenizer(corpus=DEMO_CORPUS, max_vocab_size=512)
            model = EducationalTransformer(
                vocab_size=tokenizer.max_vocab_size,
                d_model=d_model,
                num_heads=num_heads,
                d_ff=d_ff,
                num_layers=num_layers,
                max_seq_len=max_seq_len,
                dropout=CONFIG.edu_dropout,
                padding_idx=tokenizer.pad_id,
            )
            result = model.inspect_text(input_sentence, tokenizer=tokenizer, pad_to_max=False)
            st.session_state["edu_forward_result"] = result
            st.success(
                f"Forward pass complete! Tokens: {len(result.tokens)} | d_k per head: {result.d_k} | "
                "You can also inspect these weights in the Self-Attention Explorer (Mode A)."
            )

    edu_res = st.session_state.get("edu_forward_result")
    if edu_res is not None:
        st.markdown("### Live Intermediate Tensor Inspection")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sequence Length", len(edu_res.tokens))
        m2.metric("Embedding Shape", f"({len(edu_res.tokens)}, {edu_res.d_model})")
        m3.metric("Head Dim (d_k)", f"{edu_res.d_k}")
        m4.metric("Vocab Capacity", f"{edu_res.vocab_size}")

        t1, t2, t3, t4 = st.tabs(
            [
                "1. Embeddings & Positional Encoding",
                "2. Q, K, V & Scaled Scores",
                "3. Softmax Attention Weights",
                "4. FFN, Residual & LayerNorm",
            ]
        )

        with t1:
            fig_pe = go.Figure(
                data=go.Heatmap(
                    z=edu_res.positional_encodings,
                    x=[f"dim {i}" for i in range(edu_res.d_model)],
                    y=[f"{i}:{t}" for i, t in enumerate(edu_res.tokens)],
                    colorscale="RdBu",
                    zmid=0.0,
                )
            )
            fig_pe.update_layout(
                title="Sinusoidal Positional Encoding Matrix (seq_len × d_model)",
                height=340,
                margin=dict(l=20, r=20, t=45, b=30),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_pe, use_container_width=True)
            st.caption("Notice alternating sine/cosine waves across dimensions and unique signatures per token position.")

        with t2:
            sel_l = st.selectbox(
                "Inspect Layer",
                range(edu_res.num_layers),
                format_func=lambda i: f"Encoder Block {i + 1}",
                key="edu_qkv_layer",
            )
            sel_h = st.selectbox(
                "Inspect Head",
                range(edu_res.num_heads),
                format_func=lambda i: f"Head {i}",
                key="edu_qkv_head",
            )
            tr = edu_res.layer_traces[sel_l]
            c_q, c_k, c_v = st.columns(3)
            c_q.write(f"**Q Head {sel_h}** `{tr['q'][sel_h].shape}`")
            c_q.dataframe(pd.DataFrame(np.round(tr["q"][sel_h], 3)), height=180)
            c_k.write(f"**K Head {sel_h}** `{tr['k'][sel_h].shape}`")
            c_k.dataframe(pd.DataFrame(np.round(tr["k"][sel_h], 3)), height=180)
            c_v.write(f"**V Head {sel_h}** `{tr['v'][sel_h].shape}`")
            c_v.dataframe(pd.DataFrame(np.round(tr["v"][sel_h], 3)), height=180)

            st.write(f"**Raw Scaled Dot-Product Logits $QK^T / \\sqrt{{d_k}}$** (before Softmax):")
            raw_df = pd.DataFrame(
                np.round(tr["raw_scores"][sel_h], 3),
                index=[f"{i}:{t}" for i, t in enumerate(edu_res.tokens)],
                columns=[f"{i}:{t}" for i, t in enumerate(edu_res.tokens)],
            )
            st.dataframe(raw_df, use_container_width=True)

        with t3:
            tr = edu_res.layer_traces[sel_l]
            attn_mat = tr["attention_weights"][sel_h]
            fig_a = go.Figure(
                data=go.Heatmap(
                    z=attn_mat,
                    x=[f"{i}:{t}" for i, t in enumerate(edu_res.tokens)],
                    y=[f"{i}:{t}" for i, t in enumerate(edu_res.tokens)],
                    colorscale=[[0.0, "#FFFFFF"], [0.5, "#60A5FA"], [1.0, "#0B132B"]],
                    zmin=0.0,
                )
            )
            fig_a.update_layout(
                title=f"Mode A Normalized Attention Weights — Layer {sel_l + 1}, Head {sel_h}",
                height=400,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig_a, use_container_width=True)

        with t4:
            tr = edu_res.layer_traces[sel_l]
            stats_df = pd.DataFrame(
                {
                    "Stage": [
                        "MHA Output",
                        "Residual 1 (X + MHA)",
                        "LayerNorm 1",
                        "FFN Hidden (ReLU)",
                        "FFN Output",
                        "LayerNorm 2 (Block Output)",
                    ],
                    "Shape": [
                        str(tr["attn_out"].shape),
                        str(tr["residual_1"].shape),
                        str(tr["normed_1"].shape),
                        str(tr["ffn_hidden"].shape),
                        str(tr["ffn_out"].shape),
                        str(tr["output"].shape),
                    ],
                    "Mean": [
                        round(float(tr["attn_out"].mean()), 4),
                        round(float(tr["residual_1"].mean()), 4),
                        round(float(tr["normed_1"].mean()), 4),
                        round(float(tr["ffn_hidden"].mean()), 4),
                        round(float(tr["ffn_out"].mean()), 4),
                        round(float(tr["output"].mean()), 4),
                    ],
                    "Std Dev": [
                        round(float(tr["attn_out"].std()), 4),
                        round(float(tr["residual_1"].std()), 4),
                        round(float(tr["normed_1"].std()), 4),
                        round(float(tr["ffn_hidden"].std()), 4),
                        round(float(tr["ffn_out"].std()), 4),
                        round(float(tr["output"].std()), 4),
                    ],
                }
            )
            st.dataframe(stats_df, use_container_width=True)
            st.caption("Notice how LayerNorm 1 and LayerNorm 2 keep mean near 0 and std dev stabilized near 1.")

    st.divider()
    st.subheader("Component-by-Component Architecture Reference")
    for spec in COMPONENT_SPECS:
        with st.expander(spec["title"], expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"**Purpose:** {spec['purpose']}")
                st.markdown(f"**Input:** `{spec['input']}`")
                st.markdown(f"**Output:** `{spec['output']}`")
            with c2:
                st.markdown("**Mathematical Operation:**")
                st.latex(spec["math"])
                st.markdown(f"**Practical Example:** {spec['example']}")


def render_interview_learning_mode() -> None:
    """Dedicated Interview Learning Mode: English + Tamil-English explanations + 26 Q&As."""
    render_hero(
        "Interview Learning Mode",
        "Master Transformer internals with plain English + Tamil-English (Tanglish) intuition, formulas, failure modes, and 26 interview Q&As.",
    )

    tab_comp, tab_qa = st.tabs(
        ["Component Deep Dive (English + Tamil-English)", f"Interview Q&A Bank ({len(INTERVIEW_QA)} Questions)"]
    )

    with tab_comp:
        for spec in COMPONENT_SPECS:
            with st.expander(spec["title"], expanded=(spec["id"] == "scaled_dot_product_attention")):
                st.markdown(f"**Simple English Explanation:** {spec['english_simple']}")
                st.markdown(
                    dedent(
                        f"""
                        <div class="tail-card-accent">
                            <strong>Tamil + English (Tanglish) Intuition:</strong><br/>
                            {spec['tanglish_simple']}
                        </div>
                        """
                    ).strip(),
                    unsafe_allow_html=True,
                )
                st.latex(spec["math"])
                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(f"**Practical Example:**\n\n{spec['example']}")
                with c2:
                    st.markdown(f"**Why Required:**\n\n{spec['why_required']}")
                with c3:
                    st.markdown(f"**What Happens If Removed:**\n\n{spec['if_removed']}")

    with tab_qa:
        topics = ["All Topics"] + sorted({item["topic"] for item in INTERVIEW_QA})
        col_filter, col_search = st.columns([1, 1.5])
        with col_filter:
            selected_topic = st.selectbox("Filter by Topic", topics)
        with col_search:
            query = st.text_input("Search questions/answers", placeholder="e.g., sqrt, BERT, residual, mask")

        filtered = [
            item
            for item in INTERVIEW_QA
            if (selected_topic == "All Topics" or item["topic"] == selected_topic)
            and (
                not query.strip()
                or query.lower() in item["q"].lower()
                or query.lower() in item["a"].lower()
                or query.lower() in item["topic"].lower()
            )
        ]

        st.caption(f"Showing {len(filtered)} of {len(INTERVIEW_QA)} interview questions.")
        for item in filtered:
            with st.expander(f"[{item['topic']}] {item['q']}", expanded=False):
                st.write(item["a"])
