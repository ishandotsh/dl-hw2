#!/usr/bin/env python3
"""
Streamlit UI for clustering/deduplication-style category prediction on the
News Category dataset using sentence embeddings.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sentence_transformers import SentenceTransformer, util

MODEL_CHOICES = [
    "BASE Qwen/Qwen3-Embedding-0.6B",
    "FINETUNED Qwen--Qwen3-Embedding-0.6B",
    "BASE HIT-TMG/KaLM-embedding-multilingual-mini-v1",
    "FINETUNED HIT-TMG--KaLM-embedding-multilingual-mini-v1"
]

FALLBACK_DATA = [
    {
        "short_description": "The Senate passed a bill to improve infrastructure funding across several states.",
        "category": "POLITICS",
    },
    {
        "short_description": "A new study shows the health benefits of a Mediterranean-style diet.",
        "category": "HEALTHY LIVING",
    },
    {
        "short_description": "Tech giants announce a partnership to develop open-source AI safety tools.",
        "category": "TECH",
    },
    {
        "short_description": "The local team clinched the championship title in a stunning overtime victory.",
        "category": "SPORTS",
    },
    {
        "short_description": "Scientists captured the first image of a distant exoplanet's atmosphere.",
        "category": "SCIENCE",
    },
    {
        "short_description": "Celebrity couple reveals a new charitable foundation focused on education.",
        "category": "ENTERTAINMENT",
    },
    {
        "short_description": "Stock markets rallied after stronger-than-expected jobs data.",
        "category": "BUSINESS",
    },
    {
        "short_description": "The city unveiled new bike lanes aimed at reducing traffic congestion.",
        "category": "WORLD NEWS",
    },
    {
        "short_description": "A rescue dog finds a new home after months in the shelter.",
        "category": "GOOD NEWS",
    },
    {
        "short_description": "Gourmet chefs are reimagining comfort food with locally sourced ingredients.",
        "category": "TASTE",
    },
]


@st.cache_resource(show_spinner=False)
def load_model(model_name: str) -> SentenceTransformer:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if "BASE" in model_name:
        model_str = model_name.split(" ")[1]
        return SentenceTransformer(model_str, device=device)
    else:
        model_path = "models/" + model_name.split(" ")[1]
        return SentenceTransformer(model_path, device=device)

@st.cache_data(show_spinner=False)
def load_dataset(
    path_str: str | None, uploaded: bytes | None, sample_cap: int, seed: int
) -> pd.DataFrame:
    if uploaded:
        df = pd.read_json(io.BytesIO(uploaded), lines=True)
    elif path_str:
        path = Path(path_str)
        if path.exists():
            df = pd.read_json(path, lines=True)
        else:
            df = pd.DataFrame(FALLBACK_DATA)
    else:
        df = pd.DataFrame(FALLBACK_DATA)

    df = df[["short_description", "category"]].dropna()
    df["short_description"] = (
        df["short_description"].fillna("").astype(str).str.strip()
    )
    df = df[df["short_description"] != ""]

    if sample_cap and len(df) > sample_cap:
        df = df.sample(n=sample_cap, random_state=seed)

    return df.reset_index(drop=True)


def build_category_prototypes(
    model: SentenceTransformer,
    texts: Iterable[str],
    labels: Iterable[str],
    batch_size: int = 64,
) -> Tuple[List[str], torch.Tensor]:
    texts = list(texts)
    labels = list(labels)
    unique_labels = sorted(set(labels))
    label_to_indices: Dict[str, List[int]] = {lab: [] for lab in unique_labels}
    for idx, lab in enumerate(labels):
        label_to_indices[lab].append(idx)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    prototypes: List[torch.Tensor] = []
    for lab in unique_labels:
        idxs = label_to_indices[lab]
        proto = embeddings[idxs].mean(dim=0)
        prototypes.append(proto)

    proto_tensor = torch.stack(prototypes)
    return unique_labels, proto_tensor


def predict_categories(
    model: SentenceTransformer,
    texts: List[str],
    proto_labels: List[str],
    proto_matrix: torch.Tensor,
    batch_size: int = 64,
) -> Tuple[List[str], np.ndarray]:
    embeds = model.encode(
        texts,
        batch_size=batch_size,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sims = util.cos_sim(embeds, proto_matrix)  # [N, C]
    best_scores, best_idx = sims.max(dim=1)
    preds = [proto_labels[i] for i in best_idx.tolist()]
    return preds, best_scores.cpu().numpy()


def render_app() -> None:
    st.set_page_config(
        page_title="News Category Semantic Clustering",
        page_icon="🧭",
        layout="wide",
    )
    st.title("News Category Semantic Clustering / Deduplication")

    default_path = "data/News_Category_Dataset_v3.json"
    dataset_path = default_path
    uploaded_file = None
    sample_cap = 12000
    train_size = 1200
    eval_size = 200
    seed = 1337

    left, right = st.columns([2, 3], gap="medium")

    with left:
        model_name = st.selectbox("Embedding model", MODEL_CHOICES, index=0)
        run_btn = st.button("Run embedding classification", type="primary")

    with right:
        st.markdown(
            "**How it works**: sample rows -> build per-category prototype embeddings "
            "(mean vector) -> assign each eval row to the nearest prototype by cosine "
            "similarity. This mimics clustering/dedup by semantic proximity."
        )
        

    if not run_btn:
        st.info("Click **Run embedding classification** to run.")
        return

    with st.spinner("Loading data…"):
        df = load_dataset(
            dataset_path.strip() or None,
            uploaded_file.read() if uploaded_file else None,
            sample_cap=sample_cap,
            seed=seed,
        )

    if df.empty:
        st.error("No rows found. Provide a valid dataset path or upload a JSONL file.")
        return

    train_n = min(train_size, len(df))
    train_df = df.sample(n=train_n, random_state=seed)
    remaining = df.drop(train_df.index)
    eval_n = min(eval_size, len(remaining)) if len(remaining) > 0 else 0
    if eval_n == 0:
        st.error("Not enough rows to sample evaluation set. Increase the dataset cap.")
        return
    eval_df = remaining.sample(n=eval_n, random_state=seed + 1)

    with st.spinner("Loading model and building prototypes…"):
        model = load_model(model_name)
        proto_labels, proto_matrix = build_category_prototypes(
            model, train_df["short_description"], train_df["category"]
        )

    with st.spinner("Embedding evaluation rows and predicting…"):
        preds, scores = predict_categories(
            model,
            eval_df["short_description"].tolist(),
            proto_labels,
            proto_matrix,
        )


    eval_df = eval_df.copy()
    eval_df["predicted_category"] = preds
    eval_df["score"] = scores
    eval_df["correct"] = eval_df["predicted_category"] == eval_df["category"]

    accuracy = float(eval_df["correct"].mean())
    st.subheader("Metrics")
    m1, m2 = st.columns(2)
    m1.metric("Accuracy", f"{accuracy*100:.1f}%")
    m2.metric("Unique categories (prototypes)", str(len(proto_labels)))

    st.subheader("Sample predictions")
    display_df = eval_df[["short_description", "predicted_category", "category", "score", "correct"]].rename(
        columns={
            "short_description": "Article Description",
            "predicted_category": "Predicted Category",
            "category": "Actual Category",
            "score": "Similarity",
            "correct": "Correct?",
        }
    )
    st.dataframe(display_df, width='stretch', hide_index=True)

    st.subheader("Near-duplicates in the sample (by cosine similarity)")
    dup_pairs, max_sim = find_near_duplicates(
        eval_df["short_description"].tolist(),
        scores=None,
        threshold=0.50,
        _model=model,
    )
    if dup_pairs:
        dup_df = pd.DataFrame(dup_pairs)
        st.dataframe(dup_df, width='stretch', hide_index=True)
    else:
        st.write(
            f"No pairs above the similarity threshold. "
        )


def find_near_duplicates(
    texts: List[str],
    scores: np.ndarray | None,
    threshold: float,
    _model: SentenceTransformer,
) -> tuple[List[Dict[str, str]], float]:
    if len(texts) < 2:
        return [], 0.0
    embeds = _model.encode(
        texts,
        batch_size=64,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sim = util.cos_sim(embeds, embeds).cpu().numpy()
    upper = sim[np.triu_indices_from(sim, k=1)]
    max_sim = float(upper.max()) if upper.size else 0.0
    dup_rows = []
    n = len(texts)
    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                dup_rows.append(
                    {
                        "Similarity": f"{sim[i, j]:.3f}",
                        "Description 1": str(texts[i])[:200],
                        "Description 2": str(texts[j])[:200],
                    }
                )
    dup_rows = sorted(dup_rows, key=lambda r: r["Similarity"], reverse=True)[:10]
    return dup_rows, max_sim


if __name__ == "__main__":
    render_app()
