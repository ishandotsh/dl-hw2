from __future__ import annotations

import argparse
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from datasets import load_dataset

HF_CACHE_ROOT = Path("outputs/hf_cache").resolve()
os.environ.setdefault("HF_HOME", str(HF_CACHE_ROOT))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE_ROOT / "datasets"))
os.environ.setdefault("HF_MODULES_CACHE", str(HF_CACHE_ROOT / "modules"))
os.environ.setdefault("HF_EVALUATE_CACHE", str(HF_CACHE_ROOT / "evaluate"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_ROOT / "transformers"))
for env_var in (
    "HF_DATASETS_CACHE",
    "HF_MODULES_CACHE",
    "HF_EVALUATE_CACHE",
    "TRANSFORMERS_CACHE",
):
    Path(os.environ[env_var]).mkdir(parents=True, exist_ok=True)


def build_positive_pairs(
    texts: List[str], label: int, pairs_per_text: int, rng: random.Random
) -> List[Tuple[str, str, int]]:
    """Create unique same-label pairs."""
    n = len(texts)
    if n < 2:
        return []
    indices = list(range(n))
    seen = set()
    pairs = []
    for i in indices:
        candidates = [j for j in indices if j != i]
        k = min(pairs_per_text, len(candidates))
        for j in rng.sample(candidates, k=k):
            key = (min(i, j), max(i, j))
            if key in seen:
                continue
            seen.add(key)
            pairs.append((texts[i], texts[j], label))
    return pairs


def make_pair_dataset(
    ds_split, pairs_per_text: int, seed: int
) -> Tuple[pd.DataFrame, Dict[int, int]]:
    grouped: Dict[int, List[str]] = {}
    for row in ds_split:
        grouped.setdefault(int(row["label"]), []).append(str(row["text"]))

    rng = random.Random(seed)
    all_pairs: List[Tuple[str, str, int]] = []
    label_counts: Dict[int, int] = {}
    for label, texts in grouped.items():
        label_counts[label] = len(texts)
        all_pairs.extend(build_positive_pairs(texts, label, pairs_per_text, rng))

    rng.shuffle(all_pairs)
    df = pd.DataFrame(all_pairs, columns=["text_a", "text_b", "label"])
    return df, label_counts


def split_train_val(df: pd.DataFrame, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    val_size = int(len(df) * val_fraction)
    val_df = df.sample(n=val_size, random_state=seed)
    train_df = df.drop(val_df.index).reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    return train_df, val_df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-per-text", type=int, default=2, help="Same-label partners to sample per headline.")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Fraction of pairs to reserve for validation.")
    parser.add_argument("--seed", type=int, default=1337, help="Random seed.")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data"), help="Directory to write the prepared CSVs."
    )
    args = parser.parse_args()

    dataset = load_dataset("ghbacct/topic-classifier-news-headlines-classification")
    base_split = dataset["train"]

    pair_df, label_counts = make_pair_dataset(
        base_split, pairs_per_text=args.pairs_per_text, seed=args.seed
    )
    train_df, val_df = split_train_val(pair_df, val_fraction=args.val_fraction, seed=args.seed + 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.out_dir / "topic_pairs_train.csv"
    val_path = args.out_dir / "topic_pairs_val.csv"
    stats_path = args.out_dir / "topic_label_distribution.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    pd.DataFrame(
        [{"label": lbl, "count": cnt} for lbl, cnt in sorted(label_counts.items())]
    ).to_csv(stats_path, index=False)

    print(f"Wrote {len(train_df):,} train pairs -> {train_path}")
    print(f"Wrote {len(val_df):,} val pairs   -> {val_path}")
    print(f"Label distribution saved to        -> {stats_path}")


if __name__ == "__main__":
    main()
