"""Dataset loading, filtering, chronological splitting, and nested truncation for SERAF v1.

Reproduces the exact All_Beauty, Handmade_Products, and Clothing_Shoes_and_Jewelry
preprocessing from canonical_v2_pipeline.py while ensuring:
  1. Validation/test user split is frozen with SPLIT_SEED=2026 across all seeds 2026-2030
     so every test user is paired cleanly across all 5 seeds with zero leakage.
  2. Retention masks are deterministic nested most-recent subsets (mask_varies_with_seed=False),
     strictly satisfying L_10 <= L_30 <= L_50 <= L_70 <= L_100.
  3. Sampled 1+99 candidate lists vary with each seed in 2026-2030 and are shared across
     every evaluated method.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from seraf.constants import (
    DATASET_MAX_RECORDS,
    DATASET_TO_RAW_NAME,
    N_NEG_SAMPLED,
    RHOS,
    SPLIT_SEED,
)


@dataclass
class PreparedDataset:
    """In-memory prepared dataset with fixed val/test split and nested retention logs."""

    name: str
    raw_name: str
    train: pd.DataFrame
    test: pd.DataFrame
    pool_items: list[str]
    item_to_idx: dict[str, int]
    train_users: list[str]
    user_to_idx: dict[str, int]
    val_df: pd.DataFrame          # columns: user_id, true_item
    test_df: pd.DataFrame         # columns: user_id, true_item
    excluded_df: pd.DataFrame
    retained: dict[int, pd.DataFrame]
    seen_full: dict[str, set[str]]
    nested_ok: bool
    mask_varies_with_seed: bool = False


def safe_text(x: Any, limit: int = 1000) -> str:
    text = str(x).strip()
    return (text if text else "empty text")[:limit]


def read_amazon_jsonl(jsonl_path: Path, max_records: int) -> pd.DataFrame:
    """Read raw Amazon Reviews 2023 JSONL matching canonical_v2_pipeline.read_amazon_category."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Raw dataset file missing: {jsonl_path}")
    rows: list[tuple[str, str, float, str, Any, int]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= max_records:
                break
            try:
                x = json.loads(line)
                uid = x.get("user_id")
                iid = x.get("parent_asin")
                rating = x.get("rating")
                text = (str(x.get("title", "")) + " " + str(x.get("text", ""))).strip()
                if uid is None or iid is None or rating is None:
                    continue
                if len(text.split()) < 5:
                    continue
                rating_f = float(rating)
                if rating_f < 4.0:
                    continue
                rows.append((str(uid), str(iid), rating_f, text, x.get("timestamp"), i))
            except Exception:
                continue
    df = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "review_text", "timestamp", "source_row"])
    df["date"] = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit="ms", errors="coerce")
    df = df.dropna(subset=["date"]).drop(columns="timestamp").copy()
    return df


def filter_323_core(raw: pd.DataFrame) -> pd.DataFrame:
    """Exact 3/2/3-core filtering from canonical_v2_pipeline.filter_all_beauty."""
    counts = raw["user_id"].value_counts()
    df = raw[raw["user_id"].isin(counts[counts >= 3].index)].copy()
    counts = df["item_id"].value_counts()
    df = df[df["item_id"].isin(counts[counts >= 2].index)].copy()
    counts = df["user_id"].value_counts()
    df = df[df["user_id"].isin(counts[counts >= 3].index)].copy()
    assert df.groupby("user_id").size().min() >= 3
    return df


def temporal_leave_one_out(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological leave-one-out split per user."""
    ordered = df.sort_values(["user_id", "date", "source_row"], kind="mergesort")
    train = ordered.groupby("user_id", group_keys=False).head(-1).copy().reset_index(drop=True)
    test = ordered.groupby("user_id", group_keys=False).tail(1).copy().reset_index(drop=True)
    assert train["user_id"].nunique() == test["user_id"].nunique()
    assert train.groupby("user_id").size().min() >= 2
    return train, test


def build_nested_retained_histories(train: pd.DataFrame) -> tuple[dict[int, pd.DataFrame], bool]:
    """Build deterministic nested most-recent pre-test history subsets for RHOS."""
    ordered = train.sort_values(["user_id", "date", "source_row"], kind="mergesort").copy()
    result: dict[int, pd.DataFrame] = {}
    for ratio in RHOS:
        parts = []
        for _uid, group in ordered.groupby("user_id", sort=True):
            n = max(1, int(math.ceil(len(group) * ratio / 100.0)))
            parts.append(group.tail(n))
        out = (
            pd.concat(parts, ignore_index=True)
            .sort_values(["user_id", "date", "source_row"], kind="mergesort")
            .reset_index(drop=True)
        )
        result[ratio] = out
    assert len(result[100]) == len(train)

    # Verify strict nesting L_10 <= L_30 <= L_50 <= L_70 <= L_100
    nested_ok = True
    sorted_rhos = sorted(RHOS)
    for r_small, r_large in zip(sorted_rhos[:-1], sorted_rhos[1:]):
        small_pairs = set(zip(result[r_small]["user_id"].astype(str), result[r_small]["source_row"].astype(int)))
        large_pairs = set(zip(result[r_large]["user_id"].astype(str), result[r_large]["source_row"].astype(int)))
        if not small_pairs.issubset(large_pairs):
            nested_ok = False
            break
    return result, nested_ok


def prepare_dataset(dataset: str, data_dir: Path) -> PreparedDataset:
    """Prepare dataset (all_beauty, handmade, or clothing) with frozen SPLIT_SEED=2026."""
    raw_name = DATASET_TO_RAW_NAME[dataset]
    max_rec = DATASET_MAX_RECORDS[dataset]
    raw = read_amazon_jsonl(data_dir / f"{raw_name}.jsonl", max_records=max_rec)

    if dataset == "clothing":
        return _prepare_clothing(raw)

    filtered = filter_323_core(raw)
    train, test = temporal_leave_one_out(filtered)
    retained, nested_ok = build_nested_retained_histories(train)
    pool_items = sorted(train["item_id"].astype(str).unique().tolist())
    pool_set = set(pool_items)
    seen_full = train.groupby("user_id")["item_id"].apply(lambda x: set(map(str, x))).to_dict()

    eligible_rows: list[dict[str, str]] = []
    excluded_rows: list[dict[str, str]] = []
    for row in test.sort_values("user_id").itertuples():
        uid, truth = str(row.user_id), str(row.item_id)
        reason = None
        if truth not in pool_set:
            reason = "true_item_not_in_training_pool"
        elif truth in seen_full.get(uid, set()):
            reason = "true_item_already_seen"
        else:
            neg_count = len(pool_set - seen_full.get(uid, set()) - {truth})
            if neg_count < N_NEG_SAMPLED:
                reason = "fewer_than_99_negatives"
        if reason:
            excluded_rows.append({"user_id": uid, "true_item": truth, "reason": reason})
        else:
            eligible_rows.append({"user_id": uid, "true_item": truth})

    eligible_df = pd.DataFrame(eligible_rows)
    # Exact same shuffle and 30/70 val/test split as canonical_v2_pipeline.build_candidates(seed=2026)
    eligible_df = eligible_df.sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)
    n_val = max(80, int(len(eligible_df) * 0.30))
    val_df = eligible_df.iloc[:n_val].copy().reset_index(drop=True)
    test_df = eligible_df.iloc[n_val:].copy().reset_index(drop=True)

    train_users = sorted(train["user_id"].astype(str).unique().tolist())
    return PreparedDataset(
        name=dataset,
        raw_name=raw_name,
        train=train,
        test=test,
        pool_items=pool_items,
        item_to_idx={iid: i for i, iid in enumerate(pool_items)},
        train_users=train_users,
        user_to_idx={u: i for i, u in enumerate(train_users)},
        val_df=val_df,
        test_df=test_df,
        excluded_df=pd.DataFrame(excluded_rows),
        retained=retained,
        seen_full=seen_full,
        nested_ok=nested_ok,
        mask_varies_with_seed=False,
    )


def _prepare_clothing(raw: pd.DataFrame) -> PreparedDataset:
    """Prepare matched-data Clothing_Shoes_and_Jewelry replication dataset."""
    counts = raw["user_id"].value_counts()
    pos = raw[raw["user_id"].isin(counts[counts >= 3].index)].copy()
    eligible_u = sorted(pos["user_id"].astype(str).unique().tolist())
    rng = np.random.default_rng(SPLIT_SEED)
    selected_u = rng.permutation(eligible_u)[: min(1200, len(eligible_u))]
    selected = pos[pos["user_id"].astype(str).isin(set(selected_u))].copy()
    train, test = temporal_leave_one_out(selected)
    retained, nested_ok = build_nested_retained_histories(train)
    pool_items = sorted(train["item_id"].astype(str).unique().tolist())
    pool_set = set(pool_items)
    seen_full = train.groupby("user_id")["item_id"].apply(lambda x: set(map(str, x))).to_dict()

    eligible_rows: list[dict[str, str]] = []
    excluded_rows: list[dict[str, str]] = []
    for row in test.sort_values("user_id").itertuples():
        uid, truth = str(row.user_id), str(row.item_id)
        if truth not in pool_set:
            excluded_rows.append({"user_id": uid, "true_item": truth, "reason": "true_item_not_in_training_pool"})
        elif truth in seen_full.get(uid, set()):
            excluded_rows.append({"user_id": uid, "true_item": truth, "reason": "true_item_already_seen"})
        elif len(pool_set - seen_full.get(uid, set()) - {truth}) < N_NEG_SAMPLED:
            excluded_rows.append({"user_id": uid, "true_item": truth, "reason": "fewer_than_99_negatives"})
        else:
            eligible_rows.append({"user_id": uid, "true_item": truth})

    eligible_df = pd.DataFrame(eligible_rows).sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)
    n_val = max(80, int(len(eligible_df) * 0.30))
    val_df = eligible_df.iloc[:n_val].copy().reset_index(drop=True)
    test_df = eligible_df.iloc[n_val:].copy().reset_index(drop=True)
    train_users = sorted(train["user_id"].astype(str).unique().tolist())
    return PreparedDataset(
        name="clothing",
        raw_name=DATASET_TO_RAW_NAME["clothing"],
        train=train,
        test=test,
        pool_items=pool_items,
        item_to_idx={iid: i for i, iid in enumerate(pool_items)},
        train_users=train_users,
        user_to_idx={u: i for i, u in enumerate(train_users)},
        val_df=val_df,
        test_df=test_df,
        excluded_df=pd.DataFrame(excluded_rows),
        retained=retained,
        seen_full=seen_full,
        nested_ok=nested_ok,
        mask_varies_with_seed=False,
    )


def sample_fixed_candidates(
    prep: PreparedDataset,
    split_df: pd.DataFrame,
    seed: int,
    n_neg: int = N_NEG_SAMPLED,
) -> np.ndarray:
    """Sample deterministic 1 + n_neg candidate item indices per target user for a given seed.

    Column 0 is always the positive item index.
    """
    pool_set = set(prep.pool_items)
    rng = np.random.default_rng(int(seed))
    n_users = len(split_df)
    out = np.zeros((n_users, 1 + n_neg), dtype=np.int64)
    # Deterministic user order for sampling reproducibility
    user_to_row = {str(r.user_id): idx for idx, r in enumerate(split_df.itertuples())}
    for r in split_df.sort_values("user_id").itertuples():
        uid, truth = str(r.user_id), str(r.true_item)
        neg_pool = sorted(pool_set - prep.seen_full.get(uid, set()) - {truth})
        negs = rng.choice(neg_pool, n_neg, replace=False).tolist()
        row_i = user_to_row[uid]
        out[row_i, 0] = prep.item_to_idx[truth]
        out[row_i, 1:] = [prep.item_to_idx[x] for x in negs]
    return out


def build_eligible_mask(prep: PreparedDataset, split_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return boolean eligible_mask (n_users, n_pool) and integer pos_indices (n_users,).

    History items from full pre-test training are masked; positive item is always eligible.
    """
    n_users = len(split_df)
    n_items = len(prep.pool_items)
    mask = np.ones((n_users, n_items), dtype=bool)
    pos = np.zeros(n_users, dtype=np.int64)
    for u_i, row in enumerate(split_df.itertuples()):
        uid = str(row.user_id)
        truth = str(row.true_item)
        pos_idx = prep.item_to_idx[truth]
        pos[u_i] = pos_idx
        for seen_item in prep.seen_full.get(uid, set()):
            if seen_item in prep.item_to_idx and seen_item != truth:
                mask[u_i, prep.item_to_idx[seen_item]] = False
        mask[u_i, pos_idx] = True
    return mask, pos


def build_inner_holdout(
    prep: PreparedDataset,
    rho: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, set[str]]]:
    """Build Sensitivity G-B inner holdout from L_rho (Section 3.2).

    Holds out the last retained training interaction of every training user with n_u >= 2
    whose held-out item stays in the pool and was not repeated earlier in that user's inner train.
    Returns (inner_train_df, inner_eval_df[user_id, true_item], inner_seen).
    """
    df_rho = prep.retained[rho].sort_values(["user_id", "date", "source_row"], kind="mergesort").reset_index(drop=True)
    counts = df_rho.groupby("user_id").size()
    multi_users = set(counts[counts >= 2].index.astype(str))
    is_multi = df_rho["user_id"].astype(str).isin(multi_users)
    multi_df = df_rho[is_multi]
    single_df = df_rho[~is_multi]

    inner_train_multi = multi_df.groupby("user_id", group_keys=False).head(-1)
    inner_holdout = multi_df.groupby("user_id", group_keys=False).tail(1)
    inner_train = (
        pd.concat([single_df, inner_train_multi], ignore_index=True)
        .sort_values(["user_id", "date", "source_row"], kind="mergesort")
        .reset_index(drop=True)
    )
    inner_seen = inner_train.groupby("user_id")["item_id"].apply(lambda s: set(map(str, s))).to_dict()
    pool_set = set(prep.pool_items)

    rows = []
    for r in inner_holdout.sort_values("user_id").itertuples():
        uid, truth = str(r.user_id), str(r.item_id)
        if truth in pool_set and truth not in inner_seen.get(uid, set()):
            rows.append({"user_id": uid, "true_item": truth})
    inner_eval = pd.DataFrame(rows)
    return inner_train, inner_eval, inner_seen


def dataset_stats_rows(prep: PreparedDataset, seeds: tuple[int, ...]) -> list[dict[str, Any]]:
    """Build Section 5.5 dataset_stats.csv rows for all (rho, seed)."""
    val_users = set(prep.val_df["user_id"].astype(str))
    test_users = set(prep.test_df["user_id"].astype(str))
    rows: list[dict[str, Any]] = []
    for rho in RHOS:
        df_r = prep.retained[rho]
        n_inter = int(len(df_r))
        n_train_u = len(prep.train_users)
        n_pool = len(prep.pool_items)
        density_pct = 100.0 * n_inter / float(max(1, n_train_u * n_pool))
        counts = df_r.groupby("user_id").size()
        median_hist = float(counts.median())
        present_users = set(counts.index.astype(str))
        n_val_empty = int(sum(1 for u in val_users if u not in present_users))
        n_test_empty = int(sum(1 for u in test_users if u not in present_users))
        for seed in seeds:
            rows.append(
                {
                    "dataset": prep.name,
                    "rho": int(rho),
                    "seed": int(seed),
                    "n_train_users": n_train_u,
                    "n_pool_items": n_pool,
                    "n_interactions": n_inter,
                    "density_pct": round(density_pct, 6),
                    "median_hist": int(round(median_hist)),
                    "n_val_users": len(prep.val_df),
                    "n_test_users": len(prep.test_df),
                    "n_val_empty": n_val_empty,
                    "n_test_empty": n_test_empty,
                    "mask_varies_with_seed": "true" if prep.mask_varies_with_seed else "false",
                    "nested_ok": "true" if prep.nested_ok else "false",
                }
            )
    return rows
