"""Deterministic hash-based cohort builder & seed-varying nested retention for SERAF v2.

Strictly implements Section 5.1 of SERAF_Protocol_v2_amendment.md:
  1. Inputs: Appliances.jsonl & Musical_Instruments.jsonl only (review title + text; NO metadata).
  2. Cleaning & 3/2/3-core filter: exact v1 code unchanged.
  3. Deterministic user sample: rank surviving users by int(SHA-256("seraf-v2|" + category + "|" + user_id), 16),
     keep K smallest, re-run v1 3/2/3-core filter.
  4. Choosing K (counts only): K = 3000, 3500, 4000, ... smallest K with n_test >= 2000 and n_val >= 400
     and n_pool <= 8000 (if cap binds first, largest K under cap). Logs every tried K to cohort_construction_log.csv.
  5. Seed-varying nested masks (mask_varies_with_seed = true): for each seed in 2026..2030,
     permute each user's training interactions deterministically using that seed and keep the first
     max(1, ceil(len(group) * rho / 100)) interactions, guaranteeing L_10 <= L_30 <= L_50 <= L_70 <= L_100
     within every seed while varying masks across seeds.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from seraf.constants import N_NEG_SAMPLED, RHOS, SEEDS, SPLIT_SEED
from seraf.data import (
    PreparedDataset,
    filter_323_core,
    read_amazon_jsonl,
    temporal_leave_one_out,
)

V2_RAW_FILENAMES: dict[str, str] = {
    "appliances": "Appliances.jsonl",
    "musical_instruments": "Musical_Instruments.jsonl",
}


def sha256_user_rank(category: str, user_id: str) -> int:
    """Exact Section 5.1 Rule 4 deterministic hash rank."""
    key = f"seraf-v2|{category}|{user_id}".encode("utf-8")
    return int(hashlib.sha256(key).hexdigest(), 16)


def build_seed_varying_nested_histories(
    train: pd.DataFrame,
    seed: int,
) -> tuple[dict[int, pd.DataFrame], bool]:
    """Build seed-dependent nested retention masks L_10 <= L_30 <= L_50 <= L_70 <= L_100 (Section 5.1 Rule 7)."""
    ordered = train.sort_values(["user_id", "date", "source_row"], kind="mergesort").reset_index(drop=True)
    rng = np.random.default_rng(int(seed) * 1009 + 77)

    # Pre-assign a per-user permutation of row indices for this seed so subsets are strictly nested
    user_perms: dict[str, np.ndarray] = {}
    for uid, grp in ordered.groupby("user_id", sort=True):
        idxs = grp.index.to_numpy(dtype=np.int64)
        user_perms[str(uid)] = rng.permutation(idxs)

    result: dict[int, pd.DataFrame] = {}
    for ratio in RHOS:
        chosen_indices = []
        for _uid, perm in user_perms.items():
            n_keep = max(1, int(math.ceil(len(perm) * ratio / 100.0)))
            chosen_indices.append(perm[:n_keep])
        all_idx = np.concatenate(chosen_indices)
        out = (
            ordered.iloc[all_idx]
            .sort_values(["user_id", "date", "source_row"], kind="mergesort")
            .reset_index(drop=True)
        )
        result[ratio] = out

    assert len(result[100]) == len(train)
    nested_ok = True
    sorted_rhos = sorted(RHOS)
    for r_small, r_large in zip(sorted_rhos[:-1], sorted_rhos[1:]):
        small_pairs = set(zip(result[r_small]["user_id"].astype(str), result[r_small]["source_row"].astype(int)))
        large_pairs = set(zip(result[r_large]["user_id"].astype(str), result[r_large]["source_row"].astype(int)))
        if not small_pairs.issubset(large_pairs):
            nested_ok = False
            break
    return result, nested_ok


@dataclass
class PreparedV2Cohort:
    """Prepared untouched confirmatory cohort with seed-varying nested retention masks."""

    base: PreparedDataset
    retained_by_seed: dict[int, dict[int, pd.DataFrame]]
    nested_ok_by_seed: dict[int, bool]
    selected_K: int
    construction_log: list[dict[str, Any]]
    interactions_sha256: str


def _evaluate_candidate_K(
    filtered_full: pd.DataFrame,
    ranked_users: list[str],
    category: str,
    K: int,
) -> tuple[dict[str, Any], PreparedDataset | None]:
    """Apply K-user sample + v1 3/2/3-core + chronological LOO + 30/70 val/test split (counts only)."""
    top_u = set(ranked_users[:K])
    sub = filtered_full[filtered_full["user_id"].astype(str).isin(top_u)].copy()
    if len(sub) == 0:
        return {
            "category": category, "K": K, "n_users_after_core": 0, "n_train_users": 0,
            "n_val_users": 0, "n_test_users": 0, "n_pool_items": 0, "n_interactions": 0,
            "density_pct": 0.0, "median_hist": 0, "meets_targets": "false",
            "cap_binding": "false", "selected": "false",
        }, None

    try:
        cored = filter_323_core(sub)
    except AssertionError:
        return {
            "category": category, "K": K, "n_users_after_core": 0, "n_train_users": 0,
            "n_val_users": 0, "n_test_users": 0, "n_pool_items": 0, "n_interactions": 0,
            "density_pct": 0.0, "median_hist": 0, "meets_targets": "false",
            "cap_binding": "false", "selected": "false",
        }, None

    train, test = temporal_leave_one_out(cored)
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

    eligible_df = pd.DataFrame(eligible_rows)
    if len(eligible_df) < 100:
        n_val, n_test = 0, 0
        val_df = pd.DataFrame(columns=["user_id", "true_item"])
        test_df = pd.DataFrame(columns=["user_id", "true_item"])
    else:
        eligible_df = eligible_df.sample(frac=1, random_state=SPLIT_SEED).reset_index(drop=True)
        n_val = max(80, int(len(eligible_df) * 0.30))
        val_df = eligible_df.iloc[:n_val].copy().reset_index(drop=True)
        test_df = eligible_df.iloc[n_val:].copy().reset_index(drop=True)
        n_test = len(test_df)

    train_users = sorted(train["user_id"].astype(str).unique().tolist())
    n_train_u = len(train_users)
    n_pool = len(pool_items)
    n_inter = int(len(train))
    density_pct = 100.0 * n_inter / float(max(1, n_train_u * n_pool))
    median_hist = int(round(float(train.groupby("user_id").size().median()))) if n_inter > 0 else 0

    cap_binding = n_pool > 8000
    meets_targets = (n_test >= 2000) and (n_val >= 400) and (not cap_binding)

    row_log = {
        "category": category,
        "K": int(K),
        "n_users_after_core": int(cored["user_id"].nunique()),
        "n_train_users": n_train_u,
        "n_val_users": int(n_val),
        "n_test_users": int(n_test),
        "n_pool_items": n_pool,
        "n_interactions": n_inter,
        "density_pct": round(density_pct, 6),
        "median_hist": median_hist,
        "meets_targets": "true" if meets_targets else "false",
        "cap_binding": "true" if cap_binding else "false",
        "selected": "false",
    }

    prep = PreparedDataset(
        name=category,
        raw_name=V2_RAW_FILENAMES[category].replace(".jsonl", ""),
        train=train,
        test=test,
        pool_items=pool_items,
        item_to_idx={iid: i for i, iid in enumerate(pool_items)},
        train_users=train_users,
        user_to_idx={u: i for i, u in enumerate(train_users)},
        val_df=val_df,
        test_df=test_df,
        excluded_df=pd.DataFrame(excluded_rows),
        retained={},
        seen_full=seen_full,
        nested_ok=True,
        mask_varies_with_seed=True,
    )
    return row_log, prep


def build_untouched_cohort(
    category: str,
    data_dir: Path,
    seeds: tuple[int, ...] = SEEDS,
    max_records: int = 50_000_000,
) -> PreparedV2Cohort:
    """Build deterministic confirmatory cohort for appliances or musical_instruments (Section 5.1)."""
    if category not in V2_RAW_FILENAMES:
        raise ValueError(f"Unsupported v2 confirmatory category: {category}")
    raw = read_amazon_jsonl(data_dir / V2_RAW_FILENAMES[category], max_records=max_records)
    filtered_full = filter_323_core(raw)
    surviving_users = sorted(filtered_full["user_id"].astype(str).unique().tolist())
    ranked_users = sorted(surviving_users, key=lambda u: (sha256_user_rank(category, u), u))

    logs: list[dict[str, Any]] = []
    chosen_prep: PreparedDataset | None = None
    chosen_idx = -1
    last_under_cap_prep: PreparedDataset | None = None
    last_under_cap_idx = -1

    K = 3000
    while K <= len(ranked_users) + 500:
        K_eff = min(K, len(ranked_users))
        row_log, prep = _evaluate_candidate_K(filtered_full, ranked_users, category, K_eff)
        logs.append(row_log)
        idx = len(logs) - 1

        if row_log["cap_binding"] == "false" and prep is not None and row_log["n_test_users"] > 0:
            last_under_cap_prep = prep
            last_under_cap_idx = idx

        if row_log["meets_targets"] == "true":
            chosen_prep = prep
            chosen_idx = idx
            break
        if row_log["cap_binding"] == "true":
            # Cap bound before targets reached -> take largest K under cap
            chosen_prep = last_under_cap_prep
            chosen_idx = last_under_cap_idx
            break
        if K_eff >= len(ranked_users):
            chosen_prep = last_under_cap_prep
            chosen_idx = last_under_cap_idx
            break
        K += 500

    if chosen_prep is None or chosen_idx < 0:
        raise RuntimeError(f"Failed to construct valid v2 cohort for {category}")

    logs[chosen_idx]["selected"] = "true"
    selected_K = int(logs[chosen_idx]["K"])

    retained_by_seed: dict[int, dict[int, pd.DataFrame]] = {}
    nested_by_seed: dict[int, bool] = {}
    for s in seeds:
        ret_s, nok = build_seed_varying_nested_histories(chosen_prep.train, seed=s)
        retained_by_seed[s] = ret_s
        nested_by_seed[s] = nok
    chosen_prep.retained = retained_by_seed[seeds[0]]
    chosen_prep.nested_ok = all(nested_by_seed.values())

    # Deterministic SHA-256 of interactions (for Section 7.4 cohort determinism smoke test)
    h = hashlib.sha256()
    for r in chosen_prep.train.itertuples():
        h.update(f"{r.user_id}|{r.item_id}|{r.source_row}\n".encode("utf-8"))
    for r in chosen_prep.val_df.itertuples():
        h.update(f"V|{r.user_id}|{r.true_item}\n".encode("utf-8"))
    for r in chosen_prep.test_df.itertuples():
        h.update(f"T|{r.user_id}|{r.true_item}\n".encode("utf-8"))

    return PreparedV2Cohort(
        base=chosen_prep,
        retained_by_seed=retained_by_seed,
        nested_ok_by_seed=nested_by_seed,
        selected_K=selected_K,
        construction_log=logs,
        interactions_sha256=h.hexdigest(),
    )


def v2_dataset_stats_rows(
    cohort: PreparedV2Cohort,
    seeds: tuple[int, ...] = SEEDS,
    data_role: str = "confirmatory",
) -> list[dict[str, Any]]:
    """Generate Section 5.5 + 7.1 dataset_stats.csv rows for a seed-varying v2 cohort."""
    prep = cohort.base
    val_users = set(prep.val_df["user_id"].astype(str))
    test_users = set(prep.test_df["user_id"].astype(str))
    n_train_u = len(prep.train_users)
    n_pool = len(prep.pool_items)
    rows: list[dict[str, Any]] = []
    for rho in RHOS:
        for seed in seeds:
            df_r = cohort.retained_by_seed[seed][rho]
            n_inter = int(len(df_r))
            density_pct = 100.0 * n_inter / float(max(1, n_train_u * n_pool))
            counts = df_r.groupby("user_id").size()
            median_hist = int(round(float(counts.median())))
            present = set(counts.index.astype(str))
            rows.append(
                {
                    "dataset": prep.name,
                    "rho": int(rho),
                    "seed": int(seed),
                    "n_train_users": n_train_u,
                    "n_pool_items": n_pool,
                    "n_interactions": n_inter,
                    "density_pct": round(density_pct, 6),
                    "median_hist": median_hist,
                    "n_val_users": len(prep.val_df),
                    "n_test_users": len(prep.test_df),
                    "n_val_empty": int(sum(1 for u in val_users if u not in present)),
                    "n_test_empty": int(sum(1 for u in test_users if u not in present)),
                    "mask_varies_with_seed": "true",
                    "nested_ok": "true" if cohort.nested_ok_by_seed[seed] else "false",
                    "study": "v2",
                    "data_role": data_role,
                }
            )
    return rows
