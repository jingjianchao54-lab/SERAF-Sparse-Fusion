"""Score calibration and pessimistic ranking metrics for SERAF v1.

Implements Section 2.2 (per-user score calibration over eligible pool I \\ H_u),
RQ2 calibration variants C2–C5, and Section 5.4 pessimistic rank metrics.
"""

from __future__ import annotations

import numpy as np
from scipy.special import log_softmax
from scipy.stats import rankdata

from seraf.constants import EPS_S, TOP_K


def calibrate_scores(
    raw_scores: np.ndarray,
    eligible_mask: np.ndarray,
    mode: str = "zscore",
    tau: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate per-user scores over eligible items I \\ H_u.

    Args:
        raw_scores: Array of shape (n_users, n_items).
        eligible_mask: Boolean mask of shape (n_users, n_items); True for eligible items.
        mode: One of {'zscore', 'minmax', 'rank_percentile', 'temp_log_softmax', 'none'}.
        tau: Temperature for 'temp_log_softmax'.

    Returns:
        calibrated: Array of shape (n_users, n_items), float32. Non-eligible entries are 0.
        raw_std: Per-user standard deviation of raw scores over eligible items, shape (n_users,).
        top_gap: Per-user (top-1 minus top-10) z-score gap over eligible items, shape (n_users,).
    """
    scores = np.asarray(raw_scores, dtype=np.float64)
    mask = np.asarray(eligible_mask, dtype=bool)
    n_users, n_items = scores.shape
    out = np.zeros((n_users, n_items), dtype=np.float64)
    raw_std = np.zeros(n_users, dtype=np.float64)
    top_gap = np.zeros(n_users, dtype=np.float64)

    for u in range(n_users):
        m = mask[u]
        if not np.any(m):
            continue
        vals = scores[u, m]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=0))
        raw_std[u] = sd

        if sd < EPS_S:
            z_vals = np.zeros_like(vals)
        else:
            # Guarded by sd >= EPS_S, dividing by exact sd preserves strict affine invariance (P0)
            z_vals = (vals - mu) / sd

        if vals.size >= 10:
            top10 = np.partition(z_vals, -10)[-10:]
            top_gap[u] = float(np.max(top10) - np.min(top10))
        elif vals.size > 0:
            top_gap[u] = float(np.max(z_vals) - np.min(z_vals))

        if mode == "zscore":
            out[u, m] = z_vals
        elif mode == "minmax":
            lo = float(np.min(vals))
            hi = float(np.max(vals))
            if hi - lo < EPS_S:
                out[u, m] = 0.0
            else:
                out[u, m] = (vals - lo) / (hi - lo)
        elif mode == "rank_percentile":
            if sd < EPS_S or vals.size <= 1:
                out[u, m] = 0.0
            else:
                ranks = rankdata(vals, method="average")
                out[u, m] = (ranks - 1.0) / (vals.size - 1.0)
        elif mode == "temp_log_softmax":
            if sd < EPS_S:
                out[u, m] = 0.0
            else:
                out[u, m] = log_softmax(z_vals / float(tau))
        elif mode == "none":
            out[u, m] = vals
        else:
            raise ValueError(f"Unknown calibration mode: {mode}")

    return out.astype(np.float64), raw_std.astype(np.float64), top_gap.astype(np.float64)


def pessimistic_rank_full(
    scores: np.ndarray,
    eligible_mask: np.ndarray,
    pos_indices: np.ndarray,
) -> np.ndarray:
    """Compute pessimistic full-pool ranks for each user's positive item.

    Per Section 5.4:
        rank = 1 + #{k in eligible, k != pos : s_k > s_pos}
                 + #{k in eligible, k != pos : s_k == s_pos}
    The positive item is never masked even if eligible_mask[u, pos] were False.
    """
    scores = np.asarray(scores, dtype=np.float64)
    mask = np.asarray(eligible_mask, dtype=bool)
    pos = np.asarray(pos_indices, dtype=np.int64)
    n_users = scores.shape[0]
    row_idx = np.arange(n_users)
    pos_scores = scores[row_idx, pos][:, None]

    # Count eligible items other than positive with score >= pos_score
    other_eligible = mask.copy()
    other_eligible[row_idx, pos] = False
    ge_mask = other_eligible & (scores >= pos_scores)
    ranks = 1 + np.sum(ge_mask, axis=1, dtype=np.int64)
    return ranks


def pessimistic_rank_sampled(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
) -> np.ndarray:
    """Compute pessimistic ranks over fixed candidate lists (column 0 is positive).

    Args:
        scores: Full-pool score matrix (n_users, n_items).
        candidate_indices: Integer array (n_users, 1 + N_NEG) where col 0 is positive item.
    """
    scores = np.asarray(scores, dtype=np.float64)
    cand = np.asarray(candidate_indices, dtype=np.int64)
    n_users = scores.shape[0]
    row_idx = np.arange(n_users)[:, None]
    cand_scores = scores[row_idx, cand]  # (n_users, 100)
    pos_scores = cand_scores[:, 0:1]
    neg_scores = cand_scores[:, 1:]
    ranks = 1 + np.sum(neg_scores >= pos_scores, axis=1, dtype=np.int64)
    return ranks


def metrics_from_ranks(ranks: np.ndarray, top_k: int = TOP_K) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (ndcg@K, hit@K, mrr@K) arrays from 1-based integer ranks."""
    r = np.asarray(ranks, dtype=np.float64)
    in_top = r <= float(top_k)
    hit = in_top.astype(np.float64)
    ndcg = np.where(in_top, 1.0 / np.log2(r + 1.0), 0.0)
    mrr = np.where(in_top, 1.0 / r, 0.0)
    return ndcg, hit, mrr
