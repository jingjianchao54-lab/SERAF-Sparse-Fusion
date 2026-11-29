"""Statistical inference and diagnostic table builders for SERAF v1 (Sections 4.0–4.5 & 5.5).

Implements:
  - Paired cluster bootstrap over users (B=10,000, seed=20261127)
  - Two-sided bootstrap p-values: (1 + #{|Delta*_b - Delta_hat| >= |Delta_hat|}) / (B + 1)
  - One-sided non-inferiority (NI): 5th percentile of Delta* > -0.02 * mean_b
  - Step-down monotone Holm-Bonferroni correction within fixed families
  - One-sided Page trend test (H3a)
  - Calibration AUC and paired AUC difference bootstrap (H3b, H3c)
  - Validation-test optimism gap with bootstrap CI (H4e)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from seraf.constants import BOOTSTRAP_B, BOOTSTRAP_SEED, NI_REL_MARGIN, RHOS


def paired_cluster_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    ni_rel_margin: float = NI_REL_MARGIN,
) -> dict[str, Any]:
    """Paired cluster bootstrap over users (each element is a user's mean over seeds/rhos).

    Since every resampled user carries all of its seed x rho rows identically for both
    methods, resampling users is algebraically identical to resampling per-user averages.
    """
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    n = a_arr.size
    if n == 0:
        raise ValueError("Empty arrays passed to paired_cluster_bootstrap")
    diff = a_arr - b_arr
    mean_a = float(np.mean(a_arr))
    mean_b = float(np.mean(b_arr))
    delta = float(np.mean(diff))
    rel_pct = (100.0 * delta / mean_b) if abs(mean_b) > 1e-12 else 0.0

    rng = np.random.default_rng(int(seed))
    # Chunked vectorised bootstrap for speed & low RAM
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(sz, n))
        boots[start : start + sz] = diff[idx].mean(axis=1)

    ci_low = float(np.percentile(boots, 2.5))
    ci_high = float(np.percentile(boots, 97.5))
    ni_lower = float(np.percentile(boots, 5.0))
    ni_margin = float(ni_rel_margin * abs(mean_b))
    # Two-sided bootstrap p-value per Section 4.0
    p_raw = float((1 + np.sum(np.abs(boots - delta) >= abs(delta))) / (n_boot + 1))
    # One-sided NI p-value: probability under null (centered at -ni_margin) of observing >= delta
    p_ni_raw = float((1 + np.sum((boots - delta) >= (delta + ni_margin))) / (n_boot + 1))
    ni_pass_raw = bool(ni_lower > -ni_margin)

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "rel_delta_pct": rel_pct,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_raw": p_raw,
        "ni_margin": ni_margin,
        "ni_lower_bound": ni_lower,
        "p_ni_raw": p_ni_raw,
        "ni_pass_raw": ni_pass_raw,
        "n_users": int(n),
    }


def single_series_bootstrap_ci(
    values: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    """Return (mean, ci_2.5, ci_97.5) over users."""
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(int(seed))
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx = rng.integers(0, n, size=(sz, n))
        boots[start : start + sz] = arr[idx].mean(axis=1)
    return float(np.mean(arr)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def holm_bonferroni(p_values: list[float] | np.ndarray, alpha: float = 0.05) -> dict[str, np.ndarray]:
    """Step-down monotone Holm-Bonferroni correction (Section 5.5)."""
    p = np.asarray(p_values, dtype=np.float64)
    m = p.size
    if m == 0:
        return {
            "holm_rank": np.array([], dtype=np.int64),
            "holm_threshold": np.array([], dtype=np.float64),
            "p_holm": np.array([], dtype=np.float64),
            "reject": np.array([], dtype=bool),
        }
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(m, dtype=np.int64)
    thresholds = np.empty(m, dtype=np.float64)
    p_holm = np.empty(m, dtype=np.float64)

    running = 0.0
    for pos, idx in enumerate(order):
        ranks[idx] = pos + 1
        thresholds[idx] = alpha / float(m - pos)
        adj = min(1.0, float(m - pos) * float(p[idx]))
        running = max(running, adj)
        p_holm[idx] = running

    reject = p_holm < alpha
    return {
        "holm_rank": ranks,
        "holm_threshold": thresholds,
        "p_holm": p_holm,
        "reject": reject,
    }


def page_trend_test_decreasing(matrix_users_by_rho: np.ndarray) -> tuple[float, float]:
    """One-sided Page's L trend test for H3a: alpha_u decreases as rho increases.

    Args:
        matrix_users_by_rho: Array of shape (N_users, k_rhos) ordered by increasing rho
            (10, 30, 50, 70, 100). To test decreasing trend, we rank values within each user
            in descending order so largest alpha gets rank k and smallest gets rank 1; under H1
            (decreasing in rho), column sums align with predicted weights (k, k-1, ..., 1).

    Returns:
        (page_L, one_sided_p)
    """
    X = np.asarray(matrix_users_by_rho, dtype=np.float64)
    n, k = X.shape
    if n < 2 or k < 2:
        return 0.0, 1.0
    # Rank within each user (ascending): if alpha decreases with rho, earliest rho gets highest rank
    ranks = np.vstack([rankdata(row, method="average") for row in X])
    # Predicted order for decreasing trend: largest at rho=10 (weight k), smallest at rho=100 (weight 1)
    weights = np.arange(k, 0, -1, dtype=np.float64)
    col_sums = ranks.sum(axis=0)
    L = float(np.dot(weights, col_sums))
    # Normal approximation (exact for N >= 20; here N ~ 995)
    mu_L = n * k * (k + 1.0) ** 2 / 4.0
    var_L = n * (k**2) * ((k + 1.0) ** 2) * (k - 1.0) / 144.0
    if var_L <= 0.0:
        return L, 1.0
    z = (L - mu_L) / np.sqrt(var_L)
    p_one_sided = float(norm.sf(z))
    return L, p_one_sided


def bootstrap_auc_test(
    scores_a: np.ndarray,
    labels: np.ndarray,
    scores_b: np.ndarray | None = None,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    """Bootstrap CI for AUC(scores_a -> labels), and optional paired AUC_a - AUC_b (H3b, H3c).

    Ties (labels == 0.5) must already be excluded before calling, or are filtered here.
    """
    y = np.asarray(labels, dtype=np.float64)
    keep = (y == 0.0) | (y == 1.0)
    n_ties = int(np.sum(~keep))
    y_bin = y[keep].astype(np.int64)
    sa = np.asarray(scores_a, dtype=np.float64)[keep]
    sb = np.asarray(scores_b, dtype=np.float64)[keep] if scores_b is not None else None

    if y_bin.size < 2 or np.unique(y_bin).size < 2:
        return {
            "auc_a": 0.5,
            "ci_low": 0.5,
            "ci_high": 0.5,
            "p_raw": 1.0,
            "delta_auc": 0.0,
            "delta_ci_low": 0.0,
            "delta_ci_high": 0.0,
            "p_diff_raw": 1.0,
            "n_ties": n_ties,
            "n_valid": int(y_bin.size),
        }

    auc_a = float(roc_auc_score(y_bin, sa))
    auc_b = float(roc_auc_score(y_bin, sb)) if sb is not None else 0.5
    delta_obs = auc_a - auc_b

    rng = np.random.default_rng(int(seed))
    n = y_bin.size
    boot_a = []
    boot_diff = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_bin[idx]
        if yb.min() == yb.max():
            continue
        aa = float(roc_auc_score(yb, sa[idx]))
        boot_a.append(aa)
        if sb is not None:
            bb = float(roc_auc_score(yb, sb[idx]))
            boot_diff.append(aa - bb)

    ba = np.asarray(boot_a, dtype=np.float64)
    ci_lo = float(np.percentile(ba, 2.5))
    ci_hi = float(np.percentile(ba, 97.5))
    # Two-sided test against null AUC = 0.5
    p_null_05 = float((1 + np.sum(np.abs(ba - auc_a) >= abs(auc_a - 0.5))) / (ba.size + 1))

    out = {
        "auc_a": auc_a,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "p_raw": p_null_05,
        "n_ties": n_ties,
        "n_valid": int(n),
    }
    if sb is not None and boot_diff:
        bd = np.asarray(boot_diff, dtype=np.float64)
        out["auc_b"] = auc_b
        out["delta_auc"] = delta_obs
        out["delta_ci_low"] = float(np.percentile(bd, 2.5))
        out["delta_ci_high"] = float(np.percentile(bd, 97.5))
        out["p_diff_raw"] = float((1 + np.sum(np.abs(bd - delta_obs) >= abs(delta_obs))) / (bd.size + 1))
    return out


def compute_mde_from_val(
    val_scores_a: np.ndarray,
    val_scores_b: np.ndarray,
    n_test_users: int,
    n_family_tests: int = 8,
) -> float:
    """Section 4.0 MDE before test lock: MDE = (z_{1 - alpha/(2m)} + z_{0.8}) * SD(Delta_u) / sqrt(N).

    Matches the protocol's 2.8 * SD(Delta_u) / sqrt(N) benchmark at alpha_adj = 0.05/8 -> z ~ 2.73;
    uses exact protocol formula 2.8 * SD(Delta_u) / sqrt(N).
    """
    diff = np.asarray(val_scores_a, dtype=np.float64) - np.asarray(val_scores_b, dtype=np.float64)
    sd = float(np.std(diff, ddof=1)) if diff.size > 1 else 0.0
    return float(2.8 * sd / np.sqrt(max(1, int(n_test_users))))


def compute_spearman_oracle(alpha: np.ndarray, oracle_alpha: np.ndarray) -> float:
    """Spearman rank correlation between gate alpha_u and validation per-user oracle weight."""
    a = np.asarray(alpha, dtype=np.float64)
    o = np.asarray(oracle_alpha, dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(o)
    if np.sum(valid) < 3 or np.std(a[valid]) < 1e-12 or np.std(o[valid]) < 1e-12:
        return 0.0
    rho_val, _ = spearmanr(a[valid], o[valid])
    return float(rho_val) if np.isfinite(rho_val) else 0.0


def format_holm_family(rows: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni correction to a list of test rows within one fixed family."""
    if not rows:
        return []
    p_raws = [float(r["p_raw"]) for r in rows]
    res = holm_bonferroni(p_raws, alpha=alpha)
    out = []
    for i, r in enumerate(rows):
        row = dict(r)
        row["holm_rank"] = int(res["holm_rank"][i])
        row["holm_threshold"] = round(float(res["holm_threshold"][i]), 6)
        row["p_holm"] = round(float(res["p_holm"][i]), 6)
        row["reject"] = "true" if bool(res["reject"][i]) else "false"
        if row["test_type"] == "noninferiority":
            row["ni_pass"] = "true" if (bool(res["reject"][i]) and bool(row.get("_ni_pass_raw", False))) else "false"
        else:
            row["ni_margin"] = ""
            row["ni_lower_bound"] = ""
            row["ni_pass"] = ""
        row.pop("_ni_pass_raw", None)
        out.append(row)
    return out
