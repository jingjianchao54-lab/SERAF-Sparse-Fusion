"""Stratified pooled bootstrap (F1-v2), claims map verdict, and v2 diagnostic builders (Section 6)."""

from __future__ import annotations

from typing import Any

import numpy as np

from seraf.constants import BOOTSTRAP_B, BOOTSTRAP_SEED, NI_REL_MARGIN
from seraf.stats_eval import holm_bonferroni


def stratified_pooled_bootstrap(
    a1: np.ndarray,
    b1: np.ndarray,
    a2: np.ndarray,
    b2: np.ndarray,
    n_boot: int = BOOTSTRAP_B,
    seed: int = BOOTSTRAP_SEED,
    ni_rel_margin: float = NI_REL_MARGIN,
) -> dict[str, Any]:
    """Section 6.1: Stratified paired cluster bootstrap pooling 2 categories with equal weight 0.5.

    - Pooled effect: Delta = 0.5 * (Delta_cat1 + Delta_cat2)
    - Resample users with replacement independently within each category
    - Superiority p-value: two-sided centred
    - NI p-value (H0: Delta <= -delta): p = (1 + #{Delta*_b - Delta_hat >= Delta_hat + delta}) / (B + 1)
      with delta = 0.02 * comparator's pooled mean.
    """
    a1, b1 = np.asarray(a1, dtype=np.float64), np.asarray(b1, dtype=np.float64)
    a2, b2 = np.asarray(a2, dtype=np.float64), np.asarray(b2, dtype=np.float64)
    n1, n2 = a1.size, a2.size
    if n1 == 0 or n2 == 0:
        raise ValueError("Empty category array in stratified_pooled_bootstrap")

    d1, d2 = a1 - b1, a2 - b2
    mean_a = 0.5 * (float(np.mean(a1)) + float(np.mean(a2)))
    mean_b = 0.5 * (float(np.mean(b1)) + float(np.mean(b2)))
    delta = 0.5 * (float(np.mean(d1)) + float(np.mean(d2)))
    rel_pct = (100.0 * delta / mean_b) if abs(mean_b) > 1e-12 else 0.0

    rng = np.random.default_rng(int(seed))
    boots = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        i1 = rng.integers(0, n1, size=(sz, n1))
        i2 = rng.integers(0, n2, size=(sz, n2))
        boots[start : start + sz] = 0.5 * (d1[i1].mean(axis=1) + d2[i2].mean(axis=1))

    ci_low = float(np.percentile(boots, 2.5))
    ci_high = float(np.percentile(boots, 97.5))
    ni_lower = float(np.percentile(boots, 5.0))
    ni_margin = float(ni_rel_margin * abs(mean_b))
    p_sup = float((1 + np.sum(np.abs(boots - delta) >= abs(delta))) / (n_boot + 1))
    p_ni = float((1 + np.sum((boots - delta) >= (delta + ni_margin))) / (n_boot + 1))
    ni_pass_raw = bool(ni_lower > -ni_margin)

    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "rel_delta_pct": rel_pct,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_raw": p_sup,
        "p_ni_raw": p_ni,
        "ni_margin": ni_margin,
        "ni_lower_bound": ni_lower,
        "ni_pass_raw": ni_pass_raw,
        "n_users": int(n1 + n2),
    }


def evaluate_claims_map(f1_v2_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Section 6.3 Pre-registered Claims Map (rows apply top-down; first match governs)."""
    by_hyp = {str(r["hypothesis_id"]): r for r in f1_v2_rows}

    def _sup_pass(hid: str) -> bool:
        r = by_hyp.get(hid)
        return bool(r is not None and r["reject"] == "true" and float(r["delta"]) > 0.0)

    def _ni_pass(hid: str) -> bool:
        r = by_hyp.get(hid)
        return bool(r is not None and r["reject"] == "true" and r["ni_pass"] == "true")

    p1 = _sup_pass("F1.1")
    p2 = _sup_pass("F1.2")
    p3 = _sup_pass("F1.3")
    p4 = _sup_pass("F1.4")
    p5 = _ni_pass("F1.5")

    if p1 and p2 and p3 and p4:
        tier = "Tier 1: F1.1–F1.4 all pass"
        claim = "Per-user evidence reliability improves density-aware fusion of review text and CF."
        title = "SERAF: Evidence-Reliability-Aware Fusion of Review Text and Collaborative Signals for Sparse Recommendation"
    elif p1 and p2 and p5:
        tier = "Tier 2: F1.1, F1.2, F1.5 pass; F1.3 or F1.4 fails"
        claim = (
            "A density-aware closed-form gate matches learnable gates at a fraction of the cost; "
            "per-user reliability improves calibration (F4-v2), not accuracy beyond density and count."
        )
        title = "A Density-Aware Closed-Form Gate for Fusing Review Text and Collaborative Filtering under Interaction Sparsity"
    elif p1 and p2:
        tier = "Tier 3: F1.1 and F1.2 pass; F1.5 fails"
        claim = (
            "Closed-form fusion beats static and single models; learnable gates are more accurate "
            "at higher cost; the trade-off is quantified."
        )
        title = (
            "A Density-Aware Closed-Form Gate for Fusing Review Text and Collaborative Filtering "
            "under Interaction Sparsity: Cost–Accuracy Trade-offs"
        )
    else:
        tier = "Tier 4: F1.1 or F1.2 fails"
        claim = "No confirmed fusion gain on untouched data; empirical study of when reliability-aware fusion helps."
        title = "When Does Reliability-Aware Fusion Help Sparse Review-Based Recommendation? A Two-Study Pre-Registered Evaluation"

    return {
        "passes": {"F1.1": p1, "F1.2": p2, "F1.3": p3, "F1.4": p4, "F1.5": p5},
        "claims_map_tier": tier,
        "permitted_headline_claim": claim,
        "permitted_title": title,
    }


def format_v2_holm_family(
    rows: list[dict[str, Any]],
    alpha: float = 0.05,
    data_role: str = "confirmatory",
) -> list[dict[str, Any]]:
    """Apply Holm-Bonferroni within one v2 family and append study='v2', data_role."""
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
        row["study"] = "v2"
        row["data_role"] = data_role
        out.append(row)
    return out
