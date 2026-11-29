"""Semantic and collaborative evidence precision estimators for SERAF v1.

Strictly implements Sections 2.3, 2.4, 2.5, 2.6, 2.9, and 3.2 of the
SERAF Pre-Registered Experimental Protocol in float64 precision.
All corpus statistics (mu_rho, idf_rho, I_bar_rho, c_0, item degrees) are
computed solely from the retained training log L_rho.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer

from seraf.constants import D0, EPS, EPS_C, LAMBDA_DEFAULT, PAIR_MASS_FLOOR


@dataclass
class UserReliabilityTable:
    """Per-user reliability quantities computed strictly from L_rho."""

    user_ids: list[str]
    n_hist: np.ndarray            # int64
    m_sem: np.ndarray             # float64
    coverage_mean: np.ndarray     # float64
    pair_mass: np.ndarray         # float64 (P_u)
    coherence_raw: np.ndarray     # float64 (c_u)
    coherence_raw_uncentred: np.ndarray  # float64 (for ablation A6)
    coherence_shrunk: np.ndarray  # float64 (c_tilde_u)
    c0: float                     # empirical-Bayes prior mean (centred)
    c0_uncentred: float           # empirical-Bayes prior mean (raw cosines, A6)
    kappa: np.ndarray             # float64
    pi_T: np.ndarray              # float64
    m_collab: np.ndarray          # float64 (= pi_C)
    pi_C: np.ndarray              # float64
    mean_log_d_minus_u: np.ndarray  # float64 (for learnable gate feature f_u)
    frac_cold_hist: np.ndarray    # float64 (fraction of history items with d_j^{-u} == 0)
    delta_log: np.ndarray         # float64
    r_u: np.ndarray               # float64
    log_density_rho: float        # log(n_interactions / (n_users * n_items))
    # Item-side features aligned to pool order
    item_ids: list[str]
    item_degrees: np.ndarray      # float64 d_i in L_rho
    item_psi_d: np.ndarray        # float64 psi(d_i)
    item_q_i: np.ndarray          # float64 q_i = 1 - exp(-I_i / I_bar_rho)


def _compute_idf_coverage(
    retained_df: pd.DataFrame,
    pool_items: list[str],
) -> tuple[np.ndarray, float, np.ndarray]:
    """Compute smooth-IDF information coverage I_{u,j} and item coverage q_i from L_rho only."""
    texts = [str(t).strip() if str(t).strip() else "empty text" for t in retained_df["review_text"]]
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=12000,
        min_df=1,
        smooth_idf=True,
    )
    X_tfidf = vectorizer.fit_transform(texts)
    idf = np.asarray(vectorizer.idf_, dtype=np.float64)
    # Unique tokens per review: binarise non-zero entries in CSR matrix
    X_bin = X_tfidf.copy()
    X_bin.data[:] = 1.0
    I_review = np.asarray(X_bin @ idf, dtype=np.float64).ravel()
    positive_I = I_review[I_review > 0.0]
    I_bar = float(np.median(positive_I)) if positive_I.size > 0 else 1.0
    if I_bar <= 1e-12:
        I_bar = 1.0
    iota_review = 1.0 - np.exp(-I_review / I_bar)
    iota_review = np.where(I_review <= 0.0, 0.0, iota_review)

    # Candidate item text coverage q_i from retained reviews in L_rho only
    item_profiles = (
        retained_df.groupby("item_id")["review_text"]
        .apply(lambda s: " ".join(s.astype(str).unique()))
        .to_dict()
    )
    item_texts = [str(item_profiles.get(iid, "")).strip() for iid in pool_items]
    X_item = vectorizer.transform([t if t else "" for t in item_texts])
    X_item_bin = X_item.copy()
    X_item_bin.data[:] = 1.0
    I_item = np.asarray(X_item_bin @ idf, dtype=np.float64).ravel()
    q_item = np.where(I_item > 0.0, 1.0 - np.exp(-I_item / I_bar), 0.0)
    return iota_review.astype(np.float64), I_bar, q_item.astype(np.float64)


def compute_coherence_o_nd(
    embeddings: np.ndarray,
    weights: np.ndarray,
) -> tuple[float, float]:
    """Compute coverage-weighted mean off-diagonal cosine in O(n_u D).

    Formula (Section 2.3):
        c_u = (||sum_j iota_j z_j||_2^2 - sum_j iota_j^2)
              / ((sum_j iota_j)^2 - sum_j iota_j^2)
        P_u = 0.5 * ((sum_j iota_j)^2 - sum_j iota_j^2)
    """
    z = np.asarray(embeddings, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w * w))
    denom = sum_w * sum_w - sum_w2
    pair_mass = 0.5 * denom
    if pair_mass <= PAIR_MASS_FLOOR or z.shape[0] < 2:
        return 0.0, max(0.0, pair_mass)
    weighted_sum = np.sum(z * w[:, None], axis=0)
    num = float(np.dot(weighted_sum, weighted_sum)) - sum_w2
    c_u = num / denom
    return float(c_u), float(pair_mass)


def compute_reliability_table(
    retained_df: pd.DataFrame,
    review_embeddings: np.ndarray,
    target_user_ids: list[str],
    pool_items: list[str],
    n_train_users: int,
    lam: float = LAMBDA_DEFAULT,
    d0: float = D0,
) -> UserReliabilityTable:
    """Compute all SERAF reliability features for target_user_ids strictly from L_rho.

    Args:
        retained_df: Retained training log L_rho (reset_index, aligned with review_embeddings).
        review_embeddings: L2-normalised review vectors z_{u,j}, shape (len(retained_df), D).
        target_user_ids: Ordered user IDs to output (e.g. val users or test users or all train users).
        pool_items: Ordered item pool IDs.
        n_train_users: Total number of training users (for log density).
        lam: Empirical-Bayes shrinkage prior strength (default 1.0).
        d0: Co-support half-saturation constant (default 1.0).
    """
    df = retained_df.reset_index(drop=True)
    z_raw = np.asarray(review_embeddings, dtype=np.float64)
    if z_raw.shape[0] != len(df):
        raise ValueError(f"Embedding rows {z_raw.shape[0]} != retained_df rows {len(df)}")

    # Ensure unit norm on raw review embeddings
    raw_norms = np.linalg.norm(z_raw, axis=1, keepdims=True)
    z_raw = np.where(raw_norms > 1e-12, z_raw / np.maximum(raw_norms, 1e-12), 0.0)

    # Anisotropy correction: centre on L_rho mean and renormalise
    mu_rho = np.mean(z_raw, axis=0, keepdims=True)
    z_diff = z_raw - mu_rho
    diff_norms = np.linalg.norm(z_diff, axis=1, keepdims=True)
    z_bar = np.where(diff_norms > 1e-12, z_diff / np.maximum(diff_norms, 1e-12), 0.0)

    # Information coverage iota_{u,j} and candidate item coverage q_i
    iota_all, _I_bar, q_item = _compute_idf_coverage(df, pool_items)

    # Item degrees in L_rho (distinct users per item)
    item_user_counts = df.groupby("item_id")["user_id"].nunique().to_dict()
    item_degrees = np.array([float(item_user_counts.get(iid, 0)) for iid in pool_items], dtype=np.float64)
    item_psi_d = item_degrees / (item_degrees + float(d0))

    # Group row indices per training user in L_rho
    user_rows: dict[str, np.ndarray] = {}
    user_items: dict[str, list[str]] = {}
    for uid, grp in df.groupby("user_id", sort=False):
        uid_s = str(uid)
        user_rows[uid_s] = grp.index.to_numpy(dtype=np.int64)
        user_items[uid_s] = grp["item_id"].astype(str).tolist()

    # Compute c_0 over ALL training users in L_rho (both centred and uncentred)
    sum_P_c = 0.0
    sum_P_c_raw = 0.0
    sum_P = 0.0
    per_train_cache: dict[str, tuple[float, float, float]] = {}
    for uid_s, ridx in user_rows.items():
        w = iota_all[ridx]
        c_u, P_u = compute_coherence_o_nd(z_bar[ridx], w)
        c_u_raw, _ = compute_coherence_o_nd(z_raw[ridx], w)
        per_train_cache[uid_s] = (c_u, c_u_raw, P_u)
        if P_u > PAIR_MASS_FLOOR:
            sum_P_c += P_u * c_u
            sum_P_c_raw += P_u * c_u_raw
            sum_P += P_u

    c0 = float(np.clip(sum_P_c / sum_P, EPS_C, 1.0 - EPS_C)) if sum_P > PAIR_MASS_FLOOR else 0.5
    c0_raw = float(np.clip(sum_P_c_raw / sum_P, EPS_C, 1.0 - EPS_C)) if sum_P > PAIR_MASS_FLOOR else 0.5

    # Log density of L_rho
    n_inter = int(len(df))
    denom_density = max(1, int(n_train_users) * max(1, len(pool_items)))
    log_density_rho = float(np.log(max(n_inter, 1) / float(denom_density)))

    # Populate outputs for target_user_ids
    n_t = len(target_user_ids)
    n_hist = np.zeros(n_t, dtype=np.int64)
    m_sem = np.zeros(n_t, dtype=np.float64)
    coverage_mean = np.zeros(n_t, dtype=np.float64)
    pair_mass_arr = np.zeros(n_t, dtype=np.float64)
    coh_raw = np.zeros(n_t, dtype=np.float64)
    coh_raw_unc = np.zeros(n_t, dtype=np.float64)
    coh_shrunk = np.full(n_t, c0, dtype=np.float64)
    kappa = np.zeros(n_t, dtype=np.float64)
    pi_T = np.zeros(n_t, dtype=np.float64)
    pi_C = np.zeros(n_t, dtype=np.float64)
    mean_log_d_arr = np.zeros(n_t, dtype=np.float64)
    frac_cold = np.zeros(n_t, dtype=np.float64)

    for idx_u, uid_s in enumerate(target_user_ids):
        ridx = user_rows.get(uid_s)
        if ridx is None or ridx.size == 0:
            # Empty retained history
            coh_shrunk[idx_u] = c0
            kappa[idx_u] = c0 / (1.0 - c0)
            pi_T[idx_u] = 0.0
            pi_C[idx_u] = 0.0
            frac_cold[idx_u] = 1.0
            continue

        w = iota_all[ridx]
        nu = int(ridx.size)
        n_hist[idx_u] = nu
        ms = float(np.sum(w))
        m_sem[idx_u] = ms
        coverage_mean[idx_u] = ms / float(nu)

        c_u, c_u_raw, P_u = per_train_cache[uid_s]
        pair_mass_arr[idx_u] = P_u
        coh_raw[idx_u] = c_u
        coh_raw_unc[idx_u] = c_u_raw

        if P_u <= PAIR_MASS_FLOOR:
            c_tilde = c0
        else:
            c_tilde = float(np.clip((P_u * c_u + lam * c0) / (P_u + lam), EPS_C, 1.0 - EPS_C))
        coh_shrunk[idx_u] = c_tilde
        kap = c_tilde / (1.0 - c_tilde)
        kappa[idx_u] = kap
        pi_T[idx_u] = kap * (ms / (ms + 1.0))

        # Collaborative co-support: d_j^{-u} = (distinct users touching j in L_rho) - 1
        items_u = user_items[uid_s]
        d_minus_u = np.array(
            [max(0.0, float(item_user_counts.get(iid, 1)) - 1.0) for iid in items_u],
            dtype=np.float64,
        )
        psi_vals = d_minus_u / (d_minus_u + float(d0))
        pi_C[idx_u] = float(np.sum(psi_vals))
        mean_log_d_arr[idx_u] = float(np.mean(np.log1p(d_minus_u)))
        frac_cold[idx_u] = float(np.mean(d_minus_u == 0.0))

    delta_log = np.log(pi_T + EPS) - np.log(pi_C + EPS)
    r_u = expit(delta_log)

    return UserReliabilityTable(
        user_ids=list(target_user_ids),
        n_hist=n_hist,
        m_sem=m_sem,
        coverage_mean=coverage_mean,
        pair_mass=pair_mass_arr,
        coherence_raw=coh_raw,
        coherence_raw_uncentred=coh_raw_unc,
        coherence_shrunk=coh_shrunk,
        c0=c0,
        c0_uncentred=c0_raw,
        kappa=kappa,
        pi_T=pi_T,
        m_collab=pi_C.copy(),
        pi_C=pi_C,
        mean_log_d_minus_u=mean_log_d_arr,
        frac_cold_hist=frac_cold,
        delta_log=delta_log,
        r_u=r_u,
        log_density_rho=log_density_rho,
        item_ids=list(pool_items),
        item_degrees=item_degrees,
        item_psi_d=item_psi_d,
        item_q_i=q_item,
    )


def compute_variant_delta(
    rel: UserReliabilityTable,
    variant: str = "A0",
    lam: float = LAMBDA_DEFAULT,
) -> np.ndarray:
    """Compute Delta_u (or Delta_{u,i} for variant 'P') for any SERAF ablation variant.

    Variants (Section 4 RQ2):
        A0: full SERAF-U
        A1: -coherence (c_tilde := c0)
        A2: -coverage (iota := 1 -> m_u := n_hist; coherence uses unweighted average approx via c_tilde)
        A3: -co-support (psi := 1 -> pi_C := n_hist)
        A4: -saturation (pi_T := kappa * m_sem)
        A5: -shrinkage (lambda := 0; n_u == 1 still receives c0)
        A6: -anisotropy centring (raw cosines)
        A7: fixed gamma=1 (same Delta_u as A0, restricted grid)
        P:  pair-level SERAF-P -> returns shape (n_users, n_items)
        L05/L2/L4: refitted shrinkage lambda in {0.5, 2.0, 4.0}
    """
    n_u = rel.n_hist.astype(np.float64)
    P_u = rel.pair_mass

    def _shrink(c_raw: np.ndarray, prior: float, lam_val: float) -> np.ndarray:
        out = np.empty_like(c_raw, dtype=np.float64)
        for i in range(c_raw.size):
            if P_u[i] <= PAIR_MASS_FLOOR:
                out[i] = prior
            elif lam_val <= 0.0:
                out[i] = float(np.clip(c_raw[i], EPS_C, 1.0 - EPS_C))
            else:
                out[i] = float(
                    np.clip((P_u[i] * c_raw[i] + lam_val * prior) / (P_u[i] + lam_val), EPS_C, 1.0 - EPS_C)
                )
        return out

    if variant in {"A0", "A7", "C2", "C3", "C4", "C5"}:
        return rel.delta_log.copy()
    if variant == "A1":
        c_tilde = np.full_like(rel.coherence_shrunk, rel.c0)
        kap = c_tilde / (1.0 - c_tilde)
        pi_T = np.where(rel.n_hist > 0, kap * (rel.m_sem / (rel.m_sem + 1.0)), 0.0)
        return np.log(pi_T + EPS) - np.log(rel.pi_C + EPS)
    if variant == "A2":
        # iota := 1 -> effective sample size m_u = n_hist
        pi_T = np.where(rel.n_hist > 0, rel.kappa * (n_u / (n_u + 1.0)), 0.0)
        return np.log(pi_T + EPS) - np.log(rel.pi_C + EPS)
    if variant == "A3":
        pi_C = n_u
        return np.log(rel.pi_T + EPS) - np.log(pi_C + EPS)
    if variant == "A4":
        pi_T = np.where(rel.n_hist > 0, rel.kappa * rel.m_sem, 0.0)
        return np.log(pi_T + EPS) - np.log(rel.pi_C + EPS)
    if variant == "A5":
        c_tilde = _shrink(rel.coherence_raw, rel.c0, 0.0)
        kap = c_tilde / (1.0 - c_tilde)
        pi_T = np.where(rel.n_hist > 0, kap * (rel.m_sem / (rel.m_sem + 1.0)), 0.0)
        return np.log(pi_T + EPS) - np.log(rel.pi_C + EPS)
    if variant == "A6":
        c_tilde = _shrink(rel.coherence_raw_uncentred, rel.c0_uncentred, lam)
        kap = c_tilde / (1.0 - c_tilde)
        pi_T = np.where(rel.n_hist > 0, kap * (rel.m_sem / (rel.m_sem + 1.0)), 0.0)
        return np.log(pi_T + EPS) - np.log(rel.pi_C + EPS)
    if variant in {"L05", "L2", "L4"}:
        lam_map = {"L05": 0.5, "L2": 2.0, "L4": 4.0}
        c_tilde = _shrink(rel.coherence_raw, rel.c0, lam_map[variant])
        kap = c_tilde / (1.0 - c_tilde)
        pi_T = np.where(rel.n_hist > 0, kap * (rel.m_sem / (rel.m_sem + 1.0)), 0.0)
        return np.log(pi_T + EPS) - np.log(rel.pi_C + EPS)
    if variant == "P":
        # Pair-level Delta_{u,i}, shape (n_users, n_items)
        pi_T_pair = rel.pi_T[:, None] * rel.item_q_i[None, :]
        pi_C_pair = rel.pi_C[:, None] * rel.item_psi_d[None, :]
        return np.log(pi_T_pair + EPS) - np.log(pi_C_pair + EPS)
    raise ValueError(f"Unknown SERAF variant: {variant}")


def build_learnable_user_features(
    rel: UserReliabilityTable,
    raw_std_text: np.ndarray,
    raw_std_cf: np.ndarray,
    top_gap_text: np.ndarray,
    top_gap_cf: np.ndarray,
) -> np.ndarray:
    """Build 13-d user feature matrix f_u in R^13 as specified in Section 3.2.

    Features (exact order):
        0: log(1 + n_u)
        1: log(1 + m_u)
        2: c_tilde_u
        3: log(kappa_u)
        4: mean iota_u
        5: log(1 + m^C_u)
        6: mean log(1 + d_j^{-u})
        7: frac_cold_hist (fraction of history items with d_j^{-u} = 0)
        8: log_density_rho
        9: raw_std_text
       10: raw_std_cf
       11: top_gap_text
       12: top_gap_cf
    """
    n_u = len(rel.user_ids)
    feats = np.column_stack(
        [
            np.log1p(rel.n_hist.astype(np.float64)),
            np.log1p(rel.m_sem),
            rel.coherence_shrunk,
            np.log(np.maximum(rel.kappa, EPS)),
            rel.coverage_mean,
            np.log1p(rel.m_collab),
            rel.mean_log_d_minus_u,
            rel.frac_cold_hist,
            np.full(n_u, rel.log_density_rho, dtype=np.float64),
            np.asarray(raw_std_text, dtype=np.float64),
            np.asarray(raw_std_cf, dtype=np.float64),
            np.asarray(top_gap_text, dtype=np.float64),
            np.asarray(top_gap_cf, dtype=np.float64),
        ]
    )
    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def build_learnable_item_features(rel: UserReliabilityTable) -> np.ndarray:
    """Build 2-d item feature matrix g_i = (log(1 + d_i), q_i) per Section 3.2."""
    g = np.column_stack([np.log1p(rel.item_degrees), rel.item_q_i])
    return np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def reliability_to_dict(rel: UserReliabilityTable) -> dict[str, Any]:
    """Serialise UserReliabilityTable to a dict of numpy arrays/primitives for .npz caching."""
    return {
        "user_ids": np.asarray(rel.user_ids, dtype=object),
        "n_hist": rel.n_hist,
        "m_sem": rel.m_sem,
        "coverage_mean": rel.coverage_mean,
        "pair_mass": rel.pair_mass,
        "coherence_raw": rel.coherence_raw,
        "coherence_raw_uncentred": rel.coherence_raw_uncentred,
        "coherence_shrunk": rel.coherence_shrunk,
        "c0": np.array([rel.c0], dtype=np.float64),
        "c0_uncentred": np.array([rel.c0_uncentred], dtype=np.float64),
        "kappa": rel.kappa,
        "pi_T": rel.pi_T,
        "m_collab": rel.m_collab,
        "pi_C": rel.pi_C,
        "mean_log_d_minus_u": rel.mean_log_d_minus_u,
        "frac_cold_hist": rel.frac_cold_hist,
        "delta_log": rel.delta_log,
        "r_u": rel.r_u,
        "log_density_rho": np.array([rel.log_density_rho], dtype=np.float64),
        "item_ids": np.asarray(rel.item_ids, dtype=object),
        "item_degrees": rel.item_degrees,
        "item_psi_d": rel.item_psi_d,
        "item_q_i": rel.item_q_i,
    }


def reliability_from_npz(path: Any) -> UserReliabilityTable:
    """Load UserReliabilityTable from a cached .npz file."""
    data = np.load(path, allow_pickle=True)
    return UserReliabilityTable(
        user_ids=[str(x) for x in data["user_ids"].tolist()],
        n_hist=data["n_hist"].astype(np.int64),
        m_sem=data["m_sem"].astype(np.float64),
        coverage_mean=data["coverage_mean"].astype(np.float64),
        pair_mass=data["pair_mass"].astype(np.float64),
        coherence_raw=data["coherence_raw"].astype(np.float64),
        coherence_raw_uncentred=data["coherence_raw_uncentred"].astype(np.float64),
        coherence_shrunk=data["coherence_shrunk"].astype(np.float64),
        c0=float(data["c0"][0]),
        c0_uncentred=float(data["c0_uncentred"][0]),
        kappa=data["kappa"].astype(np.float64),
        pi_T=data["pi_T"].astype(np.float64),
        m_collab=data["m_collab"].astype(np.float64),
        pi_C=data["pi_C"].astype(np.float64),
        mean_log_d_minus_u=data["mean_log_d_minus_u"].astype(np.float64),
        frac_cold_hist=data["frac_cold_hist"].astype(np.float64),
        delta_log=data["delta_log"].astype(np.float64),
        r_u=data["r_u"].astype(np.float64),
        log_density_rho=float(data["log_density_rho"][0]),
        item_ids=[str(x) for x in data["item_ids"].tolist()],
        item_degrees=data["item_degrees"].astype(np.float64),
        item_psi_d=data["item_psi_d"].astype(np.float64),
        item_q_i=data["item_q_i"].astype(np.float64),
    )
