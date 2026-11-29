"""Closed-form, static, heuristic, and unsupervised fusion rules + grid selection (Sections 2, 3, 5.1)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from seraf.calibration import calibrate_scores, metrics_from_ranks, pessimistic_rank_full, pessimistic_rank_sampled
from seraf.constants import (
    BETA0_GRID,
    COMBMNZ_K_GRID,
    GAMMA_GRID,
    LAMBDA_DEFAULT,
    RHOS,
    RRF_K_GRID,
    STATIC_W_GRID,
    TAU_GRID,
    TIE_TOL,
)
from seraf.reliability import UserReliabilityTable, compute_variant_delta


def apply_alpha_fusion(
    z_text: np.ndarray,
    z_cf: np.ndarray,
    alpha: np.ndarray | float,
) -> np.ndarray:
    """Fuse calibrated text and CF scores: alpha * z^T + (1 - alpha) * z^C.

    Supports scalar alpha, per-user (n_users,) alpha, or pair-level (n_users, n_items) alpha.
    Computed in float64 to preserve exact affine invariance (P0) and pessimistic tie handling.
    """
    if np.ndim(alpha) == 1:
        a = np.asarray(alpha, dtype=np.float64)[:, None]
    else:
        a = np.asarray(alpha, dtype=np.float64)
    return a * np.asarray(z_text, dtype=np.float64) + (1.0 - a) * np.asarray(z_cf, dtype=np.float64)


def seraf_alpha(delta: np.ndarray, beta0: float, gamma: float) -> np.ndarray:
    """alpha = sigma(beta0 + gamma * Delta) computed cleanly in float64."""
    return expit(float(beta0) + float(gamma) * np.asarray(delta, dtype=np.float64))


def count_gate_alpha(n_hist: np.ndarray, a: float, b: float) -> np.ndarray:
    """Count-Gate (Section 3.1): alpha_u = sigma(a - b * log(1 + n_u)), b >= 0."""
    return expit(float(a) - float(b) * np.log1p(np.asarray(n_hist, dtype=np.float64)))


def unsupervised_rrf_scores(
    raw_text: np.ndarray,
    raw_cf: np.ndarray,
    eligible_mask: np.ndarray,
    k: int = 60,
) -> np.ndarray:
    """Reciprocal Rank Fusion (Section 3.3): sum_X 1 / (k + rank^X_{u,i}) over eligible items."""
    n_u, n_i = raw_text.shape
    out = np.zeros((n_u, n_i), dtype=np.float32)
    kf = float(k)
    for u in range(n_u):
        m = eligible_mask[u]
        if not np.any(m):
            continue
        # Descending rank (1 = best)
        r_t = rankdata(-raw_text[u, m], method="average")
        r_c = rankdata(-raw_cf[u, m], method="average")
        out[u, m] = (1.0 / (kf + r_t) + 1.0 / (kf + r_c)).astype(np.float32)
    return out


def unsupervised_combsum_scores(
    raw_text: np.ndarray,
    raw_cf: np.ndarray,
    eligible_mask: np.ndarray,
) -> np.ndarray:
    """CombSUM (Section 3.3): sum of per-user min-max normalised scores."""
    mm_t, _, _ = calibrate_scores(raw_text, eligible_mask, mode="minmax")
    mm_c, _, _ = calibrate_scores(raw_cf, eligible_mask, mode="minmax")
    return (mm_t + mm_c).astype(np.float32)


def unsupervised_combmnz_scores(
    raw_text: np.ndarray,
    raw_cf: np.ndarray,
    eligible_mask: np.ndarray,
    top_k_cut: int = 100,
) -> np.ndarray:
    """CombMNZ (Section 3.3): CombSUM * number of towers placing item i in their top K."""
    mm_t, _, _ = calibrate_scores(raw_text, eligible_mask, mode="minmax")
    mm_c, _, _ = calibrate_scores(raw_cf, eligible_mask, mode="minmax")
    n_u, n_i = raw_text.shape
    out = np.zeros((n_u, n_i), dtype=np.float32)
    for u in range(n_u):
        m = eligible_mask[u]
        if not np.any(m):
            continue
        k_eff = min(int(top_k_cut), int(np.sum(m)))
        vt = mm_t[u, m]
        vc = mm_c[u, m]
        # Items ranked within top k_eff in each tower
        in_t = rankdata(-vt, method="min") <= k_eff
        in_c = rankdata(-vc, method="min") <= k_eff
        nz = in_t.astype(np.float32) + in_c.astype(np.float32)
        out[u, m] = (vt + vc) * nz
    return out


def build_grid_configs(method: str) -> list[dict[str, Any]]:
    """Return exact Section 5.1 hyperparameter grid for any non-learnable fusion method."""
    configs: list[dict[str, Any]] = []
    cid = 0
    if method in {
        "seraf_u",
        "seraf_p",
        "seraf_rho",
        "seraf_A1",
        "seraf_A2",
        "seraf_A3",
        "seraf_A4",
        "seraf_A5",
        "seraf_A6",
        "seraf_C2",
        "seraf_C3",
        "seraf_C5",
        "seraf_L05",
        "seraf_L2",
        "seraf_L4",
    }:
        lam_map = {"seraf_L05": 0.5, "seraf_L2": 2.0, "seraf_L4": 4.0}
        lam = lam_map.get(method, LAMBDA_DEFAULT)
        for beta0 in BETA0_GRID:
            for gamma in GAMMA_GRID:
                configs.append({"config_id": cid, "beta0": beta0, "gamma": gamma, "lambda": lam})
                cid += 1
        return configs

    if method == "seraf_A7":
        for beta0 in BETA0_GRID:
            configs.append({"config_id": cid, "beta0": beta0, "gamma": 1.0, "lambda": LAMBDA_DEFAULT})
            cid += 1
        return configs

    if method == "seraf_C4":
        for tau in TAU_GRID:
            for beta0 in BETA0_GRID:
                for gamma in GAMMA_GRID:
                    configs.append(
                        {"config_id": cid, "beta0": beta0, "gamma": gamma, "tau": tau, "lambda": LAMBDA_DEFAULT}
                    )
                    cid += 1
        return configs

    if method in {"static_g", "static_rho"}:
        for w in STATIC_W_GRID:
            configs.append({"config_id": cid, "w": w})
            cid += 1
        return configs

    if method == "count_gate":
        for a in BETA0_GRID:
            for b in GAMMA_GRID:
                configs.append({"config_id": cid, "a": a, "b": b})
                cid += 1
        return configs

    if method == "rrf":
        for k in RRF_K_GRID:
            configs.append({"config_id": cid, "k": k})
            cid += 1
        return configs

    if method == "combmnz":
        for k in COMBMNZ_K_GRID:
            configs.append({"config_id": cid, "K": k})
            cid += 1
        return configs

    if method == "combsum":
        return [{"config_id": 0}]

    raise ValueError(f"No grid defined for method: {method}")


def _tie_break_key(method: str, cfg: dict[str, Any]) -> tuple[Any, ...]:
    """Lower tuple wins ties within TIE_TOL = 1e-4 per Section 5.1."""
    cid = int(cfg["config_id"])
    if method == "seraf_A7":
        return (abs(float(cfg["beta0"])), cid)
    if method == "seraf_C4":
        return (abs(float(cfg["tau"]) - 1.0), abs(float(cfg["gamma"]) - 1.0), abs(float(cfg["beta0"])), cid)
    if method.startswith("seraf_"):
        return (abs(float(cfg["gamma"]) - 1.0), abs(float(cfg["beta0"])), cid)
    if method in {"static_g", "static_rho"}:
        return (abs(float(cfg["w"]) - 0.5), cid)
    if method == "count_gate":
        return (abs(float(cfg["b"]) - 1.0), abs(float(cfg["a"])), cid)
    if method == "rrf":
        return (abs(int(cfg["k"]) - 60), cid)
    if method == "combmnz":
        return (0 if int(cfg["K"]) == 100 else 1, cid)
    return (cid,)


def select_best_config(
    method: str,
    configs: list[dict[str, Any]],
    scores_by_cid: dict[int, float],
) -> dict[str, Any]:
    """Select best config by validation full-ranking NDCG@10 with Section 5.1 tie-breaking."""
    best_score = max(scores_by_cid.values())
    tied = [cfg for cfg in configs if best_score - scores_by_cid[int(cfg["config_id"])] <= TIE_TOL]
    tied.sort(key=lambda cfg: _tie_break_key(method, cfg))
    return tied[0]


def calibration_mode_for_method(method: str) -> str:
    if method == "seraf_C2":
        return "minmax"
    if method == "seraf_C3":
        return "rank_percentile"
    if method == "seraf_C4":
        return "temp_log_softmax"
    if method == "seraf_C5":
        return "none"
    return "zscore"


def variant_code_for_method(method: str) -> str:
    mapping = {
        "seraf_u": "A0",
        "seraf_rho": "A0",
        "seraf_p": "P",
        "seraf_A1": "A1",
        "seraf_A2": "A2",
        "seraf_A3": "A3",
        "seraf_A4": "A4",
        "seraf_A5": "A5",
        "seraf_A6": "A6",
        "seraf_A7": "A7",
        "seraf_C2": "C2",
        "seraf_C3": "C3",
        "seraf_C4": "C4",
        "seraf_C5": "C5",
        "seraf_L05": "L05",
        "seraf_L2": "L2",
        "seraf_L4": "L4",
    }
    return mapping[method]


def compute_fused_scores_and_alpha(
    method: str,
    cfg: dict[str, Any],
    z_text: np.ndarray,
    z_cf: np.ndarray,
    raw_text: np.ndarray,
    raw_cf: np.ndarray,
    eligible_mask: np.ndarray,
    rel: UserReliabilityTable,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute fused score matrix (n_users, n_items) and per-user alpha_mean for any non-learnable method."""
    if method in {"static_g", "static_rho"}:
        w = float(cfg["w"])
        fused = apply_alpha_fusion(z_text, z_cf, w)
        alpha_mean = np.full(z_text.shape[0], w, dtype=np.float64)
        return fused, alpha_mean

    if method == "count_gate":
        alpha = count_gate_alpha(rel.n_hist, float(cfg["a"]), float(cfg["b"]))
        fused = apply_alpha_fusion(z_text, z_cf, alpha)
        return fused, alpha

    if method == "rrf":
        return unsupervised_rrf_scores(raw_text, raw_cf, eligible_mask, k=int(cfg["k"])), None

    if method == "combsum":
        return unsupervised_combsum_scores(raw_text, raw_cf, eligible_mask), None

    if method == "combmnz":
        return unsupervised_combmnz_scores(raw_text, raw_cf, eligible_mask, top_k_cut=int(cfg["K"])), None

    if method.startswith("seraf_"):
        variant = variant_code_for_method(method)
        delta = compute_variant_delta(rel, variant=variant)
        alpha = seraf_alpha(delta, float(cfg["beta0"]), float(cfg["gamma"]))
        fused = apply_alpha_fusion(z_text, z_cf, alpha)
        if alpha.ndim == 2:
            # Pool mean of alpha_{u,i} over eligible items (Section 5.5)
            alpha_mean = np.array(
                [float(np.mean(alpha[u, eligible_mask[u]])) if np.any(eligible_mask[u]) else float(np.mean(alpha[u]))
                 for u in range(alpha.shape[0])],
                dtype=np.float64,
            )
        else:
            alpha_mean = alpha.astype(np.float64)
        return fused, alpha_mean

    raise ValueError(f"Unsupported non-learnable fusion method: {method}")


def evaluate_grid_method_on_val(
    method: str,
    dataset: str,
    encoder: str,
    backbone: str,
    val_cells: dict[tuple[int, int], dict[str, Any]],
    seeds: tuple[int, ...],
    per_rho: bool = False,
) -> tuple[Any, list[dict[str, Any]]]:
    """Evaluate all grid configs for `method` on validation caches.

    Args:
        val_cells: dict[(rho, seed)] -> {
            'raw_text', 'raw_cf', 'z_text', 'z_cf', 'eligible_mask', 'pos_idx', 'cand_idx', 'rel',
            and optional 'cal_cache' for C2-C5
        }
        per_rho: If True (static_rho, seraf_rho), select one config per rho; else pool over rho.

    Returns:
        selected: dict (if pooled) or dict[str(rho), dict] (if per_rho)
        val_rows: list of dicts formatted for validation_selection.csv
    """
    configs = build_grid_configs(method)
    cal_mode = calibration_mode_for_method(method)

    # Pre-cache calibrated arrays if non-zscore calibration is required
    cal_override: dict[tuple[int, int, float], tuple[np.ndarray, np.ndarray]] = {}
    if cal_mode != "zscore":
        taus = TAU_GRID if cal_mode == "temp_log_softmax" else (1.0,)
        for tau in taus:
            for key, cell in val_cells.items():
                zt, _, _ = calibrate_scores(cell["raw_text"], cell["eligible_mask"], mode=cal_mode, tau=tau)
                zc, _, _ = calibrate_scores(cell["raw_cf"], cell["eligible_mask"], mode=cal_mode, tau=tau)
                cal_override[(key[0], key[1], tau)] = (zt, zc)

    # Precompute variant delta per (rho, seed) when method is SERAF
    delta_cache: dict[tuple[int, int], np.ndarray] = {}
    if method.startswith("seraf_"):
        vcode = variant_code_for_method(method)
        for key, cell in val_cells.items():
            delta_cache[key] = compute_variant_delta(cell["rel"], variant=vcode)

    # Record per-(cid, rho, seed) metrics
    records: list[dict[str, Any]] = []
    # For selection: map cid -> list of cell means (rho, seed)
    score_accum: dict[tuple[int, int] | int, list[float]] = {}

    for cfg in configs:
        cid = int(cfg["config_id"])
        tau_val = float(cfg.get("tau", 1.0))
        params_clean = {k: v for k, v in cfg.items() if k != "config_id"}
        params_str = json.dumps(params_clean, sort_keys=True)

        for rho in RHOS:
            for seed in seeds:
                cell = val_cells[(rho, seed)]
                if cal_mode == "zscore":
                    zt, zc = cell["z_text"], cell["z_cf"]
                else:
                    zt, zc = cal_override[(rho, seed, tau_val)]

                if method.startswith("seraf_"):
                    alpha = seraf_alpha(delta_cache[(rho, seed)], float(cfg["beta0"]), float(cfg["gamma"]))
                    fused = apply_alpha_fusion(zt, zc, alpha)
                else:
                    fused, _ = compute_fused_scores_and_alpha(
                        method, cfg, zt, zc, cell["raw_text"], cell["raw_cf"], cell["eligible_mask"], cell["rel"]
                    )

                ranks_full = pessimistic_rank_full(fused, cell["eligible_mask"], cell["pos_idx"])
                ndcg_f, hit_f, _ = metrics_from_ranks(ranks_full)
                ranks_s = pessimistic_rank_sampled(fused, cell["cand_idx"])
                ndcg_s, _, _ = metrics_from_ranks(ranks_s)

                m_ndcg_f = float(np.mean(ndcg_f))
                m_hit_f = float(np.mean(hit_f))
                m_ndcg_s = float(np.mean(ndcg_s))

                records.append(
                    {
                        "dataset": dataset,
                        "encoder": encoder,
                        "backbone": backbone,
                        "method": method,
                        "config_id": cid,
                        "params_json": params_str,
                        "rho": int(rho),
                        "seed": int(seed),
                        "val_ndcg10_full": round(m_ndcg_f, 6),
                        "val_hit10_full": round(m_hit_f, 6),
                        "val_ndcg10_sampled100": round(m_ndcg_s, 6),
                        "selected": "false",
                    }
                )
                acc_key: tuple[int, int] | int = (rho, cid) if per_rho else cid
                score_accum.setdefault(acc_key, []).append(m_ndcg_f)

    if per_rho:
        selected_map: dict[str, dict[str, Any]] = {}
        selected_cids: dict[int, int] = {}
        for rho in RHOS:
            scores_cid = {int(c["config_id"]): float(np.mean(score_accum[(rho, int(c["config_id"]))])) for c in configs}
            best_cfg = select_best_config(method, configs, scores_cid)
            selected_cids[rho] = int(best_cfg["config_id"])
            selected_map[str(rho)] = {k: v for k, v in best_cfg.items() if k != "config_id"}
        for r in records:
            if int(r["config_id"]) == selected_cids[int(r["rho"])]:
                r["selected"] = "true"
        return selected_map, records

    scores_cid = {int(c["config_id"]): float(np.mean(score_accum[int(c["config_id"])])) for c in configs}
    best_cfg = select_best_config(method, configs, scores_cid)
    best_cid = int(best_cfg["config_id"])
    for r in records:
        if int(r["config_id"]) == best_cid:
            r["selected"] = "true"
    return {k: v for k, v in best_cfg.items() if k != "config_id"}, records
