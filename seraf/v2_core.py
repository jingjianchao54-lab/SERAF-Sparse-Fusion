"""SERAF v2 core equations, shrunk z-score calibration, pseudo-evidence floors, and GPU grid search.

Strictly implements Sections 3, 4, and 7 of SERAF_Protocol_v2_amendment.md (2026-11-27):
  - Median-anchored shrunk z-score calibration (Section 3.2) for all fusion methods
  - Unit-matched pseudo-evidence floors tau_T, tau_C (Section 3.3)
  - Additive sign-constrained density log-odds term beta_g * log(dbar_rho) (Section 3.4)
  - 952-point grid with pre-registered one-time boundary extension rule (Section 4.3)
  - New comparators: density_static, count_gate_g, and 9 v2 ablations (Section 4.1–4.2)
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import torch
from scipy.special import expit

from seraf.calibration import metrics_from_ranks, pessimistic_rank_full, pessimistic_rank_sampled
from seraf.constants import EPS, EPS_C, EPS_S, LAMBDA_DEFAULT, RHOS, TIE_TOL
from seraf.reliability import UserReliabilityTable, compute_variant_delta

# ---------------------------------------------------------------------------
# Section 3.3 & 4.3: Locked v2 constants and grids
# ---------------------------------------------------------------------------
IOTA_STAR: float = 1.0 - math.exp(-1.0)  # 1 - e^{-1} ≈ 0.6321205588
TAU_C_FIXED: float = 0.5                 # psi(1) = 1 / (1 + 1) = 0.5

V2_BETA0_GRID: tuple[float, ...] = tuple(round(-4.0 + 0.5 * k, 4) for k in range(17))  # 17 pts
V2_GAMMA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)          # 8 pts
V2_BETAG_GRID: tuple[float, ...] = (0.0, -0.25, -0.5, -0.75, -1.0, -1.5, -2.0)         # 7 pts

# Boundary extension steps (Section 4.3: extend non-theory edges by 2 steps once)
BETA0_EXT_LOW: tuple[float, ...] = (-4.5, -5.0)
BETA0_EXT_HIGH: tuple[float, ...] = (4.5, 5.0)
GAMMA_EXT_HIGH: tuple[float, ...] = (4.0, 5.0)
BETAG_EXT_LOW: tuple[float, ...] = (-2.5, -3.0)

V2_ABLATIONS: list[tuple[str, str]] = [
    ("seraf2_A1", "minus coherence (c_tilde := c0)"),
    ("seraf2_A2", "minus coverage (iota := 1)"),
    ("seraf2_A3", "minus co-support (psi := 1)"),
    ("seraf2_F1", "v1 floors (eps = 1e-6)"),
    ("seraf2_F2", "no global density term (beta_g := 0)"),
    ("seraf2_F3a", "v1 z-score (sigma0 = 0)"),
    ("seraf2_F3b", "global-SD standardisation"),
    ("seraf2_T", "shared floor tau0 = 1.0"),
    ("seraf2_A9", "nested count-only restriction"),
]

V2_METHOD_FAMILIES: dict[str, str] = {
    "seraf2_u": "closed_form_gate",
    "seraf2_p": "closed_form_gate",
    "density_static": "static",
    "count_gate_g": "heuristic_gate",
    "seraf2_A1": "closed_form_gate",
    "seraf2_A2": "closed_form_gate",
    "seraf2_A3": "closed_form_gate",
    "seraf2_F1": "closed_form_gate",
    "seraf2_F2": "closed_form_gate",
    "seraf2_F3a": "closed_form_gate",
    "seraf2_F3b": "closed_form_gate",
    "seraf2_T": "closed_form_gate",
    "seraf2_A9": "closed_form_gate",
}

FORBIDDEN_ENCODERS_NEW_DATASETS: frozenset[str] = frozenset({"blair"})
NEW_CONFIRMATORY_DATASETS: frozenset[str] = frozenset({"appliances", "musical_instruments"})
DEV_DATASETS: frozenset[str] = frozenset({"all_beauty", "handmade"})


def guard_encoder_for_dataset(dataset: str, encoder: str) -> None:
    """Section 5.2 & 7.4 Encoder guard: strictly refuse BLaIR on untouched categories."""
    if dataset in NEW_CONFIRMATORY_DATASETS and encoder in FORBIDDEN_ENCODERS_NEW_DATASETS:
        raise ValueError(
            f"Protocol v2 Encoder Guard: encoder '{encoder}' is strictly forbidden on confirmatory dataset '{dataset}'."
        )


# ---------------------------------------------------------------------------
# Section 3.2: Median-anchored shrunk z-score calibration + global-SD ablation
# ---------------------------------------------------------------------------
def compute_per_user_raw_stats(
    raw_scores: np.ndarray,
    eligible_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-user (mu_u, sigma_u) over eligible items I \\ H_u in float64."""
    scores = np.asarray(raw_scores, dtype=np.float64)
    mask = np.asarray(eligible_mask, dtype=bool)
    n_u = scores.shape[0]
    mu = np.zeros(n_u, dtype=np.float64)
    sd = np.zeros(n_u, dtype=np.float64)
    for u in range(n_u):
        m = mask[u]
        if not np.any(m):
            continue
        vals = scores[u, m]
        mu[u] = float(np.mean(vals))
        sd[u] = float(np.std(vals, ddof=0))
    return mu, sd


def compute_validation_sigma0(raw_val_scores: np.ndarray, val_eligible_mask: np.ndarray) -> float:
    """Section 3.2: sigma0^X = median over validation users of sigma_v^X (floored at 1e-8)."""
    _, val_sds = compute_per_user_raw_stats(raw_val_scores, val_eligible_mask)
    med = float(np.median(val_sds)) if val_sds.size > 0 else EPS_S
    return max(med, EPS_S)


def compute_validation_global_sd(raw_val_scores: np.ndarray, val_eligible_mask: np.ndarray) -> float:
    """Section 4.2 (seraf2_F3b): pooled SD of centred per-user validation scores over eligible items."""
    scores = np.asarray(raw_val_scores, dtype=np.float64)
    mask = np.asarray(val_eligible_mask, dtype=bool)
    diffs = []
    for u in range(scores.shape[0]):
        m = mask[u]
        if not np.any(m):
            continue
        vals = scores[u, m]
        diffs.append(vals - float(np.mean(vals)))
    if not diffs:
        return 1.0
    all_c = np.concatenate(diffs)
    gsd = float(np.std(all_c, ddof=0))
    return max(gsd, EPS_S)


def calibrate_shrunk_zscore(
    raw_scores: np.ndarray,
    eligible_mask: np.ndarray,
    sigma0: float,
    mode: str = "shrunk_z",
    global_sd: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Calibrate per-user scores with v2 shrunk z-score (or v1 z-score / global-SD ablations).

    Args:
        raw_scores: (n_users, n_items)
        eligible_mask: boolean (n_users, n_items)
        sigma0: validation median SD for shrunk_z (ignored for global_sd; 0.0 -> v1 z-score)
        mode: 'shrunk_z', 'v1_z', or 'global_sd'
        global_sd: pooled validation SD (required for mode='global_sd')

    Returns:
        calibrated (float64), raw_std (float64), top_gap (float64), sigma_tilde (float64)
    """
    scores = np.asarray(raw_scores, dtype=np.float64)
    mask = np.asarray(eligible_mask, dtype=bool)
    n_u, n_i = scores.shape
    out = np.zeros((n_u, n_i), dtype=np.float64)
    raw_std = np.zeros(n_u, dtype=np.float64)
    top_gap = np.zeros(n_u, dtype=np.float64)
    sigma_tilde = np.zeros(n_u, dtype=np.float64)

    s0 = max(float(sigma0), 0.0)
    gsd = max(float(global_sd), EPS_S) if global_sd is not None else max(s0, EPS_S)

    for u in range(n_u):
        m = mask[u]
        if not np.any(m):
            continue
        vals = scores[u, m]
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=0))
        raw_std[u] = sd
        if sd < EPS_S:
            # Constant scores -> z = 0 (exact P2' guarantee for ItemCF / EASE^R)
            sigma_tilde[u] = s0 if mode == "shrunk_z" else (gsd if mode == "global_sd" else 0.0)
            continue

        if mode == "shrunk_z":
            denom = math.sqrt(sd * sd + s0 * s0)
        elif mode == "v1_z":
            denom = sd
        elif mode == "global_sd":
            denom = gsd
        else:
            raise ValueError(f"Unknown v2 calibration mode: {mode}")

        sigma_tilde[u] = denom
        z_vals = (vals - mu) / denom
        out[u, m] = z_vals

        if z_vals.size >= 10:
            top10 = np.partition(z_vals, -10)[-10:]
            top_gap[u] = float(np.max(top10) - np.min(top10))
        elif z_vals.size > 0:
            top_gap[u] = float(np.max(z_vals) - np.min(z_vals))

    return out, raw_std, top_gap, sigma_tilde


# ---------------------------------------------------------------------------
# Section 3.3 & 3.4: Floors, density x_g, and v2 Delta variants
# ---------------------------------------------------------------------------
def compute_v2_floors_and_density(
    c0_raw: float,
    n_interactions: int,
    n_pool_items: int,
) -> dict[str, float]:
    """Compute locked Section 3.3 & 3.4 corpus scalars from L_rho only."""
    c0 = float(np.clip(c0_raw, EPS_C, 1.0 - EPS_C))
    kappa0 = c0 / (1.0 - c0)
    tau_T = kappa0 * (IOTA_STAR / (IOTA_STAR + 1.0))
    tau_C = TAU_C_FIXED
    dbar = float(max(n_interactions, 1)) / float(max(n_pool_items, 1))
    x_g = float(math.log(dbar))
    return {
        "c0": c0,
        "kappa0": kappa0,
        "tau_T": tau_T,
        "tau_C": tau_C,
        "n_interactions": int(n_interactions),
        "n_pool_items": int(n_pool_items),
        "dbar": dbar,
        "x_g": x_g,
    }


def compute_v2_delta(
    rel: UserReliabilityTable,
    floors: dict[str, float],
    method: str = "seraf2_u",
) -> np.ndarray:
    """Compute Delta_u (or Delta_{u,i} for seraf2_p) for all v2 methods & ablations."""
    tau_T = float(floors["tau_T"])
    tau_C = float(floors["tau_C"])
    n_u = rel.n_hist.astype(np.float64)

    if method in {"seraf2_u", "seraf2_F2", "seraf2_F3a", "seraf2_F3b"}:
        return np.log(rel.pi_T + tau_T) - np.log(rel.pi_C + tau_C)

    if method == "seraf2_p":
        pi_T_pair = rel.pi_T[:, None] * rel.item_q_i[None, :]
        pi_C_pair = rel.pi_C[:, None] * rel.item_psi_d[None, :]
        return np.log(pi_T_pair + tau_T) - np.log(pi_C_pair + tau_C)

    if method == "seraf2_A1":
        # Minus coherence: c_tilde := c0
        kap0 = float(floors["kappa0"])
        pi_T = np.where(rel.n_hist > 0, kap0 * (rel.m_sem / (rel.m_sem + 1.0)), 0.0)
        return np.log(pi_T + tau_T) - np.log(rel.pi_C + tau_C)

    if method == "seraf2_A2":
        # Minus coverage: iota := 1 -> m_u := n_hist
        pi_T = np.where(rel.n_hist > 0, rel.kappa * (n_u / (n_u + 1.0)), 0.0)
        return np.log(pi_T + tau_T) - np.log(rel.pi_C + tau_C)

    if method == "seraf2_A3":
        # Minus co-support: psi := 1 -> pi_C := n_hist
        return np.log(rel.pi_T + tau_T) - np.log(n_u + tau_C)

    if method == "seraf2_F1":
        # Ablation of Fix 1: v1 floors eps = 1e-6
        return np.log(rel.pi_T + EPS) - np.log(rel.pi_C + EPS)

    if method == "seraf2_T":
        # Shared floor tau0 = 1.0 on both precisions
        return np.log(rel.pi_T + 1.0) - np.log(rel.pi_C + 1.0)

    if method == "seraf2_A9":
        # Nested count-only restriction: c_tilde := c0, iota := iota*, psi := psi(1) = 0.5
        kap0 = float(floors["kappa0"])
        m_const = n_u * IOTA_STAR
        pi_T = np.where(rel.n_hist > 0, kap0 * (m_const / (m_const + 1.0)), 0.0)
        pi_C = n_u * TAU_C_FIXED
        return np.log(pi_T + tau_T) - np.log(pi_C + tau_C)

    if method == "seraf_u":
        # v1 formula under v2 calibration
        return compute_variant_delta(rel, "A0")

    raise ValueError(f"Unknown v2 Delta method: {method}")


def compute_v2_alpha(
    method: str,
    cfg: dict[str, Any],
    rel: UserReliabilityTable,
    floors: dict[str, float],
) -> np.ndarray:
    """Compute per-user (or pair-level for seraf2_p) gate weight alpha."""
    x_g = float(floors["x_g"])
    n_u = rel.n_hist.astype(np.float64)

    if method == "density_static":
        val = float(expit(float(cfg["beta0"]) + float(cfg["beta_g"]) * x_g))
        return np.full(n_u.shape, val, dtype=np.float64)

    if method == "count_gate_g":
        logit = float(cfg["a"]) - float(cfg["b"]) * np.log1p(n_u) + float(cfg["beta_g"]) * x_g
        return expit(logit)

    if method == "seraf_u":
        delta = compute_v2_delta(rel, floors, "seraf_u")
        return expit(float(cfg["beta0"]) + float(cfg["gamma"]) * delta)

    if method.startswith("seraf2_"):
        delta = compute_v2_delta(rel, floors, method)
        bg = float(cfg.get("beta_g", 0.0))
        logit = float(cfg["beta0"]) + bg * x_g + float(cfg["gamma"]) * delta
        return expit(logit)

    raise ValueError(f"Unsupported v2 gate method: {method}")


# ---------------------------------------------------------------------------
# Section 4.3: Grid construction, tie-breaking, and one-time boundary extension
# ---------------------------------------------------------------------------
def build_v2_grid(
    method: str,
    beta0_vals: tuple[float, ...] = V2_BETA0_GRID,
    gamma_vals: tuple[float, ...] = V2_GAMMA_GRID,
    betag_vals: tuple[float, ...] = V2_BETAG_GRID,
) -> list[dict[str, Any]]:
    """Build exact Section 4.3 grid for any v2 closed-form / density baseline."""
    configs: list[dict[str, Any]] = []
    cid = 0
    if method == "density_static":
        for b0 in beta0_vals:
            for bg in betag_vals:
                configs.append({"config_id": cid, "beta0": b0, "beta_g": bg})
                cid += 1
        return configs

    if method == "count_gate_g":
        for a in beta0_vals:
            for b in gamma_vals:
                for bg in betag_vals:
                    configs.append({"config_id": cid, "a": a, "b": b, "beta_g": bg})
                    cid += 1
        return configs

    if method == "seraf2_F2":
        for b0 in beta0_vals:
            for g in gamma_vals:
                configs.append({"config_id": cid, "beta0": b0, "gamma": g, "beta_g": 0.0, "lambda": LAMBDA_DEFAULT})
                cid += 1
        return configs

    if method.startswith("seraf2_"):
        for b0 in beta0_vals:
            for g in gamma_vals:
                for bg in betag_vals:
                    configs.append({"config_id": cid, "beta0": b0, "gamma": g, "beta_g": bg, "lambda": LAMBDA_DEFAULT})
                    cid += 1
        return configs

    raise ValueError(f"No v2 grid for method: {method}")


def _v2_tie_key(method: str, cfg: dict[str, Any]) -> tuple[Any, ...]:
    """Section 4.3 tie-break: gamma closest to 1, then beta_g closest to 0, then smallest |beta0|, then cid."""
    cid = int(cfg["config_id"])
    if method == "density_static":
        return (abs(float(cfg["beta_g"])), abs(float(cfg["beta0"])), cid)
    if method == "count_gate_g":
        return (abs(float(cfg["b"]) - 1.0), abs(float(cfg["beta_g"])), abs(float(cfg["a"])), cid)
    return (
        abs(float(cfg.get("gamma", 0.0)) - 1.0),
        abs(float(cfg.get("beta_g", 0.0))),
        abs(float(cfg["beta0"])),
        cid,
    )


def _gpu_eval_full_and_sampled(
    fused_t: torch.Tensor,         # (N_u, N_i) float32 on GPU/CPU
    other_eligible_t: torch.Tensor,  # (N_u, N_i) bool (positive already False)
    pos_idx_t: torch.Tensor,       # (N_u,) long
    cand_idx_t: torch.Tensor,      # (N_u, 100) long
) -> tuple[float, float, float]:
    """Fast exact pessimistic rank evaluation on GPU/CPU for grid search (matches CPU float64 to 1e-6)."""
    n_u = fused_t.shape[0]
    row_idx = torch.arange(n_u, device=fused_t.device)
    pos_scores = fused_t[row_idx, pos_idx_t].unsqueeze(1)
    ranks_full = 1 + (other_eligible_t & (fused_t >= pos_scores)).sum(dim=1)
    in_top = ranks_full <= 10
    ndcg_f = torch.where(in_top, 1.0 / torch.log2(ranks_full.float() + 1.0), torch.zeros_like(ranks_full, dtype=torch.float32))
    hit_f = in_top.float()

    cand_scores = torch.gather(fused_t, 1, cand_idx_t)
    ranks_s = 1 + (cand_scores[:, 1:] >= cand_scores[:, 0:1]).sum(dim=1)
    in_top_s = ranks_s <= 10
    ndcg_s = torch.where(in_top_s, 1.0 / torch.log2(ranks_s.float() + 1.0), torch.zeros_like(ranks_s, dtype=torch.float32))
    return float(ndcg_f.mean().item()), float(hit_f.mean().item()), float(ndcg_s.mean().item())


def evaluate_v2_grid_on_val(
    method: str,
    dataset: str,
    encoder: str,
    backbone: str,
    val_cells: dict[tuple[int, int], dict[str, Any]],
    seeds: tuple[int, ...],
    device_str: str = "cuda:0",
    data_role: str = "confirmatory",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """GPU-accelerated Section 4.3 grid selection with pre-registered one-time boundary extension.

    Uses exact float64 on CPU for pair-level or small grids, or float64 tensors on GPU
    so pessimistic ranking ties are bit-exact with CPU float64!
    """
    dev = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    # Determine calibration tensors for this method
    cal_key = "v1_z" if method == "seraf2_F3a" else ("global_sd" if method == "seraf2_F3b" else "shrunk_z")

    # Pre-stage tensors per (rho, seed) on device in float64 (995 x 8000 x 8B ~ 64MB, fits easily on 24GB 4090)
    staged: dict[tuple[int, int], dict[str, Any]] = {}
    for rho in RHOS:
        for seed in seeds:
            cell = val_cells[(rho, seed)]
            zt = torch.tensor(cell[f"z_text_{cal_key}"], dtype=torch.float64, device=dev)
            zc = torch.tensor(cell[f"z_cf_{cal_key}"], dtype=torch.float64, device=dev)
            mask = cell["eligible_mask"].copy()
            pos = cell["pos_idx"]
            mask[np.arange(len(pos)), pos] = False
            other_elig = torch.tensor(mask, dtype=torch.bool, device=dev)
            pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
            cand_t = torch.tensor(cell["cand_idx"], dtype=torch.long, device=dev)
            rel = cell["rel"]
            floors = cell["floors"]
            delta_t = (
                torch.tensor(compute_v2_delta(rel, floors, method), dtype=torch.float64, device=dev)
                if method.startswith("seraf2_")
                else None
            )
            log1p_n_t = torch.tensor(np.log1p(rel.n_hist.astype(np.float64)), dtype=torch.float64, device=dev)
            staged[(rho, seed)] = {
                "zt": zt,
                "zc": zc,
                "other_elig": other_elig,
                "pos_t": pos_t,
                "cand_t": cand_t,
                "delta_t": delta_t,
                "log1p_n_t": log1p_n_t,
                "x_g": float(floors["x_g"]),
            }

    def _run_configs(configs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[int, float], list[dict[str, Any]]]:
        rows: list[dict[str, Any]] = []
        scores_by_cid: dict[int, float] = {}
        with torch.no_grad():
            for cfg in configs:
                cid = int(cfg["config_id"])
                params_clean = {k: v for k, v in cfg.items() if k != "config_id"}
                params_str = json.dumps(params_clean, sort_keys=True)
                cell_ndcgs: list[float] = []
                for rho in RHOS:
                    for seed in seeds:
                        st = staged[(rho, seed)]
                        if method == "density_static":
                            a_val = float(expit(float(cfg["beta0"]) + float(cfg["beta_g"]) * st["x_g"]))
                            fused = a_val * st["zt"] + (1.0 - a_val) * st["zc"]
                        elif method == "count_gate_g":
                            alpha = torch.sigmoid(
                                float(cfg["a"]) - float(cfg["b"]) * st["log1p_n_t"] + float(cfg["beta_g"]) * st["x_g"]
                            ).unsqueeze(1)
                            fused = alpha * st["zt"] + (1.0 - alpha) * st["zc"]
                        else:
                            dt = st["delta_t"]
                            bg = float(cfg.get("beta_g", 0.0))
                            alpha = torch.sigmoid(float(cfg["beta0"]) + bg * st["x_g"] + float(cfg["gamma"]) * dt)
                            if alpha.ndim == 1:
                                alpha = alpha.unsqueeze(1)
                            fused = alpha * st["zt"] + (1.0 - alpha) * st["zc"]

                        nf, hf, ns = _gpu_eval_full_and_sampled(fused, st["other_elig"], st["pos_t"], st["cand_t"])
                        cell_ndcgs.append(nf)
                        rows.append(
                            {
                                "dataset": dataset,
                                "encoder": encoder,
                                "backbone": backbone,
                                "method": method,
                                "config_id": cid,
                                "params_json": params_str,
                                "rho": int(rho),
                                "seed": int(seed),
                                "val_ndcg10_full": round(nf, 6),
                                "val_hit10_full": round(hf, 6),
                                "val_ndcg10_sampled100": round(ns, 6),
                                "selected": "false",
                                "study": "v2",
                                "data_role": data_role,
                            }
                        )
                scores_by_cid[cid] = float(np.mean(cell_ndcgs))

        best_score = max(scores_by_cid.values())
        tied = [c for c in configs if best_score - scores_by_cid[int(c["config_id"])] <= TIE_TOL]
        tied.sort(key=lambda c: _v2_tie_key(method, c))
        return tied[0], scores_by_cid, rows

    base_configs = build_v2_grid(method)
    best_cfg, scores_map, all_rows = _run_configs(base_configs)

    # Section 4.3 Pre-registered one-time boundary extension rule (non-theory edges only)
    b0_key = "a" if method == "count_gate_g" else "beta0"
    g_key = "b" if method == "count_gate_g" else "gamma"
    ext_b0: list[float] = list(V2_BETA0_GRID)
    ext_g: list[float] = list(V2_GAMMA_GRID)
    ext_bg: list[float] = list(V2_BETAG_GRID)
    need_ext = False

    if float(best_cfg[b0_key]) == V2_BETA0_GRID[0]:
        ext_b0 = list(BETA0_EXT_LOW) + ext_b0
        need_ext = True
    elif float(best_cfg[b0_key]) == V2_BETA0_GRID[-1]:
        ext_b0 = ext_b0 + list(BETA0_EXT_HIGH)
        need_ext = True

    if g_key in best_cfg and float(best_cfg[g_key]) == V2_GAMMA_GRID[-1]:
        # Note: gamma = 0 is a theory edge and is NEVER extended
        ext_g = ext_g + list(GAMMA_EXT_HIGH)
        need_ext = True

    if "beta_g" in best_cfg and method != "seraf2_F2" and float(best_cfg["beta_g"]) == V2_BETAG_GRID[-1]:
        # Note: beta_g = 0 is a theory edge and is NEVER extended
        ext_bg = ext_bg + list(BETAG_EXT_LOW)
        need_ext = True

    boundary_extended = False
    if need_ext:
        boundary_extended = True
        seen_params = {
            json.dumps({k: v for k, v in c.items() if k != "config_id"}, sort_keys=True) for c in base_configs
        }
        full_ext = build_v2_grid(method, tuple(ext_b0), tuple(ext_g), tuple(ext_bg))
        extra_configs = []
        next_cid = len(base_configs)
        for c in full_ext:
            p_str = json.dumps({k: v for k, v in c.items() if k != "config_id"}, sort_keys=True)
            if p_str not in seen_params:
                c_new = dict(c)
                c_new["config_id"] = next_cid
                extra_configs.append(c_new)
                next_cid += 1
        if extra_configs:
            _, extra_scores, extra_rows = _run_configs(extra_configs)
            all_rows.extend(extra_rows)
            scores_map.update(extra_scores)
            combined_cfgs = base_configs + extra_configs
            best_score = max(scores_map.values())
            tied = [c for c in combined_cfgs if best_score - scores_map[int(c["config_id"])] <= TIE_TOL]
            tied.sort(key=lambda c: _v2_tie_key(method, c))
            best_cfg = tied[0]

    best_cid = int(best_cfg["config_id"])
    for r in all_rows:
        if int(r["config_id"]) == best_cid:
            r["selected"] = "true"

    sel_out = {k: v for k, v in best_cfg.items() if k != "config_id"}
    sel_out["boundary_extended"] = boundary_extended
    sel_out["val_ndcg10_full_avg"] = round(scores_map[best_cid], 6)
    staged.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return sel_out, all_rows
