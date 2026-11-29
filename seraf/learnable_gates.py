"""Learnable gating baselines (B14 LinGate, B15 MLPGate, B16 AttnGate) for SERAF v1.

Strictly implements Sections 3.2 and 5.1:
  - 13-d user features f_u and 2-d item features g_i, standardised on 4 training folds only.
  - 5-fold cross-fitting grouped by user (all 5 retention ratios of a user stay in one fold).
  - Listwise softmax cross-entropy over 1+99 fixed candidate lists + L2 weight decay.
  - Adam optimiser, batch size 64 user instances, grad clip norm 5.0, patience 10, max 200 epochs.
  - Early stopping & hyperparameter selection on held-out fold full-ranking NDCG@10.
  - Test-time gate: mean of the 5 fold models' alpha (no refit on full validation set).
  - Also supports Sensitivity G-B (trained on training-user inner holdout, early-stopped on val).
"""

from __future__ import annotations

import copy
import json
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from seraf.calibration import metrics_from_ranks, pessimistic_rank_full, pessimistic_rank_sampled
from seraf.constants import (
    ATTN_DA_GRID,
    DROPOUT_GRID,
    LEARNABLE_BATCH_SIZE,
    LEARNABLE_GRAD_CLIP,
    LEARNABLE_LR_GRID,
    LEARNABLE_MAX_EPOCHS,
    LEARNABLE_N_FOLDS,
    LEARNABLE_PATIENCE,
    LEARNABLE_WD_GRID,
    MLP_H_GRID,
    RHOS,
    TIE_TOL,
)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LinGate(nn.Module):
    """B14: Linear logistic gate alpha_u = sigma(w^T f_u + b), 14 trainable params."""

    def __init__(self, in_dim: int = 13) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, f_u: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(f_u)).squeeze(-1)


class MLPGate(nn.Module):
    """B15: 2-layer MLP gate alpha_u = sigma(W2 dropout(ReLU(W1 f_u + b1)) + b2)."""

    def __init__(self, in_dim: int = 13, hidden_dim: int = 16, dropout: float = 0.0) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, f_u: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(f_u)).squeeze(-1)


class AttnGate(nn.Module):
    """B16: Pair-level two-expert attention gate (Section 3.2).

    Query: q = W_q [f_u ; g_i]   (dim = 13 + 2 = 15 -> d_a)
    Key:   k_e = W_k [onehot(e) ; z^e_{u,i} ; tower_std_e ; tower_top_gap_e]  (dim = 5 -> d_a)
    weights = softmax_e(q^T k_e / sqrt(d_a)), returning alpha_{u,i} = weight for expert T.
    """

    def __init__(self, u_dim: int = 13, i_dim: int = 2, d_a: int = 8, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_a = int(d_a)
        self.w_q = nn.Linear(u_dim + i_dim, self.d_a)
        self.w_k = nn.Linear(5, self.d_a)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        f_u: torch.Tensor,          # (B, 13)
        g_i: torch.Tensor,          # (B, C, 2)
        z_t: torch.Tensor,          # (B, C)
        z_c: torch.Tensor,          # (B, C)
        std_t: torch.Tensor,        # (B,)
        std_c: torch.Tensor,        # (B,)
        gap_t: torch.Tensor,        # (B,)
        gap_c: torch.Tensor,        # (B,)
    ) -> torch.Tensor:
        bsz, n_cand, _ = g_i.shape
        fu_exp = f_u.unsqueeze(1).expand(bsz, n_cand, -1)
        q = self.drop(self.w_q(torch.cat([fu_exp, g_i], dim=-1)))  # (B, C, d_a)

        ones = torch.ones((bsz, n_cand, 1), device=f_u.device, dtype=f_u.dtype)
        zeros = torch.zeros((bsz, n_cand, 1), device=f_u.device, dtype=f_u.dtype)
        st_exp = std_t.view(bsz, 1, 1).expand(bsz, n_cand, 1)
        sc_exp = std_c.view(bsz, 1, 1).expand(bsz, n_cand, 1)
        gt_exp = gap_t.view(bsz, 1, 1).expand(bsz, n_cand, 1)
        gc_exp = gap_c.view(bsz, 1, 1).expand(bsz, n_cand, 1)

        in_t = torch.cat([ones, zeros, z_t.unsqueeze(-1), st_exp, gt_exp], dim=-1)
        in_c = torch.cat([zeros, ones, z_c.unsqueeze(-1), sc_exp, gc_exp], dim=-1)
        k_t = self.w_k(in_t)
        k_c = self.w_k(in_c)

        scale = float(self.d_a) ** -0.5
        logit_t = (q * k_t).sum(dim=-1) * scale
        logit_c = (q * k_c).sum(dim=-1) * scale
        # softmax over 2 experts: weight on T is sigmoid(logit_t - logit_c)
        return torch.sigmoid(logit_t - logit_c)


def build_learnable_grid(method: str) -> list[dict[str, Any]]:
    """Return exact Section 5.1 hyperparameter grid for lingate / mlpgate / attngate."""
    base = method.replace("_gb", "")
    configs: list[dict[str, Any]] = []
    cid = 0
    if base == "lingate":
        for lr in LEARNABLE_LR_GRID:
            for wd in LEARNABLE_WD_GRID:
                configs.append({"config_id": cid, "lr": lr, "wd": wd})
                cid += 1
        return configs
    if base == "mlpgate":
        for lr in LEARNABLE_LR_GRID:
            for wd in LEARNABLE_WD_GRID:
                for h in MLP_H_GRID:
                    for drop in DROPOUT_GRID:
                        configs.append({"config_id": cid, "lr": lr, "wd": wd, "h": h, "dropout": drop})
                        cid += 1
        return configs
    if base == "attngate":
        for lr in LEARNABLE_LR_GRID:
            for wd in LEARNABLE_WD_GRID:
                for d_a in ATTN_DA_GRID:
                    for drop in DROPOUT_GRID:
                        configs.append({"config_id": cid, "lr": lr, "wd": wd, "d_a": d_a, "dropout": drop})
                        cid += 1
        return configs
    raise ValueError(f"Unknown learnable gate method: {method}")


def _learnable_tie_key(method: str, cfg: dict[str, Any]) -> tuple[Any, ...]:
    """Section 5.1 tie-break: larger wd, then smaller h / d_a, then lowest config_id."""
    base = method.replace("_gb", "")
    cid = int(cfg["config_id"])
    neg_wd = -float(cfg["wd"])
    if base == "lingate":
        return (neg_wd, cid)
    if base == "mlpgate":
        return (neg_wd, int(cfg["h"]), cid)
    if base == "attngate":
        return (neg_wd, int(cfg["d_a"]), cid)
    return (cid,)


def _instantiate_gate(base_method: str, cfg: dict[str, Any], device: torch.device) -> nn.Module:
    if base_method == "lingate":
        return LinGate(13).to(device)
    if base_method == "mlpgate":
        return MLPGate(13, hidden_dim=int(cfg["h"]), dropout=float(cfg["dropout"])).to(device)
    if base_method == "attngate":
        return AttnGate(13, 2, d_a=int(cfg["d_a"]), dropout=float(cfg["dropout"])).to(device)
    raise ValueError(base_method)


def count_trainable_params(base_method: str, cfg: dict[str, Any]) -> int:
    mdl = _instantiate_gate(base_method, cfg, torch.device("cpu"))
    return int(sum(p.numel() for p in mdl.parameters() if p.requires_grad))


def _standardise_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = np.mean(X, axis=0, dtype=np.float64)
    sd = np.std(X, axis=0, dtype=np.float64)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return mu.astype(np.float32), sd.astype(np.float32)


def _standardise_apply(X: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return ((X - mu[None, :]) / sd[None, :]).astype(np.float32)


@torch.no_grad()
def predict_gate_alpha(
    model: nn.Module,
    base_method: str,
    f_u_std: np.ndarray,
    g_i_std: np.ndarray,
    z_text: np.ndarray,
    z_cf: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Predict alpha_u (shape N,) or pair-level alpha_{u,i} (shape N, M) on full pool."""
    model.eval()
    fu_t = torch.tensor(f_u_std, dtype=torch.float32, device=device)
    if base_method in {"lingate", "mlpgate"}:
        return model(fu_t).cpu().numpy().astype(np.float64)

    # Pair-level AttnGate over full pool in chunks of users to keep GPU memory low
    n_u, n_i = z_text.shape
    gi_t = torch.tensor(g_i_std, dtype=torch.float32, device=device)  # (M, 2)
    out = np.empty((n_u, n_i), dtype=np.float32)
    chunk = 64
    for start in range(0, n_u, chunk):
        end = min(n_u, start + chunk)
        b = end - start
        fu_b = fu_t[start:end]
        gi_b = gi_t.unsqueeze(0).expand(b, n_i, 2)
        zt_b = torch.tensor(z_text[start:end], dtype=torch.float32, device=device)
        zc_b = torch.tensor(z_cf[start:end], dtype=torch.float32, device=device)
        # Features 9, 10, 11, 12 in f_u_std are standardised tower std/top-gap
        alpha_b = model(fu_b, gi_b, zt_b, zc_b, fu_b[:, 9], fu_b[:, 10], fu_b[:, 11], fu_b[:, 12])
        out[start:end] = alpha_b.cpu().numpy()
    return out.astype(np.float64)


def _train_single_fold(
    base_method: str,
    cfg: dict[str, Any],
    train_inst: dict[str, np.ndarray],
    val_inst: dict[str, np.ndarray],
    val_full_blocks: list[dict[str, Any]],
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, float]:
    """Train one fold model with early stopping on held-out full-ranking NDCG@10.

    Returns:
        state_dict, mu_f, sd_f, mu_g, sd_g, best_epoch, best_val_ndcg
    """
    _seed_everything(seed)
    mu_f, sd_f = _standardise_fit(train_inst["f_u"])
    mu_g, sd_g = _standardise_fit(train_inst["g_pool_samples"])

    f_tr = torch.tensor(_standardise_apply(train_inst["f_u"], mu_f, sd_f), dtype=torch.float32, device=device)
    zt_tr = torch.tensor(train_inst["zt_cand"], dtype=torch.float32, device=device)
    zc_tr = torch.tensor(train_inst["zc_cand"], dtype=torch.float32, device=device)
    gi_tr = (
        torch.tensor(
            ((train_inst["gi_cand"] - mu_g[None, None, :]) / sd_g[None, None, :]).astype(np.float32),
            dtype=torch.float32,
            device=device,
        )
        if base_method == "attngate"
        else None
    )

    model = _instantiate_gate(base_method, cfg, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["wd"]))
    criterion = nn.CrossEntropyLoss()
    n_train = f_tr.shape[0]
    rng = np.random.default_rng(seed)

    best_ndcg = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, LEARNABLE_MAX_EPOCHS + 1):
        model.train()
        perm = rng.permutation(n_train)
        for start in range(0, n_train, LEARNABLE_BATCH_SIZE):
            bidx = perm[start : start + LEARNABLE_BATCH_SIZE]
            bidx_t = torch.tensor(bidx, dtype=torch.long, device=device)
            fb = f_tr[bidx_t]
            ztb = zt_tr[bidx_t]
            zcb = zc_tr[bidx_t]
            if base_method == "attngate":
                assert gi_tr is not None
                alpha = model(fb, gi_tr[bidx_t], ztb, zcb, fb[:, 9], fb[:, 10], fb[:, 11], fb[:, 12])
                fused = alpha * ztb + (1.0 - alpha) * zcb
            else:
                alpha = model(fb).unsqueeze(1)
                fused = alpha * ztb + (1.0 - alpha) * zcb
            targets = torch.zeros(fused.shape[0], dtype=torch.long, device=device)
            loss = criterion(fused, targets)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), LEARNABLE_GRAD_CLIP)
            optimizer.step()

        # Held-out fold full-ranking NDCG@10
        fold_ndcgs: list[float] = []
        for blk in val_full_blocks:
            f_val_std = _standardise_apply(blk["f_u"], mu_f, sd_f)
            g_val_std = _standardise_apply(blk["g_i"], mu_g, sd_g)
            alpha_v = predict_gate_alpha(model, base_method, f_val_std, g_val_std, blk["z_text"], blk["z_cf"], device)
            if alpha_v.ndim == 1:
                fused_v = alpha_v[:, None].astype(np.float32) * blk["z_text"] + (
                    1.0 - alpha_v[:, None].astype(np.float32)
                ) * blk["z_cf"]
            else:
                fused_v = alpha_v.astype(np.float32) * blk["z_text"] + (1.0 - alpha_v.astype(np.float32)) * blk["z_cf"]
            ranks = pessimistic_rank_full(fused_v, blk["eligible_mask"], blk["pos_idx"])
            ndcg, _, _ = metrics_from_ranks(ranks)
            fold_ndcgs.append(float(np.mean(ndcg)))
        val_score = float(np.mean(fold_ndcgs))

        if val_score > best_ndcg + 1e-7:
            best_ndcg = val_score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= LEARNABLE_PATIENCE:
                break

    return best_state, mu_f, sd_f, mu_g, sd_g, best_epoch, best_ndcg


def fit_crossfitted_learnable_gate(
    method: str,
    dataset: str,
    encoder: str,
    backbone: str,
    val_cells: dict[tuple[int, int], dict[str, Any]],
    seeds: tuple[int, ...],
    device_str: str = "cuda",
) -> tuple[dict[str, Any], dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """5-fold user-grouped cross-fitting on validation users × 5 retention ratios (Section 3.2).

    Returns:
        best_params: selected hyperparameter dict (including best_epochs_per_fold for seed 2026)
        fold_ensembles: dict[seed] -> list of 5 fold bundles {state_dict, mu_f, sd_f, mu_g, sd_g, best_epoch}
        val_rows: list of dicts for validation_selection.csv
    """
    base_method = method.replace("_gb", "")
    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    configs = build_learnable_grid(method)

    # Extract user count from first cell
    first_cell = val_cells[(RHOS[0], seeds[0])]
    n_val_users = first_cell["f_u"].shape[0]

    # Pre-split user indices into 5 folds per seed (grouped by user across all rhos)
    folds_by_seed: dict[int, list[np.ndarray]] = {}
    for seed in seeds:
        rng = np.random.default_rng(int(seed) + 31415)
        perm = rng.permutation(n_val_users)
        folds_by_seed[seed] = [np.sort(arr) for arr in np.array_split(perm, LEARNABLE_N_FOLDS)]

    def _gather_instances(seed: int, user_idxs: np.ndarray) -> dict[str, np.ndarray]:
        f_list, zt_list, zc_list, gi_list, g_pool_list = [], [], [], [], []
        for rho in RHOS:
            cell = val_cells[(rho, seed)]
            f_list.append(cell["f_u"][user_idxs])
            cand = cell["cand_idx"][user_idxs]  # (n_sub, 100)
            row_a = np.arange(len(user_idxs))[:, None]
            zt_sub = cell["z_text"][user_idxs][row_a, cand]
            zc_sub = cell["z_cf"][user_idxs][row_a, cand]
            zt_list.append(zt_sub)
            zc_list.append(zc_sub)
            g_pool = cell["g_i"]  # (n_items, 2)
            g_pool_list.append(g_pool)
            if base_method == "attngate":
                gi_list.append(g_pool[cand])  # (n_sub, 100, 2)
        return {
            "f_u": np.concatenate(f_list, axis=0),
            "zt_cand": np.concatenate(zt_list, axis=0),
            "zc_cand": np.concatenate(zc_list, axis=0),
            "gi_cand": np.concatenate(gi_list, axis=0) if gi_list else np.empty((0, 0, 2), dtype=np.float32),
            "g_pool_samples": np.concatenate(g_pool_list, axis=0),
        }

    def _gather_val_blocks(seed: int, user_idxs: np.ndarray) -> list[dict[str, Any]]:
        blocks = []
        for rho in RHOS:
            cell = val_cells[(rho, seed)]
            blocks.append(
                {
                    "rho": rho,
                    "user_idxs": user_idxs,
                    "f_u": cell["f_u"][user_idxs],
                    "g_i": cell["g_i"],
                    "z_text": cell["z_text"][user_idxs],
                    "z_cf": cell["z_cf"][user_idxs],
                    "eligible_mask": cell["eligible_mask"][user_idxs],
                    "pos_idx": cell["pos_idx"][user_idxs],
                    "cand_idx": cell["cand_idx"][user_idxs],
                }
            )
        return blocks

    val_rows: list[dict[str, Any]] = []
    scores_by_cid: dict[int, float] = {}
    ensembles_by_cid: dict[int, dict[int, list[dict[str, Any]]]] = {}

    for cfg in configs:
        cid = int(cfg["config_id"])
        params_clean = {k: v for k, v in cfg.items() if k != "config_id"}
        params_str = json.dumps(params_clean, sort_keys=True)
        cid_scores: list[float] = []
        ensembles_by_cid[cid] = {}

        for seed in seeds:
            folds = folds_by_seed[seed]
            seed_bundles: list[dict[str, Any]] = []
            # Collect out-of-fold predictions per rho to compute exact held-out validation metrics
            oof_ndcg_full = {rho: np.zeros(n_val_users, dtype=np.float64) for rho in RHOS}
            oof_hit_full = {rho: np.zeros(n_val_users, dtype=np.float64) for rho in RHOS}
            oof_ndcg_s100 = {rho: np.zeros(n_val_users, dtype=np.float64) for rho in RHOS}

            for fold_i in range(LEARNABLE_N_FOLDS):
                val_u = folds[fold_i]
                tr_u = np.sort(np.concatenate([folds[j] for j in range(LEARNABLE_N_FOLDS) if j != fold_i]))
                tr_inst = _gather_instances(seed, tr_u)
                val_blocks = _gather_val_blocks(seed, val_u)
                state_dict, mu_f, sd_f, mu_g, sd_g, best_ep, _ = _train_single_fold(
                    base_method,
                    cfg,
                    tr_inst,
                    {},
                    val_blocks,
                    seed=int(seed) * 100 + cid * 10 + fold_i,
                    device=device,
                )
                seed_bundles.append(
                    {
                        "state_dict": state_dict,
                        "mu_f": mu_f,
                        "sd_f": sd_f,
                        "mu_g": mu_g,
                        "sd_g": sd_g,
                        "best_epoch": int(best_ep),
                    }
                )
                # Score held-out fold with restored best_state
                mdl = _instantiate_gate(base_method, cfg, device)
                mdl.load_state_dict(state_dict)
                for blk in val_blocks:
                    rho = int(blk["rho"])
                    f_std = _standardise_apply(blk["f_u"], mu_f, sd_f)
                    g_std = _standardise_apply(blk["g_i"], mu_g, sd_g)
                    alpha_v = predict_gate_alpha(mdl, base_method, f_std, g_std, blk["z_text"], blk["z_cf"], device)
                    if alpha_v.ndim == 1:
                        fused = alpha_v[:, None].astype(np.float32) * blk["z_text"] + (
                            1.0 - alpha_v[:, None].astype(np.float32)
                        ) * blk["z_cf"]
                    else:
                        fused = alpha_v.astype(np.float32) * blk["z_text"] + (
                            1.0 - alpha_v.astype(np.float32)
                        ) * blk["z_cf"]
                    r_f = pessimistic_rank_full(fused, blk["eligible_mask"], blk["pos_idx"])
                    nf, hf, _ = metrics_from_ranks(r_f)
                    r_s = pessimistic_rank_sampled(fused, blk["cand_idx"])
                    ns, _, _ = metrics_from_ranks(r_s)
                    oof_ndcg_full[rho][val_u] = nf
                    oof_hit_full[rho][val_u] = hf
                    oof_ndcg_s100[rho][val_u] = ns

            ensembles_by_cid[cid][seed] = seed_bundles
            for rho in RHOS:
                mnf = float(np.mean(oof_ndcg_full[rho]))
                mhf = float(np.mean(oof_hit_full[rho]))
                mns = float(np.mean(oof_ndcg_s100[rho]))
                cid_scores.append(mnf)
                val_rows.append(
                    {
                        "dataset": dataset,
                        "encoder": encoder,
                        "backbone": backbone,
                        "method": method,
                        "config_id": cid,
                        "params_json": params_str,
                        "rho": int(rho),
                        "seed": int(seed),
                        "val_ndcg10_full": round(mnf, 6),
                        "val_hit10_full": round(mhf, 6),
                        "val_ndcg10_sampled100": round(mns, 6),
                        "selected": "false",
                    }
                )
        scores_by_cid[cid] = float(np.mean(cid_scores))

    best_score = max(scores_by_cid.values())
    tied = [c for c in configs if best_score - scores_by_cid[int(c["config_id"])] <= TIE_TOL]
    tied.sort(key=lambda c: _learnable_tie_key(method, c))
    best_cfg = tied[0]
    best_cid = int(best_cfg["config_id"])

    for row in val_rows:
        if int(row["config_id"]) == best_cid:
            row["selected"] = "true"

    best_ens = ensembles_by_cid[best_cid]
    best_params = {k: v for k, v in best_cfg.items() if k != "config_id"}
    best_params["best_epochs_per_fold"] = [b["best_epoch"] for b in best_ens[seeds[0]]]
    best_params["val_ndcg10_full_avg"] = round(scores_by_cid[best_cid], 6)
    return best_params, best_ens, val_rows


def predict_ensemble_alpha(
    base_method: str,
    cfg: dict[str, Any],
    fold_bundles: list[dict[str, Any]],
    f_u: np.ndarray,
    g_i: np.ndarray,
    z_text: np.ndarray,
    z_cf: np.ndarray,
    device_str: str = "cuda",
) -> np.ndarray:
    """Average predicted alpha over the 5 cross-fitted fold models (Section 3.2 step 7)."""
    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    preds = []
    for bundle in fold_bundles:
        mdl = _instantiate_gate(base_method, cfg, device)
        mdl.load_state_dict(bundle["state_dict"])
        f_std = _standardise_apply(f_u, bundle["mu_f"], bundle["sd_f"])
        g_std = _standardise_apply(g_i, bundle["mu_g"], bundle["sd_g"])
        preds.append(predict_gate_alpha(mdl, base_method, f_std, g_std, z_text, z_cf, device))
    return np.mean(preds, axis=0)


def fit_gb_inner_holdout_gate(
    method: str,
    dataset: str,
    encoder: str,
    backbone: str,
    gb_train_cells: dict[tuple[int, int], dict[str, Any]],
    val_cells: dict[tuple[int, int], dict[str, Any]],
    seeds: tuple[int, ...],
    device_str: str = "cuda",
) -> tuple[dict[str, Any], dict[int, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Sensitivity G-B: train B14-B16 on inner-holdout training users, early-stop & select on val."""
    base_method = method.replace("_gb", "")
    device = torch.device(device_str if (device_str.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    configs = build_learnable_grid(method)

    val_rows: list[dict[str, Any]] = []
    scores_by_cid: dict[int, float] = {}
    bundles_by_cid: dict[int, dict[int, list[dict[str, Any]]]] = {}

    for cfg in configs:
        cid = int(cfg["config_id"])
        params_clean = {k: v for k, v in cfg.items() if k != "config_id"}
        params_str = json.dumps(params_clean, sort_keys=True)
        cid_scores: list[float] = []
        bundles_by_cid[cid] = {}

        for seed in seeds:
            f_list, zt_list, zc_list, gi_list, g_pool_list = [], [], [], [], []
            val_blocks = []
            for rho in RHOS:
                if (rho, seed) in gb_train_cells:
                    tc = gb_train_cells[(rho, seed)]
                    n_u = tc["f_u"].shape[0]
                    row_a = np.arange(n_u)[:, None]
                    cand = tc["cand_idx"]
                    f_list.append(tc["f_u"])
                    zt_list.append(tc["z_text"][row_a, cand])
                    zc_list.append(tc["z_cf"][row_a, cand])
                    g_pool_list.append(tc["g_i"])
                    if base_method == "attngate":
                        gi_list.append(tc["g_i"][cand])

                vc = val_cells[(rho, seed)]
                val_blocks.append(
                    {
                        "rho": rho,
                        "f_u": vc["f_u"],
                        "g_i": vc["g_i"],
                        "z_text": vc["z_text"],
                        "z_cf": vc["z_cf"],
                        "eligible_mask": vc["eligible_mask"],
                        "pos_idx": vc["pos_idx"],
                        "cand_idx": vc["cand_idx"],
                    }
                )
            tr_inst = {
                "f_u": np.concatenate(f_list, axis=0),
                "zt_cand": np.concatenate(zt_list, axis=0),
                "zc_cand": np.concatenate(zc_list, axis=0),
                "gi_cand": np.concatenate(gi_list, axis=0) if gi_list else np.empty((0, 0, 2), dtype=np.float32),
                "g_pool_samples": np.concatenate(g_pool_list, axis=0),
            }
            state_dict, mu_f, sd_f, mu_g, sd_g, best_ep, _ = _train_single_fold(
                base_method, cfg, tr_inst, {}, val_blocks, seed=int(seed) * 100 + cid, device=device
            )
            bundle = {
                "state_dict": state_dict,
                "mu_f": mu_f,
                "sd_f": sd_f,
                "mu_g": mu_g,
                "sd_g": sd_g,
                "best_epoch": int(best_ep),
            }
            bundles_by_cid[cid][seed] = [bundle]

            mdl = _instantiate_gate(base_method, cfg, device)
            mdl.load_state_dict(state_dict)
            for blk in val_blocks:
                rho = int(blk["rho"])
                f_std = _standardise_apply(blk["f_u"], mu_f, sd_f)
                g_std = _standardise_apply(blk["g_i"], mu_g, sd_g)
                alpha_v = predict_gate_alpha(mdl, base_method, f_std, g_std, blk["z_text"], blk["z_cf"], device)
                fused = (
                    alpha_v[:, None].astype(np.float32) * blk["z_text"]
                    + (1.0 - alpha_v[:, None].astype(np.float32)) * blk["z_cf"]
                    if alpha_v.ndim == 1
                    else alpha_v.astype(np.float32) * blk["z_text"]
                    + (1.0 - alpha_v.astype(np.float32)) * blk["z_cf"]
                )
                r_f = pessimistic_rank_full(fused, blk["eligible_mask"], blk["pos_idx"])
                nf, hf, _ = metrics_from_ranks(r_f)
                r_s = pessimistic_rank_sampled(fused, blk["cand_idx"])
                ns, _, _ = metrics_from_ranks(r_s)
                mnf = float(np.mean(nf))
                cid_scores.append(mnf)
                val_rows.append(
                    {
                        "dataset": dataset,
                        "encoder": encoder,
                        "backbone": backbone,
                        "method": method,
                        "config_id": cid,
                        "params_json": params_str,
                        "rho": rho,
                        "seed": int(seed),
                        "val_ndcg10_full": round(mnf, 6),
                        "val_hit10_full": round(float(np.mean(hf)), 6),
                        "val_ndcg10_sampled100": round(float(np.mean(ns)), 6),
                        "selected": "false",
                    }
                )
        scores_by_cid[cid] = float(np.mean(cid_scores))

    best_score = max(scores_by_cid.values())
    tied = [c for c in configs if best_score - scores_by_cid[int(c["config_id"])] <= TIE_TOL]
    tied.sort(key=lambda c: _learnable_tie_key(method, c))
    best_cfg = tied[0]
    best_cid = int(best_cfg["config_id"])
    for row in val_rows:
        if int(row["config_id"]) == best_cid:
            row["selected"] = "true"
    best_params = {k: v for k, v in best_cfg.items() if k != "config_id"}
    best_params["best_epoch_seed0"] = bundles_by_cid[best_cid][seeds[0]][0]["best_epoch"]
    best_params["val_ndcg10_full_avg"] = round(scores_by_cid[best_cid], 6)
    return best_params, bundles_by_cid[best_cid], val_rows
