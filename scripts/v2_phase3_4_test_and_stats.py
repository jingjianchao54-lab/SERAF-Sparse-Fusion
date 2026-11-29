#!/usr/bin/env python3
"""SERAF v2 Phase 3 & 4: Single locked test pass (enforcing LOCK_B.json) + full v2 stats & Claims Map.

Produces all Section 7.1 & 7.2 artefacts under outputs/seraf_v2/:
  - per_user_scores/{dataset}_{split}.csv.gz (all 4 categories, val & test)
  - reliability_per_user.csv.gz (with v2 extra columns + study,data_role)
  - test_access_log.csv
  - main_results_summary.csv (including pooled_new confirmatory rows)
  - holm_significance.csv (F1-v2, F2-v2a/b/c/floor, F3-v2, F4-v2, F5-v2, Replicates, Dev)
  - ablation_summary.csv (9 v2 ablations pooled_new + per category)
  - reliability_diagnostics.csv, reliability_bins.csv, stratified_gains.csv
  - hist1_split_diagnostics.csv (Section 6.2 & 7.2: n_u=1 split by pi_C=0 vs pi_C>0)
  - generalization_gap.csv, efficiency_profile.csv
  - claims_map_verdict.json (Section 6.3 automatic pre-registered decision)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import load_score_cache
from seraf.calibration import metrics_from_ranks, pessimistic_rank_full, pessimistic_rank_sampled
from seraf.constants import (
    ALL_SINGLE_CF_MODELS,
    BOOTSTRAP_B,
    BOOTSTRAP_SEED,
    METHOD_FAMILIES,
    METRICS,
    PLUG_IN_BACKBONES,
    RHOS,
    SEEDS,
    STATIC_W_GRID,
)
from seraf.fusion import apply_alpha_fusion, compute_fused_scores_and_alpha
from seraf.learnable_gates import count_trainable_params, predict_ensemble_alpha
from seraf.lock import record_test_access
from seraf.reliability import (
    build_learnable_item_features,
    build_learnable_user_features,
    reliability_from_npz,
)
from seraf.schema import PER_USER_SCORE_COLUMNS, SCHEMAS
from seraf.stats_eval import (
    bootstrap_auc_test,
    compute_spearman_oracle,
    page_trend_test_decreasing,
    paired_cluster_bootstrap,
    single_series_bootstrap_ci,
)
from seraf.v2_core import (
    DEV_DATASETS,
    NEW_CONFIRMATORY_DATASETS,
    V2_ABLATIONS,
    V2_METHOD_FAMILIES,
    calibrate_shrunk_zscore,
    compute_v2_alpha,
)
from seraf.v2_lock import verify_lock_b
from seraf.v2_stats import evaluate_claims_map, format_v2_holm_family, stratified_pooled_bootstrap

ALL_FAMILIES = {**METHOD_FAMILIES, **V2_METHOD_FAMILIES}
V2_REL_EXTRA_COLS = [
    "tau_T", "tau_C", "x_g", "sigma_tilde_T", "sigma_tilde_C",
    "alpha_seraf2_u", "alpha_density_static", "alpha_count_gate_g",
]


def _oracle_val_alpha(z_t: np.ndarray, z_c: np.ndarray, mask: np.ndarray, pos: np.ndarray) -> np.ndarray:
    n_u = z_t.shape[0]
    w_grid = np.asarray(STATIC_W_GRID, dtype=np.float64)
    mat = np.zeros((n_u, len(w_grid)), dtype=np.float64)
    for wi, w in enumerate(w_grid):
        ndcg, _, _ = metrics_from_ranks(pessimistic_rank_full(apply_alpha_fusion(z_t, z_c, float(w)), mask, pos))
        mat[:, wi] = ndcg
    best = np.max(mat, axis=1, keepdims=True)
    out = np.zeros(n_u, dtype=np.float64)
    for u in range(n_u):
        out[u] = float(np.median(w_grid[np.abs(mat[u] - best[u, 0]) <= 1e-12]))
    return out


def _append_rows(
    rows: list[dict[str, Any]],
    dataset: str,
    split: str,
    encoder: str,
    backbone: str,
    method: str,
    protocol: str,
    rho: int,
    seed: int,
    user_ids: list[str],
    pos_item_ids: list[str],
    n_hist: np.ndarray,
    ranks: np.ndarray,
    alpha_mean: np.ndarray | None,
    data_role: str,
) -> None:
    ndcg, hit, mrr = metrics_from_ranks(ranks)
    for i, uid in enumerate(user_ids):
        rows.append(
            {
                "dataset": dataset,
                "split": split,
                "encoder": encoder,
                "backbone": backbone,
                "method": method,
                "protocol": protocol,
                "rho": int(rho),
                "seed": int(seed),
                "user_id": uid,
                "n_hist": int(n_hist[i]),
                "pos_item_id": pos_item_ids[i],
                "rank_pos": int(ranks[i]),
                "ndcg10": round(float(ndcg[i]), 6),
                "hit10": int(hit[i]),
                "mrr10": round(float(mrr[i]), 6),
                "alpha_mean": "" if alpha_mean is None else round(float(alpha_mean[i]), 6),
                "empty_history": "true" if int(n_hist[i]) == 0 else "false",
                "study": "v2",
                "data_role": data_role,
            }
        )


def run_locked_test_pass(
    v1_dir: Path,
    v2_dir: Path,
    resolved: dict[str, Any],
    config_sha: str,
    device: str,
    rerun_reason: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sc_df = pd.read_csv(v2_dir / "calibration_scales.csv")
    sigma0_map = {(str(r.dataset), int(r.rho), int(r.seed), str(r.tower)): float(r.sigma0) for r in sc_df.itertuples()}
    gsd_map = json.loads((v2_dir / "global_sd_scales.json").read_text(encoding="utf-8"))
    fl_df = pd.read_csv(v2_dir / "floors.csv")
    floors_map = {
        (str(r.dataset), int(r.rho), int(r.seed)): {
            "c0": float(r.c0), "kappa0": float(r.kappa0), "tau_T": float(r.tau_T),
            "tau_C": float(r.tau_C), "dbar": float(r.dbar), "x_g": float(r.x_g),
        }
        for r in fl_df.itertuples()
    }

    primary_bb = "lightgcn"
    pu_dir = v2_dir / "per_user_scores"
    pu_dir.mkdir(parents=True, exist_ok=True)
    gates_dir = v2_dir / "fitted_gates"

    all_test_dfs: list[pd.DataFrame] = []
    all_val_dfs: list[pd.DataFrame] = []
    all_rel_rows: list[dict[str, Any]] = []

    for ds in ("all_beauty", "handmade", "appliances", "musical_instruments"):
        is_dev = ds in DEV_DATASETS
        role = "development" if is_dev else "confirmatory"
        src_root = v1_dir if is_dev else v2_dir
        meta_dir = src_root / "meta" / ds
        fusion_ds = resolved["fusion"][ds]["minilm"]
        selections_ds = resolved["selections"][ds]

        for split in ("val", "test"):
            print(f"[v2 Phase 3] Locked scoring dataset={ds} ({role}), split={split} ...")
            split_df = pd.read_csv(meta_dir / f"{split}_users.csv")
            user_ids = split_df["user_id"].astype(str).tolist()
            pos_item_ids = split_df["true_item"].astype(str).tolist()
            eligible_mask = np.load(meta_dir / f"eligible_mask_{split}.npy")
            pos_idx = np.load(meta_dir / f"pos_idx_{split}.npy")
            score_rows: list[dict[str, Any]] = []

            # 1. Single-signal models + best_single
            single_models = ["pop", "text"] + list(ALL_SINGLE_CF_MODELS)
            for rho in RHOS:
                best_sm = selections_ds["best_single"][str(rho)]
                for seed in SEEDS:
                    cdir = src_root / "caches" / ds / str(rho) / str(seed)
                    cand_idx = np.load(meta_dir / f"cand_sampled100_{split}_{seed}.npy")
                    rel_p = (
                        src_root / "caches" / ds / str(rho) / f"reliability_minilm_{split}.npz"
                        if is_dev
                        else src_root / "caches" / ds / str(rho) / str(seed) / f"reliability_minilm_{split}.npz"
                    )
                    rel_base = reliability_from_npz(rel_p)
                    pop_s, _, _ = load_score_cache(cdir / f"pop_{split}.npy")
                    empty_m = rel_base.n_hist == 0

                    cached_single: dict[str, np.ndarray] = {}
                    for m in single_models:
                        tag = "text_minilm" if m == "text" else m
                        p = cdir / f"{tag}_{split}.npy"
                        if not p.is_file():
                            continue
                        s, _, _ = load_score_cache(p)
                        if np.any(empty_m):
                            s = s.copy()
                            s[empty_m] = pop_s[empty_m]
                        cached_single[m] = s
                        enc_l = "minilm" if m == "text" else "none"
                        for proto in ("full", "sampled100"):
                            if split == "test":
                                record_test_access(v2_dir, config_sha, m, ds, enc_l, "none", rho, seed, proto, rerun_reason)
                            rks = pessimistic_rank_full(s, eligible_mask, pos_idx) if proto == "full" else pessimistic_rank_sampled(s, cand_idx)
                            _append_rows(score_rows, ds, split, enc_l, "none", m, proto, rho, seed, user_ids, pos_item_ids, rel_base.n_hist, rks, None, role)

                    if best_sm in cached_single:
                        for proto in ("full", "sampled100"):
                            if split == "test":
                                record_test_access(v2_dir, config_sha, "best_single", ds, "minilm", "none", rho, seed, proto, rerun_reason)
                            rks = pessimistic_rank_full(cached_single[best_sm], eligible_mask, pos_idx) if proto == "full" else pessimistic_rank_sampled(cached_single[best_sm], cand_idx)
                            _append_rows(score_rows, ds, split, "minilm", "none", "best_single", proto, rho, seed, user_ids, pos_item_ids, rel_base.n_hist, rks, None, role)

            # 2. All fitted fusion methods per backbone
            for bb, method_dict in fusion_ds.items():
                learnable_ens: dict[str, Any] = {}
                for lm in ("lingate", "mlpgate", "attngate"):
                    pt_p = gates_dir / f"{ds}_minilm_{bb}_{lm}.pt"
                    if lm in method_dict and pt_p.is_file():
                        learnable_ens[lm] = torch.load(pt_p, map_location="cpu", weights_only=False)

                for rho in RHOS:
                    for seed in SEEDS:
                        cdir = src_root / "caches" / ds / str(rho) / str(seed)
                        cand_idx = np.load(meta_dir / f"cand_sampled100_{split}_{seed}.npy")
                        raw_t, _, _ = load_score_cache(cdir / f"text_minilm_{split}.npy")
                        raw_c, _, _ = load_score_cache(cdir / f"{bb}_{split}.npy")
                        pop_s, _, _ = load_score_cache(cdir / f"pop_{split}.npy")
                        rel_p = (
                            src_root / "caches" / ds / str(rho) / f"reliability_minilm_{split}.npz"
                            if is_dev
                            else src_root / "caches" / ds / str(rho) / str(seed) / f"reliability_minilm_{split}.npz"
                        )
                        rel = reliability_from_npz(rel_p)
                        floors = floors_map[(ds, rho, seed)]
                        empty_m = rel.n_hist == 0

                        s0_t = sigma0_map[(ds, rho, seed, "text")]
                        s0_c = sigma0_map[(ds, rho, seed, bb)]
                        gsd_t = float(gsd_map[f"{ds}:{rho}:{seed}:text"])
                        gsd_c = float(gsd_map[f"{ds}:{rho}:{seed}:{bb}"])

                        zt_sh, std_t, gap_t, sig_tilde_t = calibrate_shrunk_zscore(raw_t, eligible_mask, s0_t, "shrunk_z")
                        zc_sh, std_c, gap_c, sig_tilde_c = calibrate_shrunk_zscore(raw_c, eligible_mask, s0_c, "shrunk_z")
                        zt_v1, _, _, _ = calibrate_shrunk_zscore(raw_t, eligible_mask, 0.0, "v1_z")
                        zc_v1, _, _, _ = calibrate_shrunk_zscore(raw_c, eligible_mask, 0.0, "v1_z")
                        zt_gs, _, _, _ = calibrate_shrunk_zscore(raw_t, eligible_mask, 0.0, "global_sd", global_sd=gsd_t)
                        zc_gs, _, _, _ = calibrate_shrunk_zscore(raw_c, eligible_mask, 0.0, "global_sd", global_sd=gsd_c)

                        f_u = build_learnable_user_features(rel, std_t, std_c, gap_t, gap_c)
                        g_i = build_learnable_item_features(rel)

                        alpha_track: dict[str, np.ndarray] = {}
                        lm_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

                        for m_name, m_params in method_dict.items():
                            if m_name in learnable_ens:
                                a_pred = predict_ensemble_alpha(m_name, m_params, learnable_ens[m_name][seed], f_u, g_i, zt_sh, zc_sh, device_str=device)
                                fused = apply_alpha_fusion(zt_sh, zc_sh, a_pred)
                                a_mean = (
                                    np.array([float(np.mean(a_pred[u, eligible_mask[u]])) for u in range(a_pred.shape[0])], dtype=np.float64)
                                    if a_pred.ndim == 2
                                    else a_pred.astype(np.float64)
                                )
                                lm_cache[m_name] = (fused, a_mean)
                            elif m_name.startswith("seraf2_") or m_name in {"density_static", "count_gate_g"}:
                                zt_use, zc_use = (zt_v1, zc_v1) if m_name == "seraf2_F3a" else ((zt_gs, zc_gs) if m_name == "seraf2_F3b" else (zt_sh, zc_sh))
                                a_pred = compute_v2_alpha(m_name, m_params, rel, floors)
                                fused = apply_alpha_fusion(zt_use, zc_use, a_pred)
                                a_mean = (
                                    np.array([float(np.mean(a_pred[u, eligible_mask[u]])) for u in range(a_pred.shape[0])], dtype=np.float64)
                                    if a_pred.ndim == 2
                                    else a_pred.astype(np.float64)
                                )
                            else:
                                cfg = m_params[str(rho)] if m_name == "static_rho" else m_params
                                fused, a_mean = compute_fused_scores_and_alpha(m_name, cfg, zt_sh, zc_sh, raw_t, raw_c, eligible_mask, rel)

                            if np.any(empty_m):
                                fused = fused.copy()
                                fused[empty_m] = pop_s[empty_m]
                            if a_mean is not None:
                                alpha_track[m_name] = a_mean

                            for proto in ("full", "sampled100"):
                                if split == "test":
                                    record_test_access(v2_dir, config_sha, m_name, ds, "minilm", bb, rho, seed, proto, rerun_reason)
                                rks = pessimistic_rank_full(fused, eligible_mask, pos_idx) if proto == "full" else pessimistic_rank_sampled(fused, cand_idx)
                                _append_rows(score_rows, ds, split, "minilm", bb, m_name, proto, rho, seed, user_ids, pos_item_ids, rel.n_hist, rks, a_mean, role)

                        # best_learnable alias
                        if bb in selections_ds.get("best_learnable", {}):
                            chosen_lm = selections_ds["best_learnable"][bb]
                            if chosen_lm in lm_cache:
                                fused_bl, a_bl = lm_cache[chosen_lm]
                                for proto in ("full", "sampled100"):
                                    if split == "test":
                                        record_test_access(v2_dir, config_sha, "best_learnable", ds, "minilm", bb, rho, seed, proto, rerun_reason)
                                    rks = pessimistic_rank_full(fused_bl, eligible_mask, pos_idx) if proto == "full" else pessimistic_rank_sampled(fused_bl, cand_idx)
                                    _append_rows(score_rows, ds, split, "minilm", bb, "best_learnable", proto, rho, seed, user_ids, pos_item_ids, rel.n_hist, rks, a_bl, role)

                        # reliability_per_user rows for primary backbone
                        if bb == primary_bb:
                            rank_t = pessimistic_rank_full(raw_t, eligible_mask, pos_idx)
                            rank_c = pessimistic_rank_full(raw_c, eligible_mask, pos_idx)
                            oracle_v = _oracle_val_alpha(zt_sh, zc_sh, eligible_mask, pos_idx) if split == "val" else None
                            for i, uid in enumerate(user_ids):
                                rt_i, rc_i = int(rank_t[i]), int(rank_c[i])
                                tw = 1 if rt_i < rc_i else (0 if rt_i > rc_i else 0.5)
                                all_rel_rows.append(
                                    {
                                        "dataset": ds, "split": split, "rho": int(rho), "seed": int(seed),
                                        "encoder": "minilm", "backbone": bb, "user_id": uid,
                                        "n_hist": int(rel.n_hist[i]), "m_sem": round(float(rel.m_sem[i]), 6),
                                        "coverage_mean": round(float(rel.coverage_mean[i]), 6),
                                        "pair_mass": round(float(rel.pair_mass[i]), 6),
                                        "coherence_raw": round(float(rel.coherence_raw[i]), 6),
                                        "coherence_shrunk": round(float(rel.coherence_shrunk[i]), 6),
                                        "kappa": round(float(rel.kappa[i]), 6), "pi_T": round(float(rel.pi_T[i]), 6),
                                        "m_collab": round(float(rel.m_collab[i]), 6), "pi_C": round(float(rel.pi_C[i]), 6),
                                        "frac_cold_hist": round(float(rel.frac_cold_hist[i]), 6),
                                        "delta_log": round(float(rel.delta_log[i]), 6), "r_u": round(float(rel.r_u[i]), 6),
                                        "alpha_seraf_u": round(float(alpha_track["seraf_u"][i]), 6),
                                        "alpha_count_gate": round(float(alpha_track["count_gate"][i]), 6),
                                        "alpha_static_g": round(float(alpha_track["static_g"][i]), 6),
                                        "alpha_lingate": round(float(alpha_track["lingate"][i]), 6),
                                        "alpha_mlpgate": round(float(alpha_track["mlpgate"][i]), 6),
                                        "alpha_attngate_mean": round(float(alpha_track["attngate"][i]), 6),
                                        "rank_text": rt_i, "rank_cf": rc_i, "text_wins": tw,
                                        "alpha_oracle_val": "" if oracle_v is None else round(float(oracle_v[i]), 6),
                                        "tau_T": round(float(floors["tau_T"]), 6),
                                        "tau_C": round(float(floors["tau_C"]), 6),
                                        "x_g": round(float(floors["x_g"]), 6),
                                        "sigma_tilde_T": round(float(sig_tilde_t[i]), 6),
                                        "sigma_tilde_C": round(float(sig_tilde_c[i]), 6),
                                        "alpha_seraf2_u": round(float(alpha_track["seraf2_u"][i]), 6),
                                        "alpha_density_static": round(float(alpha_track["density_static"][i]), 6),
                                        "alpha_count_gate_g": round(float(alpha_track["count_gate_g"][i]), 6),
                                        "study": "v2", "data_role": role,
                                    }
                                )

            cols = PER_USER_SCORE_COLUMNS + ["study", "data_role"]
            df_sp = pd.DataFrame(score_rows, columns=cols)
            out_gz = pu_dir / f"{ds}_{split}.csv.gz"
            df_sp.to_csv(out_gz, index=False, compression="gzip")
            print(f"  -> wrote {out_gz} ({len(df_sp):,} rows)")
            if split == "test":
                all_test_dfs.append(df_sp)
            else:
                all_val_dfs.append(df_sp)

    rel_cols = SCHEMAS["reliability_per_user.csv.gz"] + V2_REL_EXTRA_COLS + ["study", "data_role"]
    rel_df = pd.DataFrame(all_rel_rows, columns=rel_cols)
    rel_df.to_csv(v2_dir / "reliability_per_user.csv.gz", index=False, compression="gzip")

    # Section 7.1: append study, data_role to test_access_log.csv
    tal_path = v2_dir / "test_access_log.csv"
    if tal_path.is_file():
        tal_df = pd.read_csv(tal_path, dtype=str, keep_default_na=False)
        if "study" not in tal_df.columns:
            tal_df["study"] = "v2"
            tal_df["data_role"] = tal_df["dataset"].map(
                lambda d: "development" if d in DEV_DATASETS else "confirmatory"
            )
            tal_df.to_csv(tal_path, index=False)

    return pd.concat(all_val_dfs, ignore_index=True), pd.concat(all_test_dfs, ignore_index=True), rel_df


def run_v2_stats_and_profile(
    v1_dir: Path,
    v2_dir: Path,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rel_df: pd.DataFrame,
    resolved: dict[str, Any],
) -> None:
    primary_bb = "lightgcn"

    # Pre-index per-user mean Series by (ds, bb, method, proto, rho, metric) for instant lookups!
    print("[v2 Phase 4] Pre-indexing per-user means for fast stratified bootstrap ...")
    # Build fast lookup dicts for both per-rho and avg
    user_cache: dict[tuple[str, str, str, str, str, str], tuple[pd.Series, pd.Series]] = {}
    for (ds, bb, m, proto), grp in test_df.groupby(["dataset", "backbone", "method", "protocol"], sort=False):
        for metric in METRICS:
            ua_avg = grp.groupby("user_id")[metric].mean()
            sa_avg = grp.groupby("seed")[metric].mean()
            user_cache[(ds, bb, m, proto, "avg", metric)] = (ua_avg, sa_avg)
        for rho, rgrp in grp.groupby("rho", sort=False):
            for metric in METRICS:
                ua_r = rgrp.groupby("user_id")[metric].mean()
                sa_r = rgrp.groupby("seed")[metric].mean()
                user_cache[(ds, bb, m, proto, str(int(rho)), metric)] = (ua_r, sa_r)

    def _get_pair(ds: str, bb_a: str, m_a: str, bb_b: str, m_b: str, proto: str, rho: str, metric: str) -> tuple[np.ndarray, np.ndarray, int]:
        ka = (ds, bb_a, m_a, proto, rho, metric)
        kb = (ds, bb_b, m_b, proto, rho, metric)
        if ka not in user_cache or kb not in user_cache:
            return np.array([]), np.array([]), 0
        ua, sa = user_cache[ka]
        ub, sb = user_cache[kb]
        common = ua.index.intersection(ub.index).sort_values()
        cs = sa.index.intersection(sb.index)
        sgt = int(sum(1 for s in cs if float(sa.loc[s]) > float(sb.loc[s])))
        return ua.loc[common].to_numpy(dtype=np.float64), ub.loc[common].to_numpy(dtype=np.float64), sgt

    def _pooled_row(fam: str, hid: str, bb_a: str, m_a: str, bb_b: str, m_b: str, proto: str, rho: str, metric: str, ttype: str) -> dict[str, Any]:
        a1, b1, s1 = _get_pair("appliances", bb_a, m_a, bb_b, m_b, proto, rho, metric)
        a2, b2, s2 = _get_pair("musical_instruments", bb_a, m_a, bb_b, m_b, proto, rho, metric)
        bt = stratified_pooled_bootstrap(a1, b1, a2, b2, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        return {
            "family_id": fam, "hypothesis_id": hid, "dataset": "pooled_new", "encoder": "minilm",
            "backbone": bb_a, "protocol": proto, "rho": rho, "metric": metric,
            "method_a": m_a, "method_b": m_b, "test_type": ttype,
            "mean_a": round(bt["mean_a"], 6), "mean_b": round(bt["mean_b"], 6),
            "delta": round(bt["delta"], 6), "rel_delta_pct": round(bt["rel_delta_pct"], 6),
            "ci_low": round(bt["ci_low"], 6), "ci_high": round(bt["ci_high"], 6),
            "p_raw": round(bt["p_ni_raw"] if ttype == "noninferiority" else bt["p_raw"], 6),
            "holm_rank": 0, "holm_threshold": 0.0, "p_holm": 1.0, "reject": "false",
            "ni_margin": round(bt["ni_margin"], 6) if ttype == "noninferiority" else "",
            "ni_lower_bound": round(bt["ni_lower_bound"], 6) if ttype == "noninferiority" else "",
            "ni_pass": "false", "_ni_pass_raw": bt["ni_pass_raw"],
            "seeds_a_gt_b": min(s1, s2), "n_users": bt["n_users"], "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
        }

    def _single_ds_row(fam: str, hid: str, ds: str, bb_a: str, m_a: str, bb_b: str, m_b: str, proto: str, rho: str, metric: str, ttype: str) -> dict[str, Any]:
        a, b, sgt = _get_pair(ds, bb_a, m_a, bb_b, m_b, proto, rho, metric)
        bt = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        return {
            "family_id": fam, "hypothesis_id": hid, "dataset": ds, "encoder": "minilm",
            "backbone": bb_a, "protocol": proto, "rho": rho, "metric": metric,
            "method_a": m_a, "method_b": m_b, "test_type": ttype,
            "mean_a": round(bt["mean_a"], 6), "mean_b": round(bt["mean_b"], 6),
            "delta": round(bt["delta"], 6), "rel_delta_pct": round(bt["rel_delta_pct"], 6),
            "ci_low": round(bt["ci_low"], 6), "ci_high": round(bt["ci_high"], 6),
            "p_raw": round(bt["p_ni_raw"] if ttype == "noninferiority" else bt["p_raw"], 6),
            "holm_rank": 0, "holm_threshold": 0.0, "p_holm": 1.0, "reject": "false",
            "ni_margin": round(bt["ni_margin"], 6) if ttype == "noninferiority" else "",
            "ni_lower_bound": round(bt["ni_lower_bound"], 6) if ttype == "noninferiority" else "",
            "ni_pass": "false", "_ni_pass_raw": bt["ni_pass_raw"],
            "seeds_a_gt_b": sgt, "n_users": bt["n_users"], "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
        }

    # 1. main_results_summary.csv (4 categories + pooled_new)
    print("[v2 Phase 4] 1/7 Building main_results_summary.csv ...")
    main_rows: list[dict[str, Any]] = []
    for (ds, enc, bb, m, proto, role), grp in test_df.groupby(["dataset", "encoder", "backbone", "method", "protocol", "data_role"], sort=True):
        fam = ALL_FAMILIES.get(str(m), "closed_form_gate")
        n_seeds = int(grp["seed"].nunique())
        for rho_label in [str(r) for r in RHOS] + ["avg"]:
            sub = grp if rho_label == "avg" else grp[grp["rho"] == int(rho_label)]
            n_u = int(sub["user_id"].nunique())
            n_emp = int(sub.groupby("user_id")["empty_history"].apply(lambda s: (s == "true").any()).sum())
            for metric in METRICS:
                u_m = sub.groupby("user_id")[metric].mean().to_numpy(dtype=np.float64)
                s_m = sub.groupby("seed")[metric].mean().to_numpy(dtype=np.float64)
                sd_s = float(np.std(s_m, ddof=1)) if s_m.size > 1 else 0.0
                mv, lo, hi = single_series_bootstrap_ci(u_m, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                main_rows.append(
                    {
                        "dataset": ds, "encoder": enc, "backbone": bb, "method": m, "method_family": fam,
                        "protocol": proto, "rho": rho_label, "metric": metric,
                        "mean": round(mv, 6), "sd_over_seeds": round(sd_s, 6),
                        "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                        "n_users": n_u, "n_empty_history": n_emp, "n_seeds": n_seeds,
                        "study": "v2", "data_role": role,
                    }
                )
    # Add pooled_new summary rows (equal category weights) for full/sampled100 avg & per-rho
    conf_methods = sorted(set(test_df[test_df["dataset"] == "appliances"][["encoder", "backbone", "method"]].itertuples(index=False, name=None)))
    for enc, bb, m in conf_methods:
        fam = ALL_FAMILIES.get(str(m), "closed_form_gate")
        for proto in ("full", "sampled100"):
            for rho_label in [str(r) for r in RHOS] + ["avg"]:
                for metric in METRICS:
                    k1 = ("appliances", bb, m, proto, rho_label, metric)
                    k2 = ("musical_instruments", bb, m, proto, rho_label, metric)
                    if k1 not in user_cache or k2 not in user_cache:
                        continue
                    u1 = user_cache[k1][0].to_numpy(dtype=np.float64)
                    u2 = user_cache[k2][0].to_numpy(dtype=np.float64)
                    # Stratified bootstrap CI for single pooled mean
                    bt0 = stratified_pooled_bootstrap(u1, np.zeros_like(u1), u2, np.zeros_like(u2), n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                    s1 = user_cache[k1][1].to_numpy(dtype=np.float64)
                    s2 = user_cache[k2][1].to_numpy(dtype=np.float64)
                    s_pool = 0.5 * (s1 + s2)
                    sd_s = float(np.std(s_pool, ddof=1)) if s_pool.size > 1 else 0.0
                    main_rows.append(
                        {
                            "dataset": "pooled_new", "encoder": enc, "backbone": bb, "method": m, "method_family": fam,
                            "protocol": proto, "rho": rho_label, "metric": metric,
                            "mean": round(bt0["mean_a"], 6), "sd_over_seeds": round(sd_s, 6),
                            "ci_low": round(bt0["ci_low"], 6), "ci_high": round(bt0["ci_high"], 6),
                            "n_users": bt0["n_users"], "n_empty_history": 0, "n_seeds": 5,
                            "study": "v2", "data_role": "confirmatory",
                        }
                    )
    pd.DataFrame(main_rows, columns=SCHEMAS["main_results_summary.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "main_results_summary.csv", index=False
    )

    # 2. All Holm-Bonferroni families (Section 6.1 & 6.2)
    print("[v2 Phase 4] 2/7 Running F1-v2 (5 confirmatory tests) and all secondary families ...")
    all_holm: list[dict[str, Any]] = []

    # ---- F1-v2 (5 confirmatory tests, pooled_new, Holm across all 5 at FWER 0.05)
    f1_specs = [
        ("F1.1", primary_bb, "static_g", "superiority"),
        ("F1.2", "none", "best_single", "superiority"),
        ("F1.3", primary_bb, "density_static", "superiority"),
        ("F1.4", primary_bb, "count_gate_g", "superiority"),
        ("F1.5", primary_bb, "best_learnable", "noninferiority"),
    ]
    f1_raw = [_pooled_row("F1-v2", hid, primary_bb, "seraf2_u", cbb, cm, "full", "avg", "ndcg10", tt) for hid, cbb, cm, tt in f1_specs]
    f1_holm = format_v2_holm_family(f1_raw, data_role="confirmatory")
    all_holm.extend(f1_holm)

    # Pre-registered Claims Map Verdict (Section 6.3)
    verdict = evaluate_claims_map(f1_holm)
    (v2_dir / "claims_map_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"  [CLAIMS MAP VERDICT] {verdict['claims_map_tier']} -> {verdict['permitted_title']}")

    # ---- F2-v2a: F1 per new category (10 tests)
    f2a = [
        _single_ds_row("F2-v2a", hid, ds, primary_bb, "seraf2_u", cbb, cm, "full", "avg", "ndcg10", tt)
        for ds in ("appliances", "musical_instruments")
        for hid, cbb, cm, tt in f1_specs
    ]
    all_holm.extend(format_v2_holm_family(f2a, data_role="confirmatory"))

    # ---- F2-v2b: seraf2_u vs seraf_u (v1 formula), pooled (1 test)
    f2b = [_pooled_row("F2-v2b", "v2_vs_v1", primary_bb, "seraf2_u", primary_bb, "seraf_u", "full", "avg", "ndcg10", "superiority")]
    all_holm.extend(format_v2_holm_family(f2b, data_role="confirmatory"))

    # ---- F2-v2c: per-rho pooled vs density_static and count_gate_g (10 tests)
    f2c = [
        _pooled_row("F2-v2c", f"rho_{rho}", primary_bb, "seraf2_u", primary_bb, cm, "full", str(rho), "ndcg10", "superiority")
        for rho in RHOS
        for cm in ("density_static", "count_gate_g")
    ]
    all_holm.extend(format_v2_holm_family(f2c, data_role="confirmatory"))

    # ---- F2-v2-floor: NI vs best_single at each rho, pooled (5 tests)
    f2fl = [
        _pooled_row("F2-v2-floor", f"floor_{rho}", primary_bb, "seraf2_u", "none", "best_single", "full", str(rho), "ndcg10", "noninferiority")
        for rho in RHOS
    ]
    all_holm.extend(format_v2_holm_family(f2fl, data_role="confirmatory"))

    # ---- F3-v2: 9 ablations vs seraf2_u, pooled (9 tests)
    f3_raw = [
        _pooled_row("F3-v2", "H2a-v2" if m_ab == "seraf2_A1" else m_ab, primary_bb, m_ab, primary_bb, "seraf2_u", "full", "avg", "ndcg10", "superiority")
        for m_ab, _desc in V2_ABLATIONS
    ]
    f3_holm = format_v2_holm_family(f3_raw, data_role="confirmatory")
    all_holm.extend(f3_holm)
    f3_lookup = {r["method_a"]: r for r in f3_holm}

    # ---- F5-v2: seraf2_u vs static_g and density_static for itemcf, ease, gfcf, pooled (6 tests)
    f5_raw = [
        _pooled_row("F5-v2", f"plug_{bb}_{cm}", bb, "seraf2_u", bb, cm, "full", "avg", "ndcg10", "superiority")
        for bb in ("itemcf", "ease", "gfcf")
        for cm in ("static_g", "density_static")
    ]
    all_holm.extend(format_v2_holm_family(f5_raw, data_role="confirmatory"))

    # ---- Replicates: Hit@10 (full) & sampled100 (ndcg10) versions of F1-v2 (5 + 5)
    for proto, met, fid in (("full", "hit10", "F1-v2-hit10"), ("sampled100", "ndcg10", "F1-v2-sampled100")):
        rep = [_pooled_row(fid, hid, primary_bb, "seraf2_u", cbb, cm, proto, "avg", met, tt) for hid, cbb, cm, tt in f1_specs]
        all_holm.extend(format_v2_holm_family(rep, data_role="confirmatory"))

    # ---- Development replication (all_beauty, handmade — labelled data_role='development', no confirmatory weight)
    dev_f1 = [
        _single_ds_row("Dev-F1", hid, ds, primary_bb, "seraf2_u", cbb, cm, "full", "avg", "ndcg10", tt)
        for ds in ("all_beauty", "handmade")
        for hid, cbb, cm, tt in f1_specs
    ]
    all_holm.extend(format_v2_holm_family(dev_f1, data_role="development"))
    dev_v2v1 = [
        _single_ds_row("Dev-v2v1", "v2_vs_v1", ds, primary_bb, "seraf2_u", primary_bb, "seraf_u", "full", "avg", "ndcg10", "superiority")
        for ds in ("all_beauty", "handmade")
    ]
    all_holm.extend(format_v2_holm_family(dev_v2v1, data_role="development"))

    # 3. ablation_summary.csv (pooled_new + each dataset)
    print("[v2 Phase 4] 3/7 Building ablation_summary.csv ...")
    ab_rows: list[dict[str, Any]] = []
    ab_list = [("seraf2_u", "full SERAF v2")] + V2_ABLATIONS + [("seraf2_p", "pair-level SERAF2-P"), ("seraf_u", "v1 formula under v2 calibration")]
    for m_var, desc in ab_list:
        # Pooled new row (rho=avg)
        a1, b1, _ = _get_pair("appliances", primary_bb, m_var, primary_bb, "seraf2_u", "full", "avg", "ndcg10")
        a2, b2, _ = _get_pair("musical_instruments", primary_bb, m_var, primary_bb, "seraf2_u", "full", "avg", "ndcg10")
        bt_m = stratified_pooled_bootstrap(a1, np.zeros_like(a1), a2, np.zeros_like(a2), n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        if m_var == "seraf2_u":
            dv, dlo, dhi, ph, rej = 0.0, 0.0, 0.0, "", ""
        else:
            bt_d = stratified_pooled_bootstrap(a1, b1, a2, b2, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            dv, dlo, dhi = round(bt_d["delta"], 6), round(bt_d["ci_low"], 6), round(bt_d["ci_high"], 6)
            ph = f3_lookup[m_var]["p_holm"] if m_var in f3_lookup else ""
            rej = f3_lookup[m_var]["reject"] if m_var in f3_lookup else ""
        ab_rows.append(
            {
                "dataset": "pooled_new", "encoder": "minilm", "backbone": primary_bb, "protocol": "full",
                "variant_id": m_var, "method": m_var, "variant_desc": desc, "rho": "avg", "metric": "ndcg10",
                "mean": round(bt_m["mean_a"], 6), "ci_low": round(bt_m["ci_low"], 6), "ci_high": round(bt_m["ci_high"], 6),
                "delta_vs_full": dv, "delta_ci_low": dlo, "delta_ci_high": dhi,
                "p_holm": ph, "reject": rej, "selected_params_json": "{}",
                "study": "v2", "data_role": "confirmatory",
            }
        )
        # Per-dataset rows
        for ds in ("all_beauty", "handmade", "appliances", "musical_instruments"):
            role = "development" if ds in DEV_DATASETS else "confirmatory"
            a, b, _ = _get_pair(ds, primary_bb, m_var, primary_bb, "seraf2_u", "full", "avg", "ndcg10")
            if a.size == 0:
                continue
            mv, lo, hi = single_series_bootstrap_ci(a, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            sel_p = resolved["fusion"][ds]["minilm"][primary_bb].get(m_var, {})
            if m_var == "seraf2_u":
                dv, dlo, dhi = 0.0, 0.0, 0.0
            else:
                bt_d = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                dv, dlo, dhi = round(bt_d["delta"], 6), round(bt_d["ci_low"], 6), round(bt_d["ci_high"], 6)
            ab_rows.append(
                {
                    "dataset": ds, "encoder": "minilm", "backbone": primary_bb, "protocol": "full",
                    "variant_id": m_var, "method": m_var, "variant_desc": desc, "rho": "avg", "metric": "ndcg10",
                    "mean": round(mv, 6), "ci_low": round(lo, 6), "ci_high": round(hi, 6),
                    "delta_vs_full": dv, "delta_ci_low": dlo, "delta_ci_high": dhi,
                    "p_holm": "", "reject": "", "selected_params_json": json.dumps(sel_p, sort_keys=True),
                    "study": "v2", "data_role": role,
                }
            )
    pd.DataFrame(ab_rows, columns=SCHEMAS["ablation_summary.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "ablation_summary.csv", index=False
    )

    # 4. F4-v2 + reliability_diagnostics.csv + reliability_bins.csv + stratified_gains.csv
    print("[v2 Phase 4] 4/7 Running F4-v2 calibration/trend tests & reliability diagnostics ...")
    f4_conf_raw: list[dict[str, Any]] = []
    f4_dev_raw: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    gate_cols = {
        "seraf2_u": "alpha_seraf2_u",
        "density_static": "alpha_density_static",
        "count_gate_g": "alpha_count_gate_g",
        "seraf_u": "alpha_seraf_u",
        "count_gate": "alpha_count_gate",
        "lingate": "alpha_lingate",
        "mlpgate": "alpha_mlpgate",
        "attngate": "alpha_attngate_mean",
    }
    edges = np.linspace(0.0, 1.0, 11)
    for ds in ("all_beauty", "handmade", "appliances", "musical_instruments"):
        role = "development" if ds in DEV_DATASETS else "confirmatory"
        rt = rel_df[(rel_df["dataset"] == ds) & (rel_df["split"] == "test")]
        rv = rel_df[(rel_df["dataset"] == ds) & (rel_df["split"] == "val")]
        if rt.empty:
            continue
        for rho in RHOS:
            rtr = rt[rt["rho"] == rho]
            rvr = rv[rv["rho"] == rho]
            tw_r = rtr["text_wins"].to_numpy(dtype=np.float64)
            pi0 = rtr["pi_C"].to_numpy(dtype=np.float64) <= 1e-12
            for gm, col in gate_cols.items():
                vals = rtr[col].to_numpy(dtype=np.float64)
                auc_r = bootstrap_auc_test(vals, tw_r, n_boot=2000, seed=BOOTSTRAP_SEED)
                sp_o = compute_spearman_oracle(rvr[col].to_numpy(dtype=np.float64), rvr["alpha_oracle_val"].to_numpy(dtype=np.float64))
                diag_rows.append(
                    {
                        "dataset": ds, "encoder": "minilm", "backbone": primary_bb, "rho": str(int(rho)),
                        "gate_method": gm, "alpha_mean": round(float(np.mean(vals)), 6),
                        "alpha_median": round(float(np.median(vals)), 6),
                        "alpha_q25": round(float(np.percentile(vals, 25)), 6),
                        "alpha_q75": round(float(np.percentile(vals, 75)), 6),
                        "frac_pi_C_zero": round(float(np.mean(pi0)), 6),
                        "alpha_mean_pi_C_zero": round(float(np.mean(vals[pi0])), 6) if np.any(pi0) else 0.0,
                        "auc_textwin": round(auc_r["auc_a"], 6), "auc_ci_low": round(auc_r["ci_low"], 6),
                        "auc_ci_high": round(auc_r["ci_high"], 6), "n_ties_excluded": auc_r["n_ties"],
                        "spearman_oracle_val": round(sp_o, 6), "page_L": "", "page_p": "",
                        "study": "v2", "data_role": role,
                    }
                )
        # rho = all
        tw_all = rt["text_wins"].to_numpy(dtype=np.float64)
        pi0_all = rt["pi_C"].to_numpy(dtype=np.float64) <= 1e-12
        for gm, col in gate_cols.items():
            piv = rt.groupby(["user_id", "rho"])[col].mean().unstack().dropna()
            piv = piv[[r for r in RHOS if r in piv.columns]]
            page_L, page_p = page_trend_test_decreasing(piv.to_numpy(dtype=np.float64))
            vals = rt[col].to_numpy(dtype=np.float64)
            sb = rt["alpha_count_gate_g"].to_numpy(dtype=np.float64) if gm == "seraf2_u" else None
            auc_a = bootstrap_auc_test(vals, tw_all, scores_b=sb, n_boot=BOOTSTRAP_B if gm == "seraf2_u" else 2000, seed=BOOTSTRAP_SEED)
            sp_o = compute_spearman_oracle(rv[col].to_numpy(dtype=np.float64), rv["alpha_oracle_val"].to_numpy(dtype=np.float64))
            diag_rows.append(
                {
                    "dataset": ds, "encoder": "minilm", "backbone": primary_bb, "rho": "all",
                    "gate_method": gm, "alpha_mean": round(float(np.mean(vals)), 6),
                    "alpha_median": round(float(np.median(vals)), 6),
                    "alpha_q25": round(float(np.percentile(vals, 25)), 6),
                    "alpha_q75": round(float(np.percentile(vals, 75)), 6),
                    "frac_pi_C_zero": round(float(np.mean(pi0_all)), 6),
                    "alpha_mean_pi_C_zero": round(float(np.mean(vals[pi0_all])), 6) if np.any(pi0_all) else 0.0,
                    "auc_textwin": round(auc_a["auc_a"], 6), "auc_ci_low": round(auc_a["ci_low"], 6),
                    "auc_ci_high": round(auc_a["ci_high"], 6), "n_ties_excluded": auc_a["n_ties"],
                    "spearman_oracle_val": round(sp_o, 6), "page_L": round(page_L, 6), "page_p": round(page_p, 6),
                    "study": "v2", "data_role": role,
                }
            )
            if gm == "seraf2_u":
                tgt_list = f4_conf_raw if role == "confirmatory" else f4_dev_raw
                fam_id = "F4-v2" if role == "confirmatory" else "Dev-F4"
                tgt_list.append(
                    {
                        "family_id": fam_id, "hypothesis_id": "H3a-v2", "dataset": ds, "encoder": "minilm",
                        "backbone": primary_bb, "protocol": "full", "rho": "all", "metric": "alpha_trend",
                        "method_a": "seraf2_u", "method_b": "seraf2_u", "test_type": "trend",
                        "mean_a": round(float(piv[10].mean()), 6), "mean_b": round(float(piv[100].mean()), 6),
                        "delta": round(float(piv[10].mean() - piv[100].mean()), 6), "rel_delta_pct": 0.0,
                        "ci_low": "", "ci_high": "", "p_raw": round(page_p, 6), "holm_rank": 0, "holm_threshold": 0.0,
                        "p_holm": 1.0, "reject": "false", "ni_margin": "", "ni_lower_bound": "", "ni_pass": "",
                        "seeds_a_gt_b": 5, "n_users": int(len(piv)), "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
                    }
                )
                tgt_list.append(
                    {
                        "family_id": fam_id, "hypothesis_id": "H3b-v2", "dataset": ds, "encoder": "minilm",
                        "backbone": primary_bb, "protocol": "full", "rho": "all", "metric": "auc_textwin",
                        "method_a": "seraf2_u", "method_b": "density_static", "test_type": "auc",
                        "mean_a": round(auc_a["auc_a"], 6), "mean_b": 0.5,
                        "delta": round(auc_a["auc_a"] - 0.5, 6), "rel_delta_pct": round(200.0 * (auc_a["auc_a"] - 0.5), 6),
                        "ci_low": round(auc_a["ci_low"], 6), "ci_high": round(auc_a["ci_high"], 6),
                        "p_raw": round(auc_a["p_raw"], 6), "holm_rank": 0, "holm_threshold": 0.0,
                        "p_holm": 1.0, "reject": "false", "ni_margin": "", "ni_lower_bound": "", "ni_pass": "",
                        "seeds_a_gt_b": 5, "n_users": auc_a["n_valid"], "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
                    }
                )
                tgt_list.append(
                    {
                        "family_id": fam_id, "hypothesis_id": "H3c-v2", "dataset": ds, "encoder": "minilm",
                        "backbone": primary_bb, "protocol": "full", "rho": "all", "metric": "auc_textwin",
                        "method_a": "seraf2_u", "method_b": "count_gate_g", "test_type": "auc",
                        "mean_a": round(auc_a["auc_a"], 6), "mean_b": round(auc_a.get("auc_b", 0.5), 6),
                        "delta": round(auc_a.get("delta_auc", 0.0), 6), "rel_delta_pct": 0.0,
                        "ci_low": round(auc_a.get("delta_ci_low", 0.0), 6), "ci_high": round(auc_a.get("delta_ci_high", 0.0), 6),
                        "p_raw": round(auc_a.get("p_diff_raw", 1.0), 6), "holm_rank": 0, "holm_threshold": 0.0,
                        "p_holm": 1.0, "reject": "false", "ni_margin": "", "ni_lower_bound": "", "ni_pass": "",
                        "seeds_a_gt_b": 5, "n_users": auc_a["n_valid"], "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
                    }
                )
            if gm in {"seraf2_u", "count_gate_g", "density_static"}:
                valid = rt[rt["text_wins"].isin([0.0, 1.0])]
                aa = valid[col].to_numpy(dtype=np.float64)
                ww = valid["text_wins"].to_numpy(dtype=np.float64)
                for bid in range(10):
                    lo_b, hi_b = float(edges[bid]), float(edges[bid + 1])
                    inb = (aa >= lo_b) & (aa <= hi_b if bid == 9 else aa < hi_b)
                    if int(np.sum(inb)) == 0:
                        continue
                    wm, wlo, whi = single_series_bootstrap_ci(ww[inb], n_boot=2000, seed=BOOTSTRAP_SEED + bid)
                    bin_rows.append(
                        {
                            "dataset": ds, "encoder": "minilm", "backbone": primary_bb, "rho": "avg",
                            "gate_method": gm, "bin_id": bid, "alpha_lo": round(lo_b, 6), "alpha_hi": round(hi_b, 6),
                            "n_users": int(np.sum(inb)), "alpha_mean": round(float(np.mean(aa[inb])), 6),
                            "text_win_rate": round(wm, 6), "ci_low": round(wlo, 6), "ci_high": round(whi, 6),
                            "study": "v2", "data_role": role,
                        }
                    )

    all_holm.extend(format_v2_holm_family(f4_conf_raw, data_role="confirmatory"))
    all_holm.extend(format_v2_holm_family(f4_dev_raw, data_role="development"))
    pd.DataFrame(all_holm, columns=SCHEMAS["holm_significance.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "holm_significance.csv", index=False
    )
    pd.DataFrame(diag_rows, columns=SCHEMAS["reliability_diagnostics.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "reliability_diagnostics.csv", index=False
    )
    pd.DataFrame(bin_rows, columns=SCHEMAS["reliability_bins.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "reliability_bins.csv", index=False
    )

    # 5. hist1_split_diagnostics.csv (Section 6.2 & 7.2: n_u = 1 split by pi_C = 0 vs pi_C > 0)
    print("[v2 Phase 4] 5/7 Building hist1_split_diagnostics.csv & stratified_gains.csv ...")
    h1_rows: list[dict[str, Any]] = []
    for ds in ("all_beauty", "handmade", "appliances", "musical_instruments"):
        role = "development" if ds in DEV_DATASETS else "confirmatory"
        rt = rel_df[(rel_df["dataset"] == ds) & (rel_df["split"] == "test") & (rel_df["n_hist"] == 1)].copy()
        sc = test_df[
            (test_df["dataset"] == ds) & (test_df["backbone"] == primary_bb)
            & (test_df["protocol"] == "full") & (test_df["method"].isin(["seraf_u", "seraf2_u"]))
        ]
        piv = sc.pivot_table(index=["rho", "seed", "user_id"], columns="method", values="ndcg10").reset_index()
        merged = rt[["rho", "seed", "user_id", "pi_C", "alpha_seraf_u", "alpha_seraf2_u"]].merge(
            piv, on=["rho", "seed", "user_id"], how="inner"
        )
        merged["pi_C_zero"] = merged["pi_C"] <= 1e-12
        for rho in RHOS:
            sub_r = merged[merged["rho"] == rho]
            for is_zero in (True, False):
                g = sub_r[sub_r["pi_C_zero"] == is_zero]
                if g.empty:
                    continue
                ug = g.groupby("user_id")[["alpha_seraf_u", "alpha_seraf2_u", "seraf_u", "seraf2_u"]].mean()
                bt = paired_cluster_bootstrap(
                    ug["seraf2_u"].to_numpy(dtype=np.float64),
                    ug["seraf_u"].to_numpy(dtype=np.float64),
                    n_boot=2000, seed=BOOTSTRAP_SEED,
                )
                h1_rows.append(
                    {
                        "dataset": ds, "rho": int(rho), "seed": "all", "backbone": primary_bb,
                        "pi_C_zero": "true" if is_zero else "false",
                        "n_users": int(len(ug)),
                        "alpha_v1": round(float(ug["alpha_seraf_u"].mean()), 6),
                        "alpha_v2": round(float(ug["alpha_seraf2_u"].mean()), 6),
                        "ndcg10_v1_formula": round(bt["mean_b"], 6),
                        "ndcg10_v2": round(bt["mean_a"], 6),
                        "delta": round(bt["delta"], 6),
                        "ci_low": round(bt["ci_low"], 6),
                        "ci_high": round(bt["ci_high"], 6),
                        "study": "v2", "data_role": role,
                    }
                )
    pd.DataFrame(h1_rows).to_csv(v2_dir / "hist1_split_diagnostics.csv", index=False)

    # stratified_gains.csv (seraf2_u vs count_gate_g and density_static)
    strat_rows: list[dict[str, Any]] = []
    for ds in ("all_beauty", "handmade", "appliances", "musical_instruments"):
        role = "development" if ds in DEV_DATASETS else "confirmatory"
        rt = rel_df[(rel_df["dataset"] == ds) & (rel_df["split"] == "test")]
        ds_rel = rt.groupby(["rho", "user_id"], as_index=False).agg({"n_hist": "mean", "coherence_shrunk": "mean"})
        ds_rel["hist_bucket"] = ds_rel["n_hist"].map(lambda n: "1" if n <= 1.5 else ("2" if n <= 2.5 else ("3-4" if n <= 4.5 else "5+")))
        tercs = []
        for rho, g in ds_rel.groupby("rho"):
            q33, q67 = np.percentile(g["coherence_shrunk"].to_numpy(dtype=np.float64), [33.333, 66.667])
            g2 = g.copy()
            g2["coherence_tercile"] = np.where(g2["coherence_shrunk"] <= q33, "low", np.where(g2["coherence_shrunk"] <= q67, "mid", "high"))
            tercs.append(g2)
        ds_map = pd.concat(tercs, ignore_index=True)
        sc = test_df[
            (test_df["dataset"] == ds) & (test_df["backbone"] == primary_bb)
            & (test_df["protocol"] == "full") & (test_df["method"].isin(["seraf2_u", "count_gate_g", "density_static"]))
        ].groupby(["rho", "user_id", "method"], as_index=False)["ndcg10"].mean()
        piv = sc.pivot(index=["rho", "user_id"], columns="method", values="ndcg10").reset_index()
        mg = piv.merge(ds_map[["rho", "user_id", "hist_bucket", "coherence_tercile"]], on=["rho", "user_id"])
        for cb in ("count_gate_g", "density_static"):
            if cb not in mg.columns:
                continue
            for (hb, ct), grp in mg.groupby(["hist_bucket", "coherence_tercile"], sort=True):
                if len(grp) < 5:
                    continue
                bt = paired_cluster_bootstrap(grp["seraf2_u"].to_numpy(dtype=np.float64), grp[cb].to_numpy(dtype=np.float64), n_boot=2000, seed=BOOTSTRAP_SEED)
                strat_rows.append(
                    {
                        "dataset": ds, "encoder": "minilm", "backbone": primary_bb, "rho": "avg",
                        "method_a": "seraf2_u", "method_b": cb, "hist_bucket": hb, "coherence_tercile": ct,
                        "n_users": int(len(grp)), "mean_a": round(bt["mean_a"], 6), "mean_b": round(bt["mean_b"], 6),
                        "delta_ndcg10": round(bt["delta"], 6), "ci_low": round(bt["ci_low"], 6), "ci_high": round(bt["ci_high"], 6),
                        "study": "v2", "data_role": role,
                    }
                )
    pd.DataFrame(strat_rows, columns=SCHEMAS["stratified_gains.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "stratified_gains.csv", index=False
    )

    # 6. generalization_gap.csv
    print("[v2 Phase 4] 6/7 Building generalization_gap.csv ...")
    gap_rows: list[dict[str, Any]] = []
    fit_ms = ["seraf2_u", "seraf2_p", "density_static", "count_gate_g", "seraf_u", "static_g", "count_gate", "lingate", "mlpgate", "attngate", "best_learnable"]
    for ds in ("all_beauty", "handmade", "appliances", "musical_instruments"):
        role = "development" if ds in DEV_DATASETS else "confirmatory"
        for m in fit_ms:
            va = val_df[(val_df["dataset"] == ds) & (val_df["backbone"] == primary_bb) & (val_df["protocol"] == "full") & (val_df["method"] == m)].groupby("user_id")["ndcg10"].mean().to_numpy(dtype=np.float64)
            te = test_df[(test_df["dataset"] == ds) & (test_df["backbone"] == primary_bb) & (test_df["protocol"] == "full") & (test_df["method"] == m)].groupby("user_id")["ndcg10"].mean().to_numpy(dtype=np.float64)
            if va.size == 0 or te.size == 0:
                continue
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            boots = np.array([va[rng.integers(0, va.size, va.size)].mean() - te[rng.integers(0, te.size, te.size)].mean() for _ in range(BOOTSTRAP_B)])
            vm, tm = float(np.mean(va)), float(np.mean(te))
            gap_rows.append(
                {
                    "dataset": ds, "encoder": "minilm", "backbone": primary_bb, "method": m,
                    "val_ndcg10_full_avg": round(vm, 6), "test_ndcg10_full_avg": round(tm, 6),
                    "optimism": round(vm - tm, 6), "ci_low": round(float(np.percentile(boots, 2.5)), 6),
                    "ci_high": round(float(np.percentile(boots, 97.5)), 6),
                    "study": "v2", "data_role": role,
                }
            )
    pd.DataFrame(gap_rows, columns=SCHEMAS["generalization_gap.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "generalization_gap.csv", index=False
    )

    # 7. efficiency_profile.csv (on confirmatory categories appliances & musical_instruments)
    print("[v2 Phase 4] 7/7 Profiling latency for efficiency_profile.csv ...")
    fit_timings = json.loads((v2_dir / "fit_timings.json").read_text(encoding="utf-8"))
    sc_df = pd.read_csv(v2_dir / "calibration_scales.csv")
    s0_map = {(str(r.dataset), int(r.rho), int(r.seed), str(r.tower)): float(r.sigma0) for r in sc_df.itertuples()}
    fl_df = pd.read_csv(v2_dir / "floors.csv")
    fl_map = {(str(r.dataset), int(r.rho), int(r.seed)): {"c0": float(r.c0), "kappa0": float(r.kappa0), "tau_T": float(r.tau_T), "tau_C": float(r.tau_C), "x_g": float(r.x_g)} for r in fl_df.itertuples()}
    gates_dir = v2_dir / "fitted_gates"
    eff_rows: list[dict[str, Any]] = []

    for ds in ("appliances", "musical_instruments"):
        mask = np.load(v2_dir / "meta" / ds / "eligible_mask_test.npy")
        cdir = v2_dir / "caches" / ds / "100" / "2026"
        raw_t, _, _ = load_score_cache(cdir / "text_minilm_test.npy")
        raw_c, _, _ = load_score_cache(cdir / f"{primary_bb}_test.npy")
        rel = reliability_from_npz(cdir / "reliability_minilm_test.npz")
        floors = fl_map[(ds, 100, 2026)]
        # Benchmark on first 1,000 test users per protocol
        n_b = min(1000, raw_t.shape[0])
        raw_t, raw_c, mask = raw_t[:n_b], raw_c[:n_b], mask[:n_b]
        zt, std_t, gap_t, _ = calibrate_shrunk_zscore(raw_t, mask, s0_map[(ds, 100, 2026, "text")], "shrunk_z")
        zc, std_c, gap_c, _ = calibrate_shrunk_zscore(raw_c, mask, s0_map[(ds, 100, 2026, primary_bb)], "shrunk_z")
        # Slice rel fields to n_b
        rel_sub = type(rel)(
            user_ids=rel.user_ids[:n_b], n_hist=rel.n_hist[:n_b], m_sem=rel.m_sem[:n_b],
            coverage_mean=rel.coverage_mean[:n_b], pair_mass=rel.pair_mass[:n_b],
            coherence_raw=rel.coherence_raw[:n_b], coherence_raw_uncentred=rel.coherence_raw_uncentred[:n_b],
            coherence_shrunk=rel.coherence_shrunk[:n_b], c0=rel.c0, c0_uncentred=rel.c0_uncentred,
            kappa=rel.kappa[:n_b], pi_T=rel.pi_T[:n_b], m_collab=rel.m_collab[:n_b], pi_C=rel.pi_C[:n_b],
            mean_log_d_minus_u=rel.mean_log_d_minus_u[:n_b], frac_cold_hist=rel.frac_cold_hist[:n_b],
            delta_log=rel.delta_log[:n_b], r_u=rel.r_u[:n_b], log_density_rho=rel.log_density_rho,
            item_ids=rel.item_ids, item_degrees=rel.item_degrees, item_psi_d=rel.item_psi_d, item_q_i=rel.item_q_i,
        )
        f_u = build_learnable_user_features(rel_sub, std_t, std_c, gap_t, gap_c)
        g_i = build_learnable_item_features(rel_sub)
        n_items = raw_t.shape[1]
        emb_u = np.random.default_rng(2026).normal(size=(n_b, 64)).astype(np.float32)
        emb_i = np.random.default_rng(2027).normal(size=(n_items, 64)).astype(np.float32)

        for dev_label in (["cpu1t", "cuda:0"] if torch.cuda.is_available() else ["cpu1t"]):
            tdev = "cuda:0" if dev_label == "cuda:0" else "cpu"
            if dev_label == "cpu1t":
                torch.set_num_threads(1)

            def _bench(fn: Any) -> tuple[float, float]:
                for _ in range(3):
                    fn()
                if dev_label == "cuda:0":
                    torch.cuda.synchronize()
                ts = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    fn()
                    if dev_label == "cuda:0":
                        torch.cuda.synchronize()
                    ts.append(1000.0 * (time.perf_counter() - t0) / float(n_b))
                return float(np.percentile(ts, 50)), float(np.percentile(ts, 95))

            if dev_label == "cuda:0":
                eu_t, ei_t = torch.tensor(emb_u, device="cuda:0"), torch.tensor(emb_i, device="cuda:0")
                bb_p50, _ = _bench(lambda: eu_t @ ei_t.T)
            else:
                bb_p50, _ = _bench(lambda: emb_u @ emb_i.T)
            bb_p50 = max(bb_p50, 1e-4)

            pd_m = resolved["fusion"][ds]["minilm"][primary_bb]
            specs = [
                ("seraf2_u", 0, 3, 952, "cuda:0"),
                ("density_static", 0, 2, 119, "cuda:0"),
                ("count_gate_g", 0, 3, 952, "cuda:0"),
                ("lingate", count_trainable_params("lingate", pd_m["lingate"]), 0, 6, "cuda:0"),
                ("mlpgate", count_trainable_params("mlpgate", pd_m["mlpgate"]), 0, 24, "cuda:0"),
                ("attngate", count_trainable_params("attngate", pd_m["attngate"]), 0, 24, "cuda:0"),
            ]
            for mn, n_p, n_s, n_c, fdev in specs:
                cfg = pd_m[mn]
                if mn in {"seraf2_u", "density_static", "count_gate_g"}:
                    fn = lambda m=mn, c=cfg: apply_alpha_fusion(zt, zc, compute_v2_alpha(m, c, rel_sub, floors))
                else:
                    ens = torch.load(gates_dir / f"{ds}_minilm_{primary_bb}_{mn}.pt", map_location="cpu", weights_only=False)[2026]
                    fn = lambda e=ens, m=mn, c=cfg: apply_alpha_fusion(zt, zc, predict_ensemble_alpha(m, c, e, f_u, g_i, zt, zc, device_str=tdev))
                p50, p95 = _bench(fn)
                rss = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
                eff_rows.append(
                    {
                        "dataset": ds, "backbone": primary_bb, "method": mn,
                        "n_trainable_params": n_p, "n_fitted_scalars": n_s, "n_fit_configs": n_c,
                        "fit_wallclock_s": round(float(fit_timings.get(f"{ds}:minilm:{primary_bb}:{mn}", 0.0)), 6),
                        "fit_device": fdev, "infer_device": dev_label,
                        "infer_ms_per_user_p50": round(p50, 6), "infer_ms_per_user_p95": round(p95, 6),
                        "backbone_score_ms_per_user_p50": round(bb_p50, 6),
                        "overhead_pct": round(100.0 * p50 / bb_p50, 6), "peak_mem_mb": round(rss, 2),
                        "study": "v2", "data_role": "confirmatory",
                    }
                )
    pd.DataFrame(eff_rows, columns=SCHEMAS["efficiency_profile.csv"] + ["study", "data_role"]).to_csv(
        v2_dir / "efficiency_profile.csv", index=False
    )
    print("[v2 Phase 4] ALL STATS & PROFILING COMPLETE!")


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF v2 Phase 3 locked test pass + Phase 4 stats")
    parser.add_argument("--v1-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--v2-dir", type=Path, default=Path("outputs/seraf_v2"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--rerun-reason", type=str, default="")
    args = parser.parse_args()

    # Enforce Lock B BEFORE any test evaluation!
    lock_b = verify_lock_b(args.v2_dir)
    config_sha = str(lock_b["resolved_hyperparams_v2_sha256"])
    resolved = json.loads((args.v2_dir / "resolved_hyperparams_v2.json").read_text(encoding="utf-8"))

    val_df, test_df, rel_df = run_locked_test_pass(
        args.v1_dir, args.v2_dir, resolved, config_sha, args.device, args.rerun_reason
    )
    run_v2_stats_and_profile(args.v1_dir, args.v2_dir, val_df, test_df, rel_df, resolved)


if __name__ == "__main__":
    main()
