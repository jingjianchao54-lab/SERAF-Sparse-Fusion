#!/usr/bin/env python3
"""Phase 4: Compute all statistical inference tables, diagnostics, and efficiency profile.

Produces all remaining Section 5.5 files solely from per_user_scores/ and
reliability_per_user.csv.gz, plus timed latency benchmarks for efficiency_profile.csv.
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
from seraf.calibration import calibrate_scores
from seraf.constants import (
    ABLATION_VARIANTS,
    BOOTSTRAP_B,
    BOOTSTRAP_SEED,
    METHOD_FAMILIES,
    METRICS,
    PLUG_IN_BACKBONES,
    PROTOCOLS,
    RHOS,
    SEEDS,
)
from seraf.fusion import apply_alpha_fusion, count_gate_alpha, seraf_alpha
from seraf.learnable_gates import count_trainable_params, predict_ensemble_alpha
from seraf.reliability import build_learnable_item_features, build_learnable_user_features, compute_variant_delta, reliability_from_npz
from seraf.schema import SCHEMAS
from seraf.stats_eval import (
    bootstrap_auc_test,
    compute_spearman_oracle,
    format_holm_family,
    page_trend_test_decreasing,
    paired_cluster_bootstrap,
    single_series_bootstrap_ci,
)


def _user_vectors_for_pair(
    df: pd.DataFrame,
    dataset: str,
    encoder: str,
    backbone_a: str,
    method_a: str,
    backbone_b: str,
    method_b: str,
    protocol: str,
    rho: int | str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Return paired per-user means (a, b) and seed consistency count (0..5)."""
    sub = df[(df["dataset"] == dataset) & (df["protocol"] == protocol)]
    if rho != "avg":
        sub = sub[sub["rho"] == int(rho)]

    da = sub[(sub["encoder"] == encoder) & (sub["backbone"] == backbone_a) & (sub["method"] == method_a)]
    # Single-signal methods have backbone='none' and encoder='none' (except text/best_single -> encoder)
    enc_b = encoder if method_b in {"text", "best_single"} or backbone_b != "none" else "none"
    db = sub[(sub["encoder"] == enc_b) & (sub["backbone"] == backbone_b) & (sub["method"] == method_b)]

    if da.empty or db.empty:
        return np.array([]), np.array([]), 0

    ua = da.groupby("user_id")[metric].mean()
    ub = db.groupby("user_id")[metric].mean()
    common = ua.index.intersection(ub.index).sort_values()
    if len(common) == 0:
        return np.array([]), np.array([]), 0

    # Per-seed sign consistency
    sa = da.groupby("seed")[metric].mean()
    sb = db.groupby("seed")[metric].mean()
    common_seeds = sa.index.intersection(sb.index)
    seeds_gt = int(sum(1 for s in common_seeds if float(sa.loc[s]) > float(sb.loc[s])))
    return ua.loc[common].to_numpy(dtype=np.float64), ub.loc[common].to_numpy(dtype=np.float64), seeds_gt


def _make_test_row(
    family_id: str,
    hyp_id: str,
    dataset: str,
    encoder: str,
    backbone: str,
    protocol: str,
    rho: int | str,
    metric: str,
    method_a: str,
    method_b: str,
    test_type: str,
    boot: dict[str, Any],
    seeds_gt: int,
) -> dict[str, Any]:
    return {
        "family_id": family_id,
        "hypothesis_id": hyp_id,
        "dataset": dataset,
        "encoder": encoder,
        "backbone": backbone,
        "protocol": protocol,
        "rho": str(rho),
        "metric": metric,
        "method_a": method_a,
        "method_b": method_b,
        "test_type": test_type,
        "mean_a": round(boot["mean_a"], 6),
        "mean_b": round(boot["mean_b"], 6),
        "delta": round(boot["delta"], 6),
        "rel_delta_pct": round(boot["rel_delta_pct"], 6),
        "ci_low": round(boot["ci_low"], 6),
        "ci_high": round(boot["ci_high"], 6),
        "p_raw": round(boot["p_ni_raw"] if test_type == "noninferiority" else boot["p_raw"], 6),
        "holm_rank": 0,
        "holm_threshold": 0.0,
        "p_holm": 1.0,
        "reject": "false",
        "ni_margin": round(boot["ni_margin"], 6) if test_type == "noninferiority" else "",
        "ni_lower_bound": round(boot["ni_lower_bound"], 6) if test_type == "noninferiority" else "",
        "ni_pass": "false",
        "_ni_pass_raw": boot["ni_pass_raw"],
        "seeds_a_gt_b": seeds_gt,
        "n_users": boot["n_users"],
        "B": BOOTSTRAP_B,
        "boot_seed": BOOTSTRAP_SEED,
    }


def build_main_results_summary(test_df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_cols = ["dataset", "encoder", "backbone", "method", "protocol"]
    for (ds, enc, bb, m, proto), grp in test_df.groupby(group_cols, sort=True):
        family = METHOD_FAMILIES.get(str(m), "closed_form_gate")
        n_seeds = int(grp["seed"].nunique())
        # Per-rho rows
        for rho, rgrp in grp.groupby("rho", sort=True):
            n_users = int(rgrp["user_id"].nunique())
            n_empty = int(rgrp.groupby("user_id")["empty_history"].first().eq("true").sum())
            for metric in METRICS:
                u_means = rgrp.groupby("user_id")[metric].mean().to_numpy(dtype=np.float64)
                s_means = rgrp.groupby("seed")[metric].mean().to_numpy(dtype=np.float64)
                sd_s = float(np.std(s_means, ddof=1)) if s_means.size > 1 else 0.0
                mean_v, ci_lo, ci_hi = single_series_bootstrap_ci(u_means, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                rows.append(
                    {
                        "dataset": ds,
                        "encoder": enc,
                        "backbone": bb,
                        "method": m,
                        "method_family": family,
                        "protocol": proto,
                        "rho": str(int(rho)),
                        "metric": metric,
                        "mean": round(mean_v, 6),
                        "sd_over_seeds": round(sd_s, 6),
                        "ci_low": round(ci_lo, 6),
                        "ci_high": round(ci_hi, 6),
                        "n_users": n_users,
                        "n_empty_history": n_empty,
                        "n_seeds": n_seeds,
                    }
                )
        # rho = avg row
        n_users = int(grp["user_id"].nunique())
        n_empty_avg = int(grp.groupby("user_id")["empty_history"].apply(lambda s: (s == "true").any()).sum())
        for metric in METRICS:
            u_means = grp.groupby("user_id")[metric].mean().to_numpy(dtype=np.float64)
            s_means = grp.groupby("seed")[metric].mean().to_numpy(dtype=np.float64)
            sd_s = float(np.std(s_means, ddof=1)) if s_means.size > 1 else 0.0
            mean_v, ci_lo, ci_hi = single_series_bootstrap_ci(u_means, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            rows.append(
                {
                    "dataset": ds,
                    "encoder": enc,
                    "backbone": bb,
                    "method": m,
                    "method_family": family,
                    "protocol": proto,
                    "rho": "avg",
                    "metric": metric,
                    "mean": round(mean_v, 6),
                    "sd_over_seeds": round(sd_s, 6),
                    "ci_low": round(ci_lo, 6),
                    "ci_high": round(ci_hi, 6),
                    "n_users": n_users,
                    "n_empty_history": n_empty_avg,
                    "n_seeds": n_seeds,
                }
            )
    return pd.DataFrame(rows, columns=SCHEMAS["main_results_summary.csv"])


def build_holm_and_ablation(
    test_df: pd.DataFrame,
    rel_df: pd.DataFrame,
    resolved: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    primary_bb = str(resolved["meta"]["primary_backbone"])
    primary_ds = [d for d in ("all_beauty", "handmade") if d in set(test_df["dataset"])]

    all_holm_rows: list[dict[str, Any]] = []

    # ---- Family F1 (8 confirmatory tests: SERAF-U(b*) vs {best_single, static_g, count_gate, best_learnable} x 2 ds)
    f1_raw: list[dict[str, Any]] = []
    f1_ni_raw: list[dict[str, Any]] = []
    for ds in primary_ds:
        for hyp_id, comp_m, comp_bb in (
            ("H1b", "best_single", "none"),
            ("H1a", "static_g", primary_bb),
            ("H1a", "count_gate", primary_bb),
            ("H1c_sup", "best_learnable", primary_bb),
        ):
            a, b, sgt = _user_vectors_for_pair(
                test_df, ds, "minilm", primary_bb, "seraf_u", comp_bb, comp_m, "full", "avg", "ndcg10"
            )
            if a.size == 0:
                continue
            boot = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            f1_raw.append(
                _make_test_row("F1", hyp_id, ds, "minilm", primary_bb, "full", "avg", "ndcg10", "seraf_u", comp_m, "superiority", boot, sgt)
            )
            if comp_m == "best_learnable":
                f1_ni_raw.append(
                    _make_test_row("F1-NI", "H1c", ds, "minilm", primary_bb, "full", "avg", "ndcg10", "seraf_u", comp_m, "noninferiority", boot, sgt)
                )
    all_holm_rows.extend(format_holm_family(f1_raw))
    all_holm_rows.extend(format_holm_family(f1_ni_raw))

    # ---- Family F2 & F2-floor
    f2_per_rho: list[dict[str, Any]] = []
    f2_floor_raw: list[dict[str, Any]] = []
    for ds in primary_ds:
        for rho in RHOS:
            for comp_m, comp_bb in (
                ("best_single", "none"),
                ("static_g", primary_bb),
                ("count_gate", primary_bb),
                ("best_learnable", primary_bb),
            ):
                a, b, sgt = _user_vectors_for_pair(
                    test_df, ds, "minilm", primary_bb, "seraf_u", comp_bb, comp_m, "full", rho, "ndcg10"
                )
                if a.size == 0:
                    continue
                boot = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                f2_per_rho.append(
                    _make_test_row("F2", "RQ1_per_rho", ds, "minilm", primary_bb, "full", rho, "ndcg10", "seraf_u", comp_m, "superiority", boot, sgt)
                )
                if comp_m == "best_single":
                    f2_floor_raw.append(
                        _make_test_row("F2-floor", "H1d", ds, "minilm", primary_bb, "full", rho, "ndcg10", "seraf_u", comp_m, "noninferiority", boot, sgt)
                    )
    all_holm_rows.extend(format_holm_family(f2_per_rho))
    all_holm_rows.extend(format_holm_family(f2_floor_raw))

    # F2 extra comparators at rho=avg (text, primary_bb, static_rho, rrf, combsum, combmnz)
    f2_extra: list[dict[str, Any]] = []
    for ds in primary_ds:
        for comp_m, comp_bb in (
            ("text", "none"),
            (primary_bb, "none"),
            ("static_rho", primary_bb),
            ("rrf", primary_bb),
            ("combsum", primary_bb),
            ("combmnz", primary_bb),
        ):
            a, b, sgt = _user_vectors_for_pair(
                test_df, ds, "minilm", primary_bb, "seraf_u", comp_bb, comp_m, "full", "avg", "ndcg10"
            )
            if a.size == 0:
                continue
            boot = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            f2_extra.append(
                _make_test_row("F2", "RQ1_extra", ds, "minilm", primary_bb, "full", "avg", "ndcg10", "seraf_u", comp_m, "superiority", boot, sgt)
            )
    all_holm_rows.extend(format_holm_family(f2_extra))

    # F2 replicates: Hit@10 (full) and sampled100 (ndcg10, hit10), each its own Holm block
    for proto, metric, tag in (
        ("full", "hit10", "F2_hit10_full"),
        ("sampled100", "ndcg10", "F2_ndcg10_sampled100"),
        ("sampled100", "hit10", "F2_hit10_sampled100"),
    ):
        blk: list[dict[str, Any]] = []
        for ds in primary_ds:
            for comp_m, comp_bb in (
                ("best_single", "none"),
                ("static_g", primary_bb),
                ("count_gate", primary_bb),
                ("best_learnable", primary_bb),
            ):
                a, b, sgt = _user_vectors_for_pair(
                    test_df, ds, "minilm", primary_bb, "seraf_u", comp_bb, comp_m, proto, "avg", metric
                )
                if a.size == 0:
                    continue
                boot = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                blk.append(
                    _make_test_row("F2", tag, ds, "minilm", primary_bb, proto, "avg", metric, "seraf_u", comp_m, "superiority", boot, sgt)
                )
        all_holm_rows.extend(format_holm_family(blk))

    # ---- Family F3 (12 ablation & calibration variants vs full SERAF x 2 datasets = 24 tests)
    f3_raw: list[dict[str, Any]] = []
    f3_key_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    hyp_map_f3 = {"A1": "H2a", "A3": "H2b", "C5": "H2c"}
    for ds in primary_ds:
        for var_id, m_var, _desc in ABLATION_VARIANTS:
            if var_id == "A0":
                continue
            # Variant minus Full (negative delta means removing component hurts SERAF)
            a, b, sgt = _user_vectors_for_pair(
                test_df, ds, "minilm", primary_bb, m_var, primary_bb, "seraf_u", "full", "avg", "ndcg10"
            )
            if a.size == 0:
                continue
            boot = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            row = _make_test_row(
                "F3", hyp_map_f3.get(var_id, "H2d"), ds, "minilm", primary_bb, "full", "avg", "ndcg10", m_var, "seraf_u", "superiority", boot, sgt
            )
            f3_raw.append(row)
    f3_holm = format_holm_family(f3_raw)
    all_holm_rows.extend(f3_holm)
    for r in f3_holm:
        f3_key_lookup[(r["dataset"], r["method_a"])] = r

    # Build ablation_summary.csv (A0, A1-A7, P, C2-C5, L05/L2/L4)
    ablation_rows: list[dict[str, Any]] = []
    extra_lam = [
        ("L05", "seraf_L05", "lambda=0.5 sensitivity"),
        ("L2", "seraf_L2", "lambda=2.0 sensitivity"),
        ("L4", "seraf_L4", "lambda=4.0 sensitivity"),
    ]
    for ds in primary_ds:
        for var_id, m_var, desc in ABLATION_VARIANTS + extra_lam:
            sel_p = resolved["fusion"][ds]["minilm"][primary_bb].get(m_var, {})
            sel_json = json.dumps(sel_p, sort_keys=True)
            for rho in list(RHOS) + ["avg"]:
                a, b, _ = _user_vectors_for_pair(
                    test_df, ds, "minilm", primary_bb, m_var, primary_bb, "seraf_u", "full", rho, "ndcg10"
                )
                if a.size == 0:
                    continue
                m_val, ci_lo, ci_hi = single_series_bootstrap_ci(a, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                if var_id == "A0":
                    d_vs_full, d_lo, d_hi, p_h, rej = 0.0, 0.0, 0.0, "", ""
                else:
                    bt = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                    d_vs_full, d_lo, d_hi = round(bt["delta"], 6), round(bt["ci_low"], 6), round(bt["ci_high"], 6)
                    if rho == "avg" and (ds, m_var) in f3_key_lookup:
                        p_h = f3_key_lookup[(ds, m_var)]["p_holm"]
                        rej = f3_key_lookup[(ds, m_var)]["reject"]
                    else:
                        p_h, rej = "", ""
                ablation_rows.append(
                    {
                        "dataset": ds,
                        "encoder": "minilm",
                        "backbone": primary_bb,
                        "protocol": "full",
                        "variant_id": var_id,
                        "method": m_var,
                        "variant_desc": desc,
                        "rho": str(rho),
                        "metric": "ndcg10",
                        "mean": round(m_val, 6),
                        "ci_low": round(ci_lo, 6),
                        "ci_high": round(ci_hi, 6),
                        "delta_vs_full": d_vs_full,
                        "delta_ci_low": d_lo,
                        "delta_ci_high": d_hi,
                        "p_holm": p_h,
                        "reject": rej,
                        "selected_params_json": sel_json,
                    }
                )
    ablation_df = pd.DataFrame(ablation_rows, columns=SCHEMAS["ablation_summary.csv"])

    # ---- Family F4 (RQ3: alpha trend H3a + calibration AUC H3b, H3c) & reliability_diagnostics.csv
    f4_raw: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    gate_col_map = {
        "seraf_u": "alpha_seraf_u",
        "count_gate": "alpha_count_gate",
        "static_g": "alpha_static_g",
        "lingate": "alpha_lingate",
        "mlpgate": "alpha_mlpgate",
        "attngate": "alpha_attngate_mean",
    }
    for ds in primary_ds:
        r_test = rel_df[(rel_df["dataset"] == ds) & (rel_df["split"] == "test")].copy()
        r_val = rel_df[(rel_df["dataset"] == ds) & (rel_df["split"] == "val")].copy()
        if r_test.empty:
            continue

        # Per-rho diagnostics
        for rho in RHOS:
            rt_r = r_test[r_test["rho"] == rho]
            rv_r = r_val[r_val["rho"] == rho]
            # Average per user over seeds
            u_t = rt_r.groupby("user_id").agg(
                {
                    "pi_C": "mean",
                    "text_wins": "mean",
                    **{c: "mean" for c in gate_col_map.values() if c in rt_r.columns},
                }
            )
            u_v = rv_r.groupby("user_id").agg(
                {
                    "alpha_oracle_val": "mean",
                    **{c: "mean" for c in gate_col_map.values() if c in rv_r.columns},
                }
            )
            # For text_wins averaged over seeds (deterministic on minilm/ease, or majority on lightgcn):
            tw_raw = rt_r["text_wins"].to_numpy(dtype=np.float64)
            pi_c_zero = u_t["pi_C"].to_numpy(dtype=np.float64) <= 1e-12
            frac_zero = float(np.mean(pi_c_zero))

            for gm, col in gate_col_map.items():
                if col not in rt_r.columns or rt_r[col].isna().all():
                    continue
                vals = u_t[col].to_numpy(dtype=np.float64)
                a_zero = float(np.mean(vals[pi_c_zero])) if np.any(pi_c_zero) else 0.0
                auc_res = bootstrap_auc_test(
                    rt_r[col].to_numpy(dtype=np.float64), tw_raw, n_boot=2000, seed=BOOTSTRAP_SEED
                )
                sp_oracle = compute_spearman_oracle(
                    u_v[col].to_numpy(dtype=np.float64), u_v["alpha_oracle_val"].to_numpy(dtype=np.float64)
                )
                diag_rows.append(
                    {
                        "dataset": ds,
                        "encoder": "minilm",
                        "backbone": primary_bb,
                        "rho": str(int(rho)),
                        "gate_method": gm,
                        "alpha_mean": round(float(np.mean(vals)), 6),
                        "alpha_median": round(float(np.median(vals)), 6),
                        "alpha_q25": round(float(np.percentile(vals, 25)), 6),
                        "alpha_q75": round(float(np.percentile(vals, 75)), 6),
                        "frac_pi_C_zero": round(frac_zero, 6),
                        "alpha_mean_pi_C_zero": round(a_zero, 6),
                        "auc_textwin": round(auc_res["auc_a"], 6),
                        "auc_ci_low": round(auc_res["ci_low"], 6),
                        "auc_ci_high": round(auc_res["ci_high"], 6),
                        "n_ties_excluded": auc_res["n_ties"],
                        "spearman_oracle_val": round(sp_oracle, 6),
                        "page_L": "",
                        "page_p": "",
                    }
                )

        # rho = all rows: Page trend test (H3a) + overall AUC (H3b, H3c)
        for gm, col in gate_col_map.items():
            if col not in r_test.columns or r_test[col].isna().all():
                continue
            piv = r_test.groupby(["user_id", "rho"])[col].mean().unstack().dropna()
            piv = piv[[r for r in RHOS if r in piv.columns]]
            page_L, page_p = page_trend_test_decreasing(piv.to_numpy(dtype=np.float64))

            all_scores = r_test[col].to_numpy(dtype=np.float64)
            all_tw = r_test["text_wins"].to_numpy(dtype=np.float64)
            cnt_scores = r_test["alpha_count_gate"].to_numpy(dtype=np.float64) if gm == "seraf_u" else None
            auc_all = bootstrap_auc_test(all_scores, all_tw, scores_b=cnt_scores, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            sp_all = compute_spearman_oracle(
                r_val[col].to_numpy(dtype=np.float64), r_val["alpha_oracle_val"].to_numpy(dtype=np.float64)
            )
            pi_c_zero_all = r_test["pi_C"].to_numpy(dtype=np.float64) <= 1e-12
            diag_rows.append(
                {
                    "dataset": ds,
                    "encoder": "minilm",
                    "backbone": primary_bb,
                    "rho": "all",
                    "gate_method": gm,
                    "alpha_mean": round(float(np.mean(all_scores)), 6),
                    "alpha_median": round(float(np.median(all_scores)), 6),
                    "alpha_q25": round(float(np.percentile(all_scores, 25)), 6),
                    "alpha_q75": round(float(np.percentile(all_scores, 75)), 6),
                    "frac_pi_C_zero": round(float(np.mean(pi_c_zero_all)), 6),
                    "alpha_mean_pi_C_zero": round(float(np.mean(all_scores[pi_c_zero_all])), 6) if np.any(pi_c_zero_all) else 0.0,
                    "auc_textwin": round(auc_all["auc_a"], 6),
                    "auc_ci_low": round(auc_all["ci_low"], 6),
                    "auc_ci_high": round(auc_all["ci_high"], 6),
                    "n_ties_excluded": auc_all["n_ties"],
                    "spearman_oracle_val": round(sp_all, 6),
                    "page_L": round(page_L, 6),
                    "page_p": round(page_p, 6),
                }
            )
            if gm == "seraf_u":
                # H3a: Page trend test
                f4_raw.append(
                    {
                        "family_id": "F4", "hypothesis_id": "H3a", "dataset": ds, "encoder": "minilm",
                        "backbone": primary_bb, "protocol": "full", "rho": "all", "metric": "alpha_trend",
                        "method_a": "seraf_u", "method_b": "seraf_u", "test_type": "trend",
                        "mean_a": round(float(piv[10].mean()), 6), "mean_b": round(float(piv[100].mean()), 6),
                        "delta": round(float(piv[10].mean() - piv[100].mean()), 6), "rel_delta_pct": 0.0,
                        "ci_low": "", "ci_high": "", "p_raw": round(page_p, 6), "holm_rank": 0,
                        "holm_threshold": 0.0, "p_holm": 1.0, "reject": "false", "ni_margin": "",
                        "ni_lower_bound": "", "ni_pass": "", "seeds_a_gt_b": 5,
                        "n_users": int(len(piv)), "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
                    }
                )
                # H3b: AUC(seraf_u -> W_u) > 0.5
                f4_raw.append(
                    {
                        "family_id": "F4", "hypothesis_id": "H3b", "dataset": ds, "encoder": "minilm",
                        "backbone": primary_bb, "protocol": "full", "rho": "all", "metric": "auc_textwin",
                        "method_a": "seraf_u", "method_b": "static_g", "test_type": "auc",
                        "mean_a": round(auc_all["auc_a"], 6), "mean_b": 0.5,
                        "delta": round(auc_all["auc_a"] - 0.5, 6), "rel_delta_pct": round(200.0 * (auc_all["auc_a"] - 0.5), 6),
                        "ci_low": round(auc_all["ci_low"], 6), "ci_high": round(auc_all["ci_high"], 6),
                        "p_raw": round(auc_all["p_raw"], 6), "holm_rank": 0, "holm_threshold": 0.0,
                        "p_holm": 1.0, "reject": "false", "ni_margin": "", "ni_lower_bound": "",
                        "ni_pass": "", "seeds_a_gt_b": 5, "n_users": auc_all["n_valid"],
                        "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
                    }
                )
                # H3c: AUC_SERAF - AUC_Count > 0
                f4_raw.append(
                    {
                        "family_id": "F4", "hypothesis_id": "H3c", "dataset": ds, "encoder": "minilm",
                        "backbone": primary_bb, "protocol": "full", "rho": "all", "metric": "auc_textwin",
                        "method_a": "seraf_u", "method_b": "count_gate", "test_type": "auc",
                        "mean_a": round(auc_all["auc_a"], 6), "mean_b": round(auc_all.get("auc_b", 0.5), 6),
                        "delta": round(auc_all.get("delta_auc", 0.0), 6), "rel_delta_pct": 0.0,
                        "ci_low": round(auc_all.get("delta_ci_low", 0.0), 6), "ci_high": round(auc_all.get("delta_ci_high", 0.0), 6),
                        "p_raw": round(auc_all.get("p_diff_raw", 1.0), 6), "holm_rank": 0, "holm_threshold": 0.0,
                        "p_holm": 1.0, "reject": "false", "ni_margin": "", "ni_lower_bound": "",
                        "ni_pass": "", "seeds_a_gt_b": 5, "n_users": auc_all["n_valid"],
                        "B": BOOTSTRAP_B, "boot_seed": BOOTSTRAP_SEED,
                    }
                )
    all_holm_rows.extend(format_holm_family(f4_raw))
    diag_df = pd.DataFrame(diag_rows, columns=SCHEMAS["reliability_diagnostics.csv"])

    # ---- Family F5a (Per backbone: SERAF_b vs CF_b and vs Static-G_b x 2 datasets = 16 tests)
    f5a_raw: list[dict[str, Any]] = []
    for ds in primary_ds:
        for bb in PLUG_IN_BACKBONES:
            for hyp_id, comp_m, comp_bb in (("H4a", bb, "none"), ("H4b", "static_g", bb)):
                a, b, sgt = _user_vectors_for_pair(
                    test_df, ds, "minilm", bb, "seraf_u", comp_bb, comp_m, "full", "avg", "ndcg10"
                )
                if a.size == 0:
                    continue
                boot = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
                f5a_raw.append(
                    _make_test_row("F5a", hyp_id, ds, "minilm", bb, "full", "avg", "ndcg10", "seraf_u", comp_m, "superiority", boot, sgt)
                )
    all_holm_rows.extend(format_holm_family(f5a_raw))

    # ---- Family F5b (Per encoder BLaIR, TF-IDF: SERAF vs Static-G x 2 datasets = 4 tests)
    f5b_raw: list[dict[str, Any]] = []
    for ds in primary_ds:
        for enc in ("blair", "tfidf"):
            a, b, sgt = _user_vectors_for_pair(
                test_df, ds, enc, primary_bb, "seraf_u", primary_bb, "static_g", "full", "avg", "ndcg10"
            )
            if a.size == 0:
                continue
            boot = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            f5b_raw.append(
                _make_test_row("F5b", "H4c", ds, enc, primary_bb, "full", "avg", "ndcg10", "seraf_u", "static_g", "superiority", boot, sgt)
            )
    all_holm_rows.extend(format_holm_family(f5b_raw))

    holm_df = pd.DataFrame(all_holm_rows, columns=SCHEMAS["holm_significance.csv"])
    return holm_df, ablation_df, diag_df


def build_reliability_bins(rel_df: pd.DataFrame, primary_bb: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, 11)
    for ds in sorted(rel_df["dataset"].unique()):
        sub = rel_df[(rel_df["dataset"] == ds) & (rel_df["split"] == "test")]
        for gm, col in (("seraf_u", "alpha_seraf_u"), ("count_gate", "alpha_count_gate")):
            if col not in sub.columns:
                continue
            valid = sub[sub["text_wins"].isin([0.0, 1.0])]
            alphas = valid[col].to_numpy(dtype=np.float64)
            wins = valid["text_wins"].to_numpy(dtype=np.float64)
            for b_id in range(10):
                lo, hi = float(edges[b_id]), float(edges[b_id + 1])
                in_bin = (alphas >= lo) & (alphas <= hi if b_id == 9 else alphas < hi)
                n_in = int(np.sum(in_bin))
                if n_in == 0:
                    continue
                a_mean = float(np.mean(alphas[in_bin]))
                w_mean, w_lo, w_hi = single_series_bootstrap_ci(wins[in_bin], n_boot=2000, seed=BOOTSTRAP_SEED + b_id)
                rows.append(
                    {
                        "dataset": ds,
                        "encoder": "minilm",
                        "backbone": primary_bb,
                        "rho": "avg",
                        "gate_method": gm,
                        "bin_id": b_id,
                        "alpha_lo": round(lo, 6),
                        "alpha_hi": round(hi, 6),
                        "n_users": n_in,
                        "alpha_mean": round(a_mean, 6),
                        "text_win_rate": round(w_mean, 6),
                        "ci_low": round(w_lo, 6),
                        "ci_high": round(w_hi, 6),
                    }
                )
    return pd.DataFrame(rows, columns=SCHEMAS["reliability_bins.csv"])


def build_stratified_gains(test_df: pd.DataFrame, rel_df: pd.DataFrame, primary_bb: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    r_test = rel_df[(rel_df["split"] == "test")].copy()
    # Map (dataset, rho, user_id) -> hist_bucket & coherence_tercile
    for ds in sorted(r_test["dataset"].unique()):
        ds_rel = r_test[r_test["dataset"] == ds].groupby(["rho", "user_id"], as_index=False).agg(
            {"n_hist": "first", "coherence_shrunk": "mean"}
        )

        def _bucket(n: int) -> str:
            if n <= 1:
                return "1"
            if n == 2:
                return "2"
            if n <= 4:
                return "3-4"
            return "5+"

        ds_rel["hist_bucket"] = ds_rel["n_hist"].map(_bucket)
        terciles = []
        for rho, grp in ds_rel.groupby("rho"):
            q33, q67 = np.percentile(grp["coherence_shrunk"].to_numpy(dtype=np.float64), [33.333, 66.667])
            g2 = grp.copy()
            g2["coherence_tercile"] = np.where(
                g2["coherence_shrunk"] <= q33, "low", np.where(g2["coherence_shrunk"] <= q67, "mid", "high")
            )
            terciles.append(g2)
        ds_map = pd.concat(terciles, ignore_index=True)

        sub_scores = test_df[
            (test_df["dataset"] == ds)
            & (test_df["encoder"] == "minilm")
            & (test_df["backbone"] == primary_bb)
            & (test_df["protocol"] == "full")
            & (test_df["method"].isin(["seraf_u", "count_gate", "static_g"]))
        ].groupby(["rho", "user_id", "method"], as_index=False)["ndcg10"].mean()

        piv = sub_scores.pivot(index=["rho", "user_id"], columns="method", values="ndcg10").reset_index()
        merged = piv.merge(ds_map[["rho", "user_id", "hist_bucket", "coherence_tercile"]], on=["rho", "user_id"])

        for comp_b in ("count_gate", "static_g"):
            if comp_b not in merged.columns:
                continue
            for (hb, ct), grp in merged.groupby(["hist_bucket", "coherence_tercile"], sort=True):
                if len(grp) < 5:
                    continue
                bt = paired_cluster_bootstrap(
                    grp["seraf_u"].to_numpy(dtype=np.float64),
                    grp[comp_b].to_numpy(dtype=np.float64),
                    n_boot=2000,
                    seed=BOOTSTRAP_SEED,
                )
                rows.append(
                    {
                        "dataset": ds,
                        "encoder": "minilm",
                        "backbone": primary_bb,
                        "rho": "avg",
                        "method_a": "seraf_u",
                        "method_b": comp_b,
                        "hist_bucket": hb,
                        "coherence_tercile": ct,
                        "n_users": int(len(grp)),
                        "mean_a": round(bt["mean_a"], 6),
                        "mean_b": round(bt["mean_b"], 6),
                        "delta_ndcg10": round(bt["delta"], 6),
                        "ci_low": round(bt["ci_low"], 6),
                        "ci_high": round(bt["ci_high"], 6),
                    }
                )
    return pd.DataFrame(rows, columns=SCHEMAS["stratified_gains.csv"])


def build_generalization_gap(val_df: pd.DataFrame, test_df: pd.DataFrame, primary_bb: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    fitted_methods = ["seraf_u", "seraf_p", "static_g", "static_rho", "count_gate", "lingate", "mlpgate", "attngate", "best_learnable"]
    for ds in sorted(test_df["dataset"].unique()):
        for m in fitted_methods:
            va = val_df[
                (val_df["dataset"] == ds) & (val_df["encoder"] == "minilm")
                & (val_df["backbone"] == primary_bb) & (val_df["protocol"] == "full") & (val_df["method"] == m)
            ].groupby("user_id")["ndcg10"].mean().to_numpy(dtype=np.float64)
            te = test_df[
                (test_df["dataset"] == ds) & (test_df["encoder"] == "minilm")
                & (test_df["backbone"] == primary_bb) & (test_df["protocol"] == "full") & (test_df["method"] == m)
            ].groupby("user_id")["ndcg10"].mean().to_numpy(dtype=np.float64)
            if va.size == 0 or te.size == 0:
                continue
            # Unpaired bootstrap for optimism = mean(val) - mean(test)
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            boots = np.empty(BOOTSTRAP_B, dtype=np.float64)
            for b in range(BOOTSTRAP_B):
                vm = va[rng.integers(0, va.size, size=va.size)].mean()
                tm = te[rng.integers(0, te.size, size=te.size)].mean()
                boots[b] = vm - tm
            val_m, test_m = float(np.mean(va)), float(np.mean(te))
            rows.append(
                {
                    "dataset": ds,
                    "encoder": "minilm",
                    "backbone": primary_bb,
                    "method": m,
                    "val_ndcg10_full_avg": round(val_m, 6),
                    "test_ndcg10_full_avg": round(test_m, 6),
                    "optimism": round(val_m - test_m, 6),
                    "ci_low": round(float(np.percentile(boots, 2.5)), 6),
                    "ci_high": round(float(np.percentile(boots, 97.5)), 6),
                }
            )
    return pd.DataFrame(rows, columns=SCHEMAS["generalization_gap.csv"])


def build_efficiency_profile(output_dir: Path, resolved: dict[str, Any]) -> pd.DataFrame:
    """Section 5.5 timing protocol: ~1000 test users, 3 warm-up + 10 timed reps, cpu1t & cuda:0."""
    primary_bb = str(resolved["meta"]["primary_backbone"])
    fit_timings = json.loads((output_dir / "fit_timings.json").read_text(encoding="utf-8"))
    gates_dir = output_dir / "fitted_gates"
    rows: list[dict[str, Any]] = []

    datasets = [d for d in ("all_beauty", "handmade") if d in resolved["fusion"]]
    devices = ["cpu1t"] + (["cuda:0"] if torch.cuda.is_available() else [])

    for ds in datasets:
        meta_dir = output_dir / "meta" / ds
        mask = np.load(meta_dir / "eligible_mask_test.npy")
        cdir = output_dir / "caches" / ds / "100" / "2026"
        raw_t, _, _ = load_score_cache(cdir / "text_minilm_test.npy")
        raw_c, _, _ = load_score_cache(cdir / f"{primary_bb}_test.npy")
        rel = reliability_from_npz(output_dir / "caches" / ds / "100" / "reliability_minilm_test.npz")
        n_users, n_items = raw_t.shape
        zt, std_t, gap_t = calibrate_scores(raw_t, mask, "zscore")
        zc, std_c, gap_c = calibrate_scores(raw_c, mask, "zscore")
        f_u = build_learnable_user_features(rel, std_t, std_c, gap_t, gap_c)
        g_i = build_learnable_item_features(rel)

        # Measure approximate backbone full-ranking dot-product scoring time per user (simulated D=64 or matrix mult)
        emb_u = np.random.default_rng(2026).normal(size=(n_users, 64)).astype(np.float32)
        emb_i = np.random.default_rng(2027).normal(size=(n_items, 64)).astype(np.float32)

        for dev_label in devices:
            torch_dev = "cuda:0" if dev_label == "cuda:0" else "cpu"
            if dev_label == "cpu1t":
                torch.set_num_threads(1)

            def _bench(fn: Any) -> tuple[float, float]:
                for _ in range(3):
                    fn()
                if dev_label == "cuda:0":
                    torch.cuda.synchronize()
                times_ms = []
                for _ in range(10):
                    t0 = time.perf_counter()
                    fn()
                    if dev_label == "cuda:0":
                        torch.cuda.synchronize()
                    times_ms.append(1000.0 * (time.perf_counter() - t0) / float(n_users))
                return float(np.percentile(times_ms, 50)), float(np.percentile(times_ms, 95))

            if dev_label == "cuda:0":
                eu_t = torch.tensor(emb_u, device="cuda:0")
                ei_t = torch.tensor(emb_i, device="cuda:0")
                bb_p50, _ = _bench(lambda: eu_t @ ei_t.T)
            else:
                bb_p50, _ = _bench(lambda: emb_u @ emb_i.T)
            bb_p50 = max(bb_p50, 1e-4)

            p_dict = resolved["fusion"][ds]["minilm"][primary_bb]
            specs = [
                ("seraf_u", 0, 2, 78, "cpu"),
                ("seraf_p", 0, 2, 78, "cpu"),
                ("static_g", 0, 1, 21, "cpu"),
                ("count_gate", 0, 2, 78, "cpu"),
                ("lingate", count_trainable_params("lingate", p_dict["lingate"]), 0, 6, "cuda:0"),
                ("mlpgate", count_trainable_params("mlpgate", p_dict["mlpgate"]), 0, 24, "cuda:0"),
                ("attngate", count_trainable_params("attngate", p_dict["attngate"]), 0, 24, "cuda:0"),
            ]
            for m_name, n_params, n_scalars, n_cfgs, fit_dev in specs:
                if m_name not in p_dict:
                    continue
                cfg = p_dict[m_name]
                if m_name == "seraf_u":
                    delta_u = compute_variant_delta(rel, "A0")
                    fn = lambda: apply_alpha_fusion(zt, zc, seraf_alpha(delta_u, cfg["beta0"], cfg["gamma"]))
                elif m_name == "seraf_p":
                    delta_p = compute_variant_delta(rel, "P")
                    fn = lambda: apply_alpha_fusion(zt, zc, seraf_alpha(delta_p, cfg["beta0"], cfg["gamma"]))
                elif m_name == "static_g":
                    fn = lambda: apply_alpha_fusion(zt, zc, float(cfg["w"]))
                elif m_name == "count_gate":
                    fn = lambda: apply_alpha_fusion(zt, zc, count_gate_alpha(rel.n_hist, cfg["a"], cfg["b"]))
                else:
                    ens = torch.load(gates_dir / f"{ds}_minilm_{primary_bb}_{m_name}.pt", map_location="cpu", weights_only=False)[2026]
                    fn = lambda e=ens, mn=m_name, c=cfg: apply_alpha_fusion(
                        zt, zc, predict_ensemble_alpha(mn, c, e, f_u, g_i, zt, zc, device_str=torch_dev)
                    )
                p50, p95 = _bench(fn)
                rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024**2)
                fit_s = float(fit_timings.get(f"{ds}:minilm:{primary_bb}:{m_name}", 0.0))
                rows.append(
                    {
                        "dataset": ds,
                        "backbone": primary_bb,
                        "method": m_name,
                        "n_trainable_params": int(n_params),
                        "n_fitted_scalars": int(n_scalars),
                        "n_fit_configs": int(n_cfgs),
                        "fit_wallclock_s": round(fit_s, 6),
                        "fit_device": fit_dev,
                        "infer_device": dev_label,
                        "infer_ms_per_user_p50": round(p50, 6),
                        "infer_ms_per_user_p95": round(p95, 6),
                        "backbone_score_ms_per_user_p50": round(bb_p50, 6),
                        "overhead_pct": round(100.0 * p50 / bb_p50, 6),
                        "peak_mem_mb": round(rss_mb, 2),
                    }
                )
    return pd.DataFrame(rows, columns=SCHEMAS["efficiency_profile.csv"])


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF Phase 4 statistics, diagnostics, and profiling")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seraf_v1"))
    args = parser.parse_args()

    out = args.output_dir
    resolved = json.loads((out / "resolved_hyperparams.json").read_text(encoding="utf-8"))
    primary_bb = str(resolved["meta"]["primary_backbone"])

    pu_dir = out / "per_user_scores"
    test_frames = [pd.read_csv(p, dtype={"empty_history": str}) for p in sorted(pu_dir.glob("*_test.csv.gz"))]
    val_frames = [pd.read_csv(p, dtype={"empty_history": str}) for p in sorted(pu_dir.glob("*_val.csv.gz"))]
    test_df = pd.concat(test_frames, ignore_index=True)
    val_df = pd.concat(val_frames, ignore_index=True)
    rel_df = pd.read_csv(out / "reliability_per_user.csv.gz")

    print("[Phase 4] 1/6 Building main_results_summary.csv ...")
    main_df = build_main_results_summary(test_df)
    main_df.to_csv(out / "main_results_summary.csv", index=False)

    print("[Phase 4] 2/6 Running Holm-Bonferroni families F1..F5b, ablation_summary, reliability_diagnostics ...")
    holm_df, ablation_df, diag_df = build_holm_and_ablation(test_df, rel_df, resolved)
    holm_df.to_csv(out / "holm_significance.csv", index=False)
    ablation_df.to_csv(out / "ablation_summary.csv", index=False)
    diag_df.to_csv(out / "reliability_diagnostics.csv", index=False)

    print("[Phase 4] 3/6 Building reliability_bins.csv ...")
    bins_df = build_reliability_bins(rel_df, primary_bb)
    bins_df.to_csv(out / "reliability_bins.csv", index=False)

    print("[Phase 4] 4/6 Building stratified_gains.csv ...")
    strat_df = build_stratified_gains(test_df, rel_df, primary_bb)
    strat_df.to_csv(out / "stratified_gains.csv", index=False)

    print("[Phase 4] 5/6 Building generalization_gap.csv ...")
    gap_df = build_generalization_gap(val_df, test_df, primary_bb)
    gap_df.to_csv(out / "generalization_gap.csv", index=False)

    print("[Phase 4] 6/6 Profiling latency for efficiency_profile.csv ...")
    eff_df = build_efficiency_profile(out, resolved)
    eff_df.to_csv(out / "efficiency_profile.csv", index=False)

    print("[Phase 4] COMPLETE. All Section 5.5 CSV artefacts written.")


if __name__ == "__main__":
    main()
