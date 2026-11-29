#!/usr/bin/env python3
"""Exploratory post-hoc descriptive diagnostics for SERAF v2 (strictly read-only to locked artefacts).

Writes ONLY to outputs/seraf_v2/exploratory_diagnostics/:
  1. exploratory_popularity_concentration.csv
       Item-degree Gini (all pool & active items) and Top-1% / Top-5% / Top-10 interaction shares
       across all 4 categories x 5 densities, computed strictly from retained training logs.
  2. exploratory_best_tower_vs_seraf2.csv
       Descriptive comparison of seraf2_u against best_tower = argmax_{text, lightgcn} on validation
       (excluding popularity), with paired stratified bootstrap CIs (B=10,000), clearly labelled
       exploratory and separate from confirmatory F1.2.
  3. exploratory_attngate_no_item_deg_val_only.csv
       Validation-only ablation of AttnGate with item-degree feature log(1 + d_i) zeroed out
       (never touches test data), testing whether AttnGate's musical_instruments edge comes from
       item popularity weighting.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.constants import BOOTSTRAP_B, BOOTSTRAP_SEED, RHOS, SEEDS
from seraf.learnable_gates import fit_crossfitted_learnable_gate
from seraf.reliability import reliability_from_npz
from seraf.stats_eval import paired_cluster_bootstrap
from seraf.v2_core import DEV_DATASETS
from seraf.v2_stats import stratified_pooled_bootstrap

# Reuse exact v2 validation cell loader without modifying any locked module
from scripts.v2_phase2_fit_and_lockB import _load_scales_and_floors, load_v2_val_cells


def _gini(x: np.ndarray) -> float:
    """Exact Gini coefficient for non-negative array."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    total = float(np.sum(arr))
    if total <= 0.0:
        return 0.0
    s = np.sort(arr)
    n = s.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return float((2.0 * np.sum(idx * s) / (n * total)) - (n + 1.0) / n)


def run_popularity_concentration(v1_dir: Path, v2_dir: Path, out_dir: Path) -> None:
    """Diagnostic #2: Item-degree Gini and Top-1% share from training logs only (4 categories x 5 rhos)."""
    ms = pd.read_csv(v2_dir / "main_results_summary.csv")
    pop_lookup: dict[tuple[str, str], float] = {}
    pop_sub = ms[(ms["method"] == "pop") & (ms["protocol"] == "full") & (ms["metric"] == "ndcg10")]
    for r in pop_sub.itertuples():
        pop_lookup[(str(r.dataset), str(r.rho))] = float(r.mean)

    rows: list[dict[str, Any]] = []
    specs = (
        ("all_beauty", "development", v1_dir, False),
        ("handmade", "development", v1_dir, False),
        ("appliances", "confirmatory", v2_dir, True),
        ("musical_instruments", "confirmatory", v2_dir, True),
    )
    for ds, role, src_root, seed_varies in specs:
        for rho in RHOS:
            seed_metrics: list[dict[str, float]] = []
            for seed in SEEDS:
                rel_p = (
                    src_root / "caches" / ds / str(rho) / str(seed) / "reliability_minilm_val.npz"
                    if seed_varies
                    else src_root / "caches" / ds / str(rho) / "reliability_minilm_val.npz"
                )
                rel = reliability_from_npz(rel_p)
                deg = np.asarray(rel.item_degrees, dtype=np.float64)
                n_pool = int(deg.size)
                tot = float(np.sum(deg))
                active = deg[deg > 0.0]
                deg_desc = np.sort(deg)[::-1]
                k_1pct = max(1, int(math.ceil(0.01 * n_pool)))
                k_5pct = max(1, int(math.ceil(0.05 * n_pool)))
                k_10 = min(10, n_pool)
                seed_metrics.append(
                    {
                        "n_pool_items": float(n_pool),
                        "n_interactions": tot,
                        "frac_zero_deg_items": float(np.mean(deg <= 0.0)),
                        "mean_degree": float(np.mean(deg)),
                        "median_degree": float(np.median(deg)),
                        "p95_degree": float(np.percentile(deg, 95)),
                        "max_degree": float(deg_desc[0]) if n_pool > 0 else 0.0,
                        "gini_all_pool": _gini(deg),
                        "gini_active_items": _gini(active),
                        "top1pct_k": float(k_1pct),
                        "top1pct_share": float(np.sum(deg_desc[:k_1pct]) / tot) if tot > 0 else 0.0,
                        "top5pct_share": float(np.sum(deg_desc[:k_5pct]) / tot) if tot > 0 else 0.0,
                        "top10_items_share": float(np.sum(deg_desc[:k_10]) / tot) if tot > 0 else 0.0,
                        "max_item_share": float(deg_desc[0] / tot) if tot > 0 else 0.0,
                    }
                )
            df_s = pd.DataFrame(seed_metrics)
            rows.append(
                {
                    "dataset": ds,
                    "data_role": role,
                    "rho": int(rho),
                    "n_pool_items": int(round(df_s["n_pool_items"].mean())),
                    "n_interactions_mean": round(float(df_s["n_interactions"].mean()), 2),
                    "frac_zero_deg_items": round(float(df_s["frac_zero_deg_items"].mean()), 6),
                    "mean_degree": round(float(df_s["mean_degree"].mean()), 6),
                    "median_degree": round(float(df_s["median_degree"].mean()), 6),
                    "p95_degree": round(float(df_s["p95_degree"].mean()), 6),
                    "max_degree": round(float(df_s["max_degree"].mean()), 2),
                    "gini_all_pool": round(float(df_s["gini_all_pool"].mean()), 6),
                    "gini_all_pool_sd": round(float(df_s["gini_all_pool"].std(ddof=1)), 6),
                    "gini_active_items": round(float(df_s["gini_active_items"].mean()), 6),
                    "top1pct_n_items": int(round(df_s["top1pct_k"].mean())),
                    "top1pct_share": round(float(df_s["top1pct_share"].mean()), 6),
                    "top1pct_share_sd": round(float(df_s["top1pct_share"].std(ddof=1)), 6),
                    "top5pct_share": round(float(df_s["top5pct_share"].mean()), 6),
                    "top10_items_share": round(float(df_s["top10_items_share"].mean()), 6),
                    "max_item_share": round(float(df_s["max_item_share"].mean()), 6),
                    "pop_test_ndcg10_full": round(pop_lookup.get((ds, str(rho)), float("nan")), 6),
                    "analysis_role": "exploratory_training_log_only",
                }
            )

    out_p = out_dir / "exploratory_popularity_concentration.csv"
    pd.DataFrame(rows).to_csv(out_p, index=False)
    print(f"[Diag #2] Wrote {out_p} ({len(rows)} rows).")


def run_best_tower_excluding_pop(v2_dir: Path, out_dir: Path) -> None:
    """Diagnostic #3: seraf2_u vs best_tower = argmax_{text, lightgcn} on validation (excluding pop)."""
    pu_dir = v2_dir / "per_user_scores"
    primary_bb = "lightgcn"
    selected_towers: dict[tuple[str, int], str] = {}
    user_series: dict[tuple[str, str, str], pd.Series] = {}  # (ds, rho_lbl, method) -> Series indexed by user_id

    for ds in ("all_beauty", "handmade", "appliances", "musical_instruments"):
        val_df = pd.read_csv(pu_dir / f"{ds}_val.csv.gz")
        val_f = val_df[(val_df["protocol"] == "full") & (val_df["method"].isin(["text", primary_bb]))]
        for rho in RHOS:
            sub = val_f[val_f["rho"] == rho]
            m_text = float(sub[sub["method"] == "text"]["ndcg10"].mean())
            m_cf = float(sub[sub["method"] == primary_bb]["ndcg10"].mean())
            selected_towers[(ds, rho)] = "text" if m_text >= m_cf else primary_bb

        test_df = pd.read_csv(pu_dir / f"{ds}_test.csv.gz")
        tf = test_df[
            (test_df["protocol"] == "full")
            & (
                ((test_df["method"] == "seraf2_u") & (test_df["backbone"] == primary_bb))
                | (test_df["method"].isin(["text", primary_bb]))
            )
        ]
        # Per-rho per-user mean over 5 seeds
        ser_rhos: list[pd.Series] = []
        bt_rhos: list[pd.Series] = []
        for rho in RHOS:
            win = selected_towers[(ds, rho)]
            s_u = tf[(tf["rho"] == rho) & (tf["method"] == "seraf2_u")].groupby("user_id")["ndcg10"].mean()
            b_u = tf[(tf["rho"] == rho) & (tf["method"] == win)].groupby("user_id")["ndcg10"].mean()
            common = s_u.index.intersection(b_u.index).sort_values()
            s_u = s_u.loc[common]
            b_u = b_u.loc[common]
            user_series[(ds, str(rho), "seraf2_u")] = s_u
            user_series[(ds, str(rho), "best_tower")] = b_u
            ser_rhos.append(s_u)
            bt_rhos.append(b_u)

        # Average over 5 rhos per user
        user_series[(ds, "avg", "seraf2_u")] = pd.concat(ser_rhos, axis=1).mean(axis=1)
        user_series[(ds, "avg", "best_tower")] = pd.concat(bt_rhos, axis=1).mean(axis=1)

    rows: list[dict[str, Any]] = []
    rho_labels = ["avg"] + [str(r) for r in RHOS]

    # 1. Pooled new (equal 0.5 weight on appliances & musical_instruments)
    for rl in rho_labels:
        a1 = user_series[("appliances", rl, "seraf2_u")].to_numpy(dtype=np.float64)
        b1 = user_series[("appliances", rl, "best_tower")].to_numpy(dtype=np.float64)
        a2 = user_series[("musical_instruments", rl, "seraf2_u")].to_numpy(dtype=np.float64)
        b2 = user_series[("musical_instruments", rl, "best_tower")].to_numpy(dtype=np.float64)
        bt = stratified_pooled_bootstrap(a1, b1, a2, b2, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
        rel_pct = 100.0 * bt["delta"] / bt["mean_b"] if abs(bt["mean_b"]) > 1e-12 else 0.0
        sel_desc = (
            json.dumps({
                "appliances": {str(r): selected_towers[("appliances", r)] for r in RHOS},
                "musical_instruments": {str(r): selected_towers[("musical_instruments", r)] for r in RHOS},
            })
            if rl == "avg"
            else f"app:{selected_towers[('appliances', int(rl))]};mi:{selected_towers[('musical_instruments', int(rl))]}"
        )
        rows.append(
            {
                "dataset": "pooled_new",
                "data_role": "exploratory_posthoc_excluding_pop",
                "rho": rl,
                "protocol": "full",
                "metric": "ndcg10",
                "selected_best_tower": sel_desc,
                "seraf2_u_mean": round(bt["mean_a"], 6),
                "best_tower_mean": round(bt["mean_b"], 6),
                "delta": round(bt["delta"], 6),
                "rel_delta_pct": round(rel_pct, 4),
                "ci_low": round(bt["ci_low"], 6),
                "ci_high": round(bt["ci_high"], 6),
                "p_two_sided_unadjusted": round(bt["p_raw"], 6),
                "n_users": int(bt["n_users"]),
                "B": BOOTSTRAP_B,
            }
        )

    # 2. Per-category rows
    for ds in ("appliances", "musical_instruments", "all_beauty", "handmade"):
        role = "exploratory_dev_excluding_pop" if ds in DEV_DATASETS else "exploratory_posthoc_excluding_pop"
        for rl in rho_labels:
            a = user_series[(ds, rl, "seraf2_u")].to_numpy(dtype=np.float64)
            b = user_series[(ds, rl, "best_tower")].to_numpy(dtype=np.float64)
            bt = paired_cluster_bootstrap(a, b, n_boot=BOOTSTRAP_B, seed=BOOTSTRAP_SEED)
            rel_pct = 100.0 * bt["delta"] / bt["mean_b"] if abs(bt["mean_b"]) > 1e-12 else 0.0
            sel_desc = (
                json.dumps({str(r): selected_towers[(ds, r)] for r in RHOS})
                if rl == "avg"
                else selected_towers[(ds, int(rl))]
            )
            rows.append(
                {
                    "dataset": ds,
                    "data_role": role,
                    "rho": rl,
                    "protocol": "full",
                    "metric": "ndcg10",
                    "selected_best_tower": sel_desc,
                    "seraf2_u_mean": round(bt["mean_a"], 6),
                    "best_tower_mean": round(bt["mean_b"], 6),
                    "delta": round(bt["delta"], 6),
                    "rel_delta_pct": round(rel_pct, 4),
                    "ci_low": round(bt["ci_low"], 6),
                    "ci_high": round(bt["ci_high"], 6),
                    "p_two_sided_unadjusted": round(bt["p_raw"], 6),
                    "n_users": int(a.size),
                    "B": BOOTSTRAP_B,
                }
            )

    out_p = out_dir / "exploratory_best_tower_vs_seraf2.csv"
    pd.DataFrame(rows).to_csv(out_p, index=False)
    print(f"[Diag #3] Wrote {out_p} ({len(rows)} rows).")


def run_attngate_no_item_deg_val_only(
    v1_dir: Path,
    v2_dir: Path,
    out_dir: Path,
    dataset: str,
    device: str,
) -> None:
    """Diagnostic #4: AttnGate without log(1 + d_i) item feature on VALIDATION ONLY (never touches test)."""
    t0 = time.perf_counter()
    primary_bb = "lightgcn"
    sigma0_map, gsd_map, floors_map = _load_scales_and_floors(v2_dir)
    val_cells = load_v2_val_cells(v1_dir, v2_dir, dataset, primary_bb, sigma0_map, gsd_map, floors_map)

    # Zero out column 0 of g_i (log(1 + d_i)) while preserving column 1 (q_i)
    for cell in val_cells.values():
        g_mod = cell["g_i"].copy()
        g_mod[:, 0] = 0.0
        cell["g_i"] = g_mod

    print(f"[Diag #4] Fitting AttnGate (no item degree, VAL ONLY) on {dataset} ({device}) ...")
    best_p, _ens, rows = fit_crossfitted_learnable_gate(
        "attngate", dataset, "minilm", primary_bb, val_cells, SEEDS, device_str=device
    )
    elapsed = time.perf_counter() - t0
    df_rows = pd.DataFrame(rows)
    sel_df = df_rows[df_rows["selected"] == "true"]
    per_rho_ab = {int(r): float(g["val_ndcg10_full"].mean()) for r, g in sel_df.groupby("rho")}
    avg_ab = float(sel_df["val_ndcg10_full"].mean())

    # Compare against locked validation scores from Phase 2 (read-only)
    resolved = json.loads((v2_dir / "resolved_hyperparams_v2.json").read_text(encoding="utf-8"))
    val_pu = pd.read_csv(v2_dir / "per_user_scores" / f"{dataset}_val.csv.gz")
    val_pu = val_pu[(val_pu["protocol"] == "full") & (val_pu["backbone"] == primary_bb)]

    # Pull locked Phase 2 cross-fitted val per-rho for attngate from phase2_parts (exact apples-to-apples!)
    p2_part = v2_dir / "phase2_parts" / f"{dataset}_val_selection.csv"
    per_rho_full_cv: dict[int, float] = {}
    avg_full_cv = float(resolved["fusion"][dataset]["minilm"][primary_bb]["attngate"].get("val_ndcg10_full_avg", float("nan")))
    if p2_part.is_file():
        p2_df = pd.read_csv(p2_part)
        ag_sel = p2_df[(p2_df["backbone"] == primary_bb) & (p2_df["method"] == "attngate") & (p2_df["selected"].astype(str) == "true")]
        if not ag_sel.empty:
            per_rho_full_cv = {int(r): float(g["val_ndcg10_full"].mean()) for r, g in ag_sel.groupby("rho")}
            avg_full_cv = float(ag_sel["val_ndcg10_full"].mean())

    part_out = {
        "dataset": dataset,
        "elapsed_s": round(elapsed, 2),
        "best_params_no_item_deg": best_p,
        "best_params_locked_full": resolved["fusion"][dataset]["minilm"][primary_bb]["attngate"],
        "attngate_cv_val_full_avg": round(avg_full_cv, 6),
        "attngate_no_item_deg_cv_val_avg": round(avg_ab, 6),
        "delta_no_item_deg_minus_full": round(avg_ab - avg_full_cv, 6),
        "per_rho_cv_val_full": {str(k): round(v, 6) for k, v in per_rho_full_cv.items()},
        "per_rho_cv_val_no_item_deg": {str(k): round(v, 6) for k, v in per_rho_ab.items()},
        "ref_locked_val_avg": {
            m: round(float(val_pu[val_pu["method"] == m]["ndcg10"].mean()), 6)
            for m in ("attngate", "mlpgate", "lingate", "seraf2_u", "seraf2_p")
        },
        "ref_locked_val_per_rho": {
            m: {
                str(rho): round(float(val_pu[(val_pu["method"] == m) & (val_pu["rho"] == rho)]["ndcg10"].mean()), 6)
                for rho in RHOS
            }
            for m in ("attngate", "mlpgate", "seraf2_u", "seraf2_p")
        },
    }
    (out_dir / f"attngate_no_item_deg_{dataset}.json").write_text(json.dumps(part_out, indent=2), encoding="utf-8")
    print(
        f"[Diag #4] {dataset} DONE ({elapsed:.1f}s): "
        f"AttnGate full CV val={avg_full_cv:.6f} -> no_item_deg CV val={avg_ab:.6f} "
        f"(delta={avg_ab - avg_full_cv:+.6f})"
    )


def merge_attngate_parts(out_dir: Path) -> None:
    """Combine appliances & musical_instruments validation-only AttnGate ablation parts into one clean CSV."""
    rows: list[dict[str, Any]] = []
    for ds in ("appliances", "musical_instruments"):
        p = out_dir / f"attngate_no_item_deg_{ds}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        # Overall avg row
        full_v = float(d["attngate_cv_val_full_avg"])
        ab_v = float(d["attngate_no_item_deg_cv_val_avg"])
        rows.append(
            {
                "dataset": ds,
                "rho": "avg",
                "split": "val_5fold_cv_only",
                "attngate_full_cv_val": round(full_v, 6),
                "attngate_no_item_deg_cv_val": round(ab_v, 6),
                "delta_no_item_deg_minus_full": round(ab_v - full_v, 6),
                "rel_delta_pct": round(100.0 * (ab_v - full_v) / full_v, 4) if full_v > 0 else 0.0,
                "ref_mlpgate_val": d["ref_locked_val_avg"]["mlpgate"],
                "ref_seraf2_u_val": d["ref_locked_val_avg"]["seraf2_u"],
                "ref_seraf2_p_val": d["ref_locked_val_avg"]["seraf2_p"],
                "selected_params_no_item_deg": json.dumps(d["best_params_no_item_deg"], sort_keys=True),
                "analysis_role": "exploratory_val_only_no_test_access",
            }
        )
        for rho in RHOS:
            rs = str(rho)
            fv = float(d["per_rho_cv_val_full"].get(rs, float("nan")))
            av = float(d["per_rho_cv_val_no_item_deg"].get(rs, float("nan")))
            rows.append(
                {
                    "dataset": ds,
                    "rho": rs,
                    "split": "val_5fold_cv_only",
                    "attngate_full_cv_val": round(fv, 6),
                    "attngate_no_item_deg_cv_val": round(av, 6),
                    "delta_no_item_deg_minus_full": round(av - fv, 6),
                    "rel_delta_pct": round(100.0 * (av - fv) / fv, 4) if fv > 0 else 0.0,
                    "ref_mlpgate_val": d["ref_locked_val_per_rho"]["mlpgate"][rs],
                    "ref_seraf2_u_val": d["ref_locked_val_per_rho"]["seraf2_u"][rs],
                    "ref_seraf2_p_val": d["ref_locked_val_per_rho"]["seraf2_p"][rs],
                    "selected_params_no_item_deg": "",
                    "analysis_role": "exploratory_val_only_no_test_access",
                }
            )
    out_csv = out_dir / "exploratory_attngate_no_item_deg_val_only.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[Diag #4 Merge] Wrote {out_csv} ({len(rows)} rows).")


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF v2 optional exploratory diagnostics (read-only to locks)")
    parser.add_argument("--v1-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--v2-dir", type=Path, default=Path("outputs/seraf_v2"))
    parser.add_argument("--task", choices=["pop_conc", "best_tower", "attngate_val", "merge_attngate"], required=True)
    parser.add_argument("--dataset", type=str, default="appliances")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    out_dir = args.v2_dir / "exploratory_diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.task == "pop_conc":
        run_popularity_concentration(args.v1_dir, args.v2_dir, out_dir)
    elif args.task == "best_tower":
        run_best_tower_excluding_pop(args.v2_dir, out_dir)
    elif args.task == "attngate_val":
        run_attngate_no_item_deg_val_only(args.v1_dir, args.v2_dir, out_dir, args.dataset, args.device)
    elif args.task == "merge_attngate":
        merge_attngate_parts(out_dir)


if __name__ == "__main__":
    main()
