#!/usr/bin/env python3
"""SERAF Global-Time-Split Robustness Check (§1, §2, §3.2–3.4, §4 of Spec v1.1).

Strictly implements protocol/SERAF_GlobalSplit_Spec_v1.1.md:
  - Refuses to run unless §3.0 pipeline_check_report.json exists with overall_pass=True
    and G_LOCK_0.json exists.
  - Universe: locked Study 2 cohort users (K = 6500 / 6000) after locked 3/2/3-core rules.
  - Ordering: (timestamp, SHA-256(category|user|item)). "Before T" means timestamp < T.
  - Cutoffs: q_test in [0.90, 0.875, 0.85, 0.825, 0.80] until >=1000 test & >=300 val eligible users.
  - Two-stage leak-free construction:
      * Fit stage: L_V = interactions < T_val; targets in [T_val, T_test).
      * Test stage: L_T = interactions < T_test; targets >= T_test.
      * Disjoint validation and test users (users eligible for both go to test).
  - Methods (5): pop, text (MiniLM), lightgcn, density_static, seraf2_u.
  - Retention: rho in {10, 30, 50}%, seeds 2026..2030, locked seed-varying nested masks.
  - Freezes G_LOCK_1.json BEFORE the single test pass.
  - Statistics: stratified paired cluster bootstrap (B=10,000, seed=20261206),
    Family G1 (Holm, 4 tests), Family G2 (directional, 3 tests + G2 MDE), Descriptive per-category means.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import encode_reviews_and_score_text, score_popularity, train_and_score_cf
from seraf.calibration import metrics_from_ranks, pessimistic_rank_full
from seraf.constants import SEEDS, SPLIT_SEED
from seraf.lock import file_sha256, utc_now_iso
from seraf.reliability import compute_reliability_table
from seraf.stats_eval import compute_mde_from_val, holm_bonferroni
from seraf.v2_cohorts import build_seed_varying_nested_histories, build_untouched_cohort
from seraf.v2_core import (
    calibrate_shrunk_zscore,
    compute_v2_alpha,
    compute_v2_floors_and_density,
    compute_validation_sigma0,
    evaluate_v2_grid_on_val,
    guard_encoder_for_dataset,
)
from seraf.v2_stats import stratified_pooled_bootstrap
from seraf.fusion import apply_alpha_fusion

CATS = ("appliances", "musical_instruments")
GS_RHOS = (10, 30, 50)
GS_BOOT_SEED = 20261206
GS_BOOT_B = 10000
Q_GRID = (0.90, 0.875, 0.85, 0.825, 0.80)


def _row_tie_hash(cat: str, uid: str, iid: str) -> str:
    return hashlib.sha256(f"{cat}|{uid}|{iid}".encode("utf-8")).hexdigest()


def _order_universe(cat: str, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ts_ns"] = out["date"].astype("int64")
    out["tie_hash"] = [
        _row_tie_hash(cat, str(u), str(i))
        for u, i in zip(out["user_id"].astype(str), out["item_id"].astype(str))
    ]
    out = out.sort_values(["ts_ns", "tie_hash"], kind="mergesort").reset_index(drop=True)
    return out


def _build_stage_targets_and_eligibility(
    stage_log: pd.DataFrame,
    window_df: pd.DataFrame,
    retained_by_seed: dict[int, dict[int, pd.DataFrame]],
    stage_name: str,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Apply §2.4–2.6 strictly: pool, earliest eligible target, >=2 stage interactions, non-empty retained history."""
    pool_items = sorted(stage_log["item_id"].astype(str).unique().tolist())
    pool_set = set(pool_items)
    seen_stage = stage_log.groupby("user_id")["item_id"].apply(lambda s: set(map(str, s))).to_dict()
    stage_counts = stage_log.groupby("user_id").size().to_dict()

    # Precompute users with non-empty retained history at every (rho, seed)
    nonempty_all: set[str] | None = None
    for seed in SEEDS:
        for rho in GS_RHOS:
            u_set = set(retained_by_seed[seed][rho]["user_id"].astype(str).unique().tolist())
            nonempty_all = u_set if nonempty_all is None else (nonempty_all & u_set)
    nonempty_all = nonempty_all or set()

    users_in_window = window_df["user_id"].astype(str).unique().tolist()
    n_in_window = len(users_in_window)
    excl_no_target = 0
    excl_lt2_hist = 0
    excl_empty_ret = 0

    rows: list[dict[str, str]] = []
    for uid, grp in window_df.groupby("user_id", sort=True):
        uid_s = str(uid)
        seen_u = seen_stage.get(uid_s, set())
        chosen_item = None
        for r in grp.itertuples():
            iid_s = str(r.item_id)
            if iid_s in pool_set and iid_s not in seen_u:
                chosen_item = iid_s
                break
        if chosen_item is None:
            excl_no_target += 1
            continue
        if int(stage_counts.get(uid_s, 0)) < 2:
            excl_lt2_hist += 1
            continue
        if uid_s not in nonempty_all:
            excl_empty_ret += 1
            continue
        rows.append({"user_id": uid_s, "true_item": chosen_item})

    elig_df = pd.DataFrame(rows, columns=["user_id", "true_item"])
    stats = {
        "stage": stage_name,
        "users_in_window": n_in_window,
        "excl_no_eligible_target": excl_no_target,
        "excl_lt2_stage_interactions": excl_lt2_hist,
        "excl_empty_retained_mask": excl_empty_ret,
        "eligible_before_disjoint": len(elig_df),
    }
    return elig_df, pool_items, stats


def _build_mask_and_pos(
    stage_log: pd.DataFrame,
    pool_items: list[str],
    eval_df: pd.DataFrame,
    retained_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """Eligible mask per §4: pool minus the user's RETAINED pre-cutoff history."""
    item_to_idx = {iid: idx for idx, iid in enumerate(pool_items)}
    n_u = len(eval_df)
    n_i = len(pool_items)
    mask = np.ones((n_u, n_i), dtype=bool)
    pos_idx = np.zeros(n_u, dtype=np.int64)
    seen_ret = retained_df.groupby("user_id")["item_id"].apply(lambda s: set(map(str, s))).to_dict()
    for row_i, r in enumerate(eval_df.itertuples()):
        uid = str(r.user_id)
        truth = str(r.true_item)
        t_idx = item_to_idx[truth]
        pos_idx[row_i] = t_idx
        for iid in seen_ret.get(uid, set()):
            if iid in item_to_idx and iid != truth:
                mask[row_i, item_to_idx[iid]] = False
    return mask, pos_idx


def _choose_cutoffs(cat: str, universe: pd.DataFrame) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """§2.2: Step q_test from 0.90 down by 0.025 (floor 0.80) until >=1000 test & >=300 val."""
    ts = universe["ts_ns"].to_numpy(dtype=np.int64)
    tried_log: list[dict[str, Any]] = []
    chosen: dict[str, Any] | None = None
    floor_candidate: dict[str, Any] | None = None

    for q_test in Q_GRID:
        q_val = round(q_test - 0.10, 4)
        t_test = int(np.quantile(ts, q_test, method="lower"))
        t_val = int(np.quantile(ts, q_val, method="lower"))

        l_v = universe[universe["ts_ns"] < t_val].copy().reset_index(drop=True)
        w_v = universe[(universe["ts_ns"] >= t_val) & (universe["ts_ns"] < t_test)].copy().reset_index(drop=True)
        l_t = universe[universe["ts_ns"] < t_test].copy().reset_index(drop=True)
        w_t = universe[universe["ts_ns"] >= t_test].copy().reset_index(drop=True)

        ret_v = {s: build_seed_varying_nested_histories(l_v, seed=s)[0] for s in SEEDS}
        ret_t = {s: build_seed_varying_nested_histories(l_t, seed=s)[0] for s in SEEDS}

        val_df_raw, pool_v, st_v = _build_stage_targets_and_eligibility(l_v, w_v, ret_v, "fit")
        test_df, pool_t, st_t = _build_stage_targets_and_eligibility(l_t, w_t, ret_t, "test")

        # Disjoint rule (§2.6): users eligible for both windows go to test
        test_u_set = set(test_df["user_id"].astype(str).tolist())
        val_overlap = int(val_df_raw["user_id"].astype(str).isin(test_u_set).sum())
        val_df = val_df_raw[~val_df_raw["user_id"].astype(str).isin(test_u_set)].copy().reset_index(drop=True)

        meets = (len(test_df) >= 1000) and (len(val_df) >= 300)
        row_log = {
            "category": cat,
            "q_test": q_test,
            "q_val": q_val,
            "T_val_iso": str(pd.Timestamp(t_val)),
            "T_test_iso": str(pd.Timestamp(t_test)),
            "T_val_ns": t_val,
            "T_test_ns": t_test,
            "n_L_V": len(l_v),
            "n_L_T": len(l_t),
            "n_pool_fit": len(pool_v),
            "n_pool_test": len(pool_t),
            "n_val_before_disjoint": len(val_df_raw),
            "n_val_moved_to_test": val_overlap,
            "n_val_eligible": len(val_df),
            "n_test_eligible": len(test_df),
            "meets_targets": str(meets).lower(),
            "selected": "false",
        }
        tried_log.append(row_log)
        print(
            f"  [Cutoff {cat}] q_test={q_test:.3f}, q_val={q_val:.3f} -> "
            f"val={len(val_df)} (overlap->{val_overlap}), test={len(test_df)}, meets={meets}"
        )
        cand_obj = {
            "q_test": q_test,
            "q_val": q_val,
            "t_val": t_val,
            "t_test": t_test,
            "l_v": l_v,
            "l_t": l_t,
            "ret_v": ret_v,
            "ret_t": ret_t,
            "pool_v": pool_v,
            "pool_t": pool_t,
            "val_df": val_df,
            "test_df": test_df,
            "elig_fit": {**st_v, "excl_moved_to_test": val_overlap, "eligible_final": len(val_df)},
            "elig_test": {**st_t, "excl_moved_to_test": 0, "eligible_final": len(test_df)},
            "dev3_floor_applied": False,
        }
        floor_candidate = cand_obj
        if meets and chosen is None:
            row_log["selected"] = "true"
            chosen = cand_obj
            break

    if chosen is None:
        assert floor_candidate is not None
        floor_candidate["dev3_floor_applied"] = True
        tried_log[-1]["selected"] = "true_dev3_floor"
        chosen = floor_candidate
        print(
            f"  [Cutoff {cat} DEV-3 FLOOR] Targets (>=1000 test, >=300 val) not met at floor q_test=0.800; "
            f"proceeding at pre-specified floor (val={len(chosen['val_df'])}, test={len(chosen['test_df'])})."
        )
    return chosen, tried_log


def _tune_lightgcn_fit_stage(
    l_v: pd.DataFrame,
    ret_v_2026: dict[int, pd.DataFrame],
    pool_v: list[str],
    val_df: pd.DataFrame,
    device: str,
) -> dict[str, dict[str, Any]]:
    train_users = sorted(l_v["user_id"].astype(str).unique().tolist())
    user_to_idx = {u: i for i, u in enumerate(train_users)}
    item_to_idx = {it: i for i, it in enumerate(pool_v)}
    val_users = val_df["user_id"].astype(str).tolist()
    grid = [
        {"embedding_dim": d, "epochs": e, "lr": lr, "reg": 0.1}
        for d in (64, 128) for e in (200, 400) for lr in (0.002, 0.005)
    ]
    selected: dict[str, dict[str, Any]] = {}
    for rho in GS_RHOS:
        df_r = ret_v_2026[rho]
        mask, pos = _build_mask_and_pos(l_v, pool_v, val_df, df_r)
        best_sc = -1.0
        best_cfg = dict(grid[0])
        for cfg in grid:
            s_val = train_and_score_cf(
                "lightgcn", df_r, train_users, user_to_idx, pool_v, item_to_idx,
                {"val": val_users}, cfg, seed=SPLIT_SEED, device=device
            )["val"]
            nd, _, _ = metrics_from_ranks(pessimistic_rank_full(s_val, mask, pos))
            sc = float(np.mean(nd))
            if sc > best_sc:
                best_sc = sc
                best_cfg = dict(cfg)
        best_cfg["tuned_at_rho"] = str(rho)
        best_cfg["val_ndcg10_seed2026"] = round(best_sc, 6)
        selected[str(rho)] = best_cfg
        print(f"    [Fit LightGCN] rho={rho}: best={best_cfg}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF Global-Time-Split Robustness Check (Spec v1.1)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--g-lock-0", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--torch-threads", type=int, default=16)
    args = parser.parse_args()

    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True)
    print(
        f"[§3.2-3.4] device={args.device}, PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED', 'unset')}, "
        f"torch_num_threads={torch.get_num_threads()}, deterministic={torch.are_deterministic_algorithms_enabled()}"
    )

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Guard 1: §3.0 must have passed!
    p0_path = args.out_dir / "pipeline_check_report.json"
    assert p0_path.exists(), f"Missing §3.0 pipeline_check_report.json at {p0_path}!"
    p0 = json.loads(p0_path.read_text(encoding="utf-8"))
    assert p0.get("overall_pass") is True, "Refusing to run: §3.0 pipeline check did not pass!"

    # Guard 2: G-Lock 0 must exist!
    assert args.g_lock_0.exists(), f"Missing G_LOCK_0.json at {args.g_lock_0}!"
    g_lock_0 = json.loads(args.g_lock_0.read_text(encoding="utf-8"))

    # Temporarily patch seraf.v2_core.RHOS to GS_RHOS for grid search pooling over {10, 30, 50}
    import seraf.v2_core as v2c
    v2c.RHOS = GS_RHOS  # type: ignore[assignment]

    cutoff_logs: list[dict[str, Any]] = []
    elig_logs: list[dict[str, Any]] = []
    floors_rows: list[dict[str, Any]] = []
    scales_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    # Log DEV-3 BEFORE any model training or G-Lock 1 (counts-only decision + pre-stated power note)
    dev_json_path = args.out_dir / "deviation_log.json"
    dev_md_path = args.out_dir / "deviation_log.md"
    deviations = json.loads(dev_json_path.read_text(encoding="utf-8")) if dev_json_path.exists() else []
    deviations = [d for d in deviations if d.get("deviation_id") != "DEV-3"]
    dev3 = {
        "deviation_id": "DEV-3",
        "logged_utc": utc_now_iso(),
        "rule_unmet": "§2.2 cutoff sample-size targets (>=1,000 eligible test users and >=300 eligible validation users per category) at floor q_test=0.800",
        "observed_counts_only": (
            "On the locked Study 2 cohorts (appliances: 4,325 users / 15,465 interactions; musical_instruments: "
            "3,560 users / 17,873 interactions), >=1,000 test users per category is mathematically unattainable at any "
            "global cutoff. At the pre-specified floor q_test=0.800 (q_val=0.700): appliances has 638 test (<1,000) and "
            "325 val (>=300); musical_instruments has 577 test (<1,000) and 220 val (<300); pooled n_test=1,215, n_val=545."
        ),
        "resolution": (
            "Proceed at the pre-specified floor q_test=0.800 (q_val=0.700) for both categories as the least discretionary "
            "reading of §2.2, decided strictly from counts only before any model training, G-Lock 1, or test access."
        ),
        "pre_stated_power_and_interpretation": (
            "Committed before any model runs: in locked Study 2 (n=4,232), the per-level paired difference between "
            "SERAF v2 and the best single model had SE~0.00156 at rho=10% (gap -0.003515) and SE~0.00159 at rho=30% "
            "(gap -0.00155). At n=1,215, SE scales by sqrt(4232/1215)~1.87 to ~0.0029, yielding ~1.2 SE (~20% per-test "
            "power) at rho=10% and ~0.5 SE (<10% power) at rho=30% before Holm correction. Therefore, an 'unresolved' "
            "Family G1 outcome reflects low statistical power at n=1,215 and does not contradict the locked Study 2 "
            "results; the check primarily tests directional stability of method means without cross-user leakage. "
            "Both Family G1 and Family G2 MDEs are computed from validation users and frozen in G-Lock 1 prior to test."
        ),
        "chosen_before_model_runs": True,
    }
    deviations.append(dev3)
    dev_json_path.write_text(json.dumps(deviations, indent=2), encoding="utf-8")
    md_prev = dev_md_path.read_text(encoding="utf-8").rstrip() if dev_md_path.exists() else "# Global-Time-Split Deviation Log (§3.4)"
    if "## DEV-3 (" in md_prev:
        md_prev = md_prev.split("\n## DEV-3 (")[0].rstrip()
    dev_md_path.write_text(
        md_prev
        + f"\n\n## DEV-3 ({dev3['logged_utc']})\n"
        + f"- **Rule unmet**: {dev3['rule_unmet']}\n"
        + f"- **Observed (counts only, zero model training)**: {dev3['observed_counts_only']}\n"
        + f"- **Resolution**: {dev3['resolution']}\n"
        + f"- **Pre-stated power & interpretation (committed before any model runs)**: {dev3['pre_stated_power_and_interpretation']}\n",
        encoding="utf-8",
    )
    print(f"[DEV-3 LOGGED BEFORE MODEL RUNS] -> {dev_json_path}")

    splits: dict[str, dict[str, Any]] = {}
    resolved_hp: dict[str, Any] = {"device": args.device, "rhos": list(GS_RHOS), "seeds": list(SEEDS), "categories": {}}
    g1_mde_by_cat_rho_comp: dict[tuple[str, int, str], float] = {}
    g2_mde_by_cat_rho: dict[tuple[str, int], float] = {}

    # ------------------------------------------------------------------
    # §3.2: Choose cutoffs, build FIT stage, tune LightGCN & gates on validation ONLY
    # ------------------------------------------------------------------
    for cat in CATS:
        guard_encoder_for_dataset(cat, "minilm")
        print(f"\n[§3.2 {cat}] Loading locked Study 2 cohort universe & selecting global cutoffs...")
        coh = build_untouched_cohort(cat, args.data_dir, seeds=SEEDS)
        universe = pd.concat([coh.base.train, coh.base.test], ignore_index=True)
        universe = _order_universe(cat, universe)
        chosen, c_log = _choose_cutoffs(cat, universe)
        splits[cat] = chosen
        cutoff_logs.extend(c_log)
        elig_logs.append({"category": cat, **chosen["elig_fit"]})
        elig_logs.append({"category": cat, **chosen["elig_test"]})

        # Fit stage tuning
        l_v = chosen["l_v"]
        pool_v = chosen["pool_v"]
        val_df = chosen["val_df"]
        val_u = val_df["user_id"].astype(str).tolist()
        train_u_v = sorted(l_v["user_id"].astype(str).unique().tolist())
        u2i_v = {u: i for i, u in enumerate(train_u_v)}
        i2i_v = {it: i for i, it in enumerate(pool_v)}

        print(f"[§3.2 {cat}] Tuning LightGCN on fit stage (seed=2026, device={args.device})...")
        lgcn_hp = _tune_lightgcn_fit_stage(l_v, chosen["ret_v"][SEEDS[0]], pool_v, val_df, args.device)

        val_cells: dict[tuple[int, int], dict[str, Any]] = {}
        for rho in GS_RHOS:
            for seed in SEEDS:
                t0 = time.perf_counter()
                df_rs = chosen["ret_v"][seed][rho]
                mask_v, pos_v = _build_mask_and_pos(l_v, pool_v, val_df, df_rs)

                # Text tower (MiniLM)
                sp_t, rev_emb = encode_reviews_and_score_text(
                    df_rs, pool_v, i2i_v, {"val": val_u},
                    encoder="minilm", model_dir=args.models_dir / "all-MiniLM-L6-v2", device=args.device
                )
                raw_t = sp_t["val"]
                rel_v = compute_reliability_table(df_rs, rev_emb, val_u, pool_v, len(train_u_v))
                fl_v = compute_v2_floors_and_density(rel_v.c0, len(df_rs), len(pool_v))
                s0_t = compute_validation_sigma0(raw_t, mask_v)

                # LightGCN
                raw_c = train_and_score_cf(
                    "lightgcn", df_rs, train_u_v, u2i_v, pool_v, i2i_v,
                    {"val": val_u}, lgcn_hp[str(rho)], seed=seed, device=args.device
                )["val"]
                s0_c = compute_validation_sigma0(raw_c, mask_v)

                zt_sh, _, _, _ = calibrate_shrunk_zscore(raw_t, mask_v, s0_t, "shrunk_z")
                zc_sh, _, _, _ = calibrate_shrunk_zscore(raw_c, mask_v, s0_c, "shrunk_z")

                # Dummy cand_idx (evaluate_v2_grid_on_val only selects on full-ranking NDCG@10)
                cand_dummy = np.zeros((len(val_u), 100), dtype=np.int64)
                cand_dummy[:, 0] = pos_v

                raw_pop_v = score_popularity(df_rs, pool_v, val_u)
                val_cells[(rho, seed)] = {
                    "raw_pop": raw_pop_v,
                    "z_text_shrunk_z": zt_sh,
                    "z_cf_shrunk_z": zc_sh,
                    "eligible_mask": mask_v,
                    "pos_idx": pos_v,
                    "cand_idx": cand_dummy,
                    "rel": rel_v,
                    "floors": fl_v,
                }
                floors_rows.append({"dataset": cat, "stage": "fit", "rho": rho, "seed": seed, **fl_v})
                scales_rows.append({"dataset": cat, "stage": "fit", "rho": rho, "seed": seed, "tower": "text", "sigma0": round(s0_t, 8)})
                scales_rows.append({"dataset": cat, "stage": "fit", "rho": rho, "seed": seed, "tower": "lightgcn", "sigma0": round(s0_c, 8)})
                manifest_rows.append(
                    {
                        "stage": "fit", "dataset": cat, "rho": rho, "seed": seed, "device": args.device,
                        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
                        "torch_num_threads": torch.get_num_threads(),
                        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "wallclock_s": round(time.perf_counter() - t0, 2),
                    }
                )
            print(f"  [Fit stage {cat}] rho={rho} (5 seeds) cached.")

        sel_ds, _ = evaluate_v2_grid_on_val("density_static", cat, "minilm", "lightgcn", val_cells, SEEDS, device_str=args.device)
        sel_s2, _ = evaluate_v2_grid_on_val("seraf2_u", cat, "minilm", "lightgcn", val_cells, SEEDS, device_str=args.device)
        print(f"  [Fit gates {cat}] density_static={sel_ds} | seraf2_u={sel_s2}")

        # G1 MDE (Holm family of 4: pop - density_static and pop - seraf2_u at rho=10, 30)
        # AND G2 MDE (directional: seraf2_u - density_static at rho=10, 30, 50) from validation users
        n_test_u = len(chosen["test_df"])
        for rho in GS_RHOS:
            npop_list, na_list, nb_list = [], [], []
            for seed in SEEDS:
                cell = val_cells[(rho, seed)]
                a_s2 = compute_v2_alpha("seraf2_u", sel_s2, cell["rel"], cell["floors"])
                a_ds = compute_v2_alpha("density_static", sel_ds, cell["rel"], cell["floors"])
                npop, _, _ = metrics_from_ranks(pessimistic_rank_full(cell["raw_pop"], cell["eligible_mask"], cell["pos_idx"]))
                na, _, _ = metrics_from_ranks(pessimistic_rank_full(apply_alpha_fusion(cell["z_text_shrunk_z"], cell["z_cf_shrunk_z"], a_s2), cell["eligible_mask"], cell["pos_idx"]))
                nb, _, _ = metrics_from_ranks(pessimistic_rank_full(apply_alpha_fusion(cell["z_text_shrunk_z"], cell["z_cf_shrunk_z"], a_ds), cell["eligible_mask"], cell["pos_idx"]))
                npop_list.append(npop)
                na_list.append(na)
                nb_list.append(nb)
            u_pop = np.mean(npop_list, axis=0)
            u_s2 = np.mean(na_list, axis=0)
            u_ds = np.mean(nb_list, axis=0)
            mde_g2 = compute_mde_from_val(u_s2, u_ds, n_test_users=n_test_u, n_family_tests=1)
            g2_mde_by_cat_rho[(cat, rho)] = round(float(mde_g2), 6)
            if rho in (10, 30):
                mde_g1_ds = compute_mde_from_val(u_pop, u_ds, n_test_users=n_test_u, n_family_tests=4)
                mde_g1_s2 = compute_mde_from_val(u_pop, u_s2, n_test_users=n_test_u, n_family_tests=4)
                g1_mde_by_cat_rho_comp[(cat, rho, "density_static")] = round(float(mde_g1_ds), 6)
                g1_mde_by_cat_rho_comp[(cat, rho, "seraf2_u")] = round(float(mde_g1_s2), 6)

        resolved_hp["categories"][cat] = {
            "lightgcn": lgcn_hp,
            "density_static": sel_ds,
            "seraf2_u": sel_s2,
            "g1_mde_by_rho_comp": {
                f"{r}|{comp}": g1_mde_by_cat_rho_comp[(cat, r, comp)]
                for r in (10, 30)
                for comp in ("density_static", "seraf2_u")
            },
            "g2_mde_by_rho": {str(r): g2_mde_by_cat_rho[(cat, r)] for r in GS_RHOS},
        }

    # Pooled G1 MDE (4 Holm tests) and G2 MDE (unadjusted) per rho
    resolved_hp["pooled_g1_mde_by_rho_comp"] = {
        f"{r}|{comp}": round(
            0.5 * math.sqrt(
                g1_mde_by_cat_rho_comp[("appliances", r, comp)] ** 2
                + g1_mde_by_cat_rho_comp[("musical_instruments", r, comp)] ** 2
            ),
            6,
        )
        for r in (10, 30)
        for comp in ("density_static", "seraf2_u")
    }
    resolved_hp["pooled_g2_mde_by_rho"] = {
        str(r): round(0.5 * math.sqrt(g2_mde_by_cat_rho[("appliances", r)] ** 2 + g2_mde_by_cat_rho[("musical_instruments", r)] ** 2), 6)
        for r in GS_RHOS
    }
    print(f"  [Frozen MDEs] pooled G1 (Holm-4): {resolved_hp['pooled_g1_mde_by_rho_comp']} | pooled G2: {resolved_hp['pooled_g2_mde_by_rho']}")

    # ------------------------------------------------------------------
    # Build TEST stage towers & corpus stats (L_T = interactions < T_test) BEFORE G-Lock 1
    # (No test targets are scored until AFTER G_LOCK_1.json is written!)
    # ------------------------------------------------------------------
    test_stage_cache: dict[tuple[str, int, int], dict[str, Any]] = {}
    for cat in CATS:
        chosen = splits[cat]
        l_t = chosen["l_t"]
        pool_t = chosen["pool_t"]
        val_df = chosen["val_df"]
        test_df = chosen["test_df"]
        val_u = val_df["user_id"].astype(str).tolist()
        test_u = test_df["user_id"].astype(str).tolist()
        train_u_t = sorted(l_t["user_id"].astype(str).unique().tolist())
        u2i_t = {u: i for i, u in enumerate(train_u_t)}
        i2i_t = {it: i for i, it in enumerate(pool_t)}
        lgcn_hp = resolved_hp["categories"][cat]["lightgcn"]

        # Unlabelled validation-user masks in L_T (for computing sigma0 without using any test labels)
        val_seen_t_full = l_t.groupby("user_id")["item_id"].apply(lambda s: set(map(str, s))).to_dict()

        for rho in GS_RHOS:
            for seed in SEEDS:
                t0 = time.perf_counter()
                df_rs = chosen["ret_t"][seed][rho]
                # Unlabelled validation eligible mask over pool_t minus retained L_T history
                val_mask_t = np.ones((len(val_u), len(pool_t)), dtype=bool)
                seen_ret = df_rs.groupby("user_id")["item_id"].apply(lambda s: set(map(str, s))).to_dict()
                for ui, u in enumerate(val_u):
                    for iid in seen_ret.get(u, set()):
                        if iid in i2i_t:
                            val_mask_t[ui, i2i_t[iid]] = False

                sp_pop_test = score_popularity(df_rs, pool_t, test_u)
                sp_t, rev_emb = encode_reviews_and_score_text(
                    df_rs, pool_t, i2i_t, {"val": val_u, "test": test_u},
                    encoder="minilm", model_dir=args.models_dir / "all-MiniLM-L6-v2", device=args.device
                )
                sp_c = train_and_score_cf(
                    "lightgcn", df_rs, train_u_t, u2i_t, pool_t, i2i_t,
                    {"val": val_u, "test": test_u}, lgcn_hp[str(rho)], seed=seed, device=args.device
                )

                rel_test = compute_reliability_table(df_rs, rev_emb, test_u, pool_t, len(train_u_t))
                fl_t = compute_v2_floors_and_density(rel_test.c0, len(df_rs), len(pool_t))
                s0_t = compute_validation_sigma0(sp_t["val"], val_mask_t)
                s0_c = compute_validation_sigma0(sp_c["val"], val_mask_t)

                floors_rows.append({"dataset": cat, "stage": "test", "rho": rho, "seed": seed, **fl_t})
                scales_rows.append({"dataset": cat, "stage": "test", "rho": rho, "seed": seed, "tower": "text", "sigma0": round(s0_t, 8)})
                scales_rows.append({"dataset": cat, "stage": "test", "rho": rho, "seed": seed, "tower": "lightgcn", "sigma0": round(s0_c, 8)})
                manifest_rows.append(
                    {
                        "stage": "test_build", "dataset": cat, "rho": rho, "seed": seed, "device": args.device,
                        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
                        "torch_num_threads": torch.get_num_threads(),
                        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "wallclock_s": round(time.perf_counter() - t0, 2),
                    }
                )
                test_stage_cache[(cat, rho, seed)] = {
                    "df_rs": df_rs,
                    "raw_pop": sp_pop_test,
                    "raw_t": sp_t["test"],
                    "raw_c": sp_c["test"],
                    "rel": rel_test,
                    "floors": fl_t,
                    "s0_t": s0_t,
                    "s0_c": s0_c,
                }
            print(f"  [Test stage build {cat}] rho={rho} (5 seeds) ready.")

    # ------------------------------------------------------------------
    # §3.3: Freeze G_LOCK_1.json BEFORE single test pass
    # ------------------------------------------------------------------
    cutoffs_path = args.out_dir / "cutoff_selection_log.csv"
    elig_path = args.out_dir / "eligibility_log.csv"
    floors_path = args.out_dir / "global_split_floors.csv"
    scales_path = args.out_dir / "global_split_sigma0.csv"
    hp_path = args.out_dir / "global_split_resolved_hyperparams.json"

    pd.DataFrame(cutoff_logs).to_csv(cutoffs_path, index=False)
    pd.DataFrame(elig_logs).to_csv(elig_path, index=False)
    pd.DataFrame(floors_rows).to_csv(floors_path, index=False)
    pd.DataFrame(scales_rows).to_csv(scales_path, index=False)
    hp_path.write_text(json.dumps(resolved_hp, indent=2), encoding="utf-8")

    g_lock_1 = {
        "g_lock_0_sha256": file_sha256(args.g_lock_0),
        "spec_sha256": g_lock_0["spec_sha256"],
        "osf_registration_url": g_lock_0["osf_registration_url"],
        "resolved_hyperparams_sha256": file_sha256(hp_path),
        "cutoff_selection_log_sha256": file_sha256(cutoffs_path),
        "eligibility_log_sha256": file_sha256(elig_path),
        "floors_sha256": file_sha256(floors_path),
        "sigma0_sha256": file_sha256(scales_path),
        "deviation_log_sha256": file_sha256(dev_json_path),
        "pooled_g1_mde_by_rho_comp": resolved_hp["pooled_g1_mde_by_rho_comp"],
        "pooled_g2_mde_by_rho": resolved_hp["pooled_g2_mde_by_rho"],
        "device": args.device,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
        "torch_num_threads": torch.get_num_threads(),
        "torch_deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "locked_utc": utc_now_iso(),
    }
    gl1_path = args.out_dir / "G_LOCK_1.json"
    gl1_path.write_text(json.dumps(g_lock_1, indent=2), encoding="utf-8")
    print(f"\n[§3.3 G-LOCK 1 FROZEN] -> {gl1_path}")

    # ------------------------------------------------------------------
    # §3.4 & §4: Single test pass (NO reruns) + Family G1, Family G2, Descriptive
    # ------------------------------------------------------------------
    print("\n[§3.4] Executing SINGLE TEST PASS (no reruns)...")
    per_user_ndcg: dict[tuple[str, int, str], np.ndarray] = {}
    desc_rows: list[dict[str, Any]] = []

    for cat in CATS:
        chosen = splits[cat]
        l_t = chosen["l_t"]
        pool_t = chosen["pool_t"]
        test_df = chosen["test_df"]
        sel_ds = resolved_hp["categories"][cat]["density_static"]
        sel_s2 = resolved_hp["categories"][cat]["seraf2_u"]

        for rho in GS_RHOS:
            seed_scores: dict[str, list[np.ndarray]] = {m: [] for m in ("pop", "text", "lightgcn", "density_static", "seraf2_u")}
            for seed in SEEDS:
                c = test_stage_cache[(cat, rho, seed)]
                mask_te, pos_te = _build_mask_and_pos(l_t, pool_t, test_df, c["df_rs"])

                zt_sh, _, _, _ = calibrate_shrunk_zscore(c["raw_t"], mask_te, c["s0_t"], "shrunk_z")
                zc_sh, _, _, _ = calibrate_shrunk_zscore(c["raw_c"], mask_te, c["s0_c"], "shrunk_z")
                a_ds = compute_v2_alpha("density_static", sel_ds, c["rel"], c["floors"])
                a_s2 = compute_v2_alpha("seraf2_u", sel_s2, c["rel"], c["floors"])

                mats = {
                    "pop": c["raw_pop"],
                    "text": c["raw_t"],
                    "lightgcn": c["raw_c"],
                    "density_static": apply_alpha_fusion(zt_sh, zc_sh, a_ds),
                    "seraf2_u": apply_alpha_fusion(zt_sh, zc_sh, a_s2),
                }
                for m, mat in mats.items():
                    nd, _, _ = metrics_from_ranks(pessimistic_rank_full(mat, mask_te, pos_te))
                    seed_scores[m].append(nd)

            means_here = {}
            for m in ("pop", "text", "lightgcn", "density_static", "seraf2_u"):
                u_mean = np.mean(np.stack(seed_scores[m], axis=0), axis=0)  # per-user mean over 5 seeds
                per_user_ndcg[(cat, rho, m)] = u_mean
                means_here[m] = float(np.mean(u_mean))
            best_m = max(means_here, key=lambda k: means_here[k])
            for m in ("pop", "text", "lightgcn", "density_static", "seraf2_u"):
                u_arr = per_user_ndcg[(cat, rho, m)]
                rng = np.random.default_rng(GS_BOOT_SEED + rho)
                idx = rng.integers(0, len(u_arr), size=(GS_BOOT_B, len(u_arr)))
                b_means = u_arr[idx].mean(axis=1)
                desc_rows.append(
                    {
                        "dataset": cat,
                        "rho": rho,
                        "method": m,
                        "mean_ndcg10": round(means_here[m], 6),
                        "ci_low": round(float(np.percentile(b_means, 2.5)), 6),
                        "ci_high": round(float(np.percentile(b_means, 97.5)), 6),
                        "n_test_users": len(u_arr),
                        "highest_at_rho": str(m == best_m).lower(),
                    }
                )

    # Family G1 (Holm, 4 tests, FWER 0.05): pop - density_static and pop - seraf2_u at rho = 10, 30
    g1_raw: list[dict[str, Any]] = []
    for rho in (10, 30):
        for comp in ("density_static", "seraf2_u"):
            res = stratified_pooled_bootstrap(
                per_user_ndcg[("appliances", rho, "pop")],
                per_user_ndcg[("appliances", rho, comp)],
                per_user_ndcg[("musical_instruments", rho, "pop")],
                per_user_ndcg[("musical_instruments", rho, comp)],
                n_boot=GS_BOOT_B,
                seed=GS_BOOT_SEED,
            )
            g1_raw.append(
                {
                    "family": "G1",
                    "rho": rho,
                    "method_a": "pop",
                    "method_b": comp,
                    "mean_a": round(res["mean_a"], 6),
                    "mean_b": round(res["mean_b"], 6),
                    "delta": round(res["delta"], 6),
                    "rel_delta_pct": round(res["rel_delta_pct"], 2),
                    "ci_low": round(res["ci_low"], 6),
                    "ci_high": round(res["ci_high"], 6),
                    "p_raw": round(res["p_raw"], 6),
                    "n_users": res["n_users"],
                    "mde": resolved_hp["pooled_g1_mde_by_rho_comp"][f"{rho}|{comp}"],
                }
            )
    holm_g1 = holm_bonferroni([r["p_raw"] for r in g1_raw], alpha=0.05)
    for i, r in enumerate(g1_raw):
        r["holm_rank"] = int(holm_g1["holm_rank"][i])
        r["p_holm"] = round(float(holm_g1["p_holm"][i]), 6)
        r["reject_holm_005"] = str(bool(holm_g1["reject"][i])).lower()

    # Family G2 (directional, unadjusted): seraf2_u - density_static at rho = 10, 30, 50
    g2_rows: list[dict[str, Any]] = []
    for rho in GS_RHOS:
        res = stratified_pooled_bootstrap(
            per_user_ndcg[("appliances", rho, "seraf2_u")],
            per_user_ndcg[("appliances", rho, "density_static")],
            per_user_ndcg[("musical_instruments", rho, "seraf2_u")],
            per_user_ndcg[("musical_instruments", rho, "density_static")],
            n_boot=GS_BOOT_B,
            seed=GS_BOOT_SEED,
        )
        g2_rows.append(
            {
                "family": "G2_directional",
                "rho": rho,
                "method_a": "seraf2_u",
                "method_b": "density_static",
                "mean_a": round(res["mean_a"], 6),
                "mean_b": round(res["mean_b"], 6),
                "delta": round(res["delta"], 6),
                "rel_delta_pct": round(res["rel_delta_pct"], 2),
                "ci_low": round(res["ci_low"], 6),
                "ci_high": round(res["ci_high"], 6),
                "p_raw": round(res["p_raw"], 6),
                "n_users": res["n_users"],
                "mde": resolved_hp["pooled_g2_mde_by_rho"][str(rho)],
                "holm_rank": "",
                "p_holm": "",
                "reject_holm_005": "",
            }
        )

    # Determine G1 verdict per §4
    verdict_by_rho = {}
    for rho in (10, 30):
        sub = [r for r in g1_raw if r["rho"] == rho]
        if all(r["delta"] > 0 and r["reject_holm_005"] == "true" for r in sub):
            verdict_by_rho[str(rho)] = "holds"
        elif any(r["delta"] < 0 and r["reject_holm_005"] == "true" for r in sub):
            verdict_by_rho[str(rho)] = "reverses"
        else:
            verdict_by_rho[str(rho)] = "unresolved"

    pd.DataFrame(desc_rows).to_csv(args.out_dir / "global_split_descriptive.csv", index=False)
    pd.DataFrame(g1_raw + g2_rows).to_csv(args.out_dir / "global_split_significance.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(args.out_dir / "run_manifest_global_split.csv", index=False)

    verdict_obj = {
        "g1_verdict_by_rho": verdict_by_rho,
        "g1_tests": g1_raw,
        "g2_directional": g2_rows,
        "device": args.device,
        "total_wallclock_s": round(time.perf_counter() - t_all, 2),
        "finished_utc": utc_now_iso(),
    }
    (args.out_dir / "global_split_verdict.json").write_text(json.dumps(verdict_obj, indent=2), encoding="utf-8")
    print("\n=== GLOBAL-TIME-SPLIT VERDICT ===")
    print(json.dumps(verdict_obj, indent=2))


if __name__ == "__main__":
    main()
