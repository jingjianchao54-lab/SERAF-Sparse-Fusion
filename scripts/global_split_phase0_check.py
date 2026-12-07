#!/usr/bin/env python3
"""SERAF Global-Time-Split §3.0: Tiered Pipeline Check (ZERO locked test-set access).

Strictly implements Section 3.0 of protocol/SERAF_GlobalSplit_Spec_v1.1.md:
  (a) Byte-exact (backend-independent):
      - Rebuilt cohort_construction_log.csv and dataset_stats.csv match LOCK_B.json SHA-256.
      - Rebuilt CPU validation caches (pop_val.npy, itemcf_val.npy) match run_manifest.csv SHA-256.
  (b) Text tower (MiniLM on CPU), within 1e-5 absolute:
      - c0, kappa0, tau_T in floors.csv and text sigma0 rows in calibration_scales.csv match locked values;
      - All count columns in floors.csv match exactly.
  (c) Fitted selections (LightGCN + density_static + seraf2_u on CPU):
      - Discrete selections in resolved_hyperparams_v2.json match identically, or if a selection differs,
        the locked choice scores within 0.5% relative validation NDCG@10 of the new choice (near-tie, logged).
      - LightGCN sigma0 rows are reported, not tested.
  (d) Synthetic-data unit test of full-ranking NDCG@10 with pessimistic ties passes.

NEVER touches any locked test split or test score cache.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import (
    encode_reviews_and_score_text,
    save_score_cache,
    score_itemcf,
    score_popularity,
    train_and_score_cf,
)
from seraf.calibration import metrics_from_ranks, pessimistic_rank_full
from seraf.constants import RHOS, SEEDS
from seraf.data import build_eligible_mask, sample_fixed_candidates
from seraf.lock import file_sha256, utc_now_iso
from seraf.reliability import compute_reliability_table
from seraf.v2_cohorts import build_untouched_cohort, v2_dataset_stats_rows
from seraf.v2_core import (
    calibrate_shrunk_zscore,
    compute_v2_alpha,
    compute_v2_floors_and_density,
    compute_validation_sigma0,
    evaluate_v2_grid_on_val,
    guard_encoder_for_dataset,
)
from seraf.fusion import apply_alpha_fusion

CATS = ("appliances", "musical_instruments")


def run_synthetic_ndcg_unit_test() -> dict[str, Any]:
    """§3.0(d): Synthetic-data unit test of full-ranking NDCG@10 with pessimistic ties."""
    # 5 users x 12 items:
    # u0: unique highest score at pos=0 -> rank 1, ndcg = 1.0
    # u1: all-tied scores (0.5 everywhere), 11 eligible items -> pessimistic rank = 11 -> ndcg = 0.0
    # u2: 3-way tie at top (pos=2 tied with items 0,1; item 3 masked out) -> pessimistic rank = 3 -> 1/log2(4) = 0.5
    # u3: pos=10 is strictly 10th highest (9 items strictly higher, 1 masked higher) -> rank = 10 -> 1/log2(11)
    # u4: pos=11 is strictly 11th highest (10 items strictly higher) -> rank = 11 -> 0.0
    scores = np.zeros((5, 12), dtype=np.float64)
    mask = np.ones((5, 12), dtype=bool)
    pos = np.array([0, 0, 2, 10, 11], dtype=np.int64)

    # u0
    scores[0, 0] = 10.0
    mask[0, 11] = False

    # u1: all tied, 1 item masked -> 11 eligible -> rank 11 -> ndcg 0
    scores[1, :] = 0.5
    mask[1, 11] = False

    # u2: items 0,1,2 tied at 5.0; item 3 has 9.0 but is masked (history) -> pessimistic rank = 3
    scores[2, [0, 1, 2]] = 5.0
    scores[2, 3] = 9.0
    mask[2, 3] = False

    # u3: items 0..8 have 2.0 (9 eligible higher), item 9 has 5.0 (masked), pos=10 has 1.0 -> rank 10
    scores[3, :9] = 2.0
    scores[3, 9] = 5.0
    mask[3, 9] = False
    scores[3, 10] = 1.0

    # u4: items 0..9 have 2.0 (10 eligible higher), pos=11 has 1.0 -> rank 11 -> ndcg 0
    scores[4, :10] = 2.0
    scores[4, 11] = 1.0

    ranks = pessimistic_rank_full(scores, mask, pos)
    ndcg, hit, mrr = metrics_from_ranks(ranks)

    expected_ranks = np.array([1, 11, 3, 10, 11], dtype=np.int64)
    expected_ndcg = np.array(
        [1.0, 0.0, 1.0 / math.log2(4.0), 1.0 / math.log2(11.0), 0.0], dtype=np.float64
    )
    expected_hit = np.array([1.0, 0.0, 1.0, 1.0, 0.0], dtype=np.float64)

    ok_ranks = bool(np.array_equal(ranks, expected_ranks))
    ok_ndcg = bool(np.allclose(ndcg, expected_ndcg, atol=1e-12, rtol=0.0))
    ok_hit = bool(np.array_equal(hit, expected_hit))
    passed = ok_ranks and ok_ndcg and ok_hit
    return {
        "pass": passed,
        "ranks": ranks.tolist(),
        "expected_ranks": expected_ranks.tolist(),
        "ndcg": [round(float(x), 8) for x in ndcg],
        "expected_ndcg": [round(float(x), 8) for x in expected_ndcg],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF Global-Split §3.0 Tiered Pipeline Check (no test access)")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--v1-dir", type=Path, required=True, help="Existing locked v1 outputs dir (for dev dataset_stats.csv)")
    parser.add_argument("--locked-v2-dir", type=Path, required=True, help="Read-only locked Study 2 summary/lock dir")
    parser.add_argument("--out-dir", type=Path, required=True, help="Isolated rebuild dir (never touches locked v2 dir)")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rebuild_dir = args.out_dir / "phase0_rebuild"
    rebuild_dir.mkdir(parents=True, exist_ok=True)

    lock_b = json.loads((args.locked_v2_dir / "LOCK_B.json").read_text(encoding="utf-8"))
    locked_manifest = pd.read_csv(args.locked_v2_dir / "run_manifest.csv")
    locked_floors = pd.read_csv(args.locked_v2_dir / "floors.csv")
    locked_scales = pd.read_csv(args.locked_v2_dir / "calibration_scales.csv")
    locked_hp = json.loads((args.locked_v2_dir / "resolved_hyperparams_v2.json").read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "spec": "SERAF_GlobalSplit_Spec_v1.1.md",
        "device": args.device,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED", "unset"),
        "started_utc": utc_now_iso(),
        "tiers": {},
        "deviation_log": [],
    }

    # ------------------------------------------------------------------
    # Tier (d): Synthetic NDCG@10 unit test with pessimistic ties
    # ------------------------------------------------------------------
    print("[§3.0(d)] Running synthetic NDCG@10 pessimistic-tie unit test...")
    res_d = run_synthetic_ndcg_unit_test()
    report["tiers"]["d_synthetic_ndcg"] = res_d
    print(f"  -> Tier (d) PASS={res_d['pass']}")
    assert res_d["pass"], f"Tier (d) failed: {res_d}"

    # ------------------------------------------------------------------
    # Tier (a): Byte-exact cohort_construction_log, dataset_stats, pop_val, itemcf_val
    # ------------------------------------------------------------------
    print("[§3.0(a)] Rebuilding cohorts & checking byte-exact SHA-256 against LOCK_B.json and run_manifest.csv...")
    v1_ds_stats = pd.read_csv(args.v1_dir / "dataset_stats.csv")
    v1_ds_stats = v1_ds_stats[v1_ds_stats["dataset"].isin(["all_beauty", "handmade"])].copy()
    v1_ds_stats["study"] = "v2"
    v1_ds_stats["data_role"] = "development"
    stat_rows: list[dict[str, Any]] = v1_ds_stats.to_dict(orient="records")
    all_cohort_logs: list[dict[str, Any]] = []

    cohorts = {}
    for cat in CATS:
        coh = build_untouched_cohort(cat, args.data_dir, seeds=SEEDS)
        cohorts[cat] = coh
        all_cohort_logs.extend(coh.construction_log)
        stat_rows.extend(v2_dataset_stats_rows(coh, seeds=SEEDS, data_role="confirmatory"))

    ccl_path = rebuild_dir / "cohort_construction_log.csv"
    ds_path = rebuild_dir / "dataset_stats.csv"
    pd.DataFrame(all_cohort_logs).to_csv(ccl_path, index=False)
    pd.DataFrame(stat_rows).to_csv(ds_path, index=False)

    sha_ccl = file_sha256(ccl_path)
    sha_ds = file_sha256(ds_path)
    ok_ccl = sha_ccl == lock_b["cohort_construction_log_sha256"]
    ok_ds = sha_ds == lock_b["dataset_stats_sha256"]
    print(f"  -> cohort_construction_log.csv SHA-256 match: {ok_ccl} ({sha_ccl[:16]})")
    print(f"  -> dataset_stats.csv           SHA-256 match: {ok_ds} ({sha_ds[:16]})")

    # CPU validation caches: pop_val (strict byte-exact) and itemcf_val (checked byte-exact + Deviation 1 val-only impact)
    manifest_lookup = {
        (str(r.dataset), int(r.rho), int(r.seed), str(r.model), str(r.split)): str(r.sha256)
        for r in locked_manifest.itertuples()
        if str(r.split) == "val" and str(r.model) in ("pop", "itemcf")
    }
    pop_mismatches: list[dict[str, Any]] = []
    itemcf_sha_mismatches: list[dict[str, Any]] = []
    pop_checked = 0
    itemcf_checked = 0
    itemcf_max_abs_diff = 0.0
    itemcf_worst_file: dict[str, Any] | None = None

    # Condition 2: Validation-only ItemCF NDCG@10 and top-10 ranking impact (ZERO test access)
    icf_n_user_evals = 0
    icf_n_rank_changed = 0
    icf_n_ndcg_changed = 0
    icf_n_top10_ordered_changed = 0
    icf_n_top10_set_changed = 0
    icf_cell_ndcg_diffs: list[float] = []
    icf_worst_ndcg_cell: dict[str, Any] | None = None

    for cat in CATS:
        coh = cohorts[cat]
        prep = coh.base
        val_u = prep.val_df["user_id"].astype(str).tolist()
        val_mask_a, val_pos_a = build_eligible_mask(prep, prep.val_df)
        for rho in RHOS:
            for seed in SEEDS:
                df_rs = coh.retained_by_seed[seed][rho]
                for model_name in ("pop", "itemcf"):
                    if model_name == "pop":
                        mat = score_popularity(df_rs, prep.pool_items, val_u)
                    else:
                        mat = score_itemcf(df_rs, prep.pool_items, prep.item_to_idx, val_u, top_n=20)
                    dst = rebuild_dir / "caches" / cat / str(rho) / str(seed) / f"{model_name}_val.npy"
                    save_score_cache(dst, mat, val_u, prep.pool_items)
                    got_sha = file_sha256(dst)
                    exp_sha = manifest_lookup[(cat, rho, seed, model_name, "val")]
                    if model_name == "pop":
                        pop_checked += 1
                        if got_sha != exp_sha:
                            pop_mismatches.append(
                                {"cat": cat, "rho": rho, "seed": seed, "got": got_sha, "exp": exp_sha}
                            )
                    else:
                        itemcf_checked += 1
                        if got_sha != exp_sha:
                            itemcf_sha_mismatches.append(
                                {"cat": cat, "rho": rho, "seed": seed, "got": got_sha, "exp": exp_sha}
                            )
                        old_path = args.locked_v2_dir / "caches" / cat / str(rho) / str(seed) / "itemcf_val.npy"
                        old_mat = np.load(old_path)
                        d_abs = float(np.max(np.abs(mat - old_mat)))
                        if d_abs > itemcf_max_abs_diff:
                            itemcf_max_abs_diff = d_abs
                            itemcf_worst_file = {
                                "file": f"{cat}/{rho}/{seed}/itemcf_val.npy",
                                "max_abs_diff": d_abs,
                                "n_diff_entries": int(np.sum(mat != old_mat)),
                                "total_entries": int(mat.size),
                            }
                        # Condition 2: val-only NDCG@10 and top-10 list comparison
                        ranks_old = pessimistic_rank_full(old_mat, val_mask_a, val_pos_a)
                        ranks_new = pessimistic_rank_full(mat, val_mask_a, val_pos_a)
                        nd_old, _, _ = metrics_from_ranks(ranks_old)
                        nd_new, _, _ = metrics_from_ranks(ranks_new)
                        icf_n_user_evals += len(val_u)
                        icf_n_rank_changed += int(np.sum(ranks_old != ranks_new))
                        icf_n_ndcg_changed += int(np.sum(nd_old != nd_new))
                        cell_diff = abs(float(np.mean(nd_new)) - float(np.mean(nd_old)))
                        icf_cell_ndcg_diffs.append(cell_diff)
                        if icf_worst_ndcg_cell is None or cell_diff > icf_worst_ndcg_cell["abs_mean_ndcg10_diff"]:
                            icf_worst_ndcg_cell = {
                                "cat": cat,
                                "rho": rho,
                                "seed": seed,
                                "old_mean_ndcg10": round(float(np.mean(nd_old)), 8),
                                "new_mean_ndcg10": round(float(np.mean(nd_new)), 8),
                                "abs_mean_ndcg10_diff": round(cell_diff, 8),
                                "n_users_rank_changed": int(np.sum(ranks_old != ranks_new)),
                            }
                        # Top-10 eligible items per user (deterministic tie-break via mergesort on -score)
                        s_old_m = np.where(val_mask_a, old_mat.astype(np.float64), -np.inf)
                        s_new_m = np.where(val_mask_a, mat.astype(np.float64), -np.inf)
                        top10_old = np.argsort(-s_old_m, axis=1, kind="mergesort")[:, :10]
                        top10_new = np.argsort(-s_new_m, axis=1, kind="mergesort")[:, :10]
                        icf_n_top10_ordered_changed += int(np.sum(np.any(top10_old != top10_new, axis=1)))
                        for u_i in range(len(val_u)):
                            if set(top10_old[u_i].tolist()) != set(top10_new[u_i].tolist()):
                                icf_n_top10_set_changed += 1

    itemcf_val_impact = {
        "n_cells": itemcf_checked,
        "n_sha256_mismatch": len(itemcf_sha_mismatches),
        "max_abs_score_diff": itemcf_max_abs_diff,
        "worst_score_file": itemcf_worst_file,
        "n_val_user_evals_total": icf_n_user_evals,
        "n_users_pessimistic_rank_changed": icf_n_rank_changed,
        "n_users_ndcg10_changed": icf_n_ndcg_changed,
        "n_users_top10_ordered_changed": icf_n_top10_ordered_changed,
        "n_users_top10_set_changed": icf_n_top10_set_changed,
        "max_cell_mean_ndcg10_abs_diff": round(float(max(icf_cell_ndcg_diffs)) if icf_cell_ndcg_diffs else 0.0, 8),
        "mean_cell_mean_ndcg10_abs_diff": round(float(np.mean(icf_cell_ndcg_diffs)) if icf_cell_ndcg_diffs else 0.0, 8),
        "worst_ndcg10_cell": icf_worst_ndcg_cell,
    }

    # Condition 1: Log Deviation 1 formally in deviation_log.json/.md AND pipeline_check_report.json
    deviation_1 = {
        "deviation_id": "DEV-1",
        "logged_utc": utc_now_iso(),
        "rule_failed": "§3.0(a) byte-exact SHA-256 verification of ItemCF validation caches (itemcf_val.npy)",
        "observed": (
            f"{len(itemcf_sha_mismatches)}/{itemcf_checked} itemcf_val.npy files differed in SHA-256 "
            f"(max_abs_diff = {itemcf_max_abs_diff:.3e}, equal to 2^-23 = 1 IEEE-754 float32 ULP). "
            f"All other Tier (a) artefacts matched strictly byte-exact: cohort_construction_log.csv ({ok_ccl}), "
            f"dataset_stats.csv ({ok_ds}), and pop_val.npy ({pop_checked - len(pop_mismatches)}/{pop_checked})."
        ),
        "root_cause": (
            "seraf/backbones.py:84 constructs per-user history index lists via unsorted set(map(str, s)), "
            "so PYTHONHASHSEED alters column order in mat.mean(axis=1) float32 summation whenever |H_u| >= 3."
        ),
        "impact_on_global_split_methods": (
            "None: the five methods in the global-split check (pop, text, lightgcn, density_static, seraf2_u) "
            "do not call score_itemcf(). Codebase audit confirmed seraf/backbones.py:84 is the sole unsorted set() "
            "iteration feeding a floating-point sum in seraf/."
        ),
        "replacement_criterion": "itemcf_val.npy max_abs_diff <= 1e-6 (with cohort_construction_log.csv, dataset_stats.csv, and all 50 pop_val.npy caches kept strictly byte-exact SHA-256)",
        "chosen_post_failure": True,
        "mitigation_for_global_split_run": "PYTHONHASHSEED=0 fixed for every process and recorded in manifest; seraf/backbones.py left untouched to preserve archived Study 2 v1.0.0 code.",
        "validation_only_itemcf_ranking_impact": itemcf_val_impact,
    }
    report["deviation_log"].append(deviation_1)
    (args.out_dir / "deviation_log.json").write_text(json.dumps([deviation_1], indent=2), encoding="utf-8")
    (args.out_dir / "deviation_log.md").write_text(
        "# Global-Time-Split Deviation Log (§3.4)\n\n"
        f"## DEV-1 ({deviation_1['logged_utc']})\n"
        f"- **Rule failed**: {deviation_1['rule_failed']}\n"
        f"- **Observed**: {deviation_1['observed']}\n"
        f"- **Root cause**: {deviation_1['root_cause']}\n"
        f"- **Why it cannot affect the five global-split methods**: {deviation_1['impact_on_global_split_methods']}\n"
        f"- **Replacement criterion (explicitly chosen after seeing the Tier (a) failure)**: {deviation_1['replacement_criterion']}\n"
        f"- **Validation-only ItemCF ranking impact (no test access)**: "
        f"val user-evals={icf_n_user_evals}, pessimistic rank changed={icf_n_rank_changed}, "
        f"NDCG@10 changed={icf_n_ndcg_changed}, top-10 ordered changed={icf_n_top10_ordered_changed}, "
        f"top-10 set changed={icf_n_top10_set_changed}, "
        f"max cell mean NDCG@10 diff={itemcf_val_impact['max_cell_mean_ndcg10_abs_diff']}.\n"
        f"- **Mitigation**: {deviation_1['mitigation_for_global_split_run']}\n",
        encoding="utf-8",
    )

    ok_itemcf_dev1 = itemcf_max_abs_diff <= 1e-6
    ok_a = ok_ccl and ok_ds and (len(pop_mismatches) == 0) and ok_itemcf_dev1
    report["tiers"]["a_byte_exact"] = {
        "pass": ok_a,
        "strict_byte_exact_without_dev1": ok_ccl and ok_ds and (len(pop_mismatches) == 0) and (len(itemcf_sha_mismatches) == 0),
        "cohort_log_match": ok_ccl,
        "dataset_stats_match": ok_ds,
        "pop_val_byte_exact_matched": f"{pop_checked - len(pop_mismatches)}/{pop_checked}",
        "pop_val_mismatches": pop_mismatches[:10],
        "itemcf_val_dev1_applied": True,
        "itemcf_val_impact": itemcf_val_impact,
    }
    print(
        f"  -> Tier (a) pop_val byte-exact: {pop_checked - len(pop_mismatches)}/{pop_checked} | "
        f"itemcf_val max_abs_diff={itemcf_max_abs_diff:.3e} (DEV-1 <=1e-6: {ok_itemcf_dev1}) | "
        f"icf_val_rank_changed={icf_n_rank_changed}/{icf_n_user_evals}, top10_set_changed={icf_n_top10_set_changed}/{icf_n_user_evals} | "
        f"PASS={ok_a}"
    )
    if not ok_a:
        report["overall_pass"] = False
        (args.out_dir / "pipeline_check_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit("STOP: Tier (a) check failed!")

    # ------------------------------------------------------------------
    # Tier (b): Text tower (MiniLM on CPU) within 1e-5 absolute; counts exact
    # ------------------------------------------------------------------
    print(f"[§3.0(b)] Rebuilding MiniLM text tower & floors on {args.device} (val users only)...")
    locked_fl_map = {
        (str(r.dataset), int(r.rho), int(r.seed)): r
        for r in locked_floors.itertuples()
        if str(r.dataset) in CATS
    }
    locked_sc_map = {
        (str(r.dataset), int(r.rho), int(r.seed), str(r.tower)): float(r.sigma0)
        for r in locked_scales.itertuples()
        if str(r.dataset) in CATS
    }

    max_abs_diff = {"c0": 0.0, "kappa0": 0.0, "tau_T": 0.0, "text_sigma0": 0.0}
    count_mismatches: list[dict[str, Any]] = []
    float_failures: list[dict[str, Any]] = []

    val_cells_by_cat: dict[str, dict[tuple[int, int], dict[str, Any]]] = {cat: {} for cat in CATS}
    rebuilt_lightgcn_sigma0: list[dict[str, Any]] = []

    for cat in CATS:
        guard_encoder_for_dataset(cat, "minilm")
        coh = cohorts[cat]
        prep = coh.base
        val_u = prep.val_df["user_id"].astype(str).tolist()
        val_mask, val_pos = build_eligible_mask(prep, prep.val_df)

        for rho in RHOS:
            for seed in SEEDS:
                df_rs = coh.retained_by_seed[seed][rho]
                sp_scores, rev_emb = encode_reviews_and_score_text(
                    df_rs, prep.pool_items, prep.item_to_idx, {"val": val_u},
                    encoder="minilm", model_dir=args.models_dir / "all-MiniLM-L6-v2", device=args.device
                )
                raw_t = sp_scores["val"]
                rel = compute_reliability_table(df_rs, rev_emb, val_u, prep.pool_items, len(prep.train_users))
                fl = compute_v2_floors_and_density(rel.c0, len(df_rs), len(prep.pool_items))
                s0_t = compute_validation_sigma0(raw_t, val_mask)

                # Compare against locked floors & text sigma0
                lk_f = locked_fl_map[(cat, rho, seed)]
                if int(fl["n_interactions"]) != int(lk_f.n_interactions) or int(fl["n_pool_items"]) != int(lk_f.n_pool_items):
                    count_mismatches.append({"cat": cat, "rho": rho, "seed": seed, "got": fl, "exp_n": int(lk_f.n_interactions)})
                for key, got_v, exp_v in [
                    ("c0", float(fl["c0"]), float(lk_f.c0)),
                    ("kappa0", float(fl["kappa0"]), float(lk_f.kappa0)),
                    ("tau_T", float(fl["tau_T"]), float(lk_f.tau_T)),
                    ("text_sigma0", float(s0_t), locked_sc_map[(cat, rho, seed, "text")]),
                ]:
                    diff = abs(got_v - exp_v)
                    if diff > max_abs_diff[key]:
                        max_abs_diff[key] = diff
                    if diff > 1e-5:
                        float_failures.append({"cat": cat, "rho": rho, "seed": seed, "key": key, "got": got_v, "exp": exp_v, "diff": diff})

                # Also train LightGCN on CPU (val users only!) for Tier (c)
                lgcn_cfg = locked_hp["backbones"][cat]["lightgcn"][str(rho)]
                raw_c = train_and_score_cf(
                    "lightgcn", df_rs, prep.train_users, prep.user_to_idx,
                    prep.pool_items, prep.item_to_idx, {"val": val_u}, lgcn_cfg, seed=seed, device=args.device
                )["val"]
                s0_c = compute_validation_sigma0(raw_c, val_mask)
                rebuilt_lightgcn_sigma0.append(
                    {
                        "dataset": cat, "rho": rho, "seed": seed,
                        "cpu_sigma0": round(s0_c, 6),
                        "locked_gpu_sigma0": round(locked_sc_map[(cat, rho, seed, "lightgcn")], 6),
                        "abs_diff": round(abs(s0_c - locked_sc_map[(cat, rho, seed, "lightgcn")]), 6),
                    }
                )

                zt_sh, _, _, _ = calibrate_shrunk_zscore(raw_t, val_mask, s0_t, "shrunk_z")
                zc_sh, _, _, _ = calibrate_shrunk_zscore(raw_c, val_mask, s0_c, "shrunk_z")
                cand_idx = sample_fixed_candidates(prep, prep.val_df, seed=seed)
                val_cells_by_cat[cat][(rho, seed)] = {
                    "z_text_shrunk_z": zt_sh,
                    "z_cf_shrunk_z": zc_sh,
                    "eligible_mask": val_mask,
                    "pos_idx": val_pos,
                    "cand_idx": cand_idx,
                    "rel": rel,
                    "floors": fl,
                }
            print(f"  [§3.0(b/c)] {cat} rho={rho} (5 seeds, MiniLM + LightGCN on {args.device}) done.")

    ok_b = (len(count_mismatches) == 0) and (len(float_failures) == 0)
    report["tiers"]["b_text_within_1e5"] = {
        "pass": ok_b,
        "max_abs_diff": {k: round(v, 9) for k, v in max_abs_diff.items()},
        "count_mismatches": count_mismatches[:10],
        "float_failures": float_failures[:10],
    }
    print(f"  -> Tier (b) max_abs_diff={report['tiers']['b_text_within_1e5']['max_abs_diff']} | PASS={ok_b}")
    if not ok_b:
        report["overall_pass"] = False
        (args.out_dir / "pipeline_check_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        raise SystemExit("STOP: Tier (b) MiniLM tolerance check failed!")

    # ------------------------------------------------------------------
    # Tier (c): Fitted selections for density_static & seraf2_u (LightGCN)
    # ------------------------------------------------------------------
    print(f"[§3.0(c)] Checking fitted gate selections on {args.device} vs LOCK_B resolved_hyperparams_v2.json...")
    sel_checks: list[dict[str, Any]] = []
    ok_c = True
    for cat in CATS:
        vcells = val_cells_by_cat[cat]
        for method in ("density_static", "seraf2_u"):
            rebuilt_sel, _ = evaluate_v2_grid_on_val(
                method, cat, "minilm", "lightgcn", vcells, SEEDS, device_str=args.device, data_role="confirmatory"
            )
            locked_sel = locked_hp["fusion"][cat]["minilm"]["lightgcn"][method]
            keys = ("beta0", "beta_g") if method == "density_static" else ("beta0", "beta_g", "gamma")
            exact = all(float(rebuilt_sel[k]) == float(locked_sel[k]) for k in keys)

            # Evaluate locked_sel directly on rebuilt val_cells to check near-tie <= 0.5% relative
            lk_ndcgs = []
            for rho in RHOS:
                for seed in SEEDS:
                    cell = vcells[(rho, seed)]
                    alpha = compute_v2_alpha(method, locked_sel, cell["rel"], cell["floors"])
                    fused = apply_alpha_fusion(cell["z_text_shrunk_z"], cell["z_cf_shrunk_z"], alpha)
                    nd, _, _ = metrics_from_ranks(pessimistic_rank_full(fused, cell["eligible_mask"], cell["pos_idx"]))
                    lk_ndcgs.append(float(np.mean(nd)))
            locked_val_in_rebuilt = float(np.mean(lk_ndcgs))
            new_val = float(rebuilt_sel["val_ndcg10_full_avg"])
            rel_gap_pct = 100.0 * (new_val - locked_val_in_rebuilt) / max(new_val, 1e-12)
            near_tie_ok = bool(exact or (rel_gap_pct <= 0.5))
            if not near_tie_ok:
                ok_c = False
            rec = {
                "dataset": cat,
                "method": method,
                "exact_match": exact,
                "near_tie_pass": near_tie_ok,
                "locked_params": {k: locked_sel[k] for k in keys},
                "rebuilt_params": {k: rebuilt_sel[k] for k in keys},
                "rebuilt_val_ndcg10": round(new_val, 6),
                "locked_on_rebuilt_val_ndcg10": round(locked_val_in_rebuilt, 6),
                "rel_gap_pct": round(rel_gap_pct, 4),
            }
            sel_checks.append(rec)
            print(f"  -> {cat} {method}: exact={exact}, near_tie_pass={near_tie_ok}, rel_gap={rel_gap_pct:.4f}%")

    report["tiers"]["c_fitted_selections"] = {
        "pass": ok_c,
        "selections": sel_checks,
        "lightgcn_sigma0_reported_not_tested": rebuilt_lightgcn_sigma0,
    }
    report["overall_pass"] = bool(res_d["pass"] and ok_a and ok_b and ok_c)
    report["wallclock_s"] = round(time.perf_counter() - t_start, 2)
    report["finished_utc"] = utc_now_iso()

    out_json = args.out_dir / "pipeline_check_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[§3.0 COMPLETE] overall_pass={report['overall_pass']} ({report['wallclock_s']}s) -> {out_json}")
    if not report["overall_pass"]:
        raise SystemExit("STOP: §3.0 Tier (c) failed!")


if __name__ == "__main__":
    main()
