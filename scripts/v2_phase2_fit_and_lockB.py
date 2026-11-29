#!/usr/bin/env python3
"""SERAF v2 Phase 2: 4-GPU parallel validation fitting (under v2 shrunk z-score) & Lock B.

Usage:
    # Step 2a: Run 4 categories in parallel on 4 GPUs:
    CUDA_VISIBLE_DEVICES=0 python scripts/v2_phase2_fit_and_lockB.py --dataset all_beauty
    CUDA_VISIBLE_DEVICES=1 python scripts/v2_phase2_fit_and_lockB.py --dataset handmade
    CUDA_VISIBLE_DEVICES=2 python scripts/v2_phase2_fit_and_lockB.py --dataset appliances
    CUDA_VISIBLE_DEVICES=3 python scripts/v2_phase2_fit_and_lockB.py --dataset musical_instruments
    # Step 2b: Merge all 4 category results, compute confirmatory MDE, and freeze LOCK_B.json:
    python scripts/v2_phase2_fit_and_lockB.py --merge-and-lock
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import load_score_cache
from seraf.calibration import metrics_from_ranks, pessimistic_rank_full
from seraf.constants import (
    ALL_SINGLE_CF_MODELS,
    D0,
    EPS,
    EPS_C,
    EPS_S,
    LAMBDA_DEFAULT,
    PLUG_IN_BACKBONES,
    RHOS,
    SEEDS,
    V13B_BACKBONE_HYPERPARAMS,
)
from seraf.fusion import apply_alpha_fusion, evaluate_grid_method_on_val
from seraf.learnable_gates import fit_crossfitted_learnable_gate
from seraf.lock import current_git_commit, utc_now_iso
from seraf.reliability import (
    build_learnable_item_features,
    build_learnable_user_features,
    reliability_from_npz,
)
from seraf.stats_eval import compute_mde_from_val
from seraf.v2_core import (
    DEV_DATASETS,
    V2_ABLATIONS,
    calibrate_shrunk_zscore,
    compute_v2_alpha,
    evaluate_v2_grid_on_val,
    guard_encoder_for_dataset,
)
from seraf.v2_lock import verify_lock_a, write_lock_b


def _load_scales_and_floors(v2_dir: Path) -> tuple[dict[tuple[str, int, int, str], float], dict[str, float], dict[tuple[str, int, int], dict[str, float]]]:
    sc_df = pd.read_csv(v2_dir / "calibration_scales.csv")
    sigma0_map = {
        (str(r.dataset), int(r.rho), int(r.seed), str(r.tower)): float(r.sigma0)
        for r in sc_df.itertuples()
    }
    gsd_map = json.loads((v2_dir / "global_sd_scales.json").read_text(encoding="utf-8"))
    fl_df = pd.read_csv(v2_dir / "floors.csv")
    floors_map = {
        (str(r.dataset), int(r.rho), int(r.seed)): {
            "c0": float(r.c0),
            "kappa0": float(r.kappa0),
            "tau_T": float(r.tau_T),
            "tau_C": float(r.tau_C),
            "n_interactions": int(r.n_interactions),
            "n_pool_items": int(r.n_pool_items),
            "dbar": float(r.dbar),
            "x_g": float(r.x_g),
        }
        for r in fl_df.itertuples()
    }
    return sigma0_map, gsd_map, floors_map


def load_v2_val_cells(
    v1_dir: Path,
    v2_dir: Path,
    dataset: str,
    backbone: str,
    sigma0_map: dict[tuple[str, int, int, str], float],
    gsd_map: dict[str, float],
    floors_map: dict[tuple[str, int, int], dict[str, float]],
) -> dict[tuple[int, int], dict[str, Any]]:
    is_dev = dataset in DEV_DATASETS
    src_root = v1_dir if is_dev else v2_dir
    meta_dir = src_root / "meta" / dataset
    eligible_mask = np.load(meta_dir / "eligible_mask_val.npy")
    pos_idx = np.load(meta_dir / "pos_idx_val.npy")

    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for rho in RHOS:
        for seed in SEEDS:
            cdir = src_root / "caches" / dataset / str(rho) / str(seed)
            raw_t, _, _ = load_score_cache(cdir / "text_minilm_val.npy")
            raw_c, _, _ = load_score_cache(cdir / f"{backbone}_val.npy")
            rel_p = (
                src_root / "caches" / dataset / str(rho) / "reliability_minilm_val.npz"
                if is_dev
                else src_root / "caches" / dataset / str(rho) / str(seed) / "reliability_minilm_val.npz"
            )
            rel = reliability_from_npz(rel_p)
            floors = floors_map[(dataset, rho, seed)]

            s0_t = sigma0_map[(dataset, rho, seed, "text")]
            s0_c = sigma0_map[(dataset, rho, seed, backbone)]
            gsd_t = float(gsd_map[f"{dataset}:{rho}:{seed}:text"])
            gsd_c = float(gsd_map[f"{dataset}:{rho}:{seed}:{backbone}"])

            zt_sh, std_t, gap_t, _ = calibrate_shrunk_zscore(raw_t, eligible_mask, s0_t, "shrunk_z")
            zc_sh, std_c, gap_c, _ = calibrate_shrunk_zscore(raw_c, eligible_mask, s0_c, "shrunk_z")
            zt_v1, _, _, _ = calibrate_shrunk_zscore(raw_t, eligible_mask, 0.0, "v1_z")
            zc_v1, _, _, _ = calibrate_shrunk_zscore(raw_c, eligible_mask, 0.0, "v1_z")
            zt_gs, _, _, _ = calibrate_shrunk_zscore(raw_t, eligible_mask, 0.0, "global_sd", global_sd=gsd_t)
            zc_gs, _, _, _ = calibrate_shrunk_zscore(raw_c, eligible_mask, 0.0, "global_sd", global_sd=gsd_c)

            f_u = build_learnable_user_features(rel, std_t, std_c, gap_t, gap_c)
            g_i = build_learnable_item_features(rel)
            cand_idx = np.load(meta_dir / f"cand_sampled100_val_{seed}.npy")

            cells[(rho, seed)] = {
                "raw_text": raw_t,
                "raw_cf": raw_c,
                "z_text": zt_sh,  # v2 shrunk z-score is the default calibration for EVERY fusion method
                "z_cf": zc_sh,
                "z_text_shrunk_z": zt_sh,
                "z_cf_shrunk_z": zc_sh,
                "z_text_v1_z": zt_v1,
                "z_cf_v1_z": zc_v1,
                "z_text_global_sd": zt_gs,
                "z_cf_global_sd": zc_gs,
                "eligible_mask": eligible_mask,
                "pos_idx": pos_idx,
                "cand_idx": cand_idx,
                "rel": rel,
                "floors": floors,
                "f_u": f_u,
                "g_i": g_i,
            }
    return cells


def resolve_best_single_v2(src_root: Path, dataset: str) -> dict[str, str]:
    meta_dir = src_root / "meta" / dataset
    mask = np.load(meta_dir / "eligible_mask_val.npy")
    pos = np.load(meta_dir / "pos_idx_val.npy")
    candidates = ["pop", "text"] + list(ALL_SINGLE_CF_MODELS)
    best_per_rho: dict[str, str] = {}
    for rho in RHOS:
        scores_m: dict[str, float] = {}
        for m in candidates:
            vals = []
            for seed in SEEDS:
                tag = "text_minilm" if m == "text" else m
                p = src_root / "caches" / dataset / str(rho) / str(seed) / f"{tag}_val.npy"
                if not p.is_file():
                    continue
                s, _, _ = load_score_cache(p)
                ndcg, _, _ = metrics_from_ranks(pessimistic_rank_full(s, mask, pos))
                vals.append(float(np.mean(ndcg)))
            if vals:
                scores_m[m] = float(np.mean(vals))
        best_per_rho[str(rho)] = max(scores_m, key=lambda k: scores_m[k])
    return best_per_rho


def fit_one_dataset(v1_dir: Path, v2_dir: Path, dataset: str, device: str) -> None:
    guard_encoder_for_dataset(dataset, "minilm")
    is_dev = dataset in DEV_DATASETS
    role = "development" if is_dev else "confirmatory"
    src_root = v1_dir if is_dev else v2_dir
    primary_bb = "lightgcn"  # Locked from v1 (Section 5.3)

    sigma0_map, gsd_map, floors_map = _load_scales_and_floors(v2_dir)
    gates_dir = v2_dir / "fitted_gates"
    gates_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = v2_dir / "phase2_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    fusion_ds: dict[str, Any] = {"minilm": {}}
    selections_ds: dict[str, Any] = {
        "best_single": resolve_best_single_v2(src_root, dataset),
        "best_learnable": {},
    }
    fit_timings: dict[str, float] = {}
    val_rows: list[dict[str, Any]] = []

    for bb in PLUG_IN_BACKBONES:
        print(f"[v2 Phase 2] Fitting dataset={dataset} ({role}), backbone={bb} ...")
        fusion_ds["minilm"][bb] = {}
        val_cells = load_v2_val_cells(v1_dir, v2_dir, dataset, bb, sigma0_map, gsd_map, floors_map)

        # 1. v2 GPU-accelerated grids (952 pts + boundary extension)
        v2_methods = ["seraf2_u", "density_static", "count_gate_g"]
        if bb == primary_bb:
            v2_methods += ["seraf2_p"] + [m for m, _desc in V2_ABLATIONS]

        for m_name in v2_methods:
            t0 = time.perf_counter()
            sel_p, rows = evaluate_v2_grid_on_val(
                m_name, dataset, "minilm", bb, val_cells, SEEDS, device_str=device, data_role=role
            )
            fit_timings[f"{dataset}:minilm:{bb}:{m_name}"] = round(time.perf_counter() - t0, 4)
            # Section 7.4 sign constraint check
            if "beta_g" in sel_p:
                assert float(sel_p["beta_g"]) <= 0.0, f"Sign violation: beta_g > 0 in {m_name}"
            if "gamma" in sel_p:
                assert float(sel_p["gamma"]) >= 0.0, f"Sign violation: gamma < 0 in {m_name}"
            if "b" in sel_p:
                assert float(sel_p["b"]) >= 0.0, f"Sign violation: b < 0 in {m_name}"
            fusion_ds["minilm"][bb][m_name] = sel_p
            val_rows.extend(rows)
            print(f"  [{dataset}/{bb}] {m_name:15s}: val={sel_p['val_ndcg10_full_avg']:.6f} params={sel_p}")

        # 2. v1-style comparators refitted under v2 shrunk z-score calibration
        v1_grid_methods = [("static_g", False)]
        if bb == primary_bb:
            v1_grid_methods += [
                ("static_rho", True),
                ("count_gate", False),
                ("seraf_u", False),
                ("rrf", False),
                ("combsum", False),
                ("combmnz", False),
            ]
        for m_name, is_per_rho in v1_grid_methods:
            t0 = time.perf_counter()
            sel_p, rows = evaluate_grid_method_on_val(
                m_name, dataset, "minilm", bb, val_cells, SEEDS, per_rho=is_per_rho
            )
            for r in rows:
                r["study"] = "v2"
                r["data_role"] = role
            fit_timings[f"{dataset}:minilm:{bb}:{m_name}"] = round(time.perf_counter() - t0, 4)
            fusion_ds["minilm"][bb][m_name] = sel_p
            val_rows.extend(rows)

        # 3. Learnable gates on primary backbone (using v2 shrunk z-score calibration)
        if bb == primary_bb:
            lm_scores: dict[str, float] = {}
            for lm in ("lingate", "mlpgate", "attngate"):
                t0 = time.perf_counter()
                best_p, ens, rows = fit_crossfitted_learnable_gate(
                    lm, dataset, "minilm", bb, val_cells, SEEDS, device_str=device
                )
                for r in rows:
                    r["study"] = "v2"
                    r["data_role"] = role
                fit_timings[f"{dataset}:minilm:{bb}:{lm}"] = round(time.perf_counter() - t0, 4)
                fusion_ds["minilm"][bb][lm] = best_p
                lm_scores[lm] = float(best_p["val_ndcg10_full_avg"])
                val_rows.extend(rows)
                torch.save(ens, gates_dir / f"{dataset}_minilm_{bb}_{lm}.pt")
                print(f"  [{dataset}/{bb}] {lm:15s}: val={lm_scores[lm]:.6f} ({fit_timings[f'{dataset}:minilm:{bb}:{lm}']:.1f}s)")
            best_lm = max(lm_scores, key=lambda k: lm_scores[k])
            selections_ds["best_learnable"][bb] = best_lm

            # Compute per-category validation MDE (seraf2_u vs density_static)
            p_s2 = fusion_ds["minilm"][bb]["seraf2_u"]
            p_ds = fusion_ds["minilm"][bb]["density_static"]
            n_test_u = len(pd.read_csv(src_root / "meta" / dataset / "test_users.csv"))
            per_u_a, per_u_b = [], []
            for rho in RHOS:
                for seed in SEEDS:
                    cell = val_cells[(rho, seed)]
                    a_s2 = compute_v2_alpha("seraf2_u", p_s2, cell["rel"], cell["floors"])
                    a_ds = compute_v2_alpha("density_static", p_ds, cell["rel"], cell["floors"])
                    na, _, _ = metrics_from_ranks(
                        pessimistic_rank_full(apply_alpha_fusion(cell["z_text"], cell["z_cf"], a_s2), cell["eligible_mask"], cell["pos_idx"])
                    )
                    nb, _, _ = metrics_from_ranks(
                        pessimistic_rank_full(apply_alpha_fusion(cell["z_text"], cell["z_cf"], a_ds), cell["eligible_mask"], cell["pos_idx"])
                    )
                    per_u_a.append(na)
                    per_u_b.append(nb)
            mde_val = round(compute_mde_from_val(np.mean(per_u_a, axis=0), np.mean(per_u_b, axis=0), n_test_users=n_test_u), 6)

    # Save per-dataset part
    pd.DataFrame(val_rows).to_csv(parts_dir / f"val_sel_{dataset}.csv.gz", index=False, compression="gzip")
    part_payload = {
        "dataset": dataset,
        "data_role": role,
        "fusion": fusion_ds,
        "selections": selections_ds,
        "fit_timings": fit_timings,
        "mde_ndcg10": mde_val,
    }
    (parts_dir / f"resolved_{dataset}.json").write_text(json.dumps(part_payload, indent=2), encoding="utf-8")
    print(f"[v2 Phase 2] dataset={dataset} DONE. MDE={mde_val}")


def merge_and_lock_b(v1_dir: Path, v2_dir: Path) -> None:
    parts_dir = v2_dir / "phase2_parts"
    datasets = ["all_beauty", "handmade", "appliances", "musical_instruments"]
    fusion_all: dict[str, Any] = {}
    selections_all: dict[str, Any] = {}
    fit_timings_all: dict[str, float] = {}
    mde_all: dict[str, float] = {}
    val_frames = []
    locked_methods: set[str] = {"pop", "text", "best_single", "best_learnable"} | set(ALL_SINGLE_CF_MODELS)

    for ds in datasets:
        p = json.loads((parts_dir / f"resolved_{ds}.json").read_text(encoding="utf-8"))
        fusion_all[ds] = p["fusion"]
        selections_all[ds] = p["selections"]
        fit_timings_all.update(p["fit_timings"])
        mde_all[ds] = p["mde_ndcg10"]
        for bb_dict in p["fusion"]["minilm"].values():
            locked_methods.update(bb_dict.keys())
        val_frames.append(pd.read_csv(parts_dir / f"val_sel_{ds}.csv.gz"))

    pd.concat(val_frames, ignore_index=True).to_csv(v2_dir / "validation_selection.csv", index=False)
    (v2_dir / "fit_timings.json").write_text(json.dumps(fit_timings_all, indent=2), encoding="utf-8")

    new_bb_hp = json.loads((v2_dir / "v2_new_backbone_hyperparams.json").read_text(encoding="utf-8"))
    backbones_all = {
        "all_beauty": V13B_BACKBONE_HYPERPARAMS["all_beauty"],
        "handmade": V13B_BACKBONE_HYPERPARAMS["handmade"],
        "appliances": new_bb_hp["appliances"],
        "musical_instruments": new_bb_hp["musical_instruments"],
    }

    project_root = Path(__file__).resolve().parents[1]
    resolved_v2 = {
        "meta": {
            "study": "v2",
            "git_commit": current_git_commit(project_root),
            "created_utc": utc_now_iso(),
            "seeds": list(SEEDS),
            "primary_backbone": "lightgcn",
            "mask_varies_with_seed": {
                "all_beauty": False,
                "handmade": False,
                "appliances": True,
                "musical_instruments": True,
            },
            "mde_ndcg10": mde_all,
            "pooled_confirmatory_mde_est": round(
                0.5 * float(np.sqrt(mde_all["appliances"] ** 2 + mde_all["musical_instruments"] ** 2)), 6
            ),
        },
        "constants": {
            "eps_s": EPS_S,
            "eps_c": EPS_C,
            "lambda": LAMBDA_DEFAULT,
            "d0": D0,
            "tau_C": 0.5,
            "tau_T_rule": "kappa0 * iota_star / (iota_star + 1)",
            "calibration": "median_anchored_shrunk_zscore",
        },
        "backbones": backbones_all,
        "fusion": fusion_all,
        "selections": selections_all,
    }
    (v2_dir / "resolved_hyperparams_v2.json").write_text(json.dumps(resolved_v2, indent=2), encoding="utf-8")

    lock_b = write_lock_b(v2_dir, sorted(locked_methods), project_root)
    print(f"[v2 Phase 2] LOCK_B.json WRITTEN! MDE={mde_all}")
    print(json.dumps(lock_b, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF v2 Phase 2 validation fitting & Lock B")
    parser.add_argument("--v1-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--v2-dir", type=Path, default=Path("outputs/seraf_v2"))
    parser.add_argument("--amendment-md", type=Path, default=Path("SERAF_Protocol_v2_amendment.md"))
    parser.add_argument("--dataset", choices=["all_beauty", "handmade", "appliances", "musical_instruments"], default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--merge-and-lock", action="store_true")
    args = parser.parse_args()

    verify_lock_a(args.v2_dir, args.amendment_md)
    if args.dataset:
        fit_one_dataset(args.v1_dir, args.v2_dir, args.dataset, args.device)
    if args.merge_and_lock:
        merge_and_lock_b(args.v1_dir, args.v2_dir)


if __name__ == "__main__":
    main()
