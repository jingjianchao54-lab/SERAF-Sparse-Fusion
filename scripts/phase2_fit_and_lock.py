#!/usr/bin/env python3
"""Phase 2: Validation fitting for all fusion methods, MDE computation, and test LOCK.json.

Fits strictly on validation caches, writes validation_selection.csv and
resolved_hyperparams.json, saves cross-fitted learnable gate ensembles, and creates LOCK.json.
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
from seraf.calibration import calibrate_scores, metrics_from_ranks, pessimistic_rank_full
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
from seraf.fusion import (
    apply_alpha_fusion,
    evaluate_grid_method_on_val,
    seraf_alpha,
)
from seraf.learnable_gates import fit_crossfitted_learnable_gate, fit_gb_inner_holdout_gate
from seraf.lock import current_git_commit, utc_now_iso, write_lock
from seraf.reliability import (
    build_learnable_item_features,
    build_learnable_user_features,
    compute_variant_delta,
    reliability_from_npz,
)
from seraf.stats_eval import compute_mde_from_val


def load_val_cells(
    output_dir: Path,
    dataset: str,
    encoder: str,
    backbone: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    meta_dir = output_dir / "meta" / dataset
    eligible_mask = np.load(meta_dir / "eligible_mask_val.npy")
    pos_idx = np.load(meta_dir / "pos_idx_val.npy")
    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for rho in RHOS:
        rel = reliability_from_npz(output_dir / "caches" / dataset / str(rho) / f"reliability_{encoder}_val.npz")
        g_i = build_learnable_item_features(rel)
        for seed in SEEDS:
            cdir = output_dir / "caches" / dataset / str(rho) / str(seed)
            raw_t, _, _ = load_score_cache(cdir / f"text_{encoder}_val.npy")
            raw_c, _, _ = load_score_cache(cdir / f"{backbone}_val.npy")
            zt, std_t, gap_t = calibrate_scores(raw_t, eligible_mask, "zscore")
            zc, std_c, gap_c = calibrate_scores(raw_c, eligible_mask, "zscore")
            f_u = build_learnable_user_features(rel, std_t, std_c, gap_t, gap_c)
            cand_idx = np.load(meta_dir / f"cand_sampled100_val_{seed}.npy")
            cells[(rho, seed)] = {
                "raw_text": raw_t,
                "raw_cf": raw_c,
                "z_text": zt,
                "z_cf": zc,
                "eligible_mask": eligible_mask,
                "pos_idx": pos_idx,
                "cand_idx": cand_idx,
                "rel": rel,
                "f_u": f_u,
                "g_i": g_i,
            }
    return cells


def load_gb_cells(
    output_dir: Path,
    dataset: str,
    backbone: str,
) -> dict[tuple[int, int], dict[str, Any]]:
    gb_dir = output_dir / "caches_gb" / dataset
    cells: dict[tuple[int, int], dict[str, Any]] = {}
    for rho in RHOS:
        if not (gb_dir / f"mask_r{rho}.npy").is_file():
            continue
        mask = np.load(gb_dir / f"mask_r{rho}.npy")
        pos = np.load(gb_dir / f"pos_r{rho}.npy")
        raw_t, _, _ = load_score_cache(gb_dir / f"text_minilm_r{rho}.npy")
        rel = reliability_from_npz(gb_dir / f"reliability_minilm_r{rho}.npz")
        g_i = build_learnable_item_features(rel)
        zt, std_t, gap_t = calibrate_scores(raw_t, mask, "zscore")
        for seed in SEEDS:
            raw_c, _, _ = load_score_cache(gb_dir / f"{backbone}_r{rho}_{seed}.npy")
            zc, std_c, gap_c = calibrate_scores(raw_c, mask, "zscore")
            f_u = build_learnable_user_features(rel, std_t, std_c, gap_t, gap_c)
            cand = np.load(gb_dir / f"cand_r{rho}_{seed}.npy")
            cells[(rho, seed)] = {
                "z_text": zt,
                "z_cf": zc,
                "eligible_mask": mask,
                "pos_idx": pos,
                "cand_idx": cand,
                "f_u": f_u,
                "g_i": g_i,
            }
    return cells


def resolve_best_single(output_dir: Path, dataset: str) -> dict[str, str]:
    """Select Best-Single per (dataset, rho) by validation full-ranking NDCG@10 (Section 3)."""
    meta_dir = output_dir / "meta" / dataset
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
                p = output_dir / "caches" / dataset / str(rho) / str(seed) / f"{tag}_val.npy"
                if not p.is_file():
                    continue
                s, _, _ = load_score_cache(p)
                ndcg, _, _ = metrics_from_ranks(pessimistic_rank_full(s, mask, pos))
                vals.append(float(np.mean(ndcg)))
            if vals:
                scores_m[m] = float(np.mean(vals))
        best_per_rho[str(rho)] = max(scores_m, key=lambda k: scores_m[k])
    return best_per_rho


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF Phase 2 validation fitting & lock")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--include-clothing", action="store_true")
    parser.add_argument("--include-gb", action="store_true")
    args = parser.parse_args()

    output_dir = args.output_dir
    p0 = json.loads((output_dir / "phase0_primary_backbone.json").read_text(encoding="utf-8"))
    primary_backbone = str(p0["primary_backbone"])
    git_commit = current_git_commit(Path(__file__).resolve().parents[1])

    all_val_rows: list[dict[str, Any]] = []
    fit_timings: dict[str, float] = {}
    fusion_resolved: dict[str, Any] = {}
    selections_resolved: dict[str, Any] = {}
    mde_map: dict[str, float] = {}
    locked_methods: set[str] = set()

    gates_dir = output_dir / "fitted_gates"
    gates_dir.mkdir(parents=True, exist_ok=True)

    datasets = ["all_beauty", "handmade"] + (["clothing"] if args.include_clothing else [])

    for ds in datasets:
        fusion_resolved[ds] = {}
        selections_resolved[ds] = {
            "best_single": resolve_best_single(output_dir, ds),
            "best_learnable": {},
        }
        backbones_for_ds = list(PLUG_IN_BACKBONES) if ds != "clothing" else [primary_backbone]
        encoders_for_ds = ["minilm", "blair", "tfidf"] if ds != "clothing" else ["minilm"]

        for enc in encoders_for_ds:
            fusion_resolved[ds][enc] = {}
            bbs = backbones_for_ds if enc == "minilm" else [primary_backbone]
            for bb in bbs:
                print(f"[Phase 2] Fitting dataset={ds}, encoder={enc}, backbone={bb} ...")
                fusion_resolved[ds][enc][bb] = {}
                val_cells = load_val_cells(output_dir, ds, enc, bb)

                # Core grid methods for every (ds, enc, bb)
                if enc == "minilm":
                    grid_methods = [
                        ("seraf_u", False),
                        ("static_g", False),
                        ("static_rho", True),
                        ("count_gate", False),
                        ("rrf", False),
                        ("combsum", False),
                        ("combmnz", False),
                    ]
                    if bb == primary_backbone and ds != "clothing":
                        grid_methods += [
                            ("seraf_p", False),
                            ("seraf_rho", True),
                            ("seraf_A1", False),
                            ("seraf_A2", False),
                            ("seraf_A3", False),
                            ("seraf_A4", False),
                            ("seraf_A5", False),
                            ("seraf_A6", False),
                            ("seraf_A7", False),
                            ("seraf_C2", False),
                            ("seraf_C3", False),
                            ("seraf_C4", False),
                            ("seraf_C5", False),
                            ("seraf_L05", False),
                            ("seraf_L2", False),
                            ("seraf_L4", False),
                        ]
                else:
                    # RQ4 encoder generalisation (F5b): SERAF vs Static-G (+ Count-Gate)
                    grid_methods = [("seraf_u", False), ("static_g", False), ("count_gate", False)]

                for m_name, is_per_rho in grid_methods:
                    t0 = time.perf_counter()
                    sel_params, rows = evaluate_grid_method_on_val(
                        m_name, ds, enc, bb, val_cells, SEEDS, per_rho=is_per_rho
                    )
                    fit_timings[f"{ds}:{enc}:{bb}:{m_name}"] = round(time.perf_counter() - t0, 4)
                    fusion_resolved[ds][enc][bb][m_name] = sel_params
                    all_val_rows.extend(rows)
                    locked_methods.add(m_name)

                # Learnable gates on minilm
                if enc == "minilm" and (bb == primary_backbone or ds != "clothing"):
                    learnable_scores: dict[str, float] = {}
                    # Run full learnable gates on primary backbone (and all backbones if desired;
                    # per Section 4 & Table 2, learnable gates are required for b* and optional for other backbones)
                    run_learnable = (bb == primary_backbone)
                    if run_learnable:
                        for lm in ("lingate", "mlpgate", "attngate"):
                            t0 = time.perf_counter()
                            best_p, ens, rows = fit_crossfitted_learnable_gate(
                                lm, ds, enc, bb, val_cells, SEEDS, device_str=args.device
                            )
                            fit_timings[f"{ds}:{enc}:{bb}:{lm}"] = round(time.perf_counter() - t0, 4)
                            fusion_resolved[ds][enc][bb][lm] = best_p
                            learnable_scores[lm] = float(best_p["val_ndcg10_full_avg"])
                            all_val_rows.extend(rows)
                            locked_methods.add(lm)
                            torch.save(ens, gates_dir / f"{ds}_{enc}_{bb}_{lm}.pt")
                        best_lm = max(learnable_scores, key=lambda k: learnable_scores[k])
                        selections_resolved[ds]["best_learnable"][bb] = best_lm
                        locked_methods.add("best_learnable")
                        print(f"  [Phase 2] {ds} {bb} best_learnable = {best_lm} ({learnable_scores})")

                # Sensitivity G-B inner-holdout gates
                if args.include_gb and enc == "minilm" and bb == primary_backbone and ds != "clothing":
                    gb_cells = load_gb_cells(output_dir, ds, bb)
                    gb_scores: dict[str, float] = {}
                    for lm in ("lingate_gb", "mlpgate_gb", "attngate_gb"):
                        t0 = time.perf_counter()
                        best_p, ens, rows = fit_gb_inner_holdout_gate(
                            lm, ds, enc, bb, gb_cells, val_cells, SEEDS, device_str=args.device
                        )
                        fit_timings[f"{ds}:{enc}:{bb}:{lm}"] = round(time.perf_counter() - t0, 4)
                        fusion_resolved[ds][enc][bb][lm] = best_p
                        gb_scores[lm] = float(best_p["val_ndcg10_full_avg"])
                        all_val_rows.extend(rows)
                        locked_methods.add(lm)
                        torch.save(ens, gates_dir / f"{ds}_{enc}_{bb}_{lm}.pt")
                    selections_resolved[ds]["best_learnable_gb"] = {bb: max(gb_scores, key=lambda k: gb_scores[k])}
                    locked_methods.add("best_learnable_gb")

                # Compute pre-lock MDE on primary backbone & minilm (SERAF-U vs Static-G on val)
                if enc == "minilm" and bb == primary_backbone and ds in {"all_beauty", "handmade"}:
                    p_seraf = fusion_resolved[ds][enc][bb]["seraf_u"]
                    p_stat = fusion_resolved[ds][enc][bb]["static_g"]
                    n_test_u = len(pd.read_csv(output_dir / "meta" / ds / "test_users.csv"))
                    per_u_a, per_u_b = [], []
                    for rho in RHOS:
                        for seed in SEEDS:
                            cell = val_cells[(rho, seed)]
                            a_u = seraf_alpha(compute_variant_delta(cell["rel"], "A0"), p_seraf["beta0"], p_seraf["gamma"])
                            fa = apply_alpha_fusion(cell["z_text"], cell["z_cf"], a_u)
                            fb = apply_alpha_fusion(cell["z_text"], cell["z_cf"], float(p_stat["w"]))
                            na, _, _ = metrics_from_ranks(pessimistic_rank_full(fa, cell["eligible_mask"], cell["pos_idx"]))
                            nb, _, _ = metrics_from_ranks(pessimistic_rank_full(fb, cell["eligible_mask"], cell["pos_idx"]))
                            per_u_a.append(na)
                            per_u_b.append(nb)
                    u_mean_a = np.mean(per_u_a, axis=0)
                    u_mean_b = np.mean(per_u_b, axis=0)
                    mde_map[ds] = round(compute_mde_from_val(u_mean_a, u_mean_b, n_test_users=n_test_u), 6)

    # Save validation_selection.csv
    pd.DataFrame(all_val_rows).to_csv(output_dir / "validation_selection.csv", index=False)

    # Save fit_timings.json (consumed by Phase 4 efficiency_profile.csv)
    (output_dir / "fit_timings.json").write_text(json.dumps(fit_timings, indent=2), encoding="utf-8")

    # Save resolved_hyperparams.json (exact Section 5.5 structure)
    resolved = {
        "meta": {
            "git_commit": git_commit,
            "created_utc": utc_now_iso(),
            "seeds": list(SEEDS),
            "primary_backbone": primary_backbone,
            "mask_varies_with_seed": False,
            "mde_ndcg10": mde_map,
        },
        "constants": {
            "eps": EPS,
            "eps_s": EPS_S,
            "eps_c": EPS_C,
            "lambda": LAMBDA_DEFAULT,
            "d0": D0,
        },
        "backbones": {ds: V13B_BACKBONE_HYPERPARAMS[ds] for ds in datasets},
        "fusion": fusion_resolved,
        "selections": selections_resolved,
    }
    (output_dir / "resolved_hyperparams.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")

    # Lock before Phase 3
    lock_payload = write_lock(
        output_dir,
        sorted(locked_methods | {"pop", "text", "best_single"} | set(ALL_SINGLE_CF_MODELS)),
        repo_dir=Path(__file__).resolve().parents[1],
    )
    print(f"[Phase 2] COMPLETE. MDE={mde_map}")
    print(f"[Phase 2] LOCK.json written: sha256={lock_payload['resolved_hyperparams_sha256'][:16]}...")


if __name__ == "__main__":
    main()
