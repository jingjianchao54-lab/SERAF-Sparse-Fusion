#!/usr/bin/env python3
"""SERAF v2 Phase 1: Build untouched confirmatory cohorts (after Lock A) + 4-GPU score caches.

Strictly obeys Section 5.1 & 5.4:
  - Refuses to run without valid LOCK_A.json.
  - Builds appliances & musical_instruments deterministically (verifying cohort determinism twice).
  - Tunes single-model CF backbones on new categories using single-model validation NDCG@10 ONLY.
  - Builds seed-varying nested caches across 4 GPUs + CPU (mask_varies_with_seed = true).
  - Reuses read-only v1 caches for development categories (all_beauty, handmade), recomputing
    only v2 calibration_scales.csv and floors.csv.
  - Strictly excludes BLaIR from untouched categories (Encoder Guard).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import (
    encode_reviews_and_score_text,
    load_score_cache,
    save_score_cache,
    score_popularity,
    train_and_score_cf,
)
from seraf.calibration import metrics_from_ranks, pessimistic_rank_full
from seraf.constants import ALL_SINGLE_CF_MODELS, PLUG_IN_BACKBONES, RHOS, SEEDS, SPLIT_SEED
from seraf.data import build_eligible_mask, sample_fixed_candidates
from seraf.lock import current_git_commit, file_sha256
from seraf.reliability import compute_reliability_table, reliability_from_npz, reliability_to_dict
from seraf.v2_cohorts import PreparedV2Cohort, build_untouched_cohort, v2_dataset_stats_rows
from seraf.v2_core import (
    compute_v2_floors_and_density,
    compute_validation_global_sd,
    compute_validation_sigma0,
    guard_encoder_for_dataset,
)
from seraf.v2_lock import verify_lock_a

MANIFEST_COLS = [
    "run_id", "phase", "dataset", "rho", "seed", "model", "encoder", "split",
    "cache_path", "sha256", "wallclock_s", "device", "git_commit", "status",
    "study", "data_role",
]


def append_manifest(v2_dir: Path, row: dict[str, Any]) -> None:
    path = v2_dir / "run_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.seek(0, os.SEEK_END)
        hdr = fh.tell() == 0
        w = csv.DictWriter(fh, fieldnames=MANIFEST_COLS)
        if hdr:
            w.writeheader()
        w.writerow(row)
        fh.flush()
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _tune_new_category_single_models(
    cohort: PreparedV2Cohort,
    device: str,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Single-model validation tuning on seed=2026 ONLY (never touches fused scores or test)."""
    prep = cohort.base
    val_users = prep.val_df["user_id"].astype(str).tolist()
    val_mask, val_pos = build_eligible_mask(prep, prep.val_df)
    ret_2026 = cohort.retained_by_seed[SEEDS[0]]

    grids: dict[str, list[dict[str, Any]]] = {
        "ease": [{"lam": lam} for lam in (0.2, 1.0, 5.0, 10.0, 50.0, 500.0)],
        "gfcf": [{"alpha": a, "rank": r} for a in (0.05, 0.1, 0.3) for r in (512, 1024)],
        "turbocf": [{"alpha": a, "filter": 1, "s": s} for a in (0.3, 0.7) for s in (0.2, 0.4)],
        "lightgcn": [
            {"embedding_dim": d, "epochs": e, "lr": lr, "reg": 0.1}
            for d in (64, 128) for e in (200, 400) for lr in (0.002, 0.005)
        ],
        "bpr": [
            {"embedding_dim": d, "epochs": e, "lr": lr, "reg": 0.0001}
            for d in (64, 128) for e in (200, 400) for lr in (0.002, 0.005)
        ],
        "multvae": [
            {"beta": b, "epochs": e, "hidden_dim": 600, "latent_dim": 128, "lr": 0.001}
            for b in (2.0, 2.4) for e in (40, 80)
        ],
    }

    selected: dict[str, dict[str, dict[str, Any]]] = {
        "itemcf": {str(r): {"top_n": 20, "tuned_at_rho": "fixed"} for r in RHOS}
    }
    for model_name, cfg_list in grids.items():
        selected[model_name] = {}
        for rho in RHOS:
            best_score = -1.0
            best_cfg: dict[str, Any] = cfg_list[0]
            for cfg in cfg_list:
                s_val = train_and_score_cf(
                    model_name, ret_2026[rho], prep.train_users, prep.user_to_idx,
                    prep.pool_items, prep.item_to_idx, {"val": val_users}, cfg, seed=SPLIT_SEED, device=device
                )["val"]
                ndcg, _, _ = metrics_from_ranks(pessimistic_rank_full(s_val, val_mask, val_pos))
                sc = float(np.mean(ndcg))
                if sc > best_score:
                    best_score = sc
                    best_cfg = dict(cfg)
            best_cfg["tuned_at_rho"] = str(rho)
            selected[model_name][str(rho)] = best_cfg
        print(f"  [v2 Setup Tuning] {prep.name} {model_name} single-model tuning done.")
    return selected


def run_setup(data_dir: Path, v1_dir: Path, v2_dir: Path, device: str) -> None:
    """Build both untouched cohorts (with determinism check), save metadata, stats, & single-model configs."""
    all_cohort_logs: list[dict[str, Any]] = []
    # Keep v1 development rows in dataset_stats.csv tagged study=v2, data_role=development
    v1_ds_stats = pd.read_csv(v1_dir / "dataset_stats.csv")
    v1_ds_stats = v1_ds_stats[v1_ds_stats["dataset"].isin(["all_beauty", "handmade"])].copy()
    v1_ds_stats["study"] = "v2"
    v1_ds_stats["data_role"] = "development"
    stat_rows: list[dict[str, Any]] = v1_ds_stats.to_dict(orient="records")

    new_bb_hyperparams: dict[str, Any] = {}
    cohorts_dir = v2_dir / "cohorts"
    cohorts_dir.mkdir(parents=True, exist_ok=True)

    for cat in ("appliances", "musical_instruments"):
        print(f"[v2 Phase 1 Setup] Constructing untouched cohort: {cat} ...")
        t0 = time.perf_counter()
        c1 = build_untouched_cohort(cat, data_dir, seeds=SEEDS)
        # Section 7.4 Cohort determinism smoke test: build twice & assert identical SHA-256
        c2 = build_untouched_cohort(cat, data_dir, seeds=SEEDS)
        assert c1.interactions_sha256 == c2.interactions_sha256, f"Cohort determinism failed on {cat}!"
        assert c1.selected_K == c2.selected_K
        # Assert seed-varying nested masks
        s26 = set(zip(c1.retained_by_seed[2026][30]["user_id"], c1.retained_by_seed[2026][30]["source_row"]))
        s27 = set(zip(c1.retained_by_seed[2027][30]["user_id"], c1.retained_by_seed[2027][30]["source_row"]))
        assert s26 != s27, f"{cat}: masks did not vary across seeds!"
        assert all(c1.nested_ok_by_seed.values()), f"{cat}: nested retention failed!"

        print(
            f"  -> {cat}: K={c1.selected_K}, train_u={len(c1.base.train_users)}, "
            f"pool={len(c1.base.pool_items)}, val={len(c1.base.val_df)}, test={len(c1.base.test_df)}, "
            f"sha256={c1.interactions_sha256[:16]}... ({time.perf_counter() - t0:.1f}s)"
        )
        all_cohort_logs.extend(c1.construction_log)
        stat_rows.extend(v2_dataset_stats_rows(c1, seeds=SEEDS, data_role="confirmatory"))

        # Save metadata, eligible masks, and sampled100 candidate lists
        meta_dir = v2_dir / "meta" / cat
        meta_dir.mkdir(parents=True, exist_ok=True)
        c1.base.val_df.to_csv(meta_dir / "val_users.csv", index=False)
        c1.base.test_df.to_csv(meta_dir / "test_users.csv", index=False)
        (meta_dir / "pool_items.json").write_text(json.dumps(c1.base.pool_items), encoding="utf-8")
        for sp, df in (("val", c1.base.val_df), ("test", c1.base.test_df)):
            mask, pos = build_eligible_mask(c1.base, df)
            np.save(meta_dir / f"eligible_mask_{sp}.npy", mask)
            np.save(meta_dir / f"pos_idx_{sp}.npy", pos)
            for seed in SEEDS:
                cand = sample_fixed_candidates(c1.base, df, seed=seed)
                np.save(meta_dir / f"cand_sampled100_{sp}_{seed}.npy", cand)

        # Save cohort pickle for parallel workers
        with (cohorts_dir / f"{cat}.pkl").open("wb") as fh:
            pickle.dump(c1, fh)

        # Single-model validation tuning
        new_bb_hyperparams[cat] = _tune_new_category_single_models(c1, device=device)

    pd.DataFrame(all_cohort_logs).to_csv(v2_dir / "cohort_construction_log.csv", index=False)
    pd.DataFrame(stat_rows).to_csv(v2_dir / "dataset_stats.csv", index=False)
    (v2_dir / "v2_new_backbone_hyperparams.json").write_text(json.dumps(new_bb_hyperparams, indent=2), encoding="utf-8")
    print("[v2 Phase 1 Setup] cohort_construction_log.csv, dataset_stats.csv & single-model configs DONE.")


def _load_cohort(v2_dir: Path, cat: str) -> PreparedV2Cohort:
    with (v2_dir / "cohorts" / f"{cat}.pkl").open("rb") as fh:
        return pickle.load(fh)


def run_worker_models(
    worker: str,
    models_dir: Path,
    v2_dir: Path,
    git_commit: str,
) -> None:
    """Run seed-varying caches on appliances & musical_instruments across CPU + 4 GPUs."""
    new_bb_hp = json.loads((v2_dir / "v2_new_backbone_hyperparams.json").read_text(encoding="utf-8"))
    cohorts = {cat: _load_cohort(v2_dir, cat) for cat in ("appliances", "musical_instruments")}
    dev = "cuda:0"

    def _run_cf_for_models(model_list: list[str], use_dev: str) -> None:
        for cat, coh in cohorts.items():
            prep = coh.base
            val_u = prep.val_df["user_id"].astype(str).tolist()
            test_u = prep.test_df["user_id"].astype(str).tolist()
            targets = {"val": val_u, "test": test_u}
            for model_name in model_list:
                for rho in RHOS:
                    cfg = new_bb_hp[cat][model_name][str(rho)] if model_name != "pop" else {}
                    for seed in SEEDS:
                        t0 = time.perf_counter()
                        df_rs = coh.retained_by_seed[seed][rho]
                        if model_name == "pop":
                            sp_scores = {sp: score_popularity(df_rs, prep.pool_items, us) for sp, us in targets.items()}
                        else:
                            sp_scores = train_and_score_cf(
                                model_name, df_rs, prep.train_users, prep.user_to_idx,
                                prep.pool_items, prep.item_to_idx, targets, cfg, seed=seed, device=use_dev
                            )
                        elapsed = time.perf_counter() - t0
                        for sp, us in targets.items():
                            dst = v2_dir / "caches" / cat / str(rho) / str(seed) / f"{model_name}_{sp}.npy"
                            save_score_cache(dst, sp_scores[sp], us, prep.pool_items)
                            append_manifest(
                                v2_dir,
                                {
                                    "run_id": f"v2p1-{cat}-{rho}-{seed}-{model_name}-{sp}",
                                    "phase": 1, "dataset": cat, "rho": rho, "seed": seed,
                                    "model": model_name, "encoder": "none", "split": sp,
                                    "cache_path": str(dst.relative_to(v2_dir)).replace("\\", "/"),
                                    "sha256": file_sha256(dst), "wallclock_s": round(elapsed, 3),
                                    "device": use_dev, "git_commit": git_commit, "status": "ok",
                                    "study": "v2", "data_role": "confirmatory",
                                },
                            )
                    print(f"  [v2 P1 {worker}] {cat} {model_name} rho={rho} (5 seeds) done.")

    if worker == "cpu":
        _run_cf_for_models(["pop", "itemcf"], "cpu")
    elif worker == "gpu0":
        _run_cf_for_models(["lightgcn"], dev)
    elif worker == "gpu1":
        _run_cf_for_models(["multvae", "bpr"], dev)
    elif worker == "gpu2":
        # MiniLM text tower + reliability per (cat, rho, seed) — strictly NO BLaIR!
        for cat, coh in cohorts.items():
            guard_encoder_for_dataset(cat, "minilm")
            prep = coh.base
            val_u = prep.val_df["user_id"].astype(str).tolist()
            test_u = prep.test_df["user_id"].astype(str).tolist()
            targets = {"val": val_u, "test": test_u}
            for rho in RHOS:
                for seed in SEEDS:
                    t0 = time.perf_counter()
                    df_rs = coh.retained_by_seed[seed][rho]
                    sp_scores, rev_emb = encode_reviews_and_score_text(
                        df_rs, prep.pool_items, prep.item_to_idx, targets,
                        encoder="minilm", model_dir=models_dir / "all-MiniLM-L6-v2", device=dev
                    )
                    elapsed = time.perf_counter() - t0
                    for sp, us in targets.items():
                        dst = v2_dir / "caches" / cat / str(rho) / str(seed) / f"text_minilm_{sp}.npy"
                        save_score_cache(dst, sp_scores[sp], us, prep.pool_items)
                        append_manifest(
                            v2_dir,
                            {
                                "run_id": f"v2p1-{cat}-{rho}-{seed}-text_minilm-{sp}",
                                "phase": 1, "dataset": cat, "rho": rho, "seed": seed,
                                "model": "text", "encoder": "minilm", "split": sp,
                                "cache_path": str(dst.relative_to(v2_dir)).replace("\\", "/"),
                                "sha256": file_sha256(dst), "wallclock_s": round(elapsed, 3),
                                "device": dev, "git_commit": git_commit, "status": "ok",
                                "study": "v2", "data_role": "confirmatory",
                            },
                        )
                        rel = compute_reliability_table(
                            df_rs, rev_emb, us, prep.pool_items, n_train_users=len(prep.train_users)
                        )
                        rel_path = v2_dir / "caches" / cat / str(rho) / str(seed) / f"reliability_minilm_{sp}.npz"
                        np.savez_compressed(rel_path, **reliability_to_dict(rel))
                print(f"  [v2 P1 gpu2] {cat} minilm text+reliability rho={rho} (5 seeds) done.")
    elif worker == "gpu3":
        _run_cf_for_models(["ease", "gfcf", "turbocf"], dev)


def build_calibration_scales_and_floors(v1_dir: Path, v2_dir: Path) -> None:
    """Compute Section 7.2 calibration_scales.csv and floors.csv for all 4 categories."""
    ds_stats = pd.read_csv(v2_dir / "dataset_stats.csv")
    scale_rows: list[dict[str, Any]] = []
    floor_rows: list[dict[str, Any]] = []
    global_sd_map: dict[str, float] = {}

    for ds, role, src_root, seed_rel in (
        ("all_beauty", "development", v1_dir, False),
        ("handmade", "development", v1_dir, False),
        ("appliances", "confirmatory", v2_dir, True),
        ("musical_instruments", "confirmatory", v2_dir, True),
    ):
        val_mask = np.load(src_root / "meta" / ds / "eligible_mask_val.npy")
        n_val_u = int(val_mask.shape[0])
        towers = ["text_minilm"] + list(PLUG_IN_BACKBONES)
        for rho in RHOS:
            for seed in SEEDS:
                cdir = src_root / "caches" / ds / str(rho) / str(seed)
                # Calibration scales per tower
                for tw in towers:
                    p = cdir / f"{tw}_val.npy"
                    if not p.is_file():
                        continue
                    raw_val, _, _ = load_score_cache(p)
                    s0 = compute_validation_sigma0(raw_val, val_mask)
                    gsd = compute_validation_global_sd(raw_val, val_mask)
                    tw_label = "text" if tw == "text_minilm" else tw
                    scale_rows.append(
                        {
                            "dataset": ds,
                            "rho": int(rho),
                            "seed": int(seed),
                            "tower": tw_label,
                            "sigma0": round(s0, 6),
                            "n_val_users": n_val_u,
                            "study": "v2",
                            "data_role": role,
                        }
                    )
                    global_sd_map[f"{ds}:{rho}:{seed}:{tw_label}"] = round(gsd, 8)

                # Floors per (ds, rho, seed)
                rel_p = (
                    src_root / "caches" / ds / str(rho) / str(seed) / "reliability_minilm_val.npz"
                    if seed_rel
                    else src_root / "caches" / ds / str(rho) / "reliability_minilm_val.npz"
                )
                rel = reliability_from_npz(rel_p)
                st = ds_stats[
                    (ds_stats["dataset"] == ds) & (ds_stats["rho"] == rho) & (ds_stats["seed"] == seed)
                ].iloc[0]
                fl = compute_v2_floors_and_density(rel.c0, int(st["n_interactions"]), int(st["n_pool_items"]))
                floor_rows.append(
                    {
                        "dataset": ds,
                        "rho": int(rho),
                        "seed": int(seed),
                        "c0": round(fl["c0"], 6),
                        "kappa0": round(fl["kappa0"], 6),
                        "tau_T": round(fl["tau_T"], 6),
                        "tau_C": round(fl["tau_C"], 6),
                        "n_interactions": int(fl["n_interactions"]),
                        "n_pool_items": int(fl["n_pool_items"]),
                        "dbar": round(fl["dbar"], 6),
                        "x_g": round(fl["x_g"], 6),
                        "study": "v2",
                        "data_role": role,
                    }
                )

    pd.DataFrame(scale_rows).to_csv(v2_dir / "calibration_scales.csv", index=False)
    pd.DataFrame(floor_rows).to_csv(v2_dir / "floors.csv", index=False)
    (v2_dir / "global_sd_scales.json").write_text(json.dumps(global_sd_map, indent=2), encoding="utf-8")
    print(f"[v2 Phase 1 Finalize] Wrote calibration_scales.csv ({len(scale_rows)} rows) & floors.csv ({len(floor_rows)} rows).")


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF v2 Phase 1 untouched cohorts & caches")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--v1-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--v2-dir", type=Path, default=Path("outputs/seraf_v2"))
    parser.add_argument("--amendment-md", type=Path, default=Path("SERAF_Protocol_v2_amendment.md"))
    parser.add_argument("--worker", choices=["setup", "cpu", "gpu0", "gpu1", "gpu2", "gpu3", "finalize"], required=True)
    args = parser.parse_args()

    # Strictly enforce Lock A before touching untouched categories
    verify_lock_a(args.v2_dir, args.amendment_md)
    git_commit = current_git_commit(Path(__file__).resolve().parents[1])

    if args.worker == "setup":
        run_setup(args.data_dir, args.v1_dir, args.v2_dir, device="cuda:0")
    elif args.worker == "finalize":
        build_calibration_scales_and_floors(args.v1_dir, args.v2_dir)
    else:
        run_worker_models(args.worker, args.models_dir, args.v2_dir, git_commit)


if __name__ == "__main__":
    main()
