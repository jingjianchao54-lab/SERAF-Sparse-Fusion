#!/usr/bin/env python3
"""Phase 1: Build and cache all single-signal score matrices & reliability features.

Supports parallel execution across 4 GPUs + CPU via --worker {cpu,gpu0,gpu1,gpu2,gpu3,all}.
Deterministic models (pop, text, itemcf, ease, gfcf, turbocf) are computed once per
(dataset, rho) and symlinked across seeds 2027-2030 because mask_varies_with_seed = false.
"""

from __future__ import annotations

import argparse
import csv
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
import json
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
    score_popularity,
    train_and_score_cf,
)
from seraf.constants import (
    RHOS,
    SEEDS,
    SPLIT_SEED,
    V13B_BACKBONE_HYPERPARAMS,
)
from seraf.data import (
    PreparedDataset,
    build_eligible_mask,
    build_inner_holdout,
    dataset_stats_rows,
    prepare_dataset,
    sample_fixed_candidates,
)
from seraf.lock import current_git_commit, file_sha256
from seraf.reliability import compute_reliability_table, reliability_to_dict


MANIFEST_COLUMNS = [
    "run_id", "phase", "dataset", "rho", "seed", "model", "encoder", "split",
    "cache_path", "sha256", "wallclock_s", "device", "git_commit", "status",
]


def append_manifest(output_dir: Path, row: dict[str, Any]) -> None:
    path = output_dir / "run_manifest.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        fh.seek(0, os.SEEK_END)
        write_hdr = fh.tell() == 0
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        if write_hdr:
            writer.writeheader()
        writer.writerow(row)
        fh.flush()
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def symlink_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        import shutil
        shutil.copy2(src, dst)


def save_deterministic_across_seeds(
    output_dir: Path,
    dataset: str,
    rho: int,
    model_tag: str,
    encoder: str,
    split: str,
    scores: np.ndarray,
    user_ids: list[str],
    item_ids: list[str],
    wall_s: float,
    device: str,
    git_commit: str,
    model_name: str,
) -> None:
    base_dir = output_dir / "caches" / dataset / str(rho) / str(SEEDS[0])
    base_npy = base_dir / f"{model_tag}_{split}.npy"
    save_score_cache(base_npy, scores, user_ids, item_ids)
    sha = file_sha256(base_npy)
    append_manifest(
        output_dir,
        {
            "run_id": f"p1-{dataset}-{rho}-{SEEDS[0]}-{model_tag}-{split}",
            "phase": 1,
            "dataset": dataset,
            "rho": rho,
            "seed": SEEDS[0],
            "model": model_name,
            "encoder": encoder,
            "split": split,
            "cache_path": str(base_npy.relative_to(output_dir)).replace("\\", "/"),
            "sha256": sha,
            "wallclock_s": round(wall_s, 3),
            "device": device,
            "git_commit": git_commit,
            "status": "ok",
        },
    )
    for seed in SEEDS[1:]:
        dst_dir = output_dir / "caches" / dataset / str(rho) / str(seed)
        dst_npy = dst_dir / f"{model_tag}_{split}.npy"
        symlink_or_copy(base_npy, dst_npy)
        symlink_or_copy(base_npy.with_suffix(".json"), dst_npy.with_suffix(".json"))
        append_manifest(
            output_dir,
            {
                "run_id": f"p1-{dataset}-{rho}-{seed}-{model_tag}-{split}",
                "phase": 1,
                "dataset": dataset,
                "rho": rho,
                "seed": seed,
                "model": model_name,
                "encoder": encoder,
                "split": split,
                "cache_path": str(dst_npy.relative_to(output_dir)).replace("\\", "/"),
                "sha256": sha,
                "wallclock_s": 0.0,
                "device": device,
                "git_commit": git_commit,
                "status": "ok",
            },
        )


def save_metadata_and_candidates(prep: PreparedDataset, output_dir: Path) -> None:
    meta_dir = output_dir / "meta" / prep.name
    meta_dir.mkdir(parents=True, exist_ok=True)
    prep.val_df.to_csv(meta_dir / "val_users.csv", index=False)
    prep.test_df.to_csv(meta_dir / "test_users.csv", index=False)
    (meta_dir / "pool_items.json").write_text(json.dumps(prep.pool_items), encoding="utf-8")

    for split_name, df in (("val", prep.val_df), ("test", prep.test_df)):
        mask, pos = build_eligible_mask(prep, df)
        np.save(meta_dir / f"eligible_mask_{split_name}.npy", mask)
        np.save(meta_dir / f"pos_idx_{split_name}.npy", pos)
        for seed in SEEDS:
            cand = sample_fixed_candidates(prep, df, seed=seed)
            np.save(meta_dir / f"cand_sampled100_{split_name}_{seed}.npy", cand)


def run_text_and_reliability(
    prep: PreparedDataset,
    encoder: str,
    models_dir: Path,
    output_dir: Path,
    device: str,
    git_commit: str,
) -> None:
    model_subdir = {"minilm": "all-MiniLM-L6-v2", "blair": "blair-roberta-base", "tfidf": None}[encoder]
    model_path = (models_dir / model_subdir) if model_subdir else None
    val_users = prep.val_df["user_id"].astype(str).tolist()
    test_users = prep.test_df["user_id"].astype(str).tolist()
    target_lists = {"val": val_users, "test": test_users}

    for rho in RHOS:
        t0 = time.perf_counter()
        split_scores, rev_emb = encode_reviews_and_score_text(
            prep.retained[rho],
            prep.pool_items,
            prep.item_to_idx,
            target_lists,
            encoder=encoder,
            model_dir=model_path,
            device=device,
        )
        elapsed = time.perf_counter() - t0
        tag = f"text_{encoder}"
        for split_name, users in target_lists.items():
            save_deterministic_across_seeds(
                output_dir, prep.name, rho, tag, encoder, split_name,
                split_scores[split_name], users, prep.pool_items, elapsed, device, git_commit, "text"
            )
            rel = compute_reliability_table(
                prep.retained[rho], rev_emb, users, prep.pool_items, n_train_users=len(prep.train_users)
            )
            rel_path = output_dir / "caches" / prep.name / str(rho) / f"reliability_{encoder}_{split_name}.npz"
            rel_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(rel_path, **reliability_to_dict(rel))
        print(f"  [Phase 1] {prep.name} rho={rho} encoder={encoder} text+reliability done in {elapsed:.1f}s")


def run_deterministic_cf(
    prep: PreparedDataset,
    model_name: str,
    output_dir: Path,
    device: str,
    git_commit: str,
) -> None:
    val_users = prep.val_df["user_id"].astype(str).tolist()
    test_users = prep.test_df["user_id"].astype(str).tolist()
    target_lists = {"val": val_users, "test": test_users}

    for rho in RHOS:
        t0 = time.perf_counter()
        if model_name == "pop":
            split_scores = {
                sp: score_popularity(prep.retained[rho], prep.pool_items, us)
                for sp, us in target_lists.items()
            }
        else:
            cfg = V13B_BACKBONE_HYPERPARAMS[prep.name][model_name][str(rho)]
            split_scores = train_and_score_cf(
                model_name, prep.retained[rho], prep.train_users, prep.user_to_idx,
                prep.pool_items, prep.item_to_idx, target_lists, cfg, seed=SPLIT_SEED, device=device
            )
        elapsed = time.perf_counter() - t0
        for split_name, users in target_lists.items():
            save_deterministic_across_seeds(
                output_dir, prep.name, rho, model_name, "none", split_name,
                split_scores[split_name], users, prep.pool_items, elapsed, device, git_commit, model_name
            )
        print(f"  [Phase 1] {prep.name} rho={rho} {model_name} done in {elapsed:.1f}s")


def run_stochastic_cf(
    prep: PreparedDataset,
    model_name: str,
    output_dir: Path,
    device: str,
    git_commit: str,
) -> None:
    val_users = prep.val_df["user_id"].astype(str).tolist()
    test_users = prep.test_df["user_id"].astype(str).tolist()
    target_lists = {"val": val_users, "test": test_users}

    for rho in RHOS:
        cfg = V13B_BACKBONE_HYPERPARAMS[prep.name][model_name][str(rho)]
        for seed in SEEDS:
            t0 = time.perf_counter()
            split_scores = train_and_score_cf(
                model_name, prep.retained[rho], prep.train_users, prep.user_to_idx,
                prep.pool_items, prep.item_to_idx, target_lists, cfg, seed=seed, device=device
            )
            elapsed = time.perf_counter() - t0
            for split_name, users in target_lists.items():
                dst = output_dir / "caches" / prep.name / str(rho) / str(seed) / f"{model_name}_{split_name}.npy"
                save_score_cache(dst, split_scores[split_name], users, prep.pool_items)
                append_manifest(
                    output_dir,
                    {
                        "run_id": f"p1-{prep.name}-{rho}-{seed}-{model_name}-{split_name}",
                        "phase": 1,
                        "dataset": prep.name,
                        "rho": rho,
                        "seed": seed,
                        "model": model_name,
                        "encoder": "none",
                        "split": split_name,
                        "cache_path": str(dst.relative_to(output_dir)).replace("\\", "/"),
                        "sha256": file_sha256(dst),
                        "wallclock_s": round(elapsed, 3),
                        "device": device,
                        "git_commit": git_commit,
                        "status": "ok",
                    },
                )
        print(f"  [Phase 1] {prep.name} rho={rho} {model_name} (5 seeds) done.")


def run_gb_inner_holdout_caches(
    prep: PreparedDataset,
    primary_backbone: str,
    models_dir: Path,
    output_dir: Path,
    device: str,
) -> None:
    """Build inner-holdout caches for Sensitivity G-B (Section 3.2) on primary backbone + MiniLM."""
    gb_dir = output_dir / "caches_gb" / prep.name
    gb_dir.mkdir(parents=True, exist_ok=True)
    for rho in RHOS:
        inner_train, inner_eval, inner_seen = build_inner_holdout(prep, rho)
        if len(inner_eval) == 0:
            continue
        users = inner_eval["user_id"].astype(str).tolist()
        inner_eval.to_csv(gb_dir / f"inner_eval_r{rho}.csv", index=False)

        # Build eligible mask & sampled100 candidates for inner_eval
        n_u, n_i = len(inner_eval), len(prep.pool_items)
        mask = np.ones((n_u, n_i), dtype=bool)
        pos = np.zeros(n_u, dtype=np.int64)
        pool_set = set(prep.pool_items)
        for idx_u, r in enumerate(inner_eval.itertuples()):
            uid, truth = str(r.user_id), str(r.true_item)
            p_idx = prep.item_to_idx[truth]
            pos[idx_u] = p_idx
            for s_item in inner_seen.get(uid, set()):
                if s_item in prep.item_to_idx and s_item != truth:
                    mask[idx_u, prep.item_to_idx[s_item]] = False
            mask[idx_u, p_idx] = True
        np.save(gb_dir / f"mask_r{rho}.npy", mask)
        np.save(gb_dir / f"pos_r{rho}.npy", pos)
        for seed in SEEDS:
            rng = np.random.default_rng(seed + 50000 + rho)
            cand = np.zeros((n_u, 100), dtype=np.int64)
            for idx_u, r in enumerate(inner_eval.itertuples()):
                uid, truth = str(r.user_id), str(r.true_item)
                neg_pool = sorted(pool_set - inner_seen.get(uid, set()) - {truth})
                negs = rng.choice(neg_pool, 99, replace=False).tolist()
                cand[idx_u, 0] = prep.item_to_idx[truth]
                cand[idx_u, 1:] = [prep.item_to_idx[x] for x in negs]
            np.save(gb_dir / f"cand_r{rho}_{seed}.npy", cand)

        # Text MiniLM + reliability on inner_train
        t_scores, rev_emb = encode_reviews_and_score_text(
            inner_train, prep.pool_items, prep.item_to_idx, {"inner": users},
            encoder="minilm", model_dir=models_dir / "all-MiniLM-L6-v2", device=device
        )
        save_score_cache(gb_dir / f"text_minilm_r{rho}.npy", t_scores["inner"], users, prep.pool_items)
        rel = compute_reliability_table(inner_train, rev_emb, users, prep.pool_items, n_train_users=len(prep.train_users))
        np.savez_compressed(gb_dir / f"reliability_minilm_r{rho}.npz", **reliability_to_dict(rel))

        # Primary CF backbone on inner_train
        cfg = V13B_BACKBONE_HYPERPARAMS[prep.name][primary_backbone][str(rho)]
        if primary_backbone in {"itemcf", "ease", "gfcf"}:
            c_scores = train_and_score_cf(
                primary_backbone, inner_train, prep.train_users, prep.user_to_idx,
                prep.pool_items, prep.item_to_idx, {"inner": users}, cfg, seed=SPLIT_SEED, device=device
            )["inner"]
            save_score_cache(gb_dir / f"{primary_backbone}_r{rho}_{SEEDS[0]}.npy", c_scores, users, prep.pool_items)
            for seed in SEEDS[1:]:
                symlink_or_copy(gb_dir / f"{primary_backbone}_r{rho}_{SEEDS[0]}.npy", gb_dir / f"{primary_backbone}_r{rho}_{seed}.npy")
                symlink_or_copy(gb_dir / f"{primary_backbone}_r{rho}_{SEEDS[0]}.json", gb_dir / f"{primary_backbone}_r{rho}_{seed}.json")
        else:
            for seed in SEEDS:
                c_scores = train_and_score_cf(
                    primary_backbone, inner_train, prep.train_users, prep.user_to_idx,
                    prep.pool_items, prep.item_to_idx, {"inner": users}, cfg, seed=seed, device=device
                )["inner"]
                save_score_cache(gb_dir / f"{primary_backbone}_r{rho}_{seed}.npy", c_scores, users, prep.pool_items)
        print(f"  [Phase 1 G-B] {prep.name} rho={rho} inner_eval={len(inner_eval)} done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF Phase 1 score & reliability cache builder")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--worker", choices=["cpu", "gpu0", "gpu1", "gpu2", "gpu3", "all"], default="all")
    parser.add_argument("--include-clothing", action="store_true")
    parser.add_argument("--include-gb", action="store_true")
    args = parser.parse_args()

    git_commit = current_git_commit(Path(__file__).resolve().parents[1])
    datasets = ["all_beauty", "handmade"] + (["clothing"] if args.include_clothing else [])
    preps = {ds: prepare_dataset(ds, args.data_dir) for ds in datasets}

    p0_path = args.output_dir / "phase0_primary_backbone.json"
    primary_backbone = json.loads(p0_path.read_text(encoding="utf-8"))["primary_backbone"] if p0_path.is_file() else "lightgcn"

    if args.worker in {"cpu", "all"}:
        stat_rows = []
        for ds, prep in preps.items():
            save_metadata_and_candidates(prep, args.output_dir)
            stat_rows.extend(dataset_stats_rows(prep, SEEDS))
            run_deterministic_cf(prep, "pop", args.output_dir, "cpu", git_commit)
            run_deterministic_cf(prep, "itemcf", args.output_dir, "cpu", git_commit)
            if ds in {"all_beauty", "handmade"}:
                run_text_and_reliability(prep, "tfidf", args.models_dir, args.output_dir, "cpu", git_commit)
        pd.DataFrame(stat_rows).to_csv(args.output_dir / "dataset_stats.csv", index=False)
        print("[Phase 1 CPU] dataset_stats.csv, metadata, pop, itemcf, tfidf DONE.")

    # Note: When launched with CUDA_VISIBLE_DEVICES=k, the visible GPU inside the process is always cuda:0.
    dev = "cuda:0"
    if args.worker in {"gpu0", "all"}:
        for ds in ("all_beauty", "handmade"):
            run_stochastic_cf(preps[ds], "lightgcn", args.output_dir, dev, git_commit)
        if args.include_clothing and primary_backbone == "lightgcn":
            run_stochastic_cf(preps["clothing"], "lightgcn", args.output_dir, dev, git_commit)
        print("[Phase 1 GPU0] LightGCN caches DONE.")

    if args.worker in {"gpu1", "all"}:
        for ds in ("all_beauty", "handmade"):
            run_stochastic_cf(preps[ds], "multvae", args.output_dir, dev, git_commit)
            run_stochastic_cf(preps[ds], "bpr", args.output_dir, dev, git_commit)
        print("[Phase 1 GPU1] MultVAE & BPR-MF caches DONE.")

    if args.worker in {"gpu2", "all"}:
        for ds in ("all_beauty", "handmade"):
            run_text_and_reliability(preps[ds], "minilm", args.models_dir, args.output_dir, dev, git_commit)
            run_text_and_reliability(preps[ds], "blair", args.models_dir, args.output_dir, dev, git_commit)
            run_deterministic_cf(preps[ds], "ease", args.output_dir, dev, git_commit)
            run_deterministic_cf(preps[ds], "gfcf", args.output_dir, dev, git_commit)
            run_deterministic_cf(preps[ds], "turbocf", args.output_dir, dev, git_commit)
        if args.include_clothing:
            run_text_and_reliability(preps["clothing"], "minilm", args.models_dir, args.output_dir, dev, git_commit)
            if primary_backbone in {"ease", "gfcf"}:
                run_deterministic_cf(preps["clothing"], primary_backbone, args.output_dir, dev, git_commit)
        print("[Phase 1 GPU2] MiniLM, BLaIR, EASE^R, GF-CF, Turbo-CF caches DONE.")

    if args.worker in {"gpu3", "all"} and args.include_gb:
        for ds in ("all_beauty", "handmade"):
            run_gb_inner_holdout_caches(preps[ds], primary_backbone, args.models_dir, args.output_dir, dev)
        print("[Phase 1 GPU3] G-B inner-holdout caches DONE.")


if __name__ == "__main__":
    main()
