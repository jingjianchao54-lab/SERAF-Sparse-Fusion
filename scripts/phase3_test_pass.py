#!/usr/bin/env python3
"""Phase 3: Single locked test pass + validation/test per-user score & reliability export.

Refuses to run unless LOCK.json exists and matches resolved_hyperparams.json SHA-256.
Logs every test scoring call to test_access_log.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import load_score_cache
from seraf.calibration import (
    calibrate_scores,
    metrics_from_ranks,
    pessimistic_rank_full,
    pessimistic_rank_sampled,
)
from seraf.constants import ALL_SINGLE_CF_MODELS, PLUG_IN_BACKBONES, RHOS, SEEDS, STATIC_W_GRID
from seraf.fusion import (
    apply_alpha_fusion,
    calibration_mode_for_method,
    compute_fused_scores_and_alpha,
)
from seraf.learnable_gates import predict_ensemble_alpha
from seraf.lock import record_test_access, verify_lock
from seraf.reliability import (
    build_learnable_item_features,
    build_learnable_user_features,
    reliability_from_npz,
)
from seraf.schema import PER_USER_SCORE_COLUMNS, SCHEMAS


def _compute_oracle_val_alpha(
    z_text: np.ndarray,
    z_cf: np.ndarray,
    eligible_mask: np.ndarray,
    pos_idx: np.ndarray,
) -> np.ndarray:
    """For validation rows only: w in {0, 0.05, ..., 1} maximising per-user full NDCG@10 (median tie)."""
    n_u = z_text.shape[0]
    w_grid = np.asarray(STATIC_W_GRID, dtype=np.float64)
    ndcg_mat = np.zeros((n_u, len(w_grid)), dtype=np.float64)
    for wi, w in enumerate(w_grid):
        fused = apply_alpha_fusion(z_text, z_cf, float(w))
        ranks = pessimistic_rank_full(fused, eligible_mask, pos_idx)
        ndcg, _, _ = metrics_from_ranks(ranks)
        ndcg_mat[:, wi] = ndcg
    best_per_u = np.max(ndcg_mat, axis=1, keepdims=True)
    oracle = np.zeros(n_u, dtype=np.float64)
    for u in range(n_u):
        tied_ws = w_grid[np.abs(ndcg_mat[u] - best_per_u[u, 0]) <= 1e-12]
        oracle[u] = float(np.median(tied_ws))
    return oracle


def _append_score_rows(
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
            }
        )


def score_dataset_split(
    output_dir: Path,
    resolved: dict[str, Any],
    config_sha: str,
    dataset: str,
    split: str,
    device: str,
    rerun_reason: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    meta_dir = output_dir / "meta" / dataset
    split_df = pd.read_csv(meta_dir / f"{split}_users.csv")
    user_ids = split_df["user_id"].astype(str).tolist()
    pos_item_ids = split_df["true_item"].astype(str).tolist()
    eligible_mask = np.load(meta_dir / f"eligible_mask_{split}.npy")
    pos_idx = np.load(meta_dir / f"pos_idx_{split}.npy")

    primary_bb = str(resolved["meta"]["primary_backbone"])
    fusion_ds = resolved["fusion"][dataset]
    selections_ds = resolved["selections"][dataset]
    gates_dir = output_dir / "fitted_gates"

    score_rows: list[dict[str, Any]] = []
    rel_rows: list[dict[str, Any]] = []

    # 1. Single-signal models (pop, text_minilm, all CF backbones) + best_single
    single_models = ["pop", "text"] + list(ALL_SINGLE_CF_MODELS)
    for rho in RHOS:
        rel_base = reliability_from_npz(output_dir / "caches" / dataset / str(rho) / f"reliability_minilm_{split}.npz")
        best_single_m = selections_ds["best_single"][str(rho)]

        for seed in SEEDS:
            cdir = output_dir / "caches" / dataset / str(rho) / str(seed)
            cand_idx = np.load(meta_dir / f"cand_sampled100_{split}_{seed}.npy")
            pop_scores, _, _ = load_score_cache(cdir / f"pop_{split}.npy")
            empty_mask = rel_base.n_hist == 0

            cached_single_scores: dict[str, np.ndarray] = {}
            for m in single_models:
                tag = "text_minilm" if m == "text" else m
                p = cdir / f"{tag}_{split}.npy"
                if not p.is_file():
                    continue
                s, _, _ = load_score_cache(p)
                if np.any(empty_mask):
                    s = s.copy()
                    s[empty_mask] = pop_scores[empty_mask]
                cached_single_scores[m] = s
                enc_label = "minilm" if m == "text" else "none"
                for proto in ("full", "sampled100"):
                    if split == "test":
                        record_test_access(output_dir, config_sha, m, dataset, enc_label, "none", rho, seed, proto, rerun_reason)
                    ranks = (
                        pessimistic_rank_full(s, eligible_mask, pos_idx)
                        if proto == "full"
                        else pessimistic_rank_sampled(s, cand_idx)
                    )
                    _append_score_rows(
                        score_rows, dataset, split, enc_label, "none", m, proto,
                        rho, seed, user_ids, pos_item_ids, rel_base.n_hist, ranks, None
                    )

            # best_single row
            if best_single_m in cached_single_scores:
                s_bs = cached_single_scores[best_single_m]
                for proto in ("full", "sampled100"):
                    if split == "test":
                        record_test_access(output_dir, config_sha, "best_single", dataset, "minilm", "none", rho, seed, proto, rerun_reason)
                    ranks = (
                        pessimistic_rank_full(s_bs, eligible_mask, pos_idx)
                        if proto == "full"
                        else pessimistic_rank_sampled(s_bs, cand_idx)
                    )
                    _append_score_rows(
                        score_rows, dataset, split, "minilm", "none", "best_single", proto,
                        rho, seed, user_ids, pos_item_ids, rel_base.n_hist, ranks, None
                    )

    # 2. All fitted fusion methods across (encoder, backbone)
    for enc, bb_dict in fusion_ds.items():
        for bb, method_dict in bb_dict.items():
            # Pre-load learnable gate ensembles for this (dataset, enc, bb)
            learnable_ensembles: dict[str, dict[int, list[dict[str, Any]]]] = {}
            for lm in ("lingate", "mlpgate", "attngate", "lingate_gb", "mlpgate_gb", "attngate_gb"):
                pt_path = gates_dir / f"{dataset}_{enc}_{bb}_{lm}.pt"
                if lm in method_dict and pt_path.is_file():
                    learnable_ensembles[lm] = torch.load(pt_path, map_location="cpu", weights_only=False)

            for rho in RHOS:
                rel = reliability_from_npz(output_dir / "caches" / dataset / str(rho) / f"reliability_{enc}_{split}.npz")
                g_i = build_learnable_item_features(rel)
                empty_mask = rel.n_hist == 0

                for seed in SEEDS:
                    cdir = output_dir / "caches" / dataset / str(rho) / str(seed)
                    cand_idx = np.load(meta_dir / f"cand_sampled100_{split}_{seed}.npy")
                    raw_t, _, _ = load_score_cache(cdir / f"text_{enc}_{split}.npy")
                    raw_c, _, _ = load_score_cache(cdir / f"{bb}_{split}.npy")
                    pop_scores, _, _ = load_score_cache(cdir / f"pop_{split}.npy")
                    zt, std_t, gap_t = calibrate_scores(raw_t, eligible_mask, "zscore")
                    zc, std_c, gap_c = calibrate_scores(raw_c, eligible_mask, "zscore")
                    f_u = build_learnable_user_features(rel, std_t, std_c, gap_t, gap_c)

                    # Also record text tower for non-minilm encoders (BLaIR / TF-IDF)
                    if enc != "minilm":
                        for proto in ("full", "sampled100"):
                            if split == "test":
                                record_test_access(output_dir, config_sha, "text", dataset, enc, "none", rho, seed, proto, rerun_reason)
                            r_t = (
                                pessimistic_rank_full(raw_t, eligible_mask, pos_idx)
                                if proto == "full"
                                else pessimistic_rank_sampled(raw_t, cand_idx)
                            )
                            _append_score_rows(
                                score_rows, dataset, split, enc, "none", "text", proto,
                                rho, seed, user_ids, pos_item_ids, rel.n_hist, r_t, None
                            )

                    # Track alphas for reliability_per_user.csv.gz (only primary backbone + minilm)
                    alpha_track: dict[str, np.ndarray] = {}
                    fused_learnable_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

                    for m_name, m_params in method_dict.items():
                        if m_name in learnable_ensembles:
                            base_lm = m_name.replace("_gb", "")
                            alpha_pred = predict_ensemble_alpha(
                                base_lm, m_params, learnable_ensembles[m_name][seed], f_u, g_i, zt, zc, device_str=device
                            )
                            fused = apply_alpha_fusion(zt, zc, alpha_pred)
                            if alpha_pred.ndim == 2:
                                alpha_mean = np.array(
                                    [float(np.mean(alpha_pred[u, eligible_mask[u]])) for u in range(alpha_pred.shape[0])],
                                    dtype=np.float64,
                                )
                            else:
                                alpha_mean = alpha_pred.astype(np.float64)
                            fused_learnable_cache[m_name] = (fused, alpha_mean)
                        else:
                            cfg = m_params[str(rho)] if m_name in {"static_rho", "seraf_rho"} else m_params
                            cal_mode = calibration_mode_for_method(m_name)
                            if cal_mode == "zscore":
                                zt_m, zc_m = zt, zc
                            else:
                                tau_v = float(cfg.get("tau", 1.0))
                                zt_m, _, _ = calibrate_scores(raw_t, eligible_mask, mode=cal_mode, tau=tau_v)
                                zc_m, _, _ = calibrate_scores(raw_c, eligible_mask, mode=cal_mode, tau=tau_v)
                            fused, alpha_mean = compute_fused_scores_and_alpha(
                                m_name, cfg, zt_m, zc_m, raw_t, raw_c, eligible_mask, rel
                            )

                        if np.any(empty_mask):
                            fused = fused.copy()
                            fused[empty_mask] = pop_scores[empty_mask]

                        if alpha_mean is not None:
                            alpha_track[m_name] = alpha_mean

                        for proto in ("full", "sampled100"):
                            if split == "test":
                                record_test_access(output_dir, config_sha, m_name, dataset, enc, bb, rho, seed, proto, rerun_reason)
                            ranks = (
                                pessimistic_rank_full(fused, eligible_mask, pos_idx)
                                if proto == "full"
                                else pessimistic_rank_sampled(fused, cand_idx)
                            )
                            _append_score_rows(
                                score_rows, dataset, split, enc, bb, m_name, proto,
                                rho, seed, user_ids, pos_item_ids, rel.n_hist, ranks, alpha_mean
                            )

                    # Emit best_learnable and best_learnable_gb alias rows
                    for alias_key, sel_key in (("best_learnable", "best_learnable"), ("best_learnable_gb", "best_learnable_gb")):
                        if sel_key in selections_ds and bb in selections_ds[sel_key]:
                            chosen = selections_ds[sel_key][bb]
                            if chosen in fused_learnable_cache:
                                fused_bl, alpha_bl = fused_learnable_cache[chosen]
                                if np.any(empty_mask):
                                    fused_bl = fused_bl.copy()
                                    fused_bl[empty_mask] = pop_scores[empty_mask]
                                for proto in ("full", "sampled100"):
                                    if split == "test":
                                        record_test_access(output_dir, config_sha, alias_key, dataset, enc, bb, rho, seed, proto, rerun_reason)
                                    ranks = (
                                        pessimistic_rank_full(fused_bl, eligible_mask, pos_idx)
                                        if proto == "full"
                                        else pessimistic_rank_sampled(fused_bl, cand_idx)
                                    )
                                    _append_score_rows(
                                        score_rows, dataset, split, enc, bb, alias_key, proto,
                                        rho, seed, user_ids, pos_item_ids, rel.n_hist, ranks, alpha_bl
                                    )

                    # Emit reliability_per_user rows for primary backbone + minilm (RQ3 raw material)
                    if enc == "minilm" and bb == primary_bb and dataset in {"all_beauty", "handmade"}:
                        rank_t = pessimistic_rank_full(raw_t, eligible_mask, pos_idx)
                        rank_c = pessimistic_rank_full(raw_c, eligible_mask, pos_idx)
                        oracle_val = _compute_oracle_val_alpha(zt, zc, eligible_mask, pos_idx) if split == "val" else None
                        for i, uid in enumerate(user_ids):
                            rt_i, rc_i = int(rank_t[i]), int(rank_c[i])
                            tw = 1 if rt_i < rc_i else (0 if rt_i > rc_i else 0.5)
                            rel_rows.append(
                                {
                                    "dataset": dataset,
                                    "split": split,
                                    "rho": int(rho),
                                    "seed": int(seed),
                                    "encoder": enc,
                                    "backbone": bb,
                                    "user_id": uid,
                                    "n_hist": int(rel.n_hist[i]),
                                    "m_sem": round(float(rel.m_sem[i]), 6),
                                    "coverage_mean": round(float(rel.coverage_mean[i]), 6),
                                    "pair_mass": round(float(rel.pair_mass[i]), 6),
                                    "coherence_raw": round(float(rel.coherence_raw[i]), 6),
                                    "coherence_shrunk": round(float(rel.coherence_shrunk[i]), 6),
                                    "kappa": round(float(rel.kappa[i]), 6),
                                    "pi_T": round(float(rel.pi_T[i]), 6),
                                    "m_collab": round(float(rel.m_collab[i]), 6),
                                    "pi_C": round(float(rel.pi_C[i]), 6),
                                    "frac_cold_hist": round(float(rel.frac_cold_hist[i]), 6),
                                    "delta_log": round(float(rel.delta_log[i]), 6),
                                    "r_u": round(float(rel.r_u[i]), 6),
                                    "alpha_seraf_u": round(float(alpha_track["seraf_u"][i]), 6),
                                    "alpha_count_gate": round(float(alpha_track["count_gate"][i]), 6),
                                    "alpha_static_g": round(float(alpha_track["static_g"][i]), 6),
                                    "alpha_lingate": round(float(alpha_track["lingate"][i]), 6) if "lingate" in alpha_track else "",
                                    "alpha_mlpgate": round(float(alpha_track["mlpgate"][i]), 6) if "mlpgate" in alpha_track else "",
                                    "alpha_attngate_mean": round(float(alpha_track["attngate"][i]), 6) if "attngate" in alpha_track else "",
                                    "rank_text": rt_i,
                                    "rank_cf": rc_i,
                                    "text_wins": tw,
                                    "alpha_oracle_val": "" if oracle_val is None else round(float(oracle_val[i]), 6),
                                }
                            )

    df_scores = pd.DataFrame(score_rows, columns=PER_USER_SCORE_COLUMNS)
    return df_scores, rel_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF Phase 3 single locked test pass")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--rerun-reason", type=str, default="")
    args = parser.parse_args()

    # Enforce Test Lock BEFORE touching any test data
    lock_data = verify_lock(args.output_dir)
    config_sha = str(lock_data["resolved_hyperparams_sha256"])
    resolved = json.loads((args.output_dir / "resolved_hyperparams.json").read_text(encoding="utf-8"))

    pu_dir = args.output_dir / "per_user_scores"
    pu_dir.mkdir(parents=True, exist_ok=True)
    all_rel_rows: list[dict[str, Any]] = []

    for ds in resolved["fusion"].keys():
        for split in ("val", "test"):
            print(f"[Phase 3] Scoring dataset={ds}, split={split} ...")
            df_scores, rel_rows = score_dataset_split(
                args.output_dir, resolved, config_sha, ds, split, args.device, args.rerun_reason
            )
            out_gz = pu_dir / f"{ds}_{split}.csv.gz"
            df_scores.to_csv(out_gz, index=False, compression="gzip")
            all_rel_rows.extend(rel_rows)
            print(f"  -> wrote {out_gz} ({len(df_scores):,} rows)")

    rel_df = pd.DataFrame(all_rel_rows, columns=SCHEMAS["reliability_per_user.csv.gz"])
    rel_out = args.output_dir / "reliability_per_user.csv.gz"
    rel_df.to_csv(rel_out, index=False, compression="gzip")
    print(f"[Phase 3] COMPLETE. Wrote {rel_out} ({len(rel_df):,} rows) and test_access_log.csv.")


if __name__ == "__main__":
    main()
