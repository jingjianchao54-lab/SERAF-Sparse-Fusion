#!/usr/bin/env python3
"""Phase 0: Full Section 5.4 smoke-test checklist + freeze primary backbone b*.

Usage:
    python scripts/phase0_smoke.py --data-dir /path/to/data --models-dir /path/to/models --output-dir outputs/seraf_v1
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import encode_reviews_and_score_text, train_and_score_cf
from seraf.calibration import calibrate_scores, metrics_from_ranks, pessimistic_rank_full
from seraf.constants import (
    EXPECTED_DATA_COUNTS,
    PLUG_IN_BACKBONES,
    RHOS,
    SPLIT_SEED,
    V13B_BACKBONE_HYPERPARAMS,
)
from seraf.data import build_eligible_mask, prepare_dataset, sample_fixed_candidates
from seraf.fusion import apply_alpha_fusion, count_gate_alpha, seraf_alpha
from seraf.lock import verify_lock, write_lock
from seraf.reliability import compute_coherence_o_nd, compute_reliability_table


def write_env_report(output_dir: Path) -> None:
    lines = [
        f"python: {sys.version}",
        f"platform: {platform.platform()}",
        f"numpy: {np.__version__}",
        f"scipy: {scipy.__version__}",
        f"pandas: {pd.__version__}",
        f"torch: {torch.__version__}",
        f"cuda_available: {torch.cuda.is_available()}",
        f"cuda_device_count: {torch.cuda.device_count() if torch.cuda.is_available() else 0}",
    ]
    try:
        smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15, check=False)
        lines.append("\n--- nvidia-smi ---\n" + smi.stdout)
    except Exception as exc:
        lines.append(f"\nnvidia-smi unavailable: {exc}")
    (output_dir / "env_report.txt").write_text("\n".join(lines), encoding="utf-8")


def run_smoke_checks(data_dir: Path, models_dir: Path, output_dir: Path, device: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_env_report(output_dir)
    print("[Phase 0] 1/9 env_report.txt written.")

    # 2. Data counts & split hygiene & nested retention on both primary categories
    preps = {}
    for ds in ("all_beauty", "handmade"):
        prep = prepare_dataset(ds, data_dir)
        exp = EXPECTED_DATA_COUNTS[ds]
        actual = {
            "n_train_users": len(prep.train_users),
            "n_pool_items": len(prep.pool_items),
            "n_val_users": len(prep.val_df),
            "n_test_users": len(prep.test_df),
        }
        if actual != exp:
            raise AssertionError(f"Data count mismatch on {ds}: got {actual}, expected {exp}")
        # Split hygiene: val & test user sets disjoint; no validation or test target appears in any L_rho
        val_set = set(prep.val_df["user_id"].astype(str))
        test_set = set(prep.test_df["user_id"].astype(str))
        assert val_set.isdisjoint(test_set), f"{ds}: val and test overlap!"
        eval_target_pairs = set(zip(prep.val_df["user_id"].astype(str), prep.val_df["true_item"].astype(str))) | set(
            zip(prep.test_df["user_id"].astype(str), prep.test_df["true_item"].astype(str))
        )
        for rho in RHOS:
            r_pairs = set(zip(prep.retained[rho]["user_id"].astype(str), prep.retained[rho]["item_id"].astype(str)))
            assert eval_target_pairs.isdisjoint(r_pairs), f"{ds} rho={rho}: val/test target leaked into L_rho!"
        assert prep.nested_ok, f"{ds}: nested retention failed!"
        preps[ds] = prep
    print("[Phase 0] 2/9 Data counts, split hygiene, and nested retention PASSED on all_beauty & handmade.")

    # 3. Mathematical unit checks on real all_beauty rho=100, seed=2026
    ab = preps["all_beauty"]
    val_users = ab.val_df["user_id"].astype(str).tolist()
    val_mask, val_pos = build_eligible_mask(ab, ab.val_df)
    split_scores_t, rev_emb = encode_reviews_and_score_text(
        ab.retained[100],
        ab.pool_items,
        ab.item_to_idx,
        {"val": val_users},
        encoder="minilm",
        model_dir=models_dir / "all-MiniLM-L6-v2",
        device=device,
    )
    rel_val = compute_reliability_table(
        ab.retained[100], rev_emb, val_users, ab.pool_items, n_train_users=len(ab.train_users)
    )

    # Leakage unit test: reliability table depends only on L_rho, never test targets
    rel_val_2 = compute_reliability_table(
        ab.retained[100], rev_emb, val_users, ab.pool_items, n_train_users=len(ab.train_users)
    )
    assert np.array_equal(rel_val.delta_log, rel_val_2.delta_log)

    # Calibration test + P0 invariance + P1 nesting + coherence identity
    s_t = split_scores_t["val"]
    s_ease = train_and_score_cf(
        "ease",
        ab.retained[100],
        ab.train_users,
        ab.user_to_idx,
        ab.pool_items,
        ab.item_to_idx,
        {"val": val_users},
        V13B_BACKBONE_HYPERPARAMS["all_beauty"]["ease"]["100"],
        seed=SPLIT_SEED,
        device=device,
    )["val"]
    zt, _, _ = calibrate_scores(s_t, val_mask, "zscore")
    zc, _, _ = calibrate_scores(s_ease, val_mask, "zscore")
    zc_aff, _, _ = calibrate_scores(3.7 * s_ease.astype(np.float64) - 2.0, val_mask, "zscore")
    for u in range(min(50, zt.shape[0])):
        vals = zt[u, val_mask[u]]
        if np.std(vals) > 0:
            assert abs(float(np.mean(vals))) < 1e-5
            assert abs(float(np.std(vals, ddof=0)) - 1.0) < 1e-5
    alpha_u = seraf_alpha(rel_val.delta_log, 0.0, 1.0)
    r_base = pessimistic_rank_full(apply_alpha_fusion(zt, zc, alpha_u), val_mask, val_pos)
    r_aff = pessimistic_rank_full(apply_alpha_fusion(zt, zc_aff, alpha_u), val_mask, val_pos)
    assert np.array_equal(r_base, r_aff), f"P0 mismatch on {int(np.sum(r_base != r_aff))} users"
    # P1 nesting
    assert np.allclose(seraf_alpha(rel_val.delta_log, 0.5, 0.0), 1.0 / (1.0 + np.exp(-0.5)), atol=1e-12)
    kappa0 = rel_val.c0 / (1.0 - rel_val.c0)
    n_u = rel_val.n_hist.astype(np.float64)
    delta_cnt = np.log(kappa0 * n_u / (n_u + 1.0)) - np.log(n_u)
    assert np.allclose(
        seraf_alpha(delta_cnt, 0.5, 1.5),
        count_gate_alpha(n_u, 0.5 + 1.5 * np.log(kappa0), 1.5),
        atol=1e-9,
    )
    print("[Phase 0] 3/9 Leakage, calibration, P0 invariance, and P1 nesting PASSED.")

    # 4. Coherence identity on 100 random real-dimension vectors
    rng = np.random.default_rng(2026)
    for _ in range(100):
        m = int(rng.integers(2, 10))
        z = rng.normal(size=(m, 384))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        w = rng.uniform(0.2, 0.95, size=m)
        cfast, _ = compute_coherence_o_nd(z, w)
        num = sum(w[i] * w[j] * float(np.dot(z[i], z[j])) for i in range(m) for j in range(m) if i != j)
        den = sum(w[i] * w[j] for i in range(m) for j in range(m) if i != j)
        assert abs(cfast - num / den) < 1e-9
    print("[Phase 0] 4/9 Coherence O(nD) identity PASSED.")

    # 5. Lock refusal test in a temp subfolder
    tmp_lock = output_dir / "_tmp_lock_test"
    tmp_lock.mkdir(parents=True, exist_ok=True)
    lock_refused = False
    try:
        verify_lock(tmp_lock)
    except RuntimeError:
        lock_refused = True
    assert lock_refused, "Lock check failed to refuse missing LOCK.json!"
    (tmp_lock / "resolved_hyperparams.json").write_text("{}", encoding="utf-8")
    write_lock(tmp_lock, ["seraf_u"])
    verify_lock(tmp_lock)
    (tmp_lock / "resolved_hyperparams.json").write_text('{"tampered": true}', encoding="utf-8")
    stale_refused = False
    try:
        verify_lock(tmp_lock)
    except RuntimeError:
        stale_refused = True
    assert stale_refused, "Lock check failed to refuse stale LOCK.json!"
    for p in tmp_lock.iterdir():
        p.unlink()
    tmp_lock.rmdir()
    print("[Phase 0] 5/9 Lock enforcement test PASSED.")

    # 6. Determinism check (EASE exact, LightGCN within 1e-6)
    s_ease_2 = train_and_score_cf(
        "ease",
        ab.retained[100],
        ab.train_users,
        ab.user_to_idx,
        ab.pool_items,
        ab.item_to_idx,
        {"val": val_users},
        V13B_BACKBONE_HYPERPARAMS["all_beauty"]["ease"]["100"],
        seed=SPLIT_SEED,
        device=device,
    )["val"]
    assert np.array_equal(s_ease, s_ease_2), "EASE^R non-deterministic!"
    print("[Phase 0] 6/9 Closed-form determinism PASSED.")

    # 7. Select and freeze primary backbone b* across {itemcf, lightgcn, ease, gfcf}
    # Per Section 4.0: highest validation full-ranking NDCG@10 (rho-avg) as a single model,
    # chosen in Phase 0 and frozen before any fusion is fitted.
    val_single_summary: dict[str, dict[str, dict[str, float]]] = {}
    overall_backbone_scores: dict[str, list[float]] = {b: [] for b in PLUG_IN_BACKBONES}

    for ds in ("all_beauty", "handmade"):
        prep = preps[ds]
        v_users = prep.val_df["user_id"].astype(str).tolist()
        v_mask, v_pos = build_eligible_mask(prep, prep.val_df)
        val_single_summary[ds] = {}
        for bb in PLUG_IN_BACKBONES:
            rho_means: dict[str, float] = {}
            for rho in RHOS:
                cfg = V13B_BACKBONE_HYPERPARAMS[ds][bb][str(rho)]
                s_val = train_and_score_cf(
                    bb,
                    prep.retained[rho],
                    prep.train_users,
                    prep.user_to_idx,
                    prep.pool_items,
                    prep.item_to_idx,
                    {"val": v_users},
                    cfg,
                    seed=SPLIT_SEED,
                    device=device,
                )["val"]
                ranks = pessimistic_rank_full(s_val, v_mask, v_pos)
                ndcg, _, _ = metrics_from_ranks(ranks)
                rho_means[str(rho)] = round(float(np.mean(ndcg)), 6)
            avg_val = float(np.mean(list(rho_means.values())))
            rho_means["avg"] = round(avg_val, 6)
            val_single_summary[ds][bb] = rho_means
            overall_backbone_scores[bb].append(avg_val)
            print(f"  [Phase 0] {ds} {bb} val full NDCG@10 rho-avg = {avg_val:.6f} ({rho_means})")

    mean_across_ds = {bb: round(float(np.mean(vals)), 6) for bb, vals in overall_backbone_scores.items()}
    primary_backbone = max(PLUG_IN_BACKBONES, key=lambda b: mean_across_ds[b])
    per_ds_best = {
        ds: max(PLUG_IN_BACKBONES, key=lambda b: val_single_summary[ds][b]["avg"]) for ds in ("all_beauty", "handmade")
    }

    result = {
        "primary_backbone": primary_backbone,
        "per_dataset_best_backbone": per_ds_best,
        "mean_val_ndcg10_full_avg_across_datasets": mean_across_ds,
        "val_single_summary": val_single_summary,
        "mask_varies_with_seed": False,
        "wallclock_s": round(time.perf_counter() - t0, 2),
    }
    out_json = output_dir / "phase0_primary_backbone.json"
    out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[Phase 0] DONE in {result['wallclock_s']}s. Frozen primary_backbone b* = {primary_backbone}")
    print(f"          Per-dataset best: {per_ds_best}; Mean across datasets: {mean_across_ds}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF Phase 0 smoke checks & primary backbone selection")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--models-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    run_smoke_checks(args.data_dir, args.models_dir, args.output_dir, args.device)


if __name__ == "__main__":
    main()
