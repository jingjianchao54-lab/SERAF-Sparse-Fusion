#!/usr/bin/env python3
"""SERAF v2 Phase 0: Run all Section 7.4 smoke tests on dev validation only, then freeze LOCK_A.json.

Strictly obeys Section 5.4:
  - Never touches appliances or musical_instruments before LOCK_A.json is written.
  - Uses development categories (all_beauty, handmade) validation caches from read-only outputs/seraf_v1/.
  - Reports descriptive Unit Check (median & IQR of pi_T, tau_T, pi_C) before Lock A.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.backbones import load_score_cache
from seraf.calibration import pessimistic_rank_full
from seraf.constants import RHOS
from seraf.fusion import apply_alpha_fusion
from seraf.reliability import reliability_from_npz
from seraf.v2_core import (
    calibrate_shrunk_zscore,
    compute_v2_alpha,
    compute_v2_floors_and_density,
    compute_validation_sigma0,
    guard_encoder_for_dataset,
)
from seraf.v2_lock import write_lock_a


def main() -> None:
    parser = argparse.ArgumentParser(description="SERAF v2 Phase 0 smoke checks & Lock A")
    parser.add_argument("--v1-dir", type=Path, default=Path("outputs/seraf_v1"))
    parser.add_argument("--v2-dir", type=Path, default=Path("outputs/seraf_v2"))
    parser.add_argument("--amendment-md", type=Path, default=Path("SERAF_Protocol_v2_amendment.md"))
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]

    # 1. Run v2 unit tests
    res = subprocess.run([sys.executable, str(project_root / "tests" / "test_seraf_v2.py")], check=False)
    if res.returncode != 0:
        raise RuntimeError("SERAF v2 unit tests failed!")

    # 2. Encoder guard sanity check
    for ds in ("appliances", "musical_instruments"):
        try:
            guard_encoder_for_dataset(ds, "blair")
            raise AssertionError(f"Encoder guard failed on {ds}!")
        except ValueError:
            pass
    print("[v2 Phase 0] Encoder guard PASSED (blair refused on appliances & musical_instruments).")

    # 3. Real dev-validation smoke checks (P0', x_g monotonicity, and Unit Check of pi_T, tau_T, pi_C)
    v1_stats = pd.read_csv(args.v1_dir / "dataset_stats.csv")
    unit_check: dict[str, Any] = {}

    for ds in ("all_beauty", "handmade"):
        meta_dir = args.v1_dir / "meta" / ds
        val_mask = np.load(meta_dir / "eligible_mask_val.npy")
        val_pos = np.load(meta_dir / "pos_idx_val.npy")
        pi_t_all, tau_t_all, pi_c_all = [], [], []
        prev_xg = -1e18

        for rho in RHOS:
            rel = reliability_from_npz(args.v1_dir / "caches" / ds / str(rho) / "reliability_minilm_val.npz")
            st_row = v1_stats[(v1_stats["dataset"] == ds) & (v1_stats["rho"] == rho) & (v1_stats["seed"] == 2026)].iloc[0]
            floors = compute_v2_floors_and_density(rel.c0, int(st_row["n_interactions"]), int(st_row["n_pool_items"]))
            assert floors["x_g"] >= prev_xg - 1e-12, f"{ds}: x_g failed to increase with rho!"
            prev_xg = floors["x_g"]

            pi_t_all.append(rel.pi_T)
            tau_t_all.append(np.full_like(rel.pi_T, floors["tau_T"]))
            pi_c_all.append(rel.pi_C)

            if rho == 100:
                cdir = args.v1_dir / "caches" / ds / "100" / "2026"
                raw_t, _, _ = load_score_cache(cdir / "text_minilm_val.npy")
                raw_c, _, _ = load_score_cache(cdir / "lightgcn_val.npy")
                s0_t = compute_validation_sigma0(raw_t, val_mask)
                s0_c = compute_validation_sigma0(raw_c, val_mask)
                zt, _, _, _ = calibrate_shrunk_zscore(raw_t, val_mask, s0_t, "shrunk_z")
                zc1, _, _, _ = calibrate_shrunk_zscore(raw_c, val_mask, s0_c, "shrunk_z")
                raw_c_aff = 3.7 * raw_c.astype(np.float64) - 2.0
                s0_c_aff = compute_validation_sigma0(raw_c_aff, val_mask)
                zc2, _, _, _ = calibrate_shrunk_zscore(raw_c_aff, val_mask, s0_c_aff, "shrunk_z")
                alpha = compute_v2_alpha("seraf2_u", {"beta0": 0.5, "beta_g": -0.5, "gamma": 1.0}, rel, floors)
                r1 = pessimistic_rank_full(apply_alpha_fusion(zt, zc1, alpha), val_mask, val_pos)
                r2 = pessimistic_rank_full(apply_alpha_fusion(zt, zc2, alpha), val_mask, val_pos)
                assert np.array_equal(r1, r2), f"{ds}: P0' dataset-level affine invariance failed!"

        pt = np.concatenate(pi_t_all)
        tt = np.concatenate(tau_t_all)
        pc = np.concatenate(pi_c_all)

        def _q(arr: np.ndarray) -> dict[str, float]:
            q25, q50, q75 = np.percentile(arr, [25, 50, 75])
            return {"q25": round(float(q25), 6), "median": round(float(q50), 6), "q75": round(float(q75), 6), "iqr": round(float(q75 - q25), 6)}

        unit_check[ds] = {"pi_T": _q(pt), "tau_T": _q(tt), "pi_C": _q(pc)}
        print(f"[v2 Phase 0] Unit Check ({ds} val pooled): {json.dumps(unit_check[ds])}")

    # 4. Write LOCK_A.json (enforces no early access to untouched categories)
    lock_a = write_lock_a(args.v2_dir, args.amendment_md, project_root, unit_check)
    print(f"[v2 Phase 0] LOCK_A.json WRITTEN successfully!")
    print(f"  amendment_sha256 = {lock_a['amendment_sha256']}")
    print(f"  code_tree_sha256 = {lock_a['code_tree_sha256']}")
    print(f"  locked_utc       = {lock_a['locked_utc']}")


if __name__ == "__main__":
    main()
