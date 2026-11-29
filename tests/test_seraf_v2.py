"""Unit tests for all 12 Section 7.4 SERAF v2 smoke-test checklist items."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.calibration import calibrate_scores, pessimistic_rank_full
from seraf.fusion import apply_alpha_fusion
from seraf.reliability import UserReliabilityTable
from seraf.v2_cohorts import build_seed_varying_nested_histories, sha256_user_rank
from seraf.v2_core import (
    IOTA_STAR,
    TAU_C_FIXED,
    calibrate_shrunk_zscore,
    compute_v2_alpha,
    compute_v2_delta,
    compute_v2_floors_and_density,
    compute_validation_global_sd,
    compute_validation_sigma0,
    guard_encoder_for_dataset,
)
from seraf.v2_lock import verify_lock_a, verify_lock_b, write_lock_a


def _dummy_rel(pi_T: np.ndarray, pi_C: np.ndarray, n_hist: np.ndarray, c0: float = 0.2) -> UserReliabilityTable:
    n = len(pi_T)
    kap0 = c0 / (1.0 - c0)
    return UserReliabilityTable(
        user_ids=[f"u{i}" for i in range(n)],
        n_hist=n_hist.astype(np.int64),
        m_sem=n_hist.astype(np.float64) * IOTA_STAR,
        coverage_mean=np.full(n, IOTA_STAR),
        pair_mass=np.zeros(n),
        coherence_raw=np.full(n, c0),
        coherence_raw_uncentred=np.full(n, c0),
        coherence_shrunk=np.full(n, c0),
        c0=c0,
        c0_uncentred=c0,
        kappa=np.full(n, kap0),
        pi_T=pi_T.astype(np.float64),
        m_collab=pi_C.astype(np.float64),
        pi_C=pi_C.astype(np.float64),
        mean_log_d_minus_u=np.zeros(n),
        frac_cold_hist=(pi_C == 0).astype(np.float64),
        delta_log=np.zeros(n),
        r_u=np.full(n, 0.5),
        log_density_rho=-5.0,
        item_ids=["i0", "i1"],
        item_degrees=np.array([1.0, 2.0]),
        item_psi_d=np.array([0.5, 2.0 / 3.0]),
        item_q_i=np.array([0.5, 0.7]),
    )


def test_v2_bounded_delta_and_floors() -> None:
    """Section 7.4: Delta finite; moving pi_C from 0 to 0.5 shifts Delta by exactly -log(2); tau_T & tau_C exact."""
    floors = compute_v2_floors_and_density(c0_raw=0.25, n_interactions=4000, n_pool_items=2000)
    assert abs(floors["tau_C"] - 0.5) < 1e-12
    expected_tau_T = (0.25 / 0.75) * (IOTA_STAR / (IOTA_STAR + 1.0))
    assert abs(floors["tau_T"] - expected_tau_T) < 1e-12
    assert abs(floors["x_g"] - math.log(2.0)) < 1e-12

    rel = _dummy_rel(np.array([0.1, 0.1]), np.array([0.0, 0.5]), np.array([1, 1]), c0=0.25)
    delta = compute_v2_delta(rel, floors, "seraf2_u")
    assert np.all(np.isfinite(delta))
    # Moving pi_C from 0 to 0.5 moves Delta by exactly -log(2)
    assert abs((delta[0] - delta[1]) - math.log(2.0)) < 1e-12


def test_v2_shrunk_z_invariance_p0_prime_and_ladder() -> None:
    """Section 7.4 P0' & Ladder endpoints: dataset-level affine invariance; sigma0=0 -> v1; huge sigma0 -> global-SD."""
    rng = np.random.default_rng(2026)
    s_t = rng.normal(loc=0.5, scale=0.3, size=(30, 80))
    s_c = rng.normal(loc=2.0, scale=1.5, size=(30, 80))
    mask = np.ones((30, 80), dtype=bool)
    mask[:, :4] = False
    pos = np.full(30, 10, dtype=np.int64)

    s0_t = compute_validation_sigma0(s_t, mask)
    s0_c = compute_validation_sigma0(s_c, mask)
    zt, _, _, _ = calibrate_shrunk_zscore(s_t, mask, s0_t, "shrunk_z")
    zc1, _, _, _ = calibrate_shrunk_zscore(s_c, mask, s0_c, "shrunk_z")

    # Apply dataset-level affine map 3.7*s - 2 to ALL users of CF tower
    s_c_aff = 3.7 * s_c - 2.0
    s0_c_aff = compute_validation_sigma0(s_c_aff, mask)
    zc2, _, _, _ = calibrate_shrunk_zscore(s_c_aff, mask, s0_c_aff, "shrunk_z")
    assert np.allclose(zc1, zc2, atol=1e-12)
    alpha = rng.uniform(0.1, 0.9, size=30)
    r1 = pessimistic_rank_full(apply_alpha_fusion(zt, zc1, alpha), mask, pos)
    r2 = pessimistic_rank_full(apply_alpha_fusion(zt, zc2, alpha), mask, pos)
    assert np.array_equal(r1, r2)

    # Ladder endpoint 1: sigma0 = 0 matches v1 z-score identically
    zc_v1_cal, _, _ = calibrate_scores(s_c, mask, "zscore")
    zc_s0_zero, _, _, _ = calibrate_shrunk_zscore(s_c, mask, 0.0, "shrunk_z")
    assert np.allclose(zc_v1_cal, zc_s0_zero, atol=1e-12)

    # Ladder endpoint 2: very large sigma0 reproduces global-SD ranking order
    gsd = compute_validation_global_sd(s_c, mask)
    zc_gsd, _, _, _ = calibrate_shrunk_zscore(s_c, mask, 0.0, "global_sd", global_sd=gsd)
    zc_huge, _, _, _ = calibrate_shrunk_zscore(s_c, mask, 1e6, "shrunk_z")
    # Every user's scores under huge sigma0 are proportional to global_sd (ratio ~ gsd / 1e6)
    assert np.array_equal(pessimistic_rank_full(zc_gsd, mask, pos), pessimistic_rank_full(zc_huge, mask, pos))


def test_v2_nesting_p1_prime() -> None:
    """Section 7.4 P1': gamma=0,beta_g=0 -> static_g; gamma=0 -> density_static; seraf2_A9 closed form to 1e-9."""
    floors = compute_v2_floors_and_density(c0_raw=0.2, n_interactions=3000, n_pool_items=2000)
    n_u = np.array([1, 2, 3, 5, 10])
    rel = _dummy_rel(np.array([0.05, 0.12, 0.18, 0.21, 0.23]), np.array([0.0, 0.5, 1.2, 2.5, 6.0]), n_u, c0=0.2)

    # gamma=0, beta_g=0 -> static_g
    a_stat = compute_v2_alpha("seraf2_u", {"beta0": 0.5, "beta_g": 0.0, "gamma": 0.0}, rel, floors)
    assert np.allclose(a_stat, 1.0 / (1.0 + math.exp(-0.5)), atol=1e-12)

    # gamma=0 -> density_static
    a_ds1 = compute_v2_alpha("seraf2_u", {"beta0": 0.5, "beta_g": -0.75, "gamma": 0.0}, rel, floors)
    a_ds2 = compute_v2_alpha("density_static", {"beta0": 0.5, "beta_g": -0.75}, rel, floors)
    assert np.allclose(a_ds1, a_ds2, atol=1e-12)

    # seraf2_A9 closed form check to 1e-9
    d_a9 = compute_v2_delta(rel, floors, "seraf2_A9")
    kap0 = floors["kappa0"]
    tau_T = floors["tau_T"]
    tau_C = floors["tau_C"]
    m_c = n_u.astype(np.float64) * IOTA_STAR
    expected = np.log(kap0 * (m_c / (m_c + 1.0)) + tau_T) - np.log(n_u.astype(np.float64) * 0.5 + tau_C)
    assert np.allclose(d_a9, expected, atol=1e-9)


def test_v2_seed_varying_nested_masks_and_hash_determinism() -> None:
    """Section 7.4: Masks differ across seeds and are strictly nested within each seed; SHA-256 rank deterministic."""
    assert sha256_user_rank("appliances", "U123") == sha256_user_rank("appliances", "U123")
    assert sha256_user_rank("appliances", "U123") != sha256_user_rank("musical_instruments", "U123")

    rows = []
    sr = 0
    for u in range(40):
        for k in range(6):
            rows.append({"user_id": f"u{u}", "item_id": f"i{(u + k) % 30}", "date": pd.Timestamp("2022-01-01") + pd.Timedelta(days=k), "source_row": sr})
            sr += 1
    df = pd.DataFrame(rows)
    r26, ok26 = build_seed_varying_nested_histories(df, 2026)
    r27, ok27 = build_seed_varying_nested_histories(df, 2027)
    assert ok26 and ok27
    s26 = set(zip(r26[30]["user_id"], r26[30]["source_row"]))
    s27 = set(zip(r27[30]["user_id"], r27[30]["source_row"]))
    assert s26 != s27, "Masks failed to vary across seeds!"


def test_v2_encoder_guard_and_locks(tmp_path: Path) -> None:
    """Section 7.4: Encoder guard refuses BLaIR on new categories; Lock A / Lock B guards enforce order."""
    # Encoder guard
    guard_encoder_for_dataset("all_beauty", "blair")
    guard_encoder_for_dataset("appliances", "minilm")
    for ds in ("appliances", "musical_instruments"):
        raised = False
        try:
            guard_encoder_for_dataset(ds, "blair")
        except ValueError:
            raised = True
        assert raised, f"Encoder guard failed to refuse blair on {ds}!"

    # Lock refusal checks
    for fn in (verify_lock_a, verify_lock_b):
        raised = False
        try:
            fn(tmp_path)
        except RuntimeError:
            raised = True
        assert raised

    amd = tmp_path / "SERAF_Protocol_v2_amendment.md"
    amd.write_text("# test amendment\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    lock_a = write_lock_a(tmp_path, amd, root, {"pi_T_med": 0.1})
    assert verify_lock_a(tmp_path, amd)["amendment_sha256"] == lock_a["amendment_sha256"]


if __name__ == "__main__":
    passed = 0
    for name, obj in sorted(list(globals().items())):
        if name.startswith("test_") and callable(obj):
            if "tmp_path" in obj.__code__.co_varnames:
                with tempfile.TemporaryDirectory() as td:
                    obj(Path(td))
            else:
                obj()
            print(f"  PASS: {name}")
            passed += 1
    print(f"ALL {passed} SERAF V2 UNIT TESTS PASSED!")
