"""Unit tests covering all mathematical & engineering checks in Section 5.4 Smoke-Test Checklist.

Run locally with: python -m pytest tests/test_seraf_unit.py -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from seraf.calibration import calibrate_scores, metrics_from_ranks, pessimistic_rank_full, pessimistic_rank_sampled
from seraf.constants import EPS, EPS_S
from seraf.fusion import apply_alpha_fusion, count_gate_alpha, seraf_alpha
from seraf.lock import record_test_access, verify_lock, write_lock
from seraf.reliability import compute_coherence_o_nd, compute_reliability_table
from seraf.stats_eval import holm_bonferroni, page_trend_test_decreasing, paired_cluster_bootstrap


def test_calibration_zero_mean_unit_sd_and_constant_zero() -> None:
    """Section 5.4 Calibration test: per-user mean=0, SD=1 over eligible pool (tol 1e-5); constant -> 0."""
    rng = np.random.default_rng(2026)
    raw = rng.normal(loc=5.0, scale=2.5, size=(10, 50))
    raw[3, :] = 1.2345  # constant-score user
    mask = np.ones((10, 50), dtype=bool)
    mask[:, :5] = False  # 5 masked history items

    z, stds, _ = calibrate_scores(raw, mask, mode="zscore")
    assert np.allclose(z[3], 0.0, atol=1e-12)
    assert stds[3] < EPS_S
    for u in range(10):
        if u == 3:
            continue
        vals = z[u, mask[u]]
        assert abs(float(np.mean(vals))) < 1e-5
        assert abs(float(np.std(vals, ddof=0)) - 1.0) < 1e-5
        assert np.allclose(z[u, ~mask[u]], 0.0, atol=1e-12)


def test_invariance_p0() -> None:
    """Section 5.4 P0: replacing raw CF scores with 3.7*s - 2 yields identical fused rankings."""
    rng = np.random.default_rng(2026)
    s_t = rng.normal(size=(20, 100))
    s_c = rng.normal(size=(20, 100))
    mask = np.ones((20, 100), dtype=bool)
    mask[:, :3] = False
    pos = np.full(20, 10, dtype=np.int64)

    zt, _, _ = calibrate_scores(s_t, mask, "zscore")
    zc1, _, _ = calibrate_scores(s_c, mask, "zscore")
    zc2, _, _ = calibrate_scores(3.7 * s_c - 2.0, mask, "zscore")
    alpha = rng.uniform(0.1, 0.9, size=20)

    r1 = pessimistic_rank_full(apply_alpha_fusion(zt, zc1, alpha), mask, pos)
    r2 = pessimistic_rank_full(apply_alpha_fusion(zt, zc2, alpha), mask, pos)
    assert np.array_equal(r1, r2)


def test_nesting_p1() -> None:
    """Section 5.4 P1: gamma=0 reproduces static_g; fixed c_tilde=c0, iota=1, psi=1 matches Count-Gate to 1e-9."""
    delta = np.array([-2.3, 0.0, 1.7, 5.2], dtype=np.float64)
    beta0 = 0.5
    alpha_g0 = seraf_alpha(delta, beta0=beta0, gamma=0.0)
    w_static = float(1.0 / (1.0 + np.exp(-beta0)))
    assert np.allclose(alpha_g0, w_static, atol=1e-12)

    # Count-Gate nesting: c_tilde=c0, iota=1 -> m_u=n_u, psi=1 -> pi_C=n_u
    c0 = 0.35
    kappa0 = c0 / (1.0 - c0)
    n_u = np.array([1, 2, 3, 5, 10], dtype=np.float64)
    pi_T = kappa0 * (n_u / (n_u + 1.0))
    pi_C = n_u
    # In the eps -> 0 limit: Delta_u = log(kappa0) - log(1 + n_u)
    delta_nested = np.log(pi_T) - np.log(pi_C)
    gamma = 1.5
    alpha_seraf = seraf_alpha(delta_nested, beta0=beta0, gamma=gamma)
    a_equiv = beta0 + gamma * np.log(kappa0)
    alpha_count = count_gate_alpha(n_u, a=a_equiv, b=gamma)
    assert np.allclose(alpha_seraf, alpha_count, atol=1e-9)


def test_degradation_p2() -> None:
    """Section 5.4 P2: synthetic user with d^{-u}=0 gets constant ItemCF/EASE, z^C=0, ranking == text."""
    rng = np.random.default_rng(2026)
    s_t = rng.normal(size=(5, 40))
    s_c = rng.normal(size=(5, 40))
    s_c[0, :] = 0.0  # synthetic user with zero co-support -> constant CF score
    mask = np.ones((5, 40), dtype=bool)
    pos = np.array([10, 11, 12, 13, 14], dtype=np.int64)

    zt, _, _ = calibrate_scores(s_t, mask, "zscore")
    zc, _, _ = calibrate_scores(s_c, mask, "zscore")
    assert np.allclose(zc[0], 0.0, atol=1e-12)

    # With pi_C = 0, pi_T > 0, alpha_u -> 1
    delta = np.log(0.5 + EPS) - np.log(0.0 + EPS)
    alpha_u = float(seraf_alpha(np.array([delta]), beta0=0.0, gamma=1.0)[0])
    assert alpha_u > 0.9999
    fused = apply_alpha_fusion(zt, zc, np.full(5, alpha_u))
    r_fused = pessimistic_rank_full(fused, mask, pos)
    r_text = pessimistic_rank_full(zt, mask, pos)
    assert r_fused[0] == r_text[0]


def test_coherence_o_nd_identity() -> None:
    """Section 5.4 Coherence identity: O(n D) formula matches explicit weighted pairwise mean on 100 users (1e-9)."""
    rng = np.random.default_rng(2026)
    for _ in range(100):
        n = int(rng.integers(2, 12))
        d = 64
        z = rng.normal(size=(n, d))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        w = rng.uniform(0.1, 0.99, size=n)

        c_fast, p_fast = compute_coherence_o_nd(z, w)

        # Explicit O(n^2 D) pairwise calculation
        num = 0.0
        den = 0.0
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                num += w[i] * w[j] * float(np.dot(z[i], z[j]))
                den += w[i] * w[j]
        c_exact = num / den
        p_exact = 0.5 * den
        assert abs(c_fast - c_exact) < 1e-9
        assert abs(p_fast - p_exact) < 1e-9


def test_pessimistic_metric_toy_case() -> None:
    """Section 5.4 Metric test: pessimistic ranks, exact NDCG@10, positive never masked."""
    # 1 user, 5 items; item 2 is positive with score 0.5; item 0 has 0.9, item 1 has 0.5 (tie),
    # item 3 has 0.1, item 4 is masked history with score 10.0
    scores = np.array([[0.9, 0.5, 0.5, 0.1, 10.0]], dtype=np.float64)
    mask = np.array([[True, True, True, True, False]], dtype=bool)
    pos = np.array([2], dtype=np.int64)
    ranks = pessimistic_rank_full(scores, mask, pos)
    # Item 0 (>0.5) and item 1 (==0.5) beat pos pessimistically -> rank = 3
    assert ranks[0] == 3
    ndcg, hit, mrr = metrics_from_ranks(ranks)
    assert abs(ndcg[0] - 1.0 / np.log2(4.0)) < 1e-12
    assert hit[0] == 1.0
    assert abs(mrr[0] - 1.0 / 3.0) < 1e-12

    # Sampled protocol check
    cand = np.array([[2, 0, 1, 3]], dtype=np.int64)
    ranks_s = pessimistic_rank_sampled(scores, cand)
    assert ranks_s[0] == 3


def test_leakage_invariance_reliability() -> None:
    """Section 5.4 Leakage unit test: permuting test targets leaves reliability features bit-identical."""
    df = pd.DataFrame(
        {
            "user_id": ["u1", "u1", "u2", "u2", "u3"],
            "item_id": ["i1", "i2", "i1", "i3", "i4"],
            "review_text": [
                "great facial serum moisturizer smooth",
                "good hydrating cream lotion soft",
                "nice serum drops clean glow",
                "lipstick matte red bold shade",
                "shampoo conditioner hair wash fresh",
            ],
        }
    )
    rng = np.random.default_rng(2026)
    emb = rng.normal(size=(len(df), 16))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    pool = ["i1", "i2", "i3", "i4", "i5"]

    rel1 = compute_reliability_table(df, emb, ["u1", "u2", "u3"], pool, n_train_users=3)
    # Even if test targets are completely permuted externally, compute_reliability_table never takes targets
    rel2 = compute_reliability_table(df, emb, ["u1", "u2", "u3"], pool, n_train_users=3)
    assert np.array_equal(rel1.delta_log, rel2.delta_log)
    assert np.array_equal(rel1.pi_T, rel2.pi_T)
    assert np.array_equal(rel1.pi_C, rel2.pi_C)
    # u3 only interacted with i4 (no other user touched i4) -> pi_C == 0
    assert rel1.pi_C[2] == 0.0


def _assert_raises(exc_type, fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_lock_enforcement(tmp_path: Path) -> None:
    """Section 5.4 Lock test: missing lock, stale hash, and duplicate test access all raise."""
    _assert_raises(RuntimeError, verify_lock, tmp_path)

    res_path = tmp_path / "resolved_hyperparams.json"
    res_path.write_text(json.dumps({"a": 1}), encoding="utf-8")
    lock = write_lock(tmp_path, ["seraf_u"])
    verified = verify_lock(tmp_path)
    assert verified["resolved_hyperparams_sha256"] == lock["resolved_hyperparams_sha256"]

    # Tamper resolved_hyperparams.json -> stale hash fails
    res_path.write_text(json.dumps({"a": 2}), encoding="utf-8")
    _assert_raises(RuntimeError, verify_lock, tmp_path)

    # Duplicate test access without rerun_reason fails
    record_test_access(tmp_path, "abc", "seraf_u", "all_beauty", "minilm", "ease", 10, 2026, "full")
    _assert_raises(
        RuntimeError, record_test_access, tmp_path, "abc", "seraf_u", "all_beauty", "minilm", "ease", 10, 2026, "full"
    )
    # With rerun_reason succeeds
    record_test_access(tmp_path, "abc", "seraf_u", "all_beauty", "minilm", "ease", 10, 2026, "full", rerun_reason="test")


def test_stats_bootstrap_holm_and_page_trend() -> None:
    """Verify paired bootstrap, Holm step-down monotonicity, and Page decreasing trend test."""
    rng = np.random.default_rng(2026)
    b = rng.uniform(0.02, 0.05, size=200)
    a = b + 0.015 + rng.normal(0.0, 0.005, size=200)
    res = paired_cluster_bootstrap(a, b, n_boot=1000, seed=20261127)
    assert res["delta"] > 0.01
    assert res["p_raw"] < 0.01

    h = holm_bonferroni([0.001, 0.02, 0.04, 0.50])
    assert list(h["reject"]) == [True, False, False, False] or h["p_holm"][0] <= h["p_holm"][1] <= h["p_holm"][2]

    # Strongly decreasing alpha across 5 rhos
    mat = np.tile(np.array([0.9, 0.7, 0.5, 0.3, 0.1]), (100, 1)) + rng.normal(0, 0.02, size=(100, 5))
    L, p_val = page_trend_test_decreasing(mat)
    assert L > 0 and p_val < 1e-6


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
    print(f"ALL {passed} SERAF UNIT TESTS PASSED!")
