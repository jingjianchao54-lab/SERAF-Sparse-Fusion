# Global-Time-Split Deviation Log (§3.4)

## DEV-1 (2026-12-07T05:41:46Z)
- **Rule failed**: §3.0(a) byte-exact SHA-256 verification of ItemCF validation caches (itemcf_val.npy)
- **Observed**: 44/50 itemcf_val.npy files differed in SHA-256 (max_abs_diff = 1.788e-07, equal to 2^-23 = 1 IEEE-754 float32 ULP). All other Tier (a) artefacts matched strictly byte-exact: cohort_construction_log.csv (True), dataset_stats.csv (True), and pop_val.npy (50/50).
- **Root cause**: seraf/backbones.py:84 constructs per-user history index lists via unsorted set(map(str, s)), so PYTHONHASHSEED alters column order in mat.mean(axis=1) float32 summation whenever |H_u| >= 3.
- **Why it cannot affect the five global-split methods**: None: the five methods in the global-split check (pop, text, lightgcn, density_static, seraf2_u) do not call score_itemcf(). Codebase audit confirmed seraf/backbones.py:84 is the sole unsorted set() iteration feeding a floating-point sum in seraf/.
- **Replacement criterion (explicitly chosen after seeing the Tier (a) failure)**: itemcf_val.npy max_abs_diff <= 1e-6 (with cohort_construction_log.csv, dataset_stats.csv, and all 50 pop_val.npy caches kept strictly byte-exact SHA-256)
- **Validation-only ItemCF ranking impact (no test access)**: val user-evals=45300, pessimistic rank changed=0, NDCG@10 changed=0, top-10 ordered changed=0, top-10 set changed=0, max cell mean NDCG@10 diff=0.0.
- **Mitigation**: PYTHONHASHSEED=0 fixed for every process and recorded in manifest; seraf/backbones.py left untouched to preserve archived Study 2 v1.0.0 code.

## DEV-2 (2026-12-07T15:48:05Z)
- **Rule failed**: §3.0(c) CPU-rebuilt LightGCN gate selection near-tie cutoff (0.5% relative validation NDCG@10)
- **Observed**: On CPU-rebuilt LightGCN, 3/4 gate selections passed §3.0(c) (musical_instruments density_static exact; musical_instruments seraf2_u -0.0935%; appliances seraf2_u +0.4191%), while appliances density_static landed one adjacent grid step away ((2.0, -2.0) vs locked (1.5, -1.5), val NDCG@10 0.044107 vs 0.043802, abs diff 0.000305, rel_gap +0.6910% vs 0.500% cutoff).
- **Diagnostic performed (validation data only, zero test access)**: Tier (c) re-evaluated on CPU using all 50 SHA-256-verified locked CUDA lightgcn_val.npy caches (verified against run_manifest.csv, zero test access) paired with CPU-rebuilt MiniLM text caches to separate backend RNG differences from gate-fitting code.
- **Outcome**: All 4/4 gate selections reproduced identically (exact_match=True for all 4). No threshold relaxation needed.
- **Threshold relaxed**: False (`chosen_post_failure=True`)

## DEV-3 (2026-12-07T16:12:55Z)
- **Rule unmet**: §2.2 cutoff sample-size targets (>=1,000 eligible test users and >=300 eligible validation users per category) at floor q_test=0.800
- **Observed (counts only, zero model training)**: On the locked Study 2 cohorts (appliances: 4,325 users / 15,465 interactions; musical_instruments: 3,560 users / 17,873 interactions), >=1,000 test users per category is mathematically unattainable at any global cutoff. At the pre-specified floor q_test=0.800 (q_val=0.700): appliances has 638 test (<1,000) and 325 val (>=300); musical_instruments has 577 test (<1,000) and 220 val (<300); pooled n_test=1,215, n_val=545.
- **Resolution**: Proceed at the pre-specified floor q_test=0.800 (q_val=0.700) for both categories as the least discretionary reading of §2.2, decided strictly from counts only before any model training, G-Lock 1, or test access.
- **Pre-stated power & interpretation (committed before any model runs)**: Committed before any model runs: in locked Study 2 (n=4,232), the per-level paired difference between SERAF v2 and the best single model had SE~0.00156 at rho=10% (gap -0.003515) and SE~0.00159 at rho=30% (gap -0.00155). At n=1,215, SE scales by sqrt(4232/1215)~1.87 to ~0.0029, yielding ~1.2 SE (~20% per-test power) at rho=10% and ~0.5 SE (<10% power) at rho=30% before Holm correction. Therefore, an 'unresolved' Family G1 outcome reflects low statistical power at n=1,215 and does not contradict the locked Study 2 results; the check primarily tests directional stability of method means without cross-user leakage. Both Family G1 and Family G2 MDEs are computed from validation users and frozen in G-Lock 1 prior to test.
