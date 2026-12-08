# SERAF: Two-Study Author-Locked Evaluation of Reliability-Aware Fusion for Sparse Review-Based Recommendation

## Correction notice (v1.1.1, dated 2026-12-08)

This release corrects how earlier versions of this README described the
evidence. No locked result file, hash lock or historical script has been
changed; v1.0.0 and v1.1.0 remain archived on Zenodo as released.

1. **The global-time-split check is not leak-free.** Versions up to v1.1.0
   called it "leak-free". It restricts the interactions used to build model
   inputs to those before a global cutoff, but it runs inside the Study 2
   cohort, which was chosen with the full time range. Later events still
   affect which users and items pass the core filter, where the cutoff
   quantiles fall, which users go to validation or test, and the test targets
   overlap those of the locked Study 2 split. Read it as a sensitivity
   analysis conditional on that cohort.
2. **OSF registration scope.** The OSF registration
   (https://osf.io/2ug36, DOI 10.17605/OSF.IO/2UG36, frozen
   2026-12-07T05:20:36Z) froze the analysis specification only (repository
   commit `ffa7ef8f`). The runner scripts were finalised afterwards and tagged
   as v1.1.0 (commit `0814a74c`). The Study 1 and Study 2 protocols were not
   registered externally.
3. **Lock provenance.** `LOCK*.json` files and `verify_locks.py` show that
   the released files match the recorded hashes. The locks were recorded by
   the authors; the repository cannot show when they were created relative to
   test access.
4. **Pipeline-check deviations.** The tiered pipeline check did not pass as
   specified (see `results/global_split_robustness/deviation_log.md`). In
   particular, the CPU-rebuilt LightGCN stop condition failed (0.6910% against
   a 0.500% cut-off); the subsequent check with the locked CUDA caches verifies
   gate-fitting equivalence only, not end-to-end CPU parity.
5. **AUC resampling unit (DEV-4).** The text-win AUC tests in
   `results/study1_v1/holm_significance.csv` (F4) and
   `results/study2_v2/holm_significance.csv` (F4-v2, Dev-F4) resampled
   user x retention x seed rows, not users. The `n_users` field of those rows
   counts rows. A user-cluster re-analysis with the same point estimates is in
   `results/dev4_auc_user_cluster/` (script
   `scripts/dev4_auc_user_cluster_bootstrap.py`, runner `run_dev4_auc.sh`).
   The historical intervals are kept for the record and should not be read
   as user-level uncertainty.
6. **Retention levels are nominal.** Each user keeps max(1, ceil(n * rho))
   training interactions, so the share of training rows kept is above rho in
   sparse logs.

### Reproducing the global-cutoff sensitivity analysis

`run_global_split.sh` is the script used on the authors' server and is kept
unchanged. Use the portable wrapper instead:

```bash
pip install -r requirements.txt
DATA_DIR=/path/to/amazon2023 MODELS_DIR=/path/to/models \
  bash run_global_split_portable.sh
```

The wrapper checks its inputs, stages the released pipeline-check report and
deviation log (the main pass expects them), records an environment snapshot,
runs on CPU and compares the regenerated tables with the released ones. The
exact package versions of the original run are in
`results/global_split_robustness/environment_original_run.txt`.

Official code, internal hash-lock records, test-access logs, and locked summary results for:

> **When Does Reliability-Aware Fusion Help Sparse Review-Based Recommendation? A Two-Study Hash-Locked Evaluation**  
> Jianzhao Jing, Muhammad Ehsan Rana, and Zhiquan Feng

## Repository Structure

```text
.
├── seraf/                     # Core calibration, reliability estimators, backbones, fusion, learnable gates, statistics & locks
├── scripts/                   # End-to-end Study 1 (v1) and Study 2 (v2) phase scripts and schema validators
├── exploratory/               # Post-hoc descriptive diagnostic script (read-only to locked outputs; no new test scoring)
├── tests/                     # Deterministic unit tests for Study 1 and Study 2 equations, invariants, and lock guards
├── protocol/                  # Unmodified Study 2 amendment specification hashed in LOCK_A.json
├── results/
│   ├── study1_v1/             # Locked Study 1 summary CSV/JSON artefacts, LOCK.json, and test_access_log.csv
│   └── study2_v2/             # Locked Study 2 summary CSV/JSON artefacts, LOCK_A.json, LOCK_B.json, test_access_log.csv
│       └── exploratory_diagnostics/  # Clearly labelled post-hoc descriptive diagnostic CSVs
├── run_seraf_server.sh        # Study 1 orchestrator script
├── run_seraf_v2_server.sh     # Study 2 orchestrator script
├── verify_locks.py            # Independent SHA-256 verification script for LOCK.json, LOCK_A.json, and LOCK_B.json
├── requirements.txt           # Core Python dependencies
└── LICENSE                    # MIT License
```

## Quick Verification of Hash Locks

Run the standalone verifier to confirm byte-for-byte SHA-256 integrity of the protocol amendment, core modules, and all Study 1 / Study 2 locked configuration and cohort files:

```bash
python verify_locks.py
```

## Running Unit Tests

```bash
python tests/test_seraf_unit.py
python tests/test_seraf_v2.py
```

## Reproducing the Experiments

1. Download the raw Amazon Reviews 2023 category JSONL files (`All_Beauty.jsonl`, `Handmade_Products.jsonl`, `Clothing_Shoes_and_Jewelry.jsonl`, `Appliances.jsonl`, `Musical_Instruments.jsonl`) from the [McAuley Lab Amazon Reviews 2023 repository](https://amazon-reviews-2023.github.io/) into `${DATA_DIR}`.
2. Download local checkpoints of `sentence-transformers/all-MiniLM-L6-v2` (and optionally `hyp1231/blair-roberta-base` for Study 1 development categories only; BLaIR is strictly excluded from Study 2 confirmatory categories by the encoder guard) into `${MODELS_DIR}`.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run Study 1 and Study 2 pipelines:
   ```bash
   DATA_DIR=/path/to/review_categories MODELS_DIR=/path/to/models bash run_seraf_server.sh
   DATA_DIR=/path/to/review_categories MODELS_DIR=/path/to/models bash run_seraf_v2_server.sh
   ```

## Post-Hoc Global-Cutoff Sensitivity Analysis (v1.1.0; README Correction Dated 2026-12-07)

Version `v1.1.0` adds the post-hoc global-cutoff sensitivity analysis specified in `protocol/SERAF_GlobalSplit_Spec_v1.1.md` (externally registered on OSF before execution at https://osf.io/2ug36; DOI `10.17605/OSF.IO/2UG36`; Zenodo v1.1.0 DOI `10.5281/zenodo.24946472`).

- **Retrospective cohort dependence (correction 2026-12-07):** This check is a **global-cutoff sensitivity analysis conditional on the retrospectively selected full-timeline Study 2 cohort**, not a fully prospective or leak-free split. Within that cohort, stage-specific item pools, review profiles, LightGCN graphs, and popularity counts use only pre-cutoff rows, but future events still affect 3/2/3-core cohort membership, cutoff quantiles, and validation-versus-test disjoint user assignment.
- **Scripts:** `scripts/global_split_phase0_check.py` (§3.0 tiered pipeline verification, zero test-target scoring), `scripts/global_split_tier_c_diag.py` (§3.0(c) locked-LightGCN gate-fitting diagnostic), and `scripts/global_split_run.py` (§3.2–3.4 two-stage global cutoff, G-Lock 1, single test-target evaluation).
- **Locks & Outputs (`results/global_split_robustness/`):** `G_LOCK_0.json`, `G_LOCK_1.json`, `pipeline_check_report.json`, `deviation_log.json`, `deviation_log.md`, `cutoff_selection_log.csv`, `eligibility_log.csv`, `global_split_floors.csv`, `global_split_sigma0.csv`, `global_split_resolved_hyperparams.json`, `global_split_descriptive.csv`, `global_split_significance.csv`, `global_split_verdict.json`, and `run_manifest_global_split.csv`.
- **Portable reproduction command (path-parameterised; replaces server-specific paths in `run_global_split.sh`):**
  ```bash
  # Requires Python 3.12, PyTorch, sentence-transformers, scipy, pandas, numpy, scikit-learn.
  # DATA_DIR: directory containing Appliances.jsonl and Musical_Instruments.jsonl
  # MODELS_DIR: directory containing local all-MiniLM-L6-v2 checkpoint
  # V1_DIR / V2_DIR: outputs/seraf_v1 and outputs/seraf_v2 from Studies 1 and 2
  export PYTHONHASHSEED=0 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 TOKENIZERS_PARALLELISM=false

  # Step 1: §3.0 tiered pipeline check (produces pipeline_check_report.json and DEV-1)
  python -u scripts/global_split_phase0_check.py \
    --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" \
    --v1-dir "${V1_DIR}" --locked-v2-dir "${V2_DIR}" \
    --out-dir "${OUT_DIR}" --device cpu

  # Step 2: §3.0(c) locked-LightGCN diagnostic (logs DEV-2 and verifies 4/4 gate fits given locked caches)
  python -u scripts/global_split_tier_c_diag.py \
    --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" \
    --locked-v2-dir "${V2_DIR}" --out-dir "${OUT_DIR}" \
    --device cpu --torch-threads 16

  # Step 3: §3.2–3.4 global-cutoff sensitivity run (logs DEV-3 before models, freezes G-Lock 1, single test pass)
  python -u scripts/global_split_run.py \
    --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" \
    --out-dir "${OUT_DIR}" --g-lock-0 results/global_split_robustness/G_LOCK_0.json \
    --device cpu --torch-threads 16
  ```
- **Determinism:** Executed on CPU with `PYTHONHASHSEED=0`, `torch.set_num_threads(16)`, and `torch.use_deterministic_algorithms(True)`.

## Note on Lock Auditability & Reproduction Precision

All locks (`results/study1_v1/LOCK.json`, `results/study2_v2/LOCK_A.json`, `results/study2_v2/LOCK_B.json`, `results/global_split_robustness/G_LOCK_0.json`, `results/global_split_robustness/G_LOCK_1.json`) are SHA-256 hash locks generated before held-out target evaluation, accompanied by complete run manifests and deviation logs. Heavy binary score caches (`*.npy`, `*.npz`, `*.pt`), per-user score dumps (`*.csv.gz`), and `validation_selection.csv` are excluded from the repository for size and are reproducible via the scripts above.

**ItemCF reproduction note:** `seraf/backbones.py:84` iterates an unsorted Python `set` when building per-user history index lists for `score_itemcf()`, so varying `PYTHONHASHSEED` changes `float32` summation order by up to a measured maximum absolute difference of `1.788 × 10⁻⁷`. Across all 50 Study 2 validation caches (45,300 user evaluations), this caused `0 / 45,300` pessimistic-rank or top-10 changes (`max_cell_mean_ndcg10_abs_diff = 0.0`). `seraf/backbones.py` is kept unchanged to preserve archived Study 2 `v1.0.0` code; a re-run with a different `PYTHONHASHSEED` may differ at most in the last displayed digit of the ItemCF plug-in rows in Table 7.

## License

Code is released under the MIT License (`LICENSE`). Underlying review data remain subject to the Amazon Reviews 2023 dataset terms.
