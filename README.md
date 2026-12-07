# SERAF: Two-Study Hash-Locked Evaluation of Reliability-Aware Fusion for Sparse Review-Based Recommendation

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
