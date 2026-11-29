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

## Note on Lock Auditability

All locks (`results/study1_v1/LOCK.json`, `results/study2_v2/LOCK_A.json`, `results/study2_v2/LOCK_B.json`) are internal SHA-256 hash locks generated before test access, accompanied by complete `run_manifest.csv` and `test_access_log.csv` records. Heavy binary score caches (`*.npy`, `*.npz`, `*.pt`), per-user score dumps (`*.csv.gz`), and `validation_selection.csv` are excluded from the repository for size and are deterministically reproducible via the scripts above.

## License

Code is released under the MIT License (`LICENSE`). Underlying review data remain subject to the Amazon Reviews 2023 dataset terms.
