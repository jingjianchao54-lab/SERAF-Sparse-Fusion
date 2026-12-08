#!/usr/bin/env bash
# DEV-4: user-cluster bootstrap re-analysis of the locked text-win AUC tests.
# Reads locked files only; writes to results/dev4_auc_user_cluster/.
# Usage (from the repository root):
#   PER_USER_V1=/path/to/outputs/seraf_v1/reliability_per_user.csv.gz \
#   PER_USER_V2=/path/to/outputs/seraf_v2/reliability_per_user.csv.gz \
#   bash run_dev4_auc.sh
set -euo pipefail

: "${PER_USER_V1:?set PER_USER_V1 to the locked Study 1 reliability_per_user.csv.gz}"
: "${PER_USER_V2:?set PER_USER_V2 to the locked Study 2 reliability_per_user.csv.gz}"
N_BOOT="${N_BOOT:-10000}"
OUT_DIR="${OUT_DIR:-results/dev4_auc_user_cluster}"
SCRIPT="scripts/dev4_auc_user_cluster_bootstrap.py"

export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "${OUT_DIR}" logs

# Record the hashes of every locked input before reading them.
sha256sum "${PER_USER_V1}" "${PER_USER_V2}" \
  results/study1_v1/{reliability_diagnostics,holm_significance,reliability_bins}.csv \
  results/study2_v2/{reliability_diagnostics,holm_significance,reliability_bins}.csv \
  "${SCRIPT}" | tee "${OUT_DIR}/input_sha256.txt"

python -I -u "${SCRIPT}" --study v1 \
  --per-user "${PER_USER_V1}" \
  --diagnostics results/study1_v1/reliability_diagnostics.csv \
  --holm results/study1_v1/holm_significance.csv \
  --bins results/study1_v1/reliability_bins.csv \
  --out-dir "${OUT_DIR}" --n-boot "${N_BOOT}" 2>&1 | tee logs/dev4_study1.log

python -I -u "${SCRIPT}" --study v2 \
  --per-user "${PER_USER_V2}" \
  --diagnostics results/study2_v2/reliability_diagnostics.csv \
  --holm results/study2_v2/holm_significance.csv \
  --bins results/study2_v2/reliability_bins.csv \
  --out-dir "${OUT_DIR}" --n-boot "${N_BOOT}" 2>&1 | tee logs/dev4_study2.log

# Re-hash the locked inputs afterwards: they must be unchanged.
sha256sum -c "${OUT_DIR}/input_sha256.txt"
echo "DEV4_ALL_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
