#!/usr/bin/env bash
# Full end-to-end SERAF v1 execution script for a 4-GPU server (4x RTX 4090, env sauir_v2).
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
DATA_DIR="${DATA_DIR:-./data/raw/review_categories}"
MODELS_DIR="${MODELS_DIR:-./models}"
OUT_DIR="${PROJECT_DIR}/outputs/seraf_v1"

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate sauir_v2
cd "${PROJECT_DIR}"
mkdir -p logs "${OUT_DIR}"

echo "=== [0] Unit Tests ==="
python tests/test_seraf_unit.py 2>&1 | tee logs/unit_tests.log

echo "=== [Phase 0] Smoke Checks & Freeze b* ==="
CUDA_VISIBLE_DEVICES=0 python scripts/phase0_smoke.py \
  --data-dir "${DATA_DIR}" \
  --models-dir "${MODELS_DIR}" \
  --output-dir "${OUT_DIR}" \
  --device cuda:0 2>&1 | tee logs/phase0.log

echo "=== [Phase 1] Parallel Score & Feature Caches (CPU + 4 GPUs) ==="
python scripts/phase1_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --output-dir "${OUT_DIR}" --worker cpu --include-clothing > logs/p1_cpu.log 2>&1 &
PID_CPU=$!
CUDA_VISIBLE_DEVICES=0 python scripts/phase1_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --output-dir "${OUT_DIR}" --worker gpu0 --include-clothing > logs/p1_gpu0.log 2>&1 &
PID_G0=$!
CUDA_VISIBLE_DEVICES=1 python scripts/phase1_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --output-dir "${OUT_DIR}" --worker gpu1 > logs/p1_gpu1.log 2>&1 &
PID_G1=$!
CUDA_VISIBLE_DEVICES=2 python scripts/phase1_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --output-dir "${OUT_DIR}" --worker gpu2 --include-clothing > logs/p1_gpu2.log 2>&1 &
PID_G2=$!
CUDA_VISIBLE_DEVICES=3 python scripts/phase1_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --output-dir "${OUT_DIR}" --worker gpu3 --include-gb > logs/p1_gpu3.log 2>&1 &
PID_G3=$!

wait ${PID_CPU} ${PID_G0} ${PID_G1} ${PID_G2} ${PID_G3}
echo "=== [Phase 1] All 5 workers completed! ==="

echo "=== [Phase 2] Validation Fitting, MDE & Test LOCK.json ==="
CUDA_VISIBLE_DEVICES=0 python scripts/phase2_fit_and_lock.py \
  --output-dir "${OUT_DIR}" \
  --device cuda:0 \
  --include-clothing \
  --include-gb 2>&1 | tee logs/phase2.log

echo "=== [Phase 3] Single Locked Test Pass ==="
CUDA_VISIBLE_DEVICES=0 python scripts/phase3_test_pass.py \
  --output-dir "${OUT_DIR}" \
  --device cuda:0 2>&1 | tee logs/phase3.log

echo "=== [Phase 4] Statistics, Diagnostics & Latency Profiling ==="
OMP_NUM_THREADS=1 taskset -c 0 python scripts/phase4_stats_and_profile.py \
  --output-dir "${OUT_DIR}" 2>&1 | tee logs/phase4.log

echo "=== [Verify] Strict Section 5.5 Schema Validation ==="
python scripts/validate_schema.py --output-dir "${OUT_DIR}" 2>&1 | tee logs/schema_check.log

echo "=== [Package] Archiving locked Study 1 summary pack ==="
tar -czf "${PROJECT_DIR}/seraf_v1_results.tar.gz" \
  -C "${PROJECT_DIR}/outputs" \
  --exclude="seraf_v1/caches" \
  --exclude="seraf_v1/caches_gb" \
  --exclude="seraf_v1/fitted_gates" \
  --exclude="seraf_v1/meta" \
  seraf_v1
echo "ALL DONE! Deliverable archive: ${PROJECT_DIR}/seraf_v1_results.tar.gz"
