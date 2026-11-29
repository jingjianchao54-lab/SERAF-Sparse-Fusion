#!/usr/bin/env bash
# SERAF Protocol v2 End-to-End Orchestrator on a 4-GPU server (4x RTX 4090, env sauir_v2).
# Leaves outputs/seraf_v1/ strictly read-only; writes all v2 artefacts to outputs/seraf_v2/.
set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$(pwd)}"
DATA_DIR="${DATA_DIR:-./data/raw/review_categories}"
MODELS_DIR="${MODELS_DIR:-./models}"
V1_DIR="${PROJECT_DIR}/outputs/seraf_v1"
V2_DIR="${PROJECT_DIR}/outputs/seraf_v2"
AMEND_MD="${PROJECT_DIR}/protocol/SERAF_Protocol_v2_amendment.md"

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate sauir_v2
cd "${PROJECT_DIR}"
mkdir -p logs "${V2_DIR}"

if [ ! -f "${V2_DIR}/LOCK_A.json" ]; then
  echo "=== [v2 Phase 0] Smoke Tests (Dev Val Only) & Freeze LOCK_A.json ==="
  python -u scripts/v2_phase0_smoke_and_lockA.py \
    --v1-dir "${V1_DIR}" \
    --v2-dir "${V2_DIR}" \
    --amendment-md "${AMEND_MD}" 2>&1 | tee logs/v2_phase0.log
else
  echo "=== [v2 Phase 0] LOCK_A.json already frozen; skipping Phase 0 ==="
fi

echo "=== [v2 Phase 1a] Build Untouched Cohorts (Appliances & Musical Instruments) + Single-Model Tuning ==="
CUDA_VISIBLE_DEVICES=0 python -u scripts/v2_phase1_cohorts_and_caches.py \
  --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" \
  --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" \
  --worker setup 2>&1 | tee logs/v2_p1_setup.log

echo "=== [v2 Phase 1b] Parallel 4-GPU + CPU Caches on Untouched Categories ==="
python -u scripts/v2_phase1_cohorts_and_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --worker cpu > logs/v2_p1_cpu.log 2>&1 &
PID_CPU=$!
CUDA_VISIBLE_DEVICES=0 python -u scripts/v2_phase1_cohorts_and_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --worker gpu0 > logs/v2_p1_gpu0.log 2>&1 &
PID_G0=$!
CUDA_VISIBLE_DEVICES=1 python -u scripts/v2_phase1_cohorts_and_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --worker gpu1 > logs/v2_p1_gpu1.log 2>&1 &
PID_G1=$!
CUDA_VISIBLE_DEVICES=2 python -u scripts/v2_phase1_cohorts_and_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --worker gpu2 > logs/v2_p1_gpu2.log 2>&1 &
PID_G2=$!
CUDA_VISIBLE_DEVICES=3 python -u scripts/v2_phase1_cohorts_and_caches.py --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --worker gpu3 > logs/v2_p1_gpu3.log 2>&1 &
PID_G3=$!

wait ${PID_CPU} ${PID_G0} ${PID_G1} ${PID_G2} ${PID_G3}
echo "=== [v2 Phase 1b] ALL 5 WORKERS COMPLETED at $(date -u) ==="

echo "=== [v2 Phase 1c] Build calibration_scales.csv & floors.csv (All 4 Categories) ==="
python -u scripts/v2_phase1_cohorts_and_caches.py \
  --data-dir "${DATA_DIR}" --models-dir "${MODELS_DIR}" \
  --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" \
  --worker finalize 2>&1 | tee logs/v2_p1_finalize.log

echo "=== [v2 Phase 2a] 4-GPU Parallel Validation Fitting (4 Categories Simultaneously!) ==="
CUDA_VISIBLE_DEVICES=0 python -u scripts/v2_phase2_fit_and_lockB.py --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --dataset all_beauty > logs/v2_p2_ab.log 2>&1 &
P2_0=$!
CUDA_VISIBLE_DEVICES=1 python -u scripts/v2_phase2_fit_and_lockB.py --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --dataset handmade > logs/v2_p2_hm.log 2>&1 &
P2_1=$!
CUDA_VISIBLE_DEVICES=2 python -u scripts/v2_phase2_fit_and_lockB.py --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --dataset appliances > logs/v2_p2_app.log 2>&1 &
P2_2=$!
CUDA_VISIBLE_DEVICES=3 python -u scripts/v2_phase2_fit_and_lockB.py --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" --dataset musical_instruments > logs/v2_p2_mi.log 2>&1 &
P2_3=$!

wait ${P2_0} ${P2_1} ${P2_2} ${P2_3}
echo "=== [v2 Phase 2b] Merge & Freeze LOCK_B.json ==="
python -u scripts/v2_phase2_fit_and_lockB.py \
  --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --amendment-md "${AMEND_MD}" \
  --merge-and-lock 2>&1 | tee logs/v2_p2_lockb.log

echo "=== [v2 Phase 3 & 4] Single Locked Test Pass + Pooled Stats + Claims Map ==="
OMP_NUM_THREADS=1 taskset -c 0 python -u scripts/v2_phase3_4_test_and_stats.py \
  --v1-dir "${V1_DIR}" --v2-dir "${V2_DIR}" --device cuda:0 2>&1 | tee logs/v2_p3_4.log

echo "=== [v2 Schema Check] Validating all Section 7 v2 artefacts ==="
python -u scripts/validate_v2_schema.py --v2-dir "${V2_DIR}" 2>&1 | tee logs/v2_schema.log

echo "=== [Package] Archiving locked Study 2 summary pack ==="
tar -czf "${PROJECT_DIR}/seraf_v2_summary_pack.tar.gz" \
  -C "${PROJECT_DIR}/outputs" \
  --exclude="seraf_v2/caches" \
  --exclude="seraf_v2/cohorts" \
  --exclude="seraf_v2/fitted_gates" \
  --exclude="seraf_v2/meta" \
  --exclude="seraf_v2/phase2_parts" \
  --exclude="seraf_v2/per_user_scores" \
  --exclude="seraf_v2/reliability_per_user.csv.gz" \
  seraf_v2

echo "ALL_SERAF_V2_DONE at $(date -u)!"
