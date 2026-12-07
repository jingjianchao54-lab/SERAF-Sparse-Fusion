#!/usr/bin/env bash
set -euo pipefail
PROJECT_DIR="/home/aiadmin/jingjianchao/seraf_v1"
cd "${PROJECT_DIR}"
source /home/aiadmin/jingjianchao/miniconda3/etc/profile.d/conda.sh
conda activate sauir_v2

# Auto-detect DATA_DIR and MODELS_DIR strictly within /home/aiadmin/jingjianchao/
DATA_DIR=""
for cand in   "/home/aiadmin/jingjianchao/sauir_v5/data/raw/review_categories"   "/home/aiadmin/jingjianchao/sauir_v5/data/raw"   "/home/aiadmin/jingjianchao/seraf_v1/data/raw/review_categories"   "/home/aiadmin/jingjianchao/data/review_categories"; do
  if [ -f "${cand}/Appliances.jsonl" ]; then
    DATA_DIR="${cand}"
    break
  fi
done
if [ -z "${DATA_DIR}" ]; then
  FOUND=$(find /home/aiadmin/jingjianchao -maxdepth 5 -name "Appliances.jsonl" 2>/dev/null | head -n 1 || true)
  if [ -n "${FOUND}" ]; then DATA_DIR="$(dirname "${FOUND}")"; fi
fi

MODELS_DIR=""
for cand in   "/home/aiadmin/jingjianchao/sauir_v5/models"   "/home/aiadmin/jingjianchao/seraf_v1/models"   "/home/aiadmin/jingjianchao/models"; do
  if [ -d "${cand}/all-MiniLM-L6-v2" ]; then
    MODELS_DIR="${cand}"
    break
  fi
done
if [ -z "${MODELS_DIR}" ]; then
  FOUND=$(find /home/aiadmin/jingjianchao -maxdepth 5 -type d -name "all-MiniLM-L6-v2" 2>/dev/null | head -n 1 || true)
  if [ -n "${FOUND}" ]; then MODELS_DIR="$(dirname "${FOUND}")"; fi
fi

echo "DATA_DIR=${DATA_DIR}"
echo "MODELS_DIR=${MODELS_DIR}"
test -n "${DATA_DIR}"
test -n "${MODELS_DIR}"

V1_DIR="${PROJECT_DIR}/outputs/seraf_v1"
V2_DIR="${PROJECT_DIR}/outputs/seraf_v2"
OUT_DIR="${PROJECT_DIR}/outputs/global_split"
mkdir -p "${OUT_DIR}" logs

export PYTHONHASHSEED=0
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export TOKENIZERS_PARALLELISM=false

echo "=== [STEP 1] §3.0 ALREADY PASSED 4/4 EXACT (DEV-1, DEV-2) — SKIPPING RE-RUN ==="
test -f "${OUT_DIR}/pipeline_check_report.json"

echo "=== [STEP 2] §3.2-3.4 GLOBAL-TIME-SPLIT ROBUSTNESS CHECK (CPU, DETERMINISTIC, DEV-3 FLOOR) ==="
python -u scripts/global_split_run.py   --data-dir "${DATA_DIR}"   --models-dir "${MODELS_DIR}"   --out-dir "${OUT_DIR}"   --g-lock-0 "${PROJECT_DIR}/results/global_split_robustness/G_LOCK_0.json"   --device cpu   --torch-threads 16 2>&1 | tee logs/global_split_run.log

echo "=== [STEP 3] PACKING RESULTS ==="
tar -czf "${PROJECT_DIR}/global_split_results.tar.gz" -C "${PROJECT_DIR}/outputs"   global_split/pipeline_check_report.json   global_split/deviation_log.json   global_split/deviation_log.md   global_split/G_LOCK_1.json   global_split/cutoff_selection_log.csv   global_split/eligibility_log.csv   global_split/global_split_floors.csv   global_split/global_split_sigma0.csv   global_split/global_split_resolved_hyperparams.json   global_split/global_split_descriptive.csv   global_split/global_split_significance.csv   global_split/run_manifest_global_split.csv   global_split/global_split_verdict.json
echo "GLOBAL_SPLIT_ALL_DONE $(date -u)"
