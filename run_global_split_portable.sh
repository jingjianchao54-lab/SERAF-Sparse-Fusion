#!/usr/bin/env bash
# Portable reproduction of the post hoc global-cutoff sensitivity analysis.
# Replaces the server-specific run_global_split.sh (kept unchanged for the record).
#
# Required:
#   DATA_DIR    directory holding Appliances.jsonl and Musical_Instruments.jsonl
#               (Amazon Reviews 2023, McAuley Lab)
#   MODELS_DIR  directory holding a local all-MiniLM-L6-v2 checkpoint
#               (sentence_bert_config.json: max_seq_length = 256)
# Optional:
#   OUT_DIR     output directory      (default: outputs/global_split_repro)
#   THREADS     CPU threads           (default: 16)
#   CONDA_ENV   conda env to activate (default: none; use the active Python)
#
# Usage (from the repository root, after `pip install -r requirements.txt`):
#   DATA_DIR=/data/amazon2023 MODELS_DIR=/models bash run_global_split_portable.sh
set -euo pipefail

: "${DATA_DIR:?set DATA_DIR}"
: "${MODELS_DIR:?set MODELS_DIR}"
OUT_DIR="${OUT_DIR:-outputs/global_split_repro}"
THREADS="${THREADS:-16}"
REL="results/global_split_robustness"

if [[ -n "${CONDA_ENV:-}" ]]; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

for f in Appliances.jsonl Musical_Instruments.jsonl; do
  test -f "${DATA_DIR}/${f}" || { echo "missing ${DATA_DIR}/${f}" >&2; exit 1; }
done
test -f "${MODELS_DIR}/all-MiniLM-L6-v2/sentence_bert_config.json" \
  || { echo "missing MiniLM checkpoint under ${MODELS_DIR}" >&2; exit 1; }
test -f "${REL}/G_LOCK_0.json" || { echo "missing ${REL}/G_LOCK_0.json" >&2; exit 1; }

mkdir -p "${OUT_DIR}" logs
export PYTHONHASHSEED=0 OMP_NUM_THREADS="${THREADS}" MKL_NUM_THREADS="${THREADS}" TOKENIZERS_PARALLELISM=false

# Stage the released pipeline-check report and deviation log. The original run
# required the pipeline report to exist before the main pass (its tiered check
# was run separately; see deviation_log.md, DEV-1 to DEV-3). Staged copies are
# the released, author-recorded files; they are not regenerated here.
for f in pipeline_check_report.json deviation_log.json deviation_log.md; do
  if [[ ! -f "${OUT_DIR}/${f}" ]]; then
    test -f "${REL}/${f}" || { echo "missing released ${REL}/${f}" >&2; exit 1; }
    cp "${REL}/${f}" "${OUT_DIR}/${f}"
  fi
done

{ python -V; python -c "import torch, numpy, pandas, sklearn; print('torch', torch.__version__, 'numpy', numpy.__version__, 'pandas', pandas.__version__, 'sklearn', sklearn.__version__)"; pip freeze; } \
  > "${OUT_DIR}/environment_snapshot.txt"

python -u scripts/global_split_run.py \
  --data-dir "${DATA_DIR}" \
  --models-dir "${MODELS_DIR}" \
  --out-dir "${OUT_DIR}" \
  --g-lock-0 "${REL}/G_LOCK_0.json" \
  --device cpu \
  --torch-threads "${THREADS}" 2>&1 | tee logs/global_split_repro.log

# Compare regenerated outputs with the released ones (descriptive; ItemCF can
# differ at ~1e-7 because of unordered-set iteration, see DEV-1).
for f in global_split_floors.csv cutoff_selection_log.csv global_split_descriptive.csv global_split_significance.csv; do
  if cmp -s "${OUT_DIR}/${f}" "${REL}/${f}"; then echo "IDENTICAL ${f}"; else echo "DIFFERS   ${f} (inspect numerically)"; fi
done
echo "GLOBAL_SPLIT_REPRO_DONE $(date -u +%Y-%m-%dT%H:%M:%SZ)"
