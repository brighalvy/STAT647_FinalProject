#!/bin/bash

set -euo pipefail

PYTHON="${PYTHON:-python}"
DEVICE="${DEVICE:-mps}"

DATA="${DATA:-austin_listings.csv}"
RESULT_DIR="${RESULT_DIR:-austin_results}"

EPOCHS="${EPOCHS:-1000}"
POSTERIOR_SAMPLES="${POSTERIOR_SAMPLES:-1000}"
HIDDEN_WIDTH="${HIDDEN_WIDTH:-32}"
DROPOUT="${DROPOUT:-0.10}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
PRINT_EVERY="${PRINT_EVERY:-100}"
SEED="${SEED:-647}"

export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export PYTORCH_ENABLE_MPS_FALLBACK=1

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

if [[ ! -f "${DATA}" ]]; then
    echo "ERROR: Data file not found: ${DATA}" >&2
    exit 1
fi

echo "============================================================"
echo "Austin Airbnb MC-dropout analysis"
echo "Start: $(date)"
echo "Python: $(command -v "${PYTHON}")"
echo "Data: ${DATA}"
echo "Device: ${DEVICE}"
echo "Epochs: ${EPOCHS}"
echo "Posterior samples: ${POSTERIOR_SAMPLES}"
echo "============================================================"

"${PYTHON}" -X faulthandler fit_austin_mc_dropout.py \
    --data "${DATA}" \
    --result-dir "${RESULT_DIR}" \
    --folds 10 \
    --hidden-width "${HIDDEN_WIDTH}" \
    --dropout "${DROPOUT}" \
    --epochs "${EPOCHS}" \
    --posterior-samples "${POSTERIOR_SAMPLES}" \
    --learning-rate "${LEARNING_RATE}" \
    --noise-variance 1.0 \
    --seed "${SEED}" \
    --print-every "${PRINT_EVERY}" \
    --device "${DEVICE}"

echo "============================================================"
echo "Analysis complete: $(date)"
echo "Results:"
echo "  ${RESULT_DIR}/cv_metrics.csv"
echo "  ${RESULT_DIR}/cv_predictions.csv"
echo "  ${RESULT_DIR}/coefficient_surfaces.csv"
echo "  ${RESULT_DIR}/intercept_summary.csv"
echo "  ${RESULT_DIR}/transformations.json"
echo "============================================================"
