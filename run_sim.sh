#!/bin/bash

set -euo pipefail

echo "============================================================"
echo "Option 3 local SVC simulation"
echo "Start time: $(date)"
echo "Machine: $(hostname)"
echo "Working directory: $(pwd)"
echo "============================================================"

# Use Python from the currently active environment.
PYTHON="${PYTHON:-python}"

echo "Python executable: $(command -v "${PYTHON}")"
"${PYTHON}" --version

# Use Apple's MPS backend for the neural network and CPU for the
# float64 Bayesian GP calculations.
#
# If MPS is unavailable, run:
#     MC_DEVICE=cpu ./run_option3_local.sh
MC_DEVICE="${MC_DEVICE:-mps}"
BAYES_DEVICE="${BAYES_DEVICE:-cpu}"

DATA_DIR="${DATA_DIR:-option3_data}"
RESULT_DIR="${RESULT_DIR:-option3_results}"

# Option 3 simulation design.
#
# Scenario 1: matched zero-mean exponential GP
# Scenario 2: scaled quadratic surfaces
SCENARIOS="${SCENARIOS:-1 2}"
NS="${NS:-100 250 500}"
PS="${PS:-5 10 25}"
REPLICATES="${REPLICATES:-1 2}"

# MC-dropout settings.
HIDDEN_WIDTH="${HIDDEN_WIDTH:-32}"
DROPOUT="${DROPOUT:-0.10}"
EPOCHS="${EPOCHS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
POSTERIOR_SAMPLES="${POSTERIOR_SAMPLES:-1000}"
PRINT_EVERY="${PRINT_EVERY:-100}"

# Shared simulation and model parameters.
RANGE_PARAMETER="${RANGE_PARAMETER:-3.0}"
NOISE_VARIANCE="${NOISE_VARIANCE:-1.0}"

mkdir -p "${DATA_DIR}"
mkdir -p "${RESULT_DIR}/mc_dropout"
mkdir -p "${RESULT_DIR}/bayes_svc"

echo
echo "Simulation settings"
echo "-------------------"
echo "Scenarios:          ${SCENARIOS}"
echo "Sample sizes:       ${NS}"
echo "Covariate counts:   ${PS}"
echo "Replications:       ${REPLICATES}"
echo "MC device:          ${MC_DEVICE}"
echo "Bayesian device:    ${BAYES_DEVICE}"
echo "Hidden width:       ${HIDDEN_WIDTH}"
echo "Dropout:            ${DROPOUT}"
echo "Epochs:             ${EPOCHS}"
echo "Posterior samples:  ${POSTERIOR_SAMPLES}"
echo "Data directory:     ${DATA_DIR}"
echo "Results directory:  ${RESULT_DIR}"
echo

# Check the Python packages and available hardware.
"${PYTHON}" - <<'PY'
import platform
import numpy
import scipy
import torch

print("Platform:", platform.platform())
print("NumPy:", numpy.__version__)
print("SciPy:", scipy.__version__)
print("PyTorch:", torch.__version__)
print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())
print("CUDA available:", torch.cuda.is_available())
PY

for scenario in ${SCENARIOS}; do
    for n in ${NS}; do
        for p in ${PS}; do
            for replicate in ${REPLICATES}; do

                stem="scenario${scenario}_n${n}_p${p}_rep${replicate}"

                data_file="${DATA_DIR}/${stem}.npz"
                mc_result="${RESULT_DIR}/mc_dropout/${stem}.csv"
                bayes_result="${RESULT_DIR}/bayes_svc/${stem}.csv"

                echo
                echo "============================================================"
                echo "Scenario:    ${scenario}"
                echo "n:           ${n}"
                echo "p:           ${p}"
                echo "Replication: ${replicate}"
                echo "Start:       $(date)"
                echo "============================================================"

                # ----------------------------------------------------------
                # Generate data.
                # ----------------------------------------------------------
                if [[ ! -s "${data_file}" ]]; then
                    echo "Generating ${data_file}"

                    "${PYTHON}" generate_data_option3.py \
                        --scenario "${scenario}" \
                        --n "${n}" \
                        --p "${p}" \
                        --replicate "${replicate}" \
                        --range-parameter "${RANGE_PARAMETER}" \
                        --noise-variance "${NOISE_VARIANCE}" \
                        --output "${data_file}"
                else
                    echo "Data already exist; skipping:"
                    echo "  ${data_file}"
                fi

                # ----------------------------------------------------------
                # Fit MC-dropout.
                # ----------------------------------------------------------
                if [[ ! -s "${mc_result}" ]]; then
                    echo "Fitting MC-dropout SVC."

                    mc_seed=$((1000000 + 100000 * scenario + 10000 * replicate + 10 * n + p))

                    "${PYTHON}" mc_dropout_option3.py \
                        --data "${data_file}" \
                        --output "${mc_result}" \
                        --hidden-width "${HIDDEN_WIDTH}" \
                        --dropout "${DROPOUT}" \
                        --epochs "${EPOCHS}" \
                        --learning-rate "${LEARNING_RATE}" \
                        --posterior-samples "${POSTERIOR_SAMPLES}" \
                        --noise-variance "${NOISE_VARIANCE}" \
                        --print-every "${PRINT_EVERY}" \
                        --device "${MC_DEVICE}" \
                        --seed "${mc_seed}"
                else
                    echo "MC-dropout result already exists; skipping:"
                    echo "  ${mc_result}"
                fi

                # ----------------------------------------------------------
                # Fit Bayesian GP-SVC.
                # ----------------------------------------------------------
                if [[ ! -s "${bayes_result}" ]]; then
                    echo "Fitting Bayesian GP-SVC."

                    bayes_seed=$((1000000 + 100000 * scenario + 10000 * replicate + 10 * n + p))

                    "${PYTHON}" bayes_svc_option3.py \
                        --data "${data_file}" \
                        --output "${bayes_result}" \
                        --range-parameter "${RANGE_PARAMETER}" \
                        --noise-variance "${NOISE_VARIANCE}" \
                        --posterior-samples "${POSTERIOR_SAMPLES}" \
                        --device "${BAYES_DEVICE}" \
                        --print-every "5" \
                        --seed "${bayes_seed}"
                else
                    echo "Bayesian result already exists; skipping:"
                    echo "  ${bayes_result}"
                fi

                echo "Configuration completed: $(date)"
            done
        done
    done
done

# Combine all individual metric files into one CSV.
"${PYTHON}" - "${RESULT_DIR}" <<'PY'
import csv
import sys
from pathlib import Path


result_root = Path(sys.argv[1])
output_file = result_root / "all_metrics.csv"

result_files = sorted(
    (result_root / "mc_dropout").glob("*.csv")
)
result_files += sorted(
    (result_root / "bayes_svc").glob("*.csv")
)

if not result_files:
    raise RuntimeError(
        f"No result files were found under {result_root}."
    )

rows = []

for filename in result_files:
    with filename.open("r", newline="") as file:
        rows.extend(csv.DictReader(file))

if not rows:
    raise RuntimeError(
        "Result files were found, but they contained no rows."
    )

primary_columns = [
    "method",
    "scenario",
    "scenario_name",
    "n",
    "p",
    "replicate",
    "mse_beta_w",
    "mse_y",
    "beta_coverage",
    "beta_width",
    "w_coverage",
    "w_width",
    "runtime_minutes",
]

all_columns = set()

for row in rows:
    all_columns.update(row.keys())

additional_columns = sorted(
    all_columns - set(primary_columns)
)

fieldnames = primary_columns + additional_columns

with output_file.open("w", newline="") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
        extrasaction="ignore",
    )

    writer.writeheader()

    for row in rows:
        writer.writerow(
            {
                column: row.get(column, "")
                for column in fieldnames
            }
        )

print(f"Combined {len(rows)} metric rows.")
print(f"Saved combined metrics to: {output_file}")
PY

echo
echo "============================================================"
echo "Option 3 simulation completed."
echo "End time: $(date)"
echo "Combined results: ${RESULT_DIR}/all_metrics.csv"
echo "============================================================"
