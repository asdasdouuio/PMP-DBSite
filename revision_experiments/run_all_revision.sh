#!/usr/bin/env bash
set -euo pipefail

# Run from PMP-DBSite project root on a GPU node, e.g.:
#   cd /202570294478/PMP-DBSite
#   bash revision_experiments/run_all_revision.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export NUMEXPR_NUM_THREADS=4
export PYTHONUNBUFFERED=1

DEVICE="${DEVICE:-cuda:0}"
SEEDS="${SEEDS:-1 42 1024 2024 3407}"
EPOCHS="${EPOCHS:-35}"
if [ -z "${PYTHON_BIN:-}" ]; then
    if [ -x "/opt/conda/envs/myenv/bin/python" ]; then
        PYTHON_BIN="/opt/conda/envs/myenv/bin/python"
    else
        PYTHON_BIN="python"
    fi
fi

echo "============================================================"
echo "PMP-DBSite Revision Experiments Runner (Accelerated)"
echo "Project Dir : ${PROJECT_DIR}"
echo "Python      : ${PYTHON_BIN}"
echo "Device      : ${DEVICE}"
echo "OMP Threads : ${OMP_NUM_THREADS}"
echo "Seeds       : ${SEEDS}"
echo "Epochs      : ${EPOCHS}"
echo "============================================================"

# 1) Reviewer Comment #1: Dual-Scale Decay Kernel Sensitivity Analysis (Dc=10.0 A, K=15)
echo "[Step 1/3] Running Exp 1: tau_seq & tau_spat sensitivity analysis..."
"${PYTHON_BIN}" -u revision_experiments/exp1_tau_sensitivity.py \
    --distance_threshold 10.0 \
    --k_neighbors 15 \
    --tau_seq_list 2 5 10 15 20 \
    --tau_spat_list 4 6 8 10 12 16 \
    --seeds ${SEEDS} \
    --epochs ${EPOCHS} \
    --device "${DEVICE}" \
    --skip_completed

# 2) Reviewer Comment #2: Reversed Architecture (MPNN -> Transformer) vs Forward (Transformer -> MPNN)
# Reuses Exp 1's (tau_seq=10, tau_spat=10) forward checkpoints automatically if seeds match!
echo "[Step 2/3] Running Exp 2: Reversed Architecture (MPNN -> Transformer) ablation..."
"${PYTHON_BIN}" -u revision_experiments/exp2_reversed_arch.py \
    --arch both \
    --forward_ckpt_root revision_experiments/outputs/exp1_tau_sensitivity/checkpoints/tseq_10_tspat_10 \
    --distance_threshold 10.0 \
    --k_neighbors 15 \
    --tau_seq 10.0 \
    --tau_spat 10.0 \
    --seeds ${SEEDS} \
    --epochs ${EPOCHS} \
    --device "${DEVICE}" \
    --skip_completed

# 3) Reviewer Comment #3: Global FP & FN Distribution across TE129 and TE181
# Replace CKPT_DIR with your original Table II 5-fold checkpoint directory if available!
CKPT_DIR="${CKPT_DIR:-revision_experiments/outputs/exp1_tau_sensitivity/checkpoints/tseq_10_tspat_10/seed_1}"
echo "[Step 3/3] Running Exp 3: Global FP/FN distribution using ${CKPT_DIR}..."
"${PYTHON_BIN}" -u revision_experiments/exp3_fp_fn_distribution.py \
    --checkpoints_dir "${CKPT_DIR}" \
    --distance_threshold 10.0 \
    --k_neighbors 15 \
    --tau_seq 10.0 \
    --tau_spat 10.0 \
    --device "${DEVICE}"

echo "All revision experiments finished! Outputs saved in revision_experiments/outputs/"
