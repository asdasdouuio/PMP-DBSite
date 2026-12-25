# PMP-DBSite: Pre-trained Language Model and Message Passing Neural Network for Protein-DNA Binding Site Prediction

Official PyTorch implementation of **PMP-DBSite**, a decoupled global-local framework that integrates a pre-trained protein language model (ESM-2) with a coordinate-update-free geometry-aware message passing neural network (MPNN) for protein-DNA binding residue prediction.

## Architecture Overview

1. **Global Sequence Context**: Residue embeddings from `esm2_t36_3B_UR50D` (2560-D) are projected to 1024-D and refined by a 2-layer Transformer encoder (8 attention heads, GELU, dropout 0.3) to capture long-range sequence dependencies.
2. **Spatial Graph Construction**: Side-chain centers of mass (SC-CoM) computed from ESMFold-predicted 3D structures are connected under both K-nearest neighbor (`K = 15`) and spatial distance cutoff (`D_c = 10.0 A`) constraints, parameterized by dual-scale sequential and spatial decay kernels (`tau_seq = 10`, `tau_spat = 10`).
3. **Coordinate-Update-Free MPNN**: Two geometry-aware MPNN layers (512-D) aggregate local 3D structural neighborhoods without coordinate updates, preserving SE(3) invariance.
4. **Cross-Modal Skip Fusion & Classifier**: The 512-D geometric features are concatenated with the original 2560-D ESM-2 embeddings (3072-D) and passed to a 3-layer MLP trained with positively weighted Focal Loss (`alpha = 5.0`, `gamma = 2.0`).

## Repository Structure

```text
PMP-DBSite/
├── clape/
│   ├── __init__.py
│   └── model.py                         # StructuralEGNN (Transformer followed by coordinate-update-free MPNN)
├── model/
│   └── model.py                         # Mirror of StructuralEGNN for standalone imports
├── create_esm2.py                       # ESM-2 (esm2_t36_3B_UR50D) residue embedding extraction
├── create_esmfold.py                    # ESMFold 3D structure prediction
├── train_egnn.py                        # 5-fold cross-validation training on TR573
├── va-all.py                            # 5-fold soft-voting ensemble evaluation on TE129 / TE181
├── validate.py                          # Single-checkpoint evaluation script
├── data/                                # Lightweight example proteins (full datasets in Releases)
│   ├── TR-573/
│   ├── val-129/
│   └── val-181/
├── revision_experiments/                # Sensitivity, architecture ordering, and global FP/FN scripts
│   ├── README.md
│   ├── common.py
│   ├── exp1_tau_sensitivity.py          # Dual-scale decay kernel (tau_seq, tau_spat) sensitivity analysis
│   ├── exp2_reversed_arch.py            # Architectural ordering ablation (MPNN-then-Transformer)
│   ├── exp3_fp_fn_distribution.py       # Full test-set per-protein FP/FN distribution analysis
│   ├── plot_all_figures_600dpi.py       # Publication-ready 600 DPI figure generator
│   ├── run_all_revision.sh
│   └── results/                         # Summary CSV tables for all revision experiments
├── requirements.txt
└── README.md
```

## Environment Setup

```bash
conda create -n pmp_dbsite python=3.10 -y
conda activate pmp_dbsite
pip install -r requirements.txt
```

## Datasets and Pre-trained 5-Fold Weights

The benchmark datasets (`TR573`, `TE129`, and `TE181`) follow the directory structure below:
- `dist_files/<id>.dist`: sequence header and residue distance profile
- `pdb_files/<id>.pdb`: ESMFold-predicted 3D structure (for SC-CoM coordinate extraction)
- `esm2_features/<id>.npy`: per-residue embeddings from `esm2_t36_3B_UR50D` (layer 36, shape `[L, 2560]`)
- `labels/<id>.txt`: binary binding-site labels (`0`/`1`, length `L`)

- Lightweight sample data (one protein per split) is included in `data/` for quick format verification.
- The complete benchmark files (`pdb_files`, `dist_files`, `labels` for TR573/TE129/TE181) and the trained 5-fold ensemble weights (`esm2_full_K15_seed_2025/fold_1..5/best_model.pth`) are hosted in the GitHub Releases page of this repository:
  **https://github.com/asdasdouuio/PMP-DBSite/releases**
- Pre-residue ESM-2 embeddings (`esm2_features/*.npy`) can be extracted directly from the sequences using `create_esm2.py` (and 3D structures via `create_esmfold.py` if starting from raw FASTA sequences).

## Usage

### 1. Training (5-Fold Cross-Validation on TR573)

```bash
python train_egnn.py     --data_dir ./data/train-573     --epochs 35     --batch_size 4     --k_neighbors 15     --drop_edge_rate 0.15     --seeds 2025     --device cuda:0
```

Ablation variants can be trained by toggling `--no_transformer` and/or `--no_egnn`.

### 2. Ensemble Evaluation on TE129 and TE181

```bash
# 5-fold soft-voting ensemble evaluation on TE129
python va-all.py     --checkpoints_dir ./esm2_full_K15_seed_2025     --data_dir ./data/val-129     --device cuda:0

# 5-fold soft-voting ensemble evaluation on TE181
python va-all.py     --checkpoints_dir ./esm2_full_K15_seed_2025     --data_dir ./data/val-181     --device cuda:0
```

### 3. Single-Checkpoint Evaluation

```bash
python validate.py     --model_path ./esm2_full_K15_seed_2025/fold_1/best_model.pth     --data_dir ./data/val-129     --device cuda:0
```

### 4. Sensitivity, Architectural Ordering, and Global Error Analyses

```bash
bash revision_experiments/run_all_revision.sh
```

See `revision_experiments/README.md` for standalone scripts and summary CSV tables in `revision_experiments/results/`.

## Citation

If you find PMP-DBSite useful in your research, please cite:

```bibtex
@article{liu2026pmpdbsite,
  title={PMP-DBSite: Pre-trained Language Model and Message Passing Neural Network for Protein-DNA Binding Site Prediction},
  author={Liu, Ying and Wei, Cixuan and Deng, Yu and Xiao, Qiu},
  year={2026}
}
```
