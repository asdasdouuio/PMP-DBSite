# PMP-DBSite: Pre-trained Language Model and Message Passing Neural Network for Protein-DNA Binding Site Prediction

Official PyTorch implementation of **PMP-DBSite**, a decoupled global-local framework that integrates a pre-trained protein language model (ESM-2) with a coordinate-update-free geometry-aware message passing neural network (MPNN) for protein-DNA binding residue prediction.

## Repository Structure

```text
PMP-DBSite/
├── clape/
│   ├── __init__.py
│   └── model.py                # StructuralEGNN (Transformer followed by coordinate-update-free MPNN)
├── model/
│   └── model.py                # Standalone copy of StructuralEGNN
├── create_esm2.py              # ESM-2 (esm2_t36_3B_UR50D) residue embedding extraction
├── create_esmfold.py           # ESMFold 3D structure prediction
├── train_egnn.py               # 5-fold cross-validation training script
├── va-all.py                   # 5-fold soft-voting ensemble evaluation script
├── validate.py                 # Single-checkpoint evaluation script
├── data/                       # Example data format (one sample per split)
│   ├── TR-573/
│   ├── val-129/
│   └── val-181/
├── requirements.txt
└── README.md
```

## Environment Setup

```bash
conda create -n pmp_dbsite python=3.10 -y
conda activate pmp_dbsite
pip install -r requirements.txt
```

## Data Preparation

Each dataset split (`train-573`, `val-129`, `val-181`) follows the structure below:
- `dist_files/<id>.dist`: sequence header and residue distance file
- `pdb_files/<id>.pdb`: ESMFold-predicted 3D structure (used to compute side-chain centers of mass, SC-CoM)
- `esm2_features/<id>.npy`: per-residue embeddings from `esm2_t36_3B_UR50D` (layer 36, shape `[L, 2560]`)
- `labels/<id>.txt`: binary binding-site annotations (`0`/`1`, length `L`)

Lightweight format examples are provided in `data/`. Residue embeddings and predicted structures can be generated from protein sequences using `create_esm2.py` and `create_esmfold.py`. Pre-trained 5-fold model weights and full benchmark files are hosted in the [Releases](https://github.com/asdasdouuio/PMP-DBSite/releases) section.

## Usage

### 1. Training (5-Fold Cross-Validation)

```bash
python train_egnn.py \
    --data_dir ./data/train-573 \
    --epochs 35 \
    --batch_size 4 \
    --k_neighbors 15 \
    --drop_edge_rate 0.15 \
    --seeds 2025 \
    --device cuda:0
```

Ablation variants can be trained with `--no_transformer` and/or `--no_egnn`.

### 2. Ensemble Evaluation (5-Fold Soft Voting)

```bash
# Evaluate on TE129
python va-all.py \
    --checkpoints_dir ./esm2_full_K15_seed_2025 \
    --data_dir ./data/val-129 \
    --device cuda:0

# Evaluate on TE181
python va-all.py \
    --checkpoints_dir ./esm2_full_K15_seed_2025 \
    --data_dir ./data/val-181 \
    --device cuda:0
```

### 3. Single-Checkpoint Evaluation

```bash
python validate.py \
    --model_path ./esm2_full_K15_seed_2025/fold_1/best_model.pth \
    --data_dir ./data/val-129 \
    --device cuda:0
```
