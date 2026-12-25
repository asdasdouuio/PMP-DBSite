#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared utilities for PMP-DBSite revision experiments.
- Keeps original train_egnn.py, validate.py, va-all.py, and clape/model.py untouched.
- Enforces paper-consistent graph cutoff D_c = 10.0 A and K = 15 by default.
- Decouples tau_seq and tau_spat from distance_threshold for strict sensitivity analysis.
- Pre-caches PDB side-chain CoM coordinates & K-NN edge geometry for fast multi-seed runs.
"""
import os
import sys
import glob
import random
import inspect
import importlib.util
import warnings
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    precision_recall_curve,
    matthews_corrcoef,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    confusion_matrix,
)
from tqdm import tqdm

warnings.filterwarnings("ignore")

# Prevent OpenMP / MKL / PyTorch CPU thread thrashing inside 4-CPU containers on 128-core hosts
_CPU_THREADS = max(1, min(4, int(os.environ.get("OMP_NUM_THREADS", "4"))))
torch.set_num_threads(_CPU_THREADS)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

# Load clape/model.py directly without triggering clape/__init__.py
# (avoids unrelated dependencies like transformers/requests/Bio when running in lean envs)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

_MODEL_PATH = os.path.join(PROJECT_ROOT, "clape", "model.py")
_spec = importlib.util.spec_from_file_location("pmp_clape_model", _MODEL_PATH)
_clape_model_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_clape_model_mod)
StructuralEGNN = _clape_model_mod.StructuralEGNN
EGNNLayer = _clape_model_mod.EGNNLayer

BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
ATOMIC_MASSES = {
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "S": 32.06,
    "P": 30.974,
    "SE": 78.971,
    "F": 18.998,
    "CL": 35.45,
    "BR": 79.904,
    "I": 126.904,
}


def safe_torch_load(path: str, map_location="cpu"):
    """Compatible torch.load across PyTorch 1.x and 2.6+."""
    if "weights_only" in inspect.signature(torch.load).parameters:
        return torch.load(path, map_location=map_location, weights_only=False)
    return torch.load(path, map_location=map_location)


def set_seed(seed: int = 1) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def _extract_sc_com_biopython(pdb_path: str, expected_chain_id: str):
    from Bio.PDB import PDBParser

    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)
    model = structure[0]
    chain = (
        model[expected_chain_id]
        if expected_chain_id in model
        else next(iter(model.get_chains()), None)
    )
    if chain is None:
        return np.zeros((0, 3), dtype=np.float32)

    coordinates = []
    for residue in chain:
        if residue.get_id()[0] != " ":
            continue
        sc_mass = 0.0
        sc_com = np.zeros(3, dtype=np.float64)
        for atom in residue:
            name = atom.get_name()
            if name not in BACKBONE_ATOMS and atom.element != "H":
                mass = float(atom.mass) if hasattr(atom, "mass") else 12.0
                sc_com += atom.get_coord() * mass
                sc_mass += mass
        if sc_mass > 0:
            coordinates.append(sc_com / sc_mass)
        elif "CA" in residue:
            coordinates.append(residue["CA"].get_coord())
    return np.asarray(coordinates, dtype=np.float32)


def _extract_sc_com_fallback(pdb_path: str, expected_chain_id: str):
    """Pure-Python PDB parser fallback when Biopython is unavailable."""
    chains = {}
    with open(pdb_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("ENDMDL") and chains:
                break
            if not line.startswith("ATOM  "):
                continue
            atom_name = line[12:16].strip()
            alt_loc = line[16:17].strip()
            if alt_loc not in ("", "A", "1"):
                continue
            chain_id = line[21:22].strip() or "A"
            res_key = (line[22:26].strip(), line[26:27].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            element = line[76:78].strip().upper()
            if not element:
                element = "".join(ch for ch in atom_name if ch.isalpha())[:1].upper()
            chains.setdefault(chain_id, {}).setdefault(res_key, []).append(
                (atom_name, element, np.array([x, y, z], dtype=np.float64))
            )

    if not chains:
        return np.zeros((0, 3), dtype=np.float32)
    target_chain = (
        chains[expected_chain_id]
        if expected_chain_id in chains
        else next(iter(chains.values()))
    )
    coordinates = []
    for atoms in target_chain.values():
        sc_mass = 0.0
        sc_com = np.zeros(3, dtype=np.float64)
        ca_coord = None
        for atom_name, element, coord in atoms:
            if atom_name == "CA":
                ca_coord = coord
            if atom_name not in BACKBONE_ATOMS and element != "H":
                mass = ATOMIC_MASSES.get(element, 12.0)
                sc_com += coord * mass
                sc_mass += mass
        if sc_mass > 0:
            coordinates.append(sc_com / sc_mass)
        elif ca_coord is not None:
            coordinates.append(ca_coord)
    return np.asarray(coordinates, dtype=np.float32)


def extract_sc_com_coordinates(pdb_path: str, file_id: str) -> np.ndarray:
    expected_chain_id = file_id.split("_")[1] if "_" in file_id else "A"
    try:
        return _extract_sc_com_biopython(pdb_path, expected_chain_id)
    except ImportError:
        return _extract_sc_com_fallback(pdb_path, expected_chain_id)


def build_knn_geometry(coords: np.ndarray, distance_threshold: float = 10.0, k_neighbors: int = 15):
    """
    Build directed K-NN + spatial cutoff edges and store raw distances so that
    tau_seq and tau_spat can be varied without re-parsing PDBs or changing graph topology.
    """
    n_nodes = coords.shape[0]
    if n_nodes <= 1:
        return (
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
        )

    dist_matrix = squareform(pdist(coords))
    np.fill_diagonal(dist_matrix, np.inf)

    k_eff = min(k_neighbors, n_nodes - 1)
    k_nearest_idx = np.argsort(dist_matrix, axis=1)[:, :k_eff]
    rows = np.repeat(np.arange(n_nodes, dtype=np.int64), k_eff)
    cols = k_nearest_idx.astype(np.int64).flatten()
    distances = dist_matrix[rows, cols]

    valid_mask = distances <= distance_threshold
    return (
        rows[valid_mask],
        cols[valid_mask],
        distances[valid_mask].astype(np.float32),
    )


def load_or_build_structure_cache(
    data_dir: str,
    distance_threshold: float = 10.0,
    k_neighbors: int = 15,
    pdb_subdir: str = "pdb_files",
    dist_subdir: str = "dist_files",
    cache_dir: str = None,
    verbose: bool = True,
):
    """
    Pre-parse and cache (file_id, seq_len, coordinates, edge_rows, edge_cols, edge_dists, labels)
    for a dataset split. Deterministic sorted file_id ordering ensures reproducible K-Fold splits.
    """
    split_name = os.path.basename(os.path.normpath(data_dir))
    cache_path = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(
            cache_dir, f"struct_cache_{split_name}_Dc{distance_threshold:g}_K{k_neighbors}.pt"
        )
        if os.path.exists(cache_path):
            if verbose:
                print(f"[Cache] Loading cached structures from {cache_path}")
            return safe_torch_load(cache_path, map_location="cpu")

    dist_dir = os.path.join(data_dir, dist_subdir)
    pdb_dir = os.path.join(data_dir, pdb_subdir)
    label_dir = os.path.join(data_dir, "labels")
    esm2_dir = os.path.join(data_dir, "esm2_features")

    raw_ids = sorted(
        os.path.splitext(f)[0] for f in os.listdir(dist_dir) if f.endswith(".dist")
    )

    records = []
    skipped = []
    iterator = tqdm(raw_ids, desc=f"Parsing {split_name} structures") if verbose else raw_ids
    for fid in iterator:
        dist_path = os.path.join(dist_dir, f"{fid}.dist")
        pdb_path = os.path.join(pdb_dir, f"{fid}.pdb")
        esm2_path = os.path.join(esm2_dir, f"{fid}.npy")
        label_path = os.path.join(label_dir, f"{fid}.txt")
        if not (os.path.exists(pdb_path) and os.path.exists(esm2_path) and os.path.exists(label_path)):
            skipped.append(fid)
            continue

        with open(dist_path, "r", encoding="utf-8") as f:
            sequence = f.read().strip().split("\n")[0]
        seq_len = len(sequence)

        coords = extract_sc_com_coordinates(pdb_path, fid)[:seq_len]
        edge_rows, edge_cols, edge_dists = build_knn_geometry(
            coords, distance_threshold=distance_threshold, k_neighbors=k_neighbors
        )

        if len(coords) < seq_len:
            pad_len = seq_len - len(coords)
            coords = np.concatenate(
                [coords, np.full((pad_len, 3), 1e6, dtype=np.float32)], axis=0
            )

        with open(label_path, "r", encoding="utf-8") as f:
            label_str = f.read().strip()[:seq_len]
        labels = np.array([int(c) for c in label_str], dtype=np.float32)

        records.append(
            {
                "file_id": fid,
                "seq_len": seq_len,
                "coordinates": coords.astype(np.float32),
                "edge_rows": edge_rows,
                "edge_cols": edge_cols,
                "edge_dists": edge_dists,
                "labels": labels,
            }
        )

    if verbose:
        print(
            f"[Dataset] {split_name}: loaded {len(records)}/{len(raw_ids)} proteins "
            f"(Dc={distance_threshold} A, K={k_neighbors}, skipped={len(skipped)})."
        )
        if skipped:
            print(f"    Skipped IDs: {skipped}")

    if cache_path is not None:
        torch.save(records, cache_path)
        if verbose:
            print(f"[Cache] Saved structure cache to {cache_path}")

    return records


def preload_esm2_features(records, esm2_dir: str, verbose: bool = True):
    """Preload ESM-2 .npy features into RAM once as zero-copy torch.FloatTensors."""
    esm2_cache = {}
    iterator = tqdm(records, desc=f"Preloading ESM-2 ({os.path.basename(os.path.dirname(esm2_dir))})") if verbose else records
    for rec in iterator:
        fid = rec["file_id"]
        seq_len = rec["seq_len"]
        arr = np.load(os.path.join(esm2_dir, f"{fid}.npy"))[:seq_len]
        esm2_cache[fid] = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    return esm2_cache


class CachedProteinGraphDataset(Dataset):
    """
    Dataset with decoupled dual-scale decay kernels:
        E_spat(i, j) = exp(-d_ij / tau_spat)
        E_seq(i, j)  = exp(-|i - j| / tau_seq)
    Precomputes tensors & edge attributes once in __init__ for zero-overhead __getitem__.
    Column order [spatial_attr, seq_attr] matches train_egnn.py and va-all.py exactly.
    """

    def __init__(
        self,
        records,
        esm2_dir: str,
        esm2_cache: dict = None,
        tau_seq: float = 10.0,
        tau_spat: float = 10.0,
        is_train: bool = False,
        drop_edge_rate: float = 0.15,
    ):
        self.records = records
        self.esm2_dir = esm2_dir
        self.esm2_cache = esm2_cache
        self.tau_seq = float(tau_seq)
        self.tau_spat = float(tau_spat)
        self.is_train = is_train
        self.drop_edge_rate = float(drop_edge_rate)

        # Precompute per-protein tensors & edge_attr ONCE for this (tau_seq, tau_spat)
        self._precomputed = []
        for rec in records:
            rows = rec["edge_rows"]
            cols = rec["edge_cols"]
            dists = rec["edge_dists"]
            if len(rows) == 0:
                edges = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0, 2), dtype=torch.float32)
            else:
                spatial_attr = np.exp(-dists / self.tau_spat)
                seq_attr = np.exp(-np.abs(rows - cols) / self.tau_seq)
                edges = torch.from_numpy(np.stack([rows, cols], axis=0).astype(np.int64))
                edge_attr = torch.from_numpy(
                    np.stack([spatial_attr, seq_attr], axis=1).astype(np.float32)
                )
            self._precomputed.append(
                {
                    "file_id": rec["file_id"],
                    "seq_len": rec["seq_len"],
                    "coordinates": torch.from_numpy(np.ascontiguousarray(rec["coordinates"], dtype=np.float32)),
                    "edges": edges,
                    "edge_attr": edge_attr,
                    "labels": torch.from_numpy(np.ascontiguousarray(rec["labels"], dtype=np.float32)),
                }
            )

    def __len__(self):
        return len(self._precomputed)

    def __getitem__(self, idx):
        item = self._precomputed[idx]
        fid = item["file_id"]
        seq_len = item["seq_len"]
        edges = item["edges"]
        edge_attr = item["edge_attr"]

        if self.is_train and self.drop_edge_rate > 0.0 and edges.shape[1] > 0:
            keep_mask = torch.rand(edges.shape[1]) > self.drop_edge_rate
            edges = edges[:, keep_mask]
            edge_attr = edge_attr[keep_mask, :]

        if self.esm2_cache is not None:
            seq_features = self.esm2_cache[fid]
        else:
            arr = np.load(os.path.join(self.esm2_dir, f"{fid}.npy"))[:seq_len]
            seq_features = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))

        return {
            "file_id": fid,
            "coordinates": item["coordinates"],
            "edges": edges,
            "edge_attr": edge_attr,
            "seq_features": seq_features,
            "labels": item["labels"],
            "seq_len": seq_len,
        }


def collate_fn(batch):
    batch_size = len(batch)
    max_seq_len = max(item["seq_len"] for item in batch)
    embedding_dim = batch[0]["seq_features"].shape[1]

    seq_features_batched = torch.zeros(batch_size, max_seq_len, embedding_dim, dtype=torch.float32)
    all_coords, all_labels, all_edges, all_edge_attrs = [], [], [], []

    for i, item in enumerate(batch):
        seq_len = item["seq_len"]
        coords = item["coordinates"]
        if seq_len < max_seq_len:
            pad_coords = torch.full((max_seq_len - seq_len, 3), 1e6, dtype=torch.float32)
            coords = torch.cat([coords, pad_coords], dim=0)
        all_coords.append(coords)
        all_labels.append(item["labels"])

        offset = i * max_seq_len
        if item["edges"].shape[1] > 0:
            all_edges.append(item["edges"] + offset)
            all_edge_attrs.append(item["edge_attr"])

        feat = item["seq_features"]
        if seq_len < max_seq_len:
            feat = torch.cat(
                [feat, torch.zeros(max_seq_len - seq_len, embedding_dim, dtype=torch.float32)],
                dim=0,
            )
        seq_features_batched[i] = feat

    if all_edges:
        batched_edges = torch.cat(all_edges, dim=1)
        batched_edge_attrs = torch.cat(all_edge_attrs, dim=0)
    else:
        batched_edges = torch.empty((2, 0), dtype=torch.long)
        batched_edge_attrs = torch.empty((0, 2), dtype=torch.float32)

    coordinates = torch.stack(all_coords, dim=0).reshape(-1, 3)
    labels = torch.nn.utils.rnn.pad_sequence(all_labels, batch_first=True, padding_value=-1)

    return {
        "file_ids": [item["file_id"] for item in batch],
        "seq_lens": [item["seq_len"] for item in batch],
        "seq_features": seq_features_batched,
        "structural_input": {
            "coordinates": coordinates,
            "edges": batched_edges,
            "edge_attr": batched_edge_attrs,
            "batch_size": batch_size,
            "mask": labels != -1,
        },
        "labels": labels,
    }


class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0, pos_weight: float = 5.0):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        pos_weight_tensor = torch.tensor([self.pos_weight], device=inputs.device, dtype=inputs.dtype)
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction="none", pos_weight=pos_weight_tensor
        )
        p = torch.sigmoid(inputs)
        p_t = p * targets + (1.0 - p) * (1.0 - targets)
        focal_weight = (1.0 - p_t) ** self.gamma
        return (focal_weight * bce_loss).mean()


def find_optimal_threshold(labels: np.ndarray, probs: np.ndarray):
    if len(np.unique(labels)) < 2:
        return 0.5, 0.0
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    precision = precision[:-1]
    recall = recall[:-1]
    f1_scores = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) != 0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def compute_metrics_at_threshold(labels: np.ndarray, probs: np.ndarray, threshold: float):
    preds = (probs > threshold).astype(int)
    labels_int = labels.astype(int)
    tn, fp, fn, tp = confusion_matrix(labels_int, preds, labels=[0, 1]).ravel()
    spe = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    rec = recall_score(labels_int, preds, zero_division=0)
    pre = precision_score(labels_int, preds, zero_division=0)
    f1 = f1_score(labels_int, preds, zero_division=0)
    mcc = matthews_corrcoef(labels_int, preds) if len(np.unique(labels_int)) > 1 else 0.0
    acc = accuracy_score(labels_int, preds)
    return {
        "Threshold": float(threshold),
        "Spe": float(spe),
        "Rec": float(rec),
        "Pre": float(pre),
        "F1": float(f1),
        "MCC": float(mcc),
        "Acc": float(acc),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    }


def train_one_epoch(model, dataloader, criterion, optimizer, device, accumulation_steps: int = 8, use_bf16: bool = False):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    for batch_idx, batch in enumerate(dataloader):
        seq_features = batch["seq_features"].to(device, non_blocking=True)
        structural_input = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch["structural_input"].items()
        }
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = model(seq_features, structural_input)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

        mask = labels >= 0
        valid_labels = labels[mask].float()
        valid_logits = outputs.reshape(-1)[mask.flatten()].float()

        loss = criterion(valid_logits, valid_labels)
        total_loss += float(loss.item())

        (loss / accumulation_steps).backward()

        if (batch_idx + 1) % accumulation_steps == 0 or (batch_idx + 1) == len(dataloader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return total_loss / max(len(dataloader), 1)


@torch.no_grad()
def evaluate_single_model(model, dataloader, criterion, device, compute_threshold_metrics: bool = False, use_bf16: bool = False):
    model.eval()
    total_loss = 0.0
    all_probs, all_labels = [], []
    amp_enabled = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    for batch in dataloader:
        seq_features = batch["seq_features"].to(device, non_blocking=True)
        structural_input = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch["structural_input"].items()
        }
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
            outputs = model(seq_features, structural_input)
            if isinstance(outputs, tuple):
                outputs = outputs[0]

        mask = labels >= 0
        valid_labels = labels[mask].float()
        valid_logits = outputs.reshape(-1)[mask.flatten()].float()

        loss = criterion(valid_logits, valid_labels)
        total_loss += float(loss.item())

        probs = torch.sigmoid(valid_logits)
        all_probs.append(probs.cpu().numpy())
        all_labels.append(valid_labels.cpu().numpy())

    all_probs = np.concatenate(all_probs)
    all_labels = np.concatenate(all_labels)

    if len(np.unique(all_labels)) > 1:
        auprc = float(average_precision_score(all_labels, all_probs))
        auc_roc = float(roc_auc_score(all_labels, all_probs))
        if compute_threshold_metrics:
            opt_th, _ = find_optimal_threshold(all_labels, all_probs)
            m_opt = compute_metrics_at_threshold(all_labels, all_probs, opt_th)
            m_05 = compute_metrics_at_threshold(all_labels, all_probs, 0.5)
        else:
            m_opt = {"Threshold": 0.5, "Spe": 0.0, "Rec": 0.0, "Pre": 0.0, "F1": 0.0, "MCC": 0.0, "Acc": 0.0}
            m_05 = {"F1": 0.0, "MCC": 0.0}
    else:
        auprc, auc_roc = 0.0, 0.0
        m_opt = {"Threshold": 0.5, "Spe": 0.0, "Rec": 0.0, "Pre": 0.0, "F1": 0.0, "MCC": 0.0, "Acc": 0.0}
        m_05 = {"F1": 0.0, "MCC": 0.0}

    metrics = {
        "Loss": total_loss / max(len(dataloader), 1),
        "AUPRC": auprc,
        "AUC": auc_roc,
        "Threshold": m_opt["Threshold"],
        "Spe": m_opt["Spe"],
        "Rec": m_opt["Rec"],
        "Pre": m_opt["Pre"],
        "F1": m_opt["F1"],
        "MCC": m_opt["MCC"],
        "Acc": m_opt["Acc"],
        "F1_05": m_05["F1"],
        "MCC_05": m_05["MCC"],
    }
    return metrics


@torch.no_grad()
def evaluate_ensemble(models, dataloader, device, fixed_threshold: float = None):
    """
    Soft-voting 5-fold ensemble evaluation (matching Section II.G and va-all.py).
    Returns global metrics (at Optimal F1 Threshold, plus fixed threshold if requested),
    raw concatenated (labels, probs), and per-protein probability/label dictionary.
    """
    for m in models:
        m.eval()

    per_protein_probs = {}
    per_protein_labels = {}
    ordered_ids = []

    for batch in dataloader:
        file_ids = batch["file_ids"]
        seq_features = batch["seq_features"].to(device, non_blocking=True)
        structural_input = {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch["structural_input"].items()
        }
        labels = batch["labels"].to(device, non_blocking=True)

        # Forward each model ONCE per batch and average probabilities (Soft Voting)
        batch_probs_sum = None
        for model in models:
            outputs = model(seq_features, structural_input)
            logits = outputs[0] if isinstance(outputs, tuple) else outputs
            probs = torch.sigmoid(logits).squeeze(-1)
            batch_probs_sum = probs if batch_probs_sum is None else (batch_probs_sum + probs)
        batch_probs_avg = batch_probs_sum / len(models)

        for i, fid in enumerate(file_ids):
            mask_i = labels[i] >= 0
            valid_probs_i = batch_probs_avg[i][mask_i].cpu().numpy().astype(np.float64)
            valid_labels_i = labels[i][mask_i].cpu().numpy().astype(np.int64)
            per_protein_probs[fid] = valid_probs_i
            per_protein_labels[fid] = valid_labels_i
            ordered_ids.append(fid)

    all_probs = np.concatenate([per_protein_probs[fid] for fid in ordered_ids])
    all_labels = np.concatenate([per_protein_labels[fid] for fid in ordered_ids])

    auc_roc = float(roc_auc_score(all_labels, all_probs)) if len(np.unique(all_labels)) > 1 else 0.0
    auprc = float(average_precision_score(all_labels, all_probs)) if len(np.unique(all_labels)) > 1 else 0.0

    opt_threshold, _ = find_optimal_threshold(all_labels, all_probs)
    eval_threshold = opt_threshold if fixed_threshold is None else float(fixed_threshold)
    metrics_opt = compute_metrics_at_threshold(all_labels, all_probs, eval_threshold)
    metrics_opt["AUC"] = auc_roc
    metrics_opt["AUPRC"] = auprc
    metrics_opt["OptimalThreshold"] = opt_threshold

    metrics_05 = compute_metrics_at_threshold(all_labels, all_probs, 0.50)
    metrics_05["AUC"] = auc_roc
    metrics_05["AUPRC"] = auprc

    per_protein = {
        fid: {"probs": per_protein_probs[fid], "labels": per_protein_labels[fid]}
        for fid in ordered_ids
    }
    return {
        "metrics_opt": metrics_opt,
        "metrics_05": metrics_05,
        "all_labels": all_labels,
        "all_probs": all_probs,
        "per_protein": per_protein,
        "ordered_ids": ordered_ids,
    }


def load_structural_egnn_checkpoint(model_path: str, device, model_cls=StructuralEGNN, model_kwargs=None):
    """Load checkpoint with trans_to_hidden -> trans_to_egnn compatibility (matching va-all.py)."""
    checkpoint = safe_torch_load(model_path, map_location=device)
    default_cfg = {
        "hidden_nf": 512,
        "out_node_nf": 1,
        "egnn_layers": 2,
        "dropout_rate": 0.3,
        "input_seq_dim": 2560,
        "transformer_layers": 2,
        "transformer_dim": 1024,
        "return_features": False,
        "use_transformer": True,
        "use_egnn": True,
    }
    if model_kwargs:
        default_cfg.update(model_kwargs)

    sig_params = inspect.signature(model_cls.__init__).parameters.keys()
    filtered_kwargs = {k: v for k, v in default_cfg.items() if k in sig_params}
    filtered_kwargs["device"] = device

    model = model_cls(**filtered_kwargs).to(device)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )

    new_state_dict = {}
    for k, v in state_dict.items():
        if "trans_to_hidden" in k:
            k = k.replace("trans_to_hidden", "trans_to_egnn")
        new_state_dict[k] = v

    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    return model


def discover_fold_checkpoints(checkpoints_dir: str):
    """Discover fold_1..fold_5 checkpoints (or flat *.pth/*.pt/*.ckpt files) in checkpoints_dir."""
    paths = []
    for fold in range(1, 6):
        fold_dir = os.path.join(checkpoints_dir, f"fold_{fold}")
        if os.path.isdir(fold_dir):
            cand = sorted(
                glob.glob(os.path.join(fold_dir, "*.pt*"))
                + glob.glob(os.path.join(fold_dir, "*.ckpt"))
            )
            if cand:
                # Prefer best_model.pth if multiple exist
                best = [p for p in cand if "best" in os.path.basename(p).lower()]
                paths.append(best[0] if best else cand[0])
    if not paths and os.path.isdir(checkpoints_dir):
        paths = sorted(
            glob.glob(os.path.join(checkpoints_dir, "*.pt*"))
            + glob.glob(os.path.join(checkpoints_dir, "*.ckpt"))
        )
    return paths
