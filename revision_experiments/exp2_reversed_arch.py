#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reviewer #1 Comment 2: Architectural Order Ablation
Comparing:
  - Forward  (PMP-DBSite): Global Transformer (2 layers, 1024D) -> Local MPNN (2 layers, 512D)
  - Reversed (Local-First): Local MPNN (2 layers, 512D) -> Global Transformer (2 layers, 1024D)

Both architectures use:
  - Identical input (ESM-2 2560D + SC-CoM graph with Dc=10.0 A, K=15, tau_seq=10, tau_spat=10)
  - Identical coordinate-update-free EGNNLayer (from clape/model.py)
  - Identical 2-layer TransformerEncoder (d_model=1024, nhead=8, ffn=4096, GELU, dropout=0.3)
  - Identical cross-modal skip connection (concat([ESM-2 2560D, h 512D]) -> 3072D)
  - Identical 3-layer MLP classifier head (3072 -> 512 -> 128 -> 1)
  - Identical multi-seed 5-fold CV training & 5-fold Soft-Voting ensemble evaluation
"""
import os
import csv
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold
from scipy import stats

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    HAS_MATPLOTLIB = False

from common import (
    PROJECT_ROOT,
    StructuralEGNN,
    EGNNLayer,
    safe_torch_load,
    set_seed,
    load_or_build_structure_cache,
    preload_esm2_features,
    CachedProteinGraphDataset,
    collate_fn,
    FocalLoss,
    train_one_epoch,
    evaluate_single_model,
    evaluate_ensemble,
    load_structural_egnn_checkpoint,
)


class ReversedStructuralEGNN(nn.Module):
    """
    Reversed decoupled pipeline: Local MPNN first, followed by Global Transformer.
    Uses exact same EGNNLayer, TransformerEncoder hyperparameters, skip-connection,
    and classifier head as StructuralEGNN for a strictly controlled order comparison.
    """

    def __init__(
        self,
        hidden_nf: int = 512,
        out_node_nf: int = 1,
        device: str = "cpu",
        egnn_layers: int = 2,
        return_features: bool = False,
        dropout_rate: float = 0.3,
        input_seq_dim: int = 2560,
        transformer_layers: int = 2,
        transformer_dim: int = 1024,
        **kwargs,
    ):
        super().__init__()
        self.device = device
        self.hidden_nf = hidden_nf
        self.return_features = return_features

        # 1. Project PLM embedding to MPNN hidden space and apply Local MPNN first
        self.input_proj = nn.Sequential(
            nn.Linear(input_seq_dim, hidden_nf),
            nn.LayerNorm(hidden_nf),
        )
        self.egnn_layers_list = nn.ModuleList(
            [EGNNLayer(hidden_nf=hidden_nf, edge_attr_dim=2) for _ in range(egnn_layers)]
        )

        # 2. Lift local geometric features to Transformer dimension and apply Global Transformer
        self.egnn_to_trans = nn.Sequential(
            nn.Linear(hidden_nf, transformer_dim),
            nn.LayerNorm(transformer_dim),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=8,
            dim_feedforward=transformer_dim * 4,
            dropout=dropout_rate,
            batch_first=True,
            activation="gelu",
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=transformer_layers
        )
        self.trans_to_out = nn.Sequential(
            nn.Linear(transformer_dim, hidden_nf),
            nn.LayerNorm(hidden_nf),
        )

        # 3. Identical cross-modal skip-connection + MLP classifier
        classifier_in_dim = input_seq_dim + hidden_nf
        self.classifier = nn.Sequential(
            nn.Linear(classifier_in_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, out_node_nf),
        )

    def forward(self, seq_features, structural_input):
        mask = structural_input["mask"]
        batch_size, max_seq_len = mask.shape
        flat_seq_features = seq_features.view(batch_size * max_seq_len, -1)

        # Step 1: Local 3D geometric MPNN
        h = self.input_proj(seq_features).view(batch_size * max_seq_len, -1)
        coords = structural_input["coordinates"]
        edges = structural_input["edges"]
        edge_attr = structural_input["edge_attr"]
        for egnn_layer in self.egnn_layers_list:
            h = egnn_layer(h, edges, coords, edge_attr)

        # Zero-mask padded nodes before global self-attention
        h_local = h.view(batch_size, max_seq_len, self.hidden_nf) * mask.unsqueeze(-1).to(h.dtype)

        # Step 2: Global Transformer
        x_trans = self.egnn_to_trans(h_local)
        h_global = self.transformer_encoder(x_trans, src_key_padding_mask=~mask)
        h_out = self.trans_to_out(h_global).view(batch_size * max_seq_len, -1)

        # Step 3: Skip-connection fusion & classification
        concat_features = torch.cat([flat_seq_features, h_out], dim=-1)
        logits_flat = self.classifier(concat_features)
        logits = logits_flat.view(batch_size, max_seq_len, 1)
        out = torch.full((batch_size, max_seq_len, 1), -1e6, device=seq_features.device, dtype=logits.dtype)
        out[mask] = logits[mask]
        return out


def build_arch_model(arch_name: str, device):
    if arch_name == "forward":
        return StructuralEGNN(
            hidden_nf=512,
            out_node_nf=1,
            device=device,
            egnn_layers=2,
            return_features=False,
            dropout_rate=0.3,
            input_seq_dim=2560,
            transformer_layers=2,
            transformer_dim=1024,
            use_transformer=True,
            use_egnn=True,
        ).to(device)
    elif arch_name == "reversed":
        return ReversedStructuralEGNN(
            hidden_nf=512,
            out_node_nf=1,
            device=device,
            egnn_layers=2,
            return_features=False,
            dropout_rate=0.3,
            input_seq_dim=2560,
            transformer_layers=2,
            transformer_dim=1024,
        ).to(device)
    else:
        raise ValueError(f"Unknown arch_name: {arch_name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def write_rows_csv(rows, csv_path):
    if not rows:
        return
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_5fold_arch(
    arch_name,
    train_records,
    train_esm2_cache,
    train_esm2_dir,
    seed,
    save_seed_dir,
    args,
    device,
):
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_ckpts = []
    cv_auprcs, cv_aucs = [], []

    train_dataset = CachedProteinGraphDataset(
        train_records, train_esm2_dir, train_esm2_cache,
        tau_seq=args.tau_seq, tau_spat=args.tau_spat,
        is_train=True, drop_edge_rate=args.drop_edge_rate,
    )
    val_dataset = CachedProteinGraphDataset(
        train_records, train_esm2_dir, train_esm2_cache,
        tau_seq=args.tau_seq, tau_spat=args.tau_spat,
        is_train=False, drop_edge_rate=0.0,
    )
    num_workers = 0 if train_esm2_cache is not None else args.num_workers

    for fold, (train_idx, val_idx) in enumerate(kf.split(np.arange(len(train_records)))):
        set_seed(seed + fold)
        fold_dir = os.path.join(save_seed_dir, f"fold_{fold + 1}")
        os.makedirs(fold_dir, exist_ok=True)
        ckpt_path = os.path.join(fold_dir, "best_model.pth")

        if args.skip_completed and os.path.exists(ckpt_path):
            try:
                ckpt = safe_torch_load(ckpt_path, map_location="cpu")
                if "metrics" in ckpt:
                    print(
                        f"  [Skip] arch={arch_name} seed={seed} fold={fold+1} "
                        f"| Val AUPRC={ckpt['metrics']['AUPRC']:.4f}"
                    )
                    fold_ckpts.append(ckpt_path)
                    cv_auprcs.append(ckpt["metrics"]["AUPRC"])
                    cv_aucs.append(ckpt["metrics"]["AUC"])
                    continue
            except Exception as e:
                print(f"  [Warn] Reload failed for {ckpt_path} ({e}), retraining...")

        g = torch.Generator()
        g.manual_seed(seed + fold)
        train_loader = DataLoader(
            Subset(train_dataset, train_idx),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
            generator=g,
        )
        val_loader = DataLoader(
            Subset(val_dataset, val_idx),
            batch_size=args.eval_batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )

        model = build_arch_model(arch_name, device)
        criterion = FocalLoss(gamma=2.0, pos_weight=5.0)
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=1, eta_min=1e-6
        )

        best_auprc = -1.0
        best_metrics = None
        best_epoch = 0
        t0 = time.time()

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(
                model, train_loader, criterion, optimizer, device, accumulation_steps=args.accumulation_steps
            )
            val_metrics = evaluate_single_model(model, val_loader, criterion, device)
            scheduler.step()

            if val_metrics["AUPRC"] > best_auprc:
                best_auprc = val_metrics["AUPRC"]
                best_metrics = val_metrics.copy()
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "arch": arch_name,
                        "seed": seed,
                        "fold": fold + 1,
                        "distance_threshold": args.distance_threshold,
                        "tau_seq": args.tau_seq,
                        "tau_spat": args.tau_spat,
                        "model_state_dict": model.state_dict(),
                        "metrics": best_metrics,
                    },
                    ckpt_path,
                )

            if epoch % 10 == 0 or epoch == args.epochs:
                print(
                    f"    arch={arch_name} seed={seed} fold={fold+1} ep={epoch:02d}/{args.epochs} "
                    f"| tr_loss={train_loss:.4f} | val_AUPRC={val_metrics['AUPRC']:.4f} "
                    f"(best={best_auprc:.4f}@{best_epoch})"
                )

        print(
            f"  [Done] arch={arch_name} seed={seed} fold={fold+1} | "
            f"Best Val AUPRC={best_auprc:.4f}, AUC={best_metrics['AUC']:.4f} ({time.time()-t0:.1f}s)"
        )
        fold_ckpts.append(ckpt_path)
        cv_auprcs.append(best_metrics["AUPRC"])
        cv_aucs.append(best_metrics["AUC"])

    return fold_ckpts, {"CV_AUPRC": float(np.mean(cv_auprcs)), "CV_AUC": float(np.mean(cv_aucs))}


def aggregate_and_plot(per_seed_csv, out_dir):
    if not os.path.exists(per_seed_csv):
        return
    with open(per_seed_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    grouped = {}
    for r in rows:
        grouped.setdefault(r["arch"], []).append(r)

    metric_cols = [
        "CV_AUPRC", "CV_AUC",
        "TE129_AUPRC", "TE129_AUC", "TE129_Spe", "TE129_Rec", "TE129_Pre", "TE129_F1", "TE129_MCC",
        "TE181_AUPRC", "TE181_AUC", "TE181_Spe", "TE181_Rec", "TE181_Pre", "TE181_F1", "TE181_MCC",
    ]

    summary_rows = []
    for arch in ["forward", "reversed"]:
        if arch not in grouped:
            continue
        grp = grouped[arch]
        srow = {"arch": arch, "n_seeds": len(grp)}
        for col in metric_cols:
            vals = np.array([float(g[col]) for g in grp], dtype=np.float64)
            srow[f"{col}_mean"] = float(np.mean(vals))
            srow[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(srow)

    summary_csv = os.path.join(out_dir, "reversed_arch_summary.csv")
    write_rows_csv(summary_rows, summary_csv)
    print(f"\n[Saved] Architecture comparison summary -> {summary_csv}")

    # Paired statistical test if both forward & reversed have matching seeds
    stat_lines = []
    if "forward" in grouped and "reversed" in grouped:
        fwd_by_seed = {int(r["seed"]): r for r in grouped["forward"]}
        rev_by_seed = {int(r["seed"]): r for r in grouped["reversed"]}
        common_seeds = sorted(set(fwd_by_seed.keys()) & set(rev_by_seed.keys()))
        if len(common_seeds) >= 2:
            stat_lines.append(f"Paired comparison across {len(common_seeds)} common seeds {common_seeds}:")
            for col in ["TE129_AUPRC", "TE129_AUC", "TE129_F1", "TE129_MCC", "TE129_Pre", "TE181_AUPRC", "TE181_AUC", "TE181_F1", "TE181_MCC", "TE181_Pre"]:
                v_f = np.array([float(fwd_by_seed[s][col]) for s in common_seeds])
                v_r = np.array([float(rev_by_seed[s][col]) for s in common_seeds])
                diff = v_f - v_r
                t_stat, p_val = stats.ttest_rel(v_f, v_r)
                stat_lines.append(
                    f"  {col:12s}: Forward={v_f.mean():.4f}±{v_f.std(ddof=1):.4f} vs "
                    f"Reversed={v_r.mean():.4f}±{v_r.std(ddof=1):.4f} | "
                    f"Delta={diff.mean():+.4f} (paired t-test p={p_val:.4e})"
                )
            stat_path = os.path.join(out_dir, "paired_significance.txt")
            with open(stat_path, "w", encoding="utf-8") as sf:
                sf.write("\n".join(stat_lines) + "\n")
            print("\n" + "\n".join(stat_lines))

    if not HAS_MATPLOTLIB:
        print("[Warn] matplotlib is not installed; CSV & significance files saved, skipping figure plotting (run --plot_only once matplotlib is available).")
        return

    # Comparison Bar Chart
    if len(summary_rows) == 2:
        fwd = next(r for r in summary_rows if r["arch"] == "forward")
        rev = next(r for r in summary_rows if r["arch"] == "reversed")
        metrics = [("AUPRC", "PR-AUC"), ("AUC", "ROC-AUC"), ("Pre", "Precision"), ("F1", "F1"), ("MCC", "MCC")]

        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)
        x = np.arange(len(metrics))
        width = 0.35

        for ax, ds, title in [(axes[0], "TE129", "(A) TE129"), (axes[1], "TE181", "(B) TE181")]:
            f_means = [fwd[f"{ds}_{k}_mean"] for k, _ in metrics]
            f_stds = [fwd[f"{ds}_{k}_std"] for k, _ in metrics]
            r_means = [rev[f"{ds}_{k}_mean"] for k, _ in metrics]
            r_stds = [rev[f"{ds}_{k}_std"] for k, _ in metrics]

            b1 = ax.bar(x - width / 2, f_means, width, yerr=f_stds, capsize=3.5, label="Transformer → MPNN (PMP-DBSite)", color="#D62728", alpha=0.88)
            b2 = ax.bar(x + width / 2, r_means, width, yerr=r_stds, capsize=3.5, label="MPNN → Transformer (Reversed)", color="#4C72B0", alpha=0.88)

            for bars in (b1, b2):
                for bar in bars:
                    h = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

            ax.set_title(title, fontweight="bold")
            ax.set_xticks(x)
            ax.set_xticklabels([lbl for _, lbl in metrics])
            ax.set_ylabel("Score (Mean ± SD)")
            ax.set_ylim(0, 1.08)
            ax.grid(axis="y", linestyle=":", alpha=0.5)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(frameon=False, fontsize=8.5, loc="upper left")

        plt.tight_layout()
        png_path = os.path.join(out_dir, "fig_reversed_arch_comparison.png")
        pdf_path = os.path.join(out_dir, "fig_reversed_arch_comparison.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        print(f"[Saved] Architecture comparison figures -> {png_path} & {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description="Reversed Architecture (MPNN -> Transformer) Ablation (Comment #2)")
    parser.add_argument("--train_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "train-573"))
    parser.add_argument("--te129_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "val-129"))
    parser.add_argument("--te181_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "val-181"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "outputs", "exp2_reversed_arch"))
    parser.add_argument("--cache_dir", type=str, default=os.path.join(os.path.dirname(__file__), "outputs", "struct_cache"))
    parser.add_argument(
        "--forward_ckpt_root",
        type=str,
        default="",
        help="Optional directory containing seed_<id>/fold_<k>/best_model.pth from exp1 (tau=10,10) to reuse forward models",
    )

    parser.add_argument("--arch", type=str, choices=["both", "forward", "reversed"], default="both")
    parser.add_argument("--distance_threshold", type=float, default=10.0)
    parser.add_argument("--k_neighbors", type=int, default=15)
    parser.add_argument("--tau_seq", type=float, default=10.0)
    parser.add_argument("--tau_spat", type=float, default=10.0)

    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 42, 1024, 2024, 3407])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--accumulation_steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--drop_edge_rate", type=float, default=0.15)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--no_preload_esm2", action="store_true")
    parser.add_argument("--skip_completed", action="store_true", default=True)
    parser.add_argument("--no_skip_completed", action="store_false", dest="skip_completed")
    parser.add_argument("--plot_only", action="store_true")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    per_seed_csv = os.path.join(args.out_dir, "reversed_arch_per_seed.csv")

    if args.plot_only:
        aggregate_and_plot(per_seed_csv, args.out_dir)
        return

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    fwd_params = count_params(build_arch_model("forward", torch.device("cpu")))
    rev_params = count_params(build_arch_model("reversed", torch.device("cpu")))
    print("=" * 90)
    print(f"Exp 2: Architectural Order Comparison | Device={device} | Dc={args.distance_threshold} A")
    print(f"Parameter Count -> Forward (Trans->MPNN): {fwd_params:,} | Reversed (MPNN->Trans): {rev_params:,}")
    print(f"Arch={args.arch} | Seeds={args.seeds} | Epochs={args.epochs}")
    print("=" * 90)

    train_records = load_or_build_structure_cache(args.train_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir)
    te129_records = load_or_build_structure_cache(args.te129_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir)
    te181_records = load_or_build_structure_cache(args.te181_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir)

    train_esm2_dir = os.path.join(args.train_dir, "esm2_features")
    te129_esm2_dir = os.path.join(args.te129_dir, "esm2_features")
    te181_esm2_dir = os.path.join(args.te181_dir, "esm2_features")

    train_esm2_cache = None if args.no_preload_esm2 else preload_esm2_features(train_records, train_esm2_dir)
    te129_esm2_cache = None if args.no_preload_esm2 else preload_esm2_features(te129_records, te129_esm2_dir)
    te181_esm2_cache = None if args.no_preload_esm2 else preload_esm2_features(te181_records, te181_esm2_dir)

    num_workers = 0 if not args.no_preload_esm2 else args.num_workers
    te129_loader = DataLoader(
        CachedProteinGraphDataset(te129_records, te129_esm2_dir, te129_esm2_cache, args.tau_seq, args.tau_spat, False, 0.0),
        batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers,
    )
    te181_loader = DataLoader(
        CachedProteinGraphDataset(te181_records, te181_esm2_dir, te181_esm2_cache, args.tau_seq, args.tau_spat, False, 0.0),
        batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers,
    )

    existing_rows = {}
    if os.path.exists(per_seed_csv):
        with open(per_seed_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                existing_rows[(r["arch"], int(r["seed"]))] = r

    archs_to_run = ["forward", "reversed"] if args.arch == "both" else [args.arch]

    for arch_name in archs_to_run:
        model_cls = StructuralEGNN if arch_name == "forward" else ReversedStructuralEGNN
        for seed in args.seeds:
            if arch_name == "forward" and args.forward_ckpt_root:
                save_seed_dir = os.path.join(args.forward_ckpt_root, f"seed_{seed}")
            else:
                save_seed_dir = os.path.join(args.out_dir, "checkpoints", arch_name, f"seed_{seed}")
            os.makedirs(save_seed_dir, exist_ok=True)

            print(f"\n>>> Running arch={arch_name}, seed={seed} <<<")
            fold_ckpts, cv_summary = train_5fold_arch(
                arch_name, train_records, train_esm2_cache, train_esm2_dir,
                seed, save_seed_dir, args, device,
            )

            models = [load_structural_egnn_checkpoint(p, device, model_cls=model_cls) for p in fold_ckpts]
            res_129 = evaluate_ensemble(models, te129_loader, device)
            res_181 = evaluate_ensemble(models, te181_loader, device)
            del models
            if device.type == "cuda":
                torch.cuda.empty_cache()

            m129 = res_129["metrics_opt"]
            m181 = res_181["metrics_opt"]
            print(
                f"  [Ensemble Result] arch={arch_name} seed={seed} | "
                f"TE129: PR-AUC={m129['AUPRC']:.4f}, AUC={m129['AUC']:.4f}, Pre={m129['Pre']:.4f}, F1={m129['F1']:.4f}, MCC={m129['MCC']:.4f} | "
                f"TE181: PR-AUC={m181['AUPRC']:.4f}, AUC={m181['AUC']:.4f}, Pre={m181['Pre']:.4f}, F1={m181['F1']:.4f}, MCC={m181['MCC']:.4f}"
            )

            row = {
                "arch": arch_name,
                "seed": int(seed),
                "CV_AUPRC": cv_summary["CV_AUPRC"],
                "CV_AUC": cv_summary["CV_AUC"],
                "TE129_AUPRC": m129["AUPRC"],
                "TE129_AUC": m129["AUC"],
                "TE129_Spe": m129["Spe"],
                "TE129_Rec": m129["Rec"],
                "TE129_Pre": m129["Pre"],
                "TE129_F1": m129["F1"],
                "TE129_MCC": m129["MCC"],
                "TE129_OptTh": m129["Threshold"],
                "TE181_AUPRC": m181["AUPRC"],
                "TE181_AUC": m181["AUC"],
                "TE181_Spe": m181["Spe"],
                "TE181_Rec": m181["Rec"],
                "TE181_Pre": m181["Pre"],
                "TE181_F1": m181["F1"],
                "TE181_MCC": m181["MCC"],
                "TE181_OptTh": m181["Threshold"],
            }
            existing_rows[(arch_name, int(seed))] = row
            write_rows_csv([existing_rows[k] for k in sorted(existing_rows.keys())], per_seed_csv)

            with open(os.path.join(save_seed_dir, f"{arch_name}_ensemble_metrics.json"), "w", encoding="utf-8") as jf:
                json.dump(row, jf, indent=2)

    aggregate_and_plot(per_seed_csv, args.out_dir)


if __name__ == "__main__":
    main()
