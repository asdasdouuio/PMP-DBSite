#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reviewer #1 Comment 1: Hyperparameter Sensitivity Analysis for Dual-Scale Decay Kernels
(tau_seq and tau_spat) under fixed graph cutoff D_c = 10.0 A and K = 15.

Protocol:
- One-at-a-time controlled sweep (deduplicating the baseline pair (10, 10)):
    1) Fix tau_spat = 10.0, vary tau_seq in {2, 5, 10, 15, 20}
    2) Fix tau_seq  = 10.0, vary tau_spat in {4, 6, 8, 10, 12, 16}
- Multi-seed 5-fold cross-validation on TR573 (best checkpoint per fold by Val PR-AUC).
- 5-fold Soft-Voting ensemble evaluation on TE129 (val-129) and TE181 (val-181) at Optimal F1 Threshold.
- Outputs:
    - tau_sensitivity_per_seed.csv
    - tau_sensitivity_summary.csv (Mean +/- Std across seeds)
    - fig_tau_sensitivity.png / .pdf (publication-ready sensitivity curves)
"""
import os
import csv
import json
import time
import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import KFold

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


def parse_tau_pairs(tau_seq_list, tau_spat_list, base_seq=10.0, base_spat=10.0, only_pairs=None):
    if only_pairs:
        pairs = []
        for s in only_pairs:
            a, b = s.split(",")
            pairs.append((float(a), float(b)))
        return pairs

    pairs = []
    seen = set()
    # Start with baseline (10, 10)
    for pair in (
        [(base_seq, base_spat)]
        + [(float(ts), base_spat) for ts in tau_seq_list]
        + [(base_seq, float(tp)) for tp in tau_spat_list]
    ):
        if pair not in seen:
            seen.add(pair)
            pairs.append(pair)
    return pairs


def fmt_num(v: float) -> str:
    return f"{int(v)}" if float(v).is_integer() else f"{v:g}"


def train_5fold_for_seed(
    train_records,
    train_esm2_cache,
    train_esm2_dir,
    tau_seq,
    tau_spat,
    seed,
    save_seed_dir,
    args,
    device,
):
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    fold_ckpts = []
    fold_cv_auprcs = []
    fold_cv_aucs = []
    fold_cv_f1s = []
    fold_cv_mccs = []

    train_dataset = CachedProteinGraphDataset(
        train_records,
        esm2_dir=train_esm2_dir,
        esm2_cache=train_esm2_cache,
        tau_seq=tau_seq,
        tau_spat=tau_spat,
        is_train=True,
        drop_edge_rate=args.drop_edge_rate,
    )
    val_dataset = CachedProteinGraphDataset(
        train_records,
        esm2_dir=train_esm2_dir,
        esm2_cache=train_esm2_cache,
        tau_seq=tau_seq,
        tau_spat=tau_spat,
        is_train=False,
        drop_edge_rate=0.0,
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
                    m = ckpt["metrics"]
                    print(
                        f"  [Skip] tau=({fmt_num(tau_seq)},{fmt_num(tau_spat)}) "
                        f"seed={seed} fold={fold+1} | Val AUPRC={m['AUPRC']:.4f}"
                    )
                    fold_ckpts.append(ckpt_path)
                    fold_cv_auprcs.append(m["AUPRC"])
                    fold_cv_aucs.append(m["AUC"])
                    fold_cv_f1s.append(m.get("F1", 0.0))
                    fold_cv_mccs.append(m.get("MCC", 0.0))
                    continue
            except Exception as e:
                print(f"  [Warn] Failed loading {ckpt_path} ({e}), retraining...")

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

        model = StructuralEGNN(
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
                        "seed": seed,
                        "fold": fold + 1,
                        "tau_seq": tau_seq,
                        "tau_spat": tau_spat,
                        "distance_threshold": args.distance_threshold,
                        "k_neighbors": args.k_neighbors,
                        "model_state_dict": model.state_dict(),
                        "metrics": best_metrics,
                    },
                    ckpt_path,
                )

            if epoch % 10 == 0 or epoch == args.epochs:
                print(
                    f"    tau=({fmt_num(tau_seq)},{fmt_num(tau_spat)}) seed={seed} fold={fold+1} "
                    f"ep={epoch:02d}/{args.epochs} | tr_loss={train_loss:.4f} | "
                    f"val_AUPRC={val_metrics['AUPRC']:.4f} (best={best_auprc:.4f}@{best_epoch})"
                )

        elapsed = time.time() - t0
        print(
            f"  [Done] tau=({fmt_num(tau_seq)},{fmt_num(tau_spat)}) seed={seed} fold={fold+1} "
            f"| Best Val AUPRC={best_auprc:.4f}, AUC={best_metrics['AUC']:.4f} ({elapsed:.1f}s)"
        )
        fold_ckpts.append(ckpt_path)
        fold_cv_auprcs.append(best_metrics["AUPRC"])
        fold_cv_aucs.append(best_metrics["AUC"])
        fold_cv_f1s.append(best_metrics["F1"])
        fold_cv_mccs.append(best_metrics["MCC"])

    cv_summary = {
        "CV_AUPRC": float(np.mean(fold_cv_auprcs)),
        "CV_AUC": float(np.mean(fold_cv_aucs)),
        "CV_F1": float(np.mean(fold_cv_f1s)),
        "CV_MCC": float(np.mean(fold_cv_mccs)),
    }
    return fold_ckpts, cv_summary


def write_rows_csv(rows, csv_path):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_and_plot(per_seed_csv, out_dir, tau_seq_list, tau_spat_list):
    if not os.path.exists(per_seed_csv):
        print(f"[Warn] {per_seed_csv} not found; skipping summary and plot.")
        return

    with open(per_seed_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    grouped = {}
    for r in rows:
        key = (float(r["tau_seq"]), float(r["tau_spat"]))
        grouped.setdefault(key, []).append(r)

    metric_cols = [
        "CV_AUPRC", "CV_AUC",
        "TE129_AUPRC", "TE129_AUC", "TE129_F1", "TE129_MCC", "TE129_Pre", "TE129_Rec", "TE129_Spe",
        "TE181_AUPRC", "TE181_AUC", "TE181_F1", "TE181_MCC", "TE181_Pre", "TE181_Rec", "TE181_Spe",
    ]

    summary_rows = []
    for (ts, tp), group in sorted(grouped.items()):
        srow = {"tau_seq": ts, "tau_spat": tp, "n_seeds": len(group)}
        for col in metric_cols:
            vals = np.array([float(g[col]) for g in group], dtype=np.float64)
            srow[f"{col}_mean"] = float(np.mean(vals))
            srow[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(srow)

    summary_csv = os.path.join(out_dir, "tau_sensitivity_summary.csv")
    write_rows_csv(summary_rows, summary_csv)
    print(f"\n[Saved] Aggregated sensitivity summary -> {summary_csv}")

    # Pretty console table
    print("\n" + "=" * 110)
    print(
        f"{'tau_seq':>8} {'tau_spat':>9} {'N':>3} | "
        f"{'TE129 PR-AUC':>14} {'TE129 ROC-AUC':>14} {'TE129 MCC':>14} | "
        f"{'TE181 PR-AUC':>14} {'TE181 ROC-AUC':>14} {'TE181 MCC':>14}"
    )
    print("-" * 110)
    for r in summary_rows:
        print(
            f"{r['tau_seq']:8.1f} {r['tau_spat']:9.1f} {r['n_seeds']:3d} | "
            f"{r['TE129_AUPRC_mean']:.4f}±{r['TE129_AUPRC_std']:.4f} "
            f"{r['TE129_AUC_mean']:.4f}±{r['TE129_AUC_std']:.4f} "
            f"{r['TE129_MCC_mean']:.4f}±{r['TE129_MCC_std']:.4f} | "
            f"{r['TE181_AUPRC_mean']:.4f}±{r['TE181_AUPRC_std']:.4f} "
            f"{r['TE181_AUC_mean']:.4f}±{r['TE181_AUC_std']:.4f} "
            f"{r['TE181_MCC_mean']:.4f}±{r['TE181_MCC_std']:.4f}"
        )
    print("=" * 110)

    if not HAS_MATPLOTLIB:
        print("[Warn] matplotlib is not installed; CSV tables saved, skipping figure plotting (run --plot_only once matplotlib is available).")
        return

    # Publication-ready 2x2 figure
    by_key = {(r["tau_seq"], r["tau_spat"]): r for r in summary_rows}
    seq_vals = sorted([float(x) for x in tau_seq_list if (float(x), 10.0) in by_key])
    spat_vals = sorted([float(x) for x in tau_spat_list if (10.0, float(x)) in by_key])

    if not seq_vals and not spat_vals:
        return

    plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.0})
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2), dpi=300)

    metrics_to_plot = [
        ("AUPRC", "PR-AUC", "#D62728", "o"),
        ("F1", "F1-score", "#1F77B4", "s"),
        ("MCC", "MCC", "#2CA02C", "^"),
    ]

    panels = [
        (axes[0, 0], seq_vals, lambda v: by_key[(v, 10.0)], "TE129", r"$\tau_{\mathrm{seq}}$ (fixed $\tau_{\mathrm{spat}}=10$)", "(A) TE129: Sensitivity to $\\tau_{\\mathrm{seq}}$"),
        (axes[0, 1], spat_vals, lambda v: by_key[(10.0, v)], "TE129", r"$\tau_{\mathrm{spat}}$ (fixed $\tau_{\mathrm{seq}}=10$)", "(B) TE129: Sensitivity to $\\tau_{\\mathrm{spat}}$"),
        (axes[1, 0], seq_vals, lambda v: by_key[(v, 10.0)], "TE181", r"$\tau_{\mathrm{seq}}$ (fixed $\tau_{\mathrm{spat}}=10$)", "(C) TE181: Sensitivity to $\\tau_{\\mathrm{seq}}$"),
        (axes[1, 1], spat_vals, lambda v: by_key[(10.0, v)], "TE181", r"$\tau_{\mathrm{spat}}$ (fixed $\tau_{\mathrm{seq}}=10$)", "(D) TE181: Sensitivity to $\\tau_{\\mathrm{spat}}$"),
    ]

    for ax, xs, getter, ds_prefix, xlabel, title in panels:
        if not xs:
            ax.set_visible(False)
            continue
        for m_key, m_label, color, marker in metrics_to_plot:
            means = [getter(v)[f"{ds_prefix}_{m_key}_mean"] for v in xs]
            stds = [getter(v)[f"{ds_prefix}_{m_key}_std"] for v in xs]
            ax.errorbar(
                xs, means, yerr=stds, label=m_label, color=color, marker=marker,
                linewidth=1.8, markersize=5.5, capsize=3.5, elinewidth=1.1,
            )
        if 10.0 in xs:
            ax.axvline(10.0, color="#555555", linestyle="--", linewidth=1.1, alpha=0.8, label="Default (10)")
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Score (Mean ± SD)")
        ax.set_xticks(xs)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=False, fontsize=8.5, loc="best")

    plt.tight_layout()
    png_path = os.path.join(out_dir, "fig_tau_sensitivity.png")
    pdf_path = os.path.join(out_dir, "fig_tau_sensitivity.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Sensitivity figures -> {png_path} & {pdf_path}")


def main():
    parser = argparse.ArgumentParser(description="Dual-Scale Decay Kernel Sensitivity Analysis (Comment #1)")
    parser.add_argument("--train_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "train-573"))
    parser.add_argument("--te129_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "val-129"))
    parser.add_argument("--te181_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "val-181"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "outputs", "exp1_tau_sensitivity"))
    parser.add_argument("--cache_dir", type=str, default=os.path.join(os.path.dirname(__file__), "outputs", "struct_cache"))

    parser.add_argument("--distance_threshold", type=float, default=10.0, help="Fixed graph cutoff Dc (paper: 10.0 A)")
    parser.add_argument("--k_neighbors", type=int, default=15, help="Fixed K-NN neighbors (paper: 15)")
    parser.add_argument("--tau_seq_list", type=float, nargs="+", default=[2.0, 5.0, 10.0, 15.0, 20.0])
    parser.add_argument("--tau_spat_list", type=float, nargs="+", default=[4.0, 6.0, 8.0, 10.0, 12.0, 16.0])
    parser.add_argument("--only_pairs", type=str, nargs="*", default=None, help="Optional subset e.g. '10,10' '5,10'")

    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 42, 1024, 2024, 3407], help="Multi-seed list (5 seeds x 5 folds)")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--accumulation_steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--drop_edge_rate", type=float, default=0.15)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--no_preload_esm2", action="store_true", help="Disable preloading ESM-2 .npy into RAM")
    parser.add_argument("--skip_completed", action="store_true", default=True, help="Resume by skipping completed folds")
    parser.add_argument("--no_skip_completed", action="store_false", dest="skip_completed")
    parser.add_argument("--plot_only", action="store_true", help="Only re-aggregate CSV and re-plot figures")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    per_seed_csv = os.path.join(args.out_dir, "tau_sensitivity_per_seed.csv")

    if args.plot_only:
        aggregate_and_plot(per_seed_csv, args.out_dir, args.tau_seq_list, args.tau_spat_list)
        return

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
    print("=" * 90)
    print(f"Exp 1: Tau Sensitivity Analysis | Device={device} | Dc={args.distance_threshold} A | K={args.k_neighbors}")
    pairs = parse_tau_pairs(args.tau_seq_list, args.tau_spat_list, only_pairs=args.only_pairs)
    print(f"Pairs ({len(pairs)}): {pairs}")
    print(f"Seeds ({len(args.seeds)}): {args.seeds} | Epochs={args.epochs}")
    print("=" * 90)

    # 1. Pre-parse & cache structures ONCE (topology is fixed at Dc=10.0, K=15)
    train_records = load_or_build_structure_cache(
        args.train_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir
    )
    te129_records = load_or_build_structure_cache(
        args.te129_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir
    )
    te181_records = load_or_build_structure_cache(
        args.te181_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir
    )

    # 2. Preload ESM-2 features into RAM once (fast & shares across all configs/seeds)
    train_esm2_dir = os.path.join(args.train_dir, "esm2_features")
    te129_esm2_dir = os.path.join(args.te129_dir, "esm2_features")
    te181_esm2_dir = os.path.join(args.te181_dir, "esm2_features")

    train_esm2_cache = None if args.no_preload_esm2 else preload_esm2_features(train_records, train_esm2_dir)
    te129_esm2_cache = None if args.no_preload_esm2 else preload_esm2_features(te129_records, te129_esm2_dir)
    te181_esm2_cache = None if args.no_preload_esm2 else preload_esm2_features(te181_records, te181_esm2_dir)

    # Load existing per-seed rows if resuming
    existing_rows = {}
    if os.path.exists(per_seed_csv):
        with open(per_seed_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                key = (float(r["tau_seq"]), float(r["tau_spat"]), int(r["seed"]))
                existing_rows[key] = r

    num_workers = 0 if not args.no_preload_esm2 else args.num_workers

    for tau_seq, tau_spat in pairs:
        te129_ds = CachedProteinGraphDataset(
            te129_records, te129_esm2_dir, te129_esm2_cache,
            tau_seq=tau_seq, tau_spat=tau_spat, is_train=False, drop_edge_rate=0.0,
        )
        te181_ds = CachedProteinGraphDataset(
            te181_records, te181_esm2_dir, te181_esm2_cache,
            tau_seq=tau_seq, tau_spat=tau_spat, is_train=False, drop_edge_rate=0.0,
        )
        te129_loader = DataLoader(te129_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)
        te181_loader = DataLoader(te181_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=num_workers)

        for seed in args.seeds:
            row_key = (float(tau_seq), float(tau_spat), int(seed))
            save_seed_dir = os.path.join(
                args.out_dir, "checkpoints",
                f"tseq_{fmt_num(tau_seq)}_tspat_{fmt_num(tau_spat)}",
                f"seed_{seed}",
            )
            os.makedirs(save_seed_dir, exist_ok=True)

            print(f"\n>>> Running tau_seq={tau_seq}, tau_spat={tau_spat}, seed={seed} <<<")
            fold_ckpts, cv_summary = train_5fold_for_seed(
                train_records, train_esm2_cache, train_esm2_dir,
                tau_seq, tau_spat, seed, save_seed_dir, args, device,
            )

            # Evaluate 5-fold Soft Voting Ensemble on TE129 and TE181 (Optimal F1 Threshold)
            models = [load_structural_egnn_checkpoint(p, device) for p in fold_ckpts]
            res_129 = evaluate_ensemble(models, te129_loader, device)
            res_181 = evaluate_ensemble(models, te181_loader, device)
            del models
            if device.type == "cuda":
                torch.cuda.empty_cache()

            m129 = res_129["metrics_opt"]
            m181 = res_181["metrics_opt"]
            print(
                f"  [Ensemble Result] tau=({fmt_num(tau_seq)},{fmt_num(tau_spat)}) seed={seed} | "
                f"TE129: PR-AUC={m129['AUPRC']:.4f}, AUC={m129['AUC']:.4f}, F1={m129['F1']:.4f}, MCC={m129['MCC']:.4f} | "
                f"TE181: PR-AUC={m181['AUPRC']:.4f}, AUC={m181['AUC']:.4f}, F1={m181['F1']:.4f}, MCC={m181['MCC']:.4f}"
            )

            row = {
                "tau_seq": float(tau_seq),
                "tau_spat": float(tau_spat),
                "seed": int(seed),
                "CV_AUPRC": cv_summary["CV_AUPRC"],
                "CV_AUC": cv_summary["CV_AUC"],
                "TE129_AUPRC": m129["AUPRC"],
                "TE129_AUC": m129["AUC"],
                "TE129_F1": m129["F1"],
                "TE129_MCC": m129["MCC"],
                "TE129_Pre": m129["Pre"],
                "TE129_Rec": m129["Rec"],
                "TE129_Spe": m129["Spe"],
                "TE129_OptTh": m129["Threshold"],
                "TE181_AUPRC": m181["AUPRC"],
                "TE181_AUC": m181["AUC"],
                "TE181_F1": m181["F1"],
                "TE181_MCC": m181["MCC"],
                "TE181_Pre": m181["Pre"],
                "TE181_Rec": m181["Rec"],
                "TE181_Spe": m181["Spe"],
                "TE181_OptTh": m181["Threshold"],
            }
            existing_rows[row_key] = row

            # Save incrementally after every seed
            ordered_rows = [existing_rows[k] for k in sorted(existing_rows.keys())]
            write_rows_csv(ordered_rows, per_seed_csv)

            # Also persist per-seed JSON summary inside checkpoint dir
            with open(os.path.join(save_seed_dir, "ensemble_metrics.json"), "w", encoding="utf-8") as jf:
                json.dump(row, jf, indent=2)

    aggregate_and_plot(per_seed_csv, args.out_dir, args.tau_seq_list, args.tau_spat_list)


if __name__ == "__main__":
    main()
