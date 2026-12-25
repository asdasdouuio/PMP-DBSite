#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reviewer #1 Comment 3: Global False Positive (FP) and False Negative (FN) Distribution Analysis
across the full independent test sets TE129 (val-129) and TE181 (val-181).

Features:
- Compatible with existing 5-fold checkpoints (fold_1..fold_5 or flat *.pt*/*.ckpt),
  including automatic trans_to_hidden -> trans_to_egnn state_dict key remapping.
- Evaluates 5-fold Soft-Voting ensemble at Optimal F1 Threshold (matching Table II),
  with optional user-specified thresholds (--threshold_129 / --threshold_181).
- Exports:
    1) TE129_per_protein_fp_fn.csv & TE181_per_protein_fp_fn.csv
    2) fp_fn_global_summary.csv & fp_fn_global_summary.txt (ready for Supplementary Table)
    3) fig_S_fp_fn_distribution.png & .pdf (2x2 publication-ready Supplementary Figure
       annotating case-study proteins 5K7Z_A and 6L8E_A)
"""
import os
import csv
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    accuracy_score,
)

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
    load_or_build_structure_cache,
    CachedProteinGraphDataset,
    collate_fn,
    evaluate_ensemble,
    discover_fold_checkpoints,
    load_structural_egnn_checkpoint,
)


def compute_per_protein_table(per_protein_dict, ordered_ids, threshold: float):
    rows = []
    for fid in ordered_ids:
        probs = per_protein_dict[fid]["probs"]
        labels = per_protein_dict[fid]["labels"].astype(int)
        preds = (probs > threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
        n_pos = int(tp + fn)
        n_neg = int(tn + fp)
        seq_len = int(len(labels))

        fpr = fp / n_neg if n_neg > 0 else 0.0
        fnr = fn / n_pos if n_pos > 0 else 0.0
        spe = tn / n_neg if n_neg > 0 else 0.0
        rec = recall_score(labels, preds, zero_division=0)
        pre = precision_score(labels, preds, zero_division=0)
        f1 = f1_score(labels, preds, zero_division=0)
        acc = accuracy_score(labels, preds)
        if len(np.unique(labels)) > 1 or len(np.unique(preds)) > 1:
            mcc = matthews_corrcoef(labels, preds)
        else:
            mcc = 1.0 if acc == 1.0 else 0.0

        rows.append(
            {
                "file_id": fid,
                "seq_len": seq_len,
                "n_binding": n_pos,
                "n_non_binding": n_neg,
                "TP": int(tp),
                "FP": int(fp),
                "TN": int(tn),
                "FN": int(fn),
                "FPR": float(fpr),
                "FNR": float(fnr),
                "Specificity": float(spe),
                "Recall": float(rec),
                "Precision": float(pre),
                "F1": float(f1),
                "MCC": float(mcc),
            }
        )
    return rows


def summarize_dataset(dataset_name: str, global_metrics: dict, protein_rows: list):
    fps = np.array([r["FP"] for r in protein_rows], dtype=np.float64)
    fns = np.array([r["FN"] for r in protein_rows], dtype=np.float64)
    fprs = np.array([r["FPR"] for r in protein_rows], dtype=np.float64)
    fnrs = np.array([r["FNR"] for r in protein_rows], dtype=np.float64)
    n_prot = len(protein_rows)

    g_tp = global_metrics["TP"]
    g_fp = global_metrics["FP"]
    g_tn = global_metrics["TN"]
    g_fn = global_metrics["FN"]
    g_fpr = g_fp / (g_fp + g_tn) if (g_fp + g_tn) > 0 else 0.0
    g_fnr = g_fn / (g_fn + g_tp) if (g_fn + g_tp) > 0 else 0.0

    summary = {
        "Dataset": dataset_name,
        "Num_Proteins": n_prot,
        "Total_Residues": int(g_tp + g_fp + g_tn + g_fn),
        "Threshold": global_metrics["Threshold"],
        "ROC_AUC": global_metrics["AUC"],
        "PR_AUC": global_metrics["AUPRC"],
        "Spe": global_metrics["Spe"],
        "Rec": global_metrics["Rec"],
        "Pre": global_metrics["Pre"],
        "F1": global_metrics["F1"],
        "MCC": global_metrics["MCC"],
        "Global_TP": g_tp,
        "Global_FP": g_fp,
        "Global_TN": g_tn,
        "Global_FN": g_fn,
        "Global_FPR": float(g_fpr),
        "Global_FNR": float(g_fnr),
        "FP_mean": float(np.mean(fps)),
        "FP_std": float(np.std(fps, ddof=1)) if n_prot > 1 else 0.0,
        "FP_median": float(np.median(fps)),
        "FP_Q25": float(np.percentile(fps, 25)),
        "FP_Q75": float(np.percentile(fps, 75)),
        "FP_max": int(np.max(fps)),
        "Pct_FP_eq_0": float(100.0 * np.mean(fps == 0)),
        "Pct_FP_le_1": float(100.0 * np.mean(fps <= 1)),
        "Pct_FP_le_3": float(100.0 * np.mean(fps <= 3)),
        "Pct_FP_le_5": float(100.0 * np.mean(fps <= 5)),
        "Pct_FPR_lt_5pct": float(100.0 * np.mean(fprs < 0.05)),
        "FPR_mean": float(np.mean(fprs)),
        "FPR_median": float(np.median(fprs)),
        "FN_mean": float(np.mean(fns)),
        "FN_std": float(np.std(fns, ddof=1)) if n_prot > 1 else 0.0,
        "FN_median": float(np.median(fns)),
        "FN_Q25": float(np.percentile(fns, 25)),
        "FN_Q75": float(np.percentile(fns, 75)),
        "FN_max": int(np.max(fns)),
        "Pct_FN_eq_0": float(100.0 * np.mean(fns == 0)),
        "Pct_FN_le_3": float(100.0 * np.mean(fns <= 3)),
        "FNR_mean": float(np.mean(fnrs)),
        "FNR_median": float(np.median(fnrs)),
    }
    return summary


def find_case_row(protein_rows, target_id: str):
    target_lower = target_id.lower()
    for r in protein_rows:
        if r["file_id"].lower() == target_lower:
            return r
    return None


def plot_fp_fn_distributions(rows_129, rows_181, out_dir):
    if not HAS_MATPLOTLIB:
        print("[Warn] matplotlib is not installed; CSV & TXT summaries saved, skipping figure plotting (run --plot_only once matplotlib is available).")
        return

    fp_129 = np.array([r["FP"] for r in rows_129])
    fn_129 = np.array([r["FN"] for r in rows_129])
    fp_181 = np.array([r["FP"] for r in rows_181])
    fn_181 = np.array([r["FN"] for r in rows_181])

    fpr_129 = np.array([r["FPR"] * 100.0 for r in rows_129])
    fnr_129 = np.array([r["FNR"] * 100.0 for r in rows_129])
    fpr_181 = np.array([r["FPR"] * 100.0 for r in rows_181])
    fnr_181 = np.array([r["FNR"] * 100.0 for r in rows_181])

    case_5k7z = find_case_row(rows_129, "5K7Z_A")
    case_6l8e = find_case_row(rows_181, "6L8E_A")

    plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.0})
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.8), dpi=300)

    # (A) TE129 per-protein FP and FN counts
    ax = axes[0, 0]
    cap_129 = int(max(np.percentile(np.concatenate([fp_129, fn_129]), 98), 20))
    bins_129 = np.linspace(0, cap_129, 25)
    ax.hist(np.clip(fp_129, 0, cap_129), bins=bins_129, alpha=0.72, color="#D62728", edgecolor="white", label=f"FP (median={np.median(fp_129):.1f}, mean={np.mean(fp_129):.1f})")
    ax.hist(np.clip(fn_129, 0, cap_129), bins=bins_129, alpha=0.58, color="#1F77B4", edgecolor="white", label=f"FN (median={np.median(fn_129):.1f}, mean={np.mean(fn_129):.1f})")
    if case_5k7z is not None:
        ax.axvline(case_5k7z["FP"], color="#8B0000", linestyle="--", linewidth=1.3, label=f"5K7Z_A (FP={case_5k7z['FP']}, FN={case_5k7z['FN']})")
    ax.set_title("(A) TE129: Per-Protein FP & FN Count Distribution", fontweight="bold")
    ax.set_xlabel(f"Residue Error Count per Protein (clipped at {cap_129})")
    ax.set_ylabel("Number of Proteins")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (B) TE181 per-protein FP and FN counts
    ax = axes[0, 1]
    cap_181 = int(max(np.percentile(np.concatenate([fp_181, fn_181]), 98), 20))
    bins_181 = np.linspace(0, cap_181, 25)
    ax.hist(np.clip(fp_181, 0, cap_181), bins=bins_181, alpha=0.72, color="#D62728", edgecolor="white", label=f"FP (median={np.median(fp_181):.1f}, mean={np.mean(fp_181):.1f})")
    ax.hist(np.clip(fn_181, 0, cap_181), bins=bins_181, alpha=0.58, color="#1F77B4", edgecolor="white", label=f"FN (median={np.median(fn_181):.1f}, mean={np.mean(fn_181):.1f})")
    if case_6l8e is not None:
        ax.axvline(case_6l8e["FP"], color="#8B0000", linestyle="--", linewidth=1.3, label=f"6L8E_A (FP={case_6l8e['FP']}, FN={case_6l8e['FN']})")
    ax.set_title("(B) TE181: Per-Protein FP & FN Count Distribution", fontweight="bold")
    ax.set_xlabel(f"Residue Error Count per Protein (clipped at {cap_181})")
    ax.set_ylabel("Number of Proteins")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (C) Normalized per-protein FPR & FNR boxplots
    ax = axes[1, 0]
    bp = ax.boxplot(
        [fpr_129, fpr_181, fnr_129, fnr_181],
        labels=["TE129\nFPR (%)", "TE181\nFPR (%)", "TE129\nFNR (%)", "TE181\nFNR (%)"],
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "black", "linewidth": 1.6},
    )
    colors = ["#F4A582", "#D6604D", "#92C5DE", "#4393C3"]
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.78)
    rng = np.random.default_rng(42)
    for idx, vals in enumerate([fpr_129, fpr_181, fnr_129, fnr_181], start=1):
        jitter = rng.normal(idx, 0.06, size=len(vals))
        ax.scatter(jitter, vals, s=8, alpha=0.35, color="#333333", edgecolors="none")
    ax.set_title("(C) Per-Protein Normalized FPR and FNR Distributions", fontweight="bold")
    ax.set_ylabel("Rate (%)")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (D) Cumulative distribution (CDF) of per-protein FP counts
    ax = axes[1, 1]
    max_k = int(max(np.percentile(fp_129, 95), np.percentile(fp_181, 95), 25))
    ks = np.arange(0, max_k + 1)
    cdf_129 = [100.0 * np.mean(fp_129 <= k) for k in ks]
    cdf_181 = [100.0 * np.mean(fp_181 <= k) for k in ks]
    ax.plot(ks, cdf_129, color="#D62728", linewidth=2.0, label=f"TE129 (FP≤5: {100.0*np.mean(fp_129<=5):.1f}%)")
    ax.plot(ks, cdf_181, color="#1F77B4", linewidth=2.0, label=f"TE181 (FP≤5: {100.0*np.mean(fp_181<=5):.1f}%)")
    ax.axvline(5, color="#666666", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_title("(D) Cumulative Proportion of Proteins by FP Count", fontweight="bold")
    ax.set_xlabel("Maximum False Positives per Protein (k)")
    ax.set_ylabel("Proteins with FP ≤ k (%)")
    ax.set_ylim(0, 103)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    png_path = os.path.join(out_dir, "fig_S_fp_fn_distribution.png")
    pdf_path = os.path.join(out_dir, "fig_S_fp_fn_distribution.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Supplementary FP/FN distribution figures -> {png_path} & {pdf_path}")


def write_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Global FP/FN Distribution Analysis on TE129 & TE181 (Comment #3)")
    parser.add_argument("--checkpoints_dir", type=str, default="", help="Directory with fold_1..fold_5 checkpoints")
    parser.add_argument("--plot_only", action="store_true", help="Re-plot from existing TE129/TE181 CSV files in --out_dir")
    parser.add_argument("--te129_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "val-129"))
    parser.add_argument("--te181_dir", type=str, default=os.path.join(PROJECT_ROOT, "data", "val-181"))
    parser.add_argument("--out_dir", type=str, default=os.path.join(os.path.dirname(__file__), "outputs", "exp3_fp_fn"))
    parser.add_argument("--cache_dir", type=str, default=os.path.join(os.path.dirname(__file__), "outputs", "struct_cache"))

    parser.add_argument("--distance_threshold", type=float, default=10.0)
    parser.add_argument("--k_neighbors", type=int, default=15)
    parser.add_argument("--tau_seq", type=float, default=10.0)
    parser.add_argument("--tau_spat", type=float, default=10.0)
    parser.add_argument("--threshold_129", type=float, default=None, help="Optional fixed threshold for TE129 (default: optimal F1)")
    parser.add_argument("--threshold_181", type=float, default=None, help="Optional fixed threshold for TE181 (default: optimal F1)")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.plot_only:
        def _load_rows(p):
            with open(p, "r", encoding="utf-8") as f:
                out = []
                for r in csv.DictReader(f):
                    out.append({
                        "file_id": r["file_id"],
                        "seq_len": int(r["seq_len"]),
                        "TP": int(r["TP"]),
                        "FP": int(r["FP"]),
                        "TN": int(r["TN"]),
                        "FN": int(r["FN"]),
                        "FPR": float(r["FPR"]),
                        "FNR": float(r["FNR"]),
                    })
                return out
        rows_129 = _load_rows(os.path.join(args.out_dir, "TE129_per_protein_fp_fn.csv"))
        rows_181 = _load_rows(os.path.join(args.out_dir, "TE181_per_protein_fp_fn.csv"))
        plot_fp_fn_distributions(rows_129, rows_181, args.out_dir)
        return

    if not args.checkpoints_dir:
        raise ValueError("--checkpoints_dir is required unless --plot_only is specified.")

    device = torch.device(args.device if (args.device.startswith("cuda") and torch.cuda.is_available()) else "cpu")

    ckpt_paths = discover_fold_checkpoints(args.checkpoints_dir)
    if not ckpt_paths:
        raise RuntimeError(f"No checkpoints found in {args.checkpoints_dir}")
    print(f"[Models] Found {len(ckpt_paths)} fold checkpoints:")
    for p in ckpt_paths:
        print(f"  - {p}")
    models = [load_structural_egnn_checkpoint(p, device) for p in ckpt_paths]

    # Build datasets & evaluate
    te129_records = load_or_build_structure_cache(args.te129_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir)
    te181_records = load_or_build_structure_cache(args.te181_dir, args.distance_threshold, args.k_neighbors, cache_dir=args.cache_dir)

    te129_loader = DataLoader(
        CachedProteinGraphDataset(te129_records, os.path.join(args.te129_dir, "esm2_features"), None, args.tau_seq, args.tau_spat, False, 0.0),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
    )
    te181_loader = DataLoader(
        CachedProteinGraphDataset(te181_records, os.path.join(args.te181_dir, "esm2_features"), None, args.tau_seq, args.tau_spat, False, 0.0),
        batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn,
    )

    res_129 = evaluate_ensemble(models, te129_loader, device, fixed_threshold=args.threshold_129)
    res_181 = evaluate_ensemble(models, te181_loader, device, fixed_threshold=args.threshold_181)

    th_129 = res_129["metrics_opt"]["Threshold"]
    th_181 = res_181["metrics_opt"]["Threshold"]

    rows_129 = compute_per_protein_table(res_129["per_protein"], res_129["ordered_ids"], th_129)
    rows_181 = compute_per_protein_table(res_181["per_protein"], res_181["ordered_ids"], th_181)

    write_csv(rows_129, os.path.join(args.out_dir, "TE129_per_protein_fp_fn.csv"))
    write_csv(rows_181, os.path.join(args.out_dir, "TE181_per_protein_fp_fn.csv"))

    sum_129 = summarize_dataset("TE129", res_129["metrics_opt"], rows_129)
    sum_181 = summarize_dataset("TE181", res_181["metrics_opt"], rows_181)
    write_csv([sum_129, sum_181], os.path.join(args.out_dir, "fp_fn_global_summary.csv"))

    # Human-readable summary report
    report_lines = ["=" * 80, "Global FP and FN Distribution Summary (5-Fold Soft-Voting Ensemble)", "=" * 80]
    for s, prows, case_id in [(sum_129, rows_129, "5K7Z_A"), (sum_181, rows_181, "6L8E_A")]:
        report_lines.extend([
            f"\n[{s['Dataset']}] (N={s['Num_Proteins']} proteins, {s['Total_Residues']} residues, Optimal Threshold={s['Threshold']:.4f})",
            f"  Global Metrics : ROC-AUC={s['ROC_AUC']:.4f} | PR-AUC={s['PR_AUC']:.4f} | Spe={s['Spe']:.4f} | Rec={s['Rec']:.4f} | Pre={s['Pre']:.4f} | F1={s['F1']:.4f} | MCC={s['MCC']:.4f}",
            f"  Global Counts  : TP={s['Global_TP']}, FP={s['Global_FP']}, TN={s['Global_TN']}, FN={s['Global_FN']} (Global FPR={s['Global_FPR']*100:.2f}%, Global FNR={s['Global_FNR']*100:.2f}%)",
            f"  Per-Protein FP : Mean={s['FP_mean']:.2f} ± {s['FP_std']:.2f} | Median={s['FP_median']:.1f} (IQR: {s['FP_Q25']:.1f}-{s['FP_Q75']:.1f}) | Max={s['FP_max']}",
            f"                   FP=0: {s['Pct_FP_eq_0']:.1f}% | FP<=1: {s['Pct_FP_le_1']:.1f}% | FP<=3: {s['Pct_FP_le_3']:.1f}% | FP<=5: {s['Pct_FP_le_5']:.1f}% | FPR<5%: {s['Pct_FPR_lt_5pct']:.1f}%",
            f"  Per-Protein FN : Mean={s['FN_mean']:.2f} ± {s['FN_std']:.2f} | Median={s['FN_median']:.1f} (IQR: {s['FN_Q25']:.1f}-{s['FN_Q75']:.1f}) | Max={s['FN_max']}",
            f"                   FN=0: {s['Pct_FN_eq_0']:.1f}% | FN<=3: {s['Pct_FN_le_3']:.1f}% | Median FNR={s['FNR_median']*100:.2f}%",
        ])
        crow = find_case_row(prows, case_id)
        if crow:
            report_lines.append(
                f"  Case {case_id}    : Len={crow['seq_len']}, TP={crow['TP']}, FP={crow['FP']}, TN={crow['TN']}, FN={crow['FN']} "
                f"(FPR={crow['FPR']*100:.2f}%, FNR={crow['FNR']*100:.2f}%, F1={crow['F1']:.4f}, MCC={crow['MCC']:.4f})"
            )

    report_text = "\n".join(report_lines) + "\n"
    print(report_text)
    with open(os.path.join(args.out_dir, "fp_fn_global_summary.txt"), "w", encoding="utf-8") as rf:
        rf.write(report_text)

    plot_fp_fn_distributions(rows_129, rows_181, args.out_dir)


if __name__ == "__main__":
    main()
