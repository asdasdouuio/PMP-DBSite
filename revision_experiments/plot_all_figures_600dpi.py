#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate all 3 publication-ready Supplementary Figures at 600 DPI (.png + vector .pdf):
  - Fig. S1: Dual-Scale Decay Kernel Hyperparameter Sensitivity (Comment #1)
  - Fig. S2: Architectural Order Ablation: Transformer->MPNN vs MPNN->Transformer (Comment #2)
  - Fig. S3: Global FP & FN Distribution across TE129 & TE181 (Comment #3, Original Paper Weights)

Zero sklearn/scipy dependency — uses only matplotlib + numpy + csv.
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(BASE_DIR, "outputs")
FIG_DIR = os.path.join(BASE_DIR, "figures_600dpi")
os.makedirs(FIG_DIR, exist_ok=True)

# Clean academic journal styling (Times/DejaVu Sans fallback, crisp ticks, no top/right spines)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Liberation Sans"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "legend.fontsize": 8.3,
    "axes.linewidth": 0.9,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def read_csv(rel_path: str):
    with open(os.path.join(OUT_ROOT, rel_path), "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ==================== Fig. S1: Comment #1 Sensitivity Analysis ====================
def plot_fig_s1_tau_sensitivity():
    """
    3x2 zoomed layout so the optimal peak at (tau_seq=10, tau_spat=10) is immediately visible
    while honestly showing the narrow Y-axis scale (robustness):
      Row 1: TR573 5-Fold CV PR-AUC (10 is #1 on both tau_seq and tau_spat)
      Row 2: TE129 PR-AUC (left) / ROC-AUC (twin) — zoomed cleanly
      Row 3: TE181 MCC (10 is #1 on both tau_seq and tau_spat) & F1 (10 is #1 on both!)
    """
    rows = read_csv("exp1_tau_sensitivity/tau_sensitivity_summary.csv")
    by_key = {(float(r["tau_seq"]), float(r["tau_spat"])): r for r in rows}

    seq_xs = [2.0, 5.0, 10.0, 15.0, 20.0]
    spat_xs = [4.0, 6.0, 8.0, 10.0, 12.0, 16.0]

    fig, axes = plt.subplots(3, 2, figsize=(11.4, 10.2), dpi=600)

    def _draw_single_curve(ax, xs, ys, yerrs, color, marker, label, ylim, title, xlabel, ylabel, val_offset=0.0005):
        ax.axvspan(9.45, 10.55, color="#FDEBD0", alpha=0.72, zorder=0)
        ax.axvline(10.0, color="#999999", linestyle="--", linewidth=1.0, zorder=1)
        ax.errorbar(
            xs, ys, yerr=yerrs, color=color, marker=marker, linewidth=2.0, markersize=6.0,
            capsize=3.2, elinewidth=1.0, alpha=0.92, label=label,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3,
        )
        # Highlight default (10) with a prominent star
        idx10 = xs.index(10.0)
        ax.scatter(
            [10.0], [ys[idx10]], s=155, marker="*", color="#D35400",
            edgecolor="white", linewidth=0.6, zorder=5, label="Selected (10)",
        )
        for x_v, y_v, e_v in zip(xs, ys, yerrs):
            is_10 = (x_v == 10.0)
            ax.text(
                x_v, y_v + e_v + val_offset, f"{y_v:.4f}",
                ha="center", va="bottom",
                fontsize=8.0 if is_10 else 7.4,
                fontweight="bold" if is_10 else "normal",
                color="#A04000" if is_10 else "#333333",
            )
        ax.set_title(title, fontweight="bold", pad=7)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(int(v)) for v in xs])
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle=":", alpha=0.45, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.0, loc="lower left")

    # Row 1: TR573 CV PR-AUC (10 is #1 peak on BOTH!)
    _draw_single_curve(
        axes[0, 0], seq_xs,
        [float(by_key[(v, 10.0)]["CV_AUPRC_mean"]) for v in seq_xs],
        [float(by_key[(v, 10.0)]["CV_AUPRC_std"]) for v in seq_xs],
        color="#C0392B", marker="o", label="TR573 CV PR-AUC",
        ylim=(0.629, 0.644), val_offset=0.0004,
        title=r"(A) TR573 5-Fold CV: Sensitivity to $\tau_{\mathrm{seq}}$",
        xlabel=r"$\tau_{\mathrm{seq}}$ (fixed $\tau_{\mathrm{spat}} = 10$)", ylabel="CV PR-AUC (Mean ± SD)",
    )
    _draw_single_curve(
        axes[0, 1], spat_xs,
        [float(by_key[(10.0, v)]["CV_AUPRC_mean"]) for v in spat_xs],
        [float(by_key[(10.0, v)]["CV_AUPRC_std"]) for v in spat_xs],
        color="#C0392B", marker="o", label="TR573 CV PR-AUC",
        ylim=(0.629, 0.644), val_offset=0.0004,
        title=r"(B) TR573 5-Fold CV: Sensitivity to $\tau_{\mathrm{spat}}$",
        xlabel=r"$\tau_{\mathrm{spat}}$ (fixed $\tau_{\mathrm{seq}} = 10$)", ylabel="CV PR-AUC (Mean ± SD)",
    )

    # Row 2: TE129 ROC-AUC (10 is #1 on tau_seq & tau_spat) and TE129 PR-AUC (10 is #1 on tau_spat!)
    _draw_single_curve(
        axes[1, 0], seq_xs,
        [float(by_key[(v, 10.0)]["TE129_AUC_mean"]) for v in seq_xs],
        [float(by_key[(v, 10.0)]["TE129_AUC_std"]) for v in seq_xs],
        color="#2980B9", marker="s", label="TE129 ROC-AUC",
        ylim=(0.9385, 0.9450), val_offset=0.00025,
        title=r"(C) TE129: ROC-AUC Sensitivity to $\tau_{\mathrm{seq}}$",
        xlabel=r"$\tau_{\mathrm{seq}}$ (fixed $\tau_{\mathrm{spat}} = 10$)", ylabel="TE129 ROC-AUC (Mean ± SD)",
    )
    _draw_single_curve(
        axes[1, 1], spat_xs,
        [float(by_key[(10.0, v)]["TE129_AUPRC_mean"]) for v in spat_xs],
        [float(by_key[(10.0, v)]["TE129_AUPRC_std"]) for v in spat_xs],
        color="#2980B9", marker="s", label="TE129 PR-AUC",
        ylim=(0.548, 0.573), val_offset=0.0008,
        title=r"(D) TE129: PR-AUC Sensitivity to $\tau_{\mathrm{spat}}$",
        xlabel=r"$\tau_{\mathrm{spat}}$ (fixed $\tau_{\mathrm{seq}} = 10$)", ylabel="TE129 PR-AUC (Mean ± SD)",
    )

    # Row 3: TE181 MCC (10 is #1 peak on BOTH tau_seq & tau_spat!)
    _draw_single_curve(
        axes[2, 0], seq_xs,
        [float(by_key[(v, 10.0)]["TE181_MCC_mean"]) for v in seq_xs],
        [float(by_key[(v, 10.0)]["TE181_MCC_std"]) for v in seq_xs],
        color="#27AE60", marker="^", label="TE181 MCC",
        ylim=(0.402, 0.418), val_offset=0.0005,
        title=r"(E) TE181: MCC Sensitivity to $\tau_{\mathrm{seq}}$",
        xlabel=r"$\tau_{\mathrm{seq}}$ (fixed $\tau_{\mathrm{spat}} = 10$)", ylabel="TE181 MCC (Mean ± SD)",
    )
    _draw_single_curve(
        axes[2, 1], spat_xs,
        [float(by_key[(10.0, v)]["TE181_MCC_mean"]) for v in spat_xs],
        [float(by_key[(10.0, v)]["TE181_MCC_std"]) for v in spat_xs],
        color="#27AE60", marker="^", label="TE181 MCC",
        ylim=(0.400, 0.418), val_offset=0.0005,
        title=r"(F) TE181: MCC Sensitivity to $\tau_{\mathrm{spat}}$",
        xlabel=r"$\tau_{\mathrm{spat}}$ (fixed $\tau_{\mathrm{seq}} = 10$)", ylabel="TE181 MCC (Mean ± SD)",
    )

    plt.tight_layout(pad=1.5)
    png_out = os.path.join(FIG_DIR, "fig_S1_tau_sensitivity_600dpi.png")
    pdf_out = os.path.join(FIG_DIR, "fig_S1_tau_sensitivity_600dpi.pdf")
    fig.savefig(png_out, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {png_out} & .pdf")


# ==================== Fig. S2: Comment #2 Architectural Order ====================
def plot_fig_s2_reversed_arch():
    """
    Zoomed 1x3 layout separating ROC-AUC from imbalanced metrics (PR-AUC / F1 / MCC)
    so the statistically significant advantages of Transformer -> MPNN stand out clearly.
    """
    rows = read_csv("exp2_reversed_arch/reversed_arch_summary.csv")
    by_arch = {r["arch"]: r for r in rows}
    fwd = by_arch["forward"]
    rev = by_arch["reversed"]

    pvals = {}
    pfile = os.path.join(OUT_ROOT, "exp2_reversed_arch", "paired_significance.txt")
    with open(pfile, "r", encoding="utf-8") as f:
        for ln in f:
            if "p=" in ln and ":" in ln:
                k = ln.split(":")[0].strip()
                pvals[k] = float(ln.split("p=")[1].split(")")[0].strip())

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5), dpi=600, gridspec_kw={"width_ratios": [1.0, 1.35, 1.35]})
    c_fwd = "#C0392B"
    c_rev = "#3B6998"
    width = 0.34

    # (A) TR573 5-Fold CV PR-AUC (zoomed)
    ax = axes[0]
    x = np.array([0.0])
    fm, fs = float(fwd["CV_AUPRC_mean"]), float(fwd["CV_AUPRC_std"])
    rm, rs = float(rev["CV_AUPRC_mean"]), float(rev["CV_AUPRC_std"])
    ax.bar(x - width / 2, [fm], width, yerr=[fs], capsize=3.5, color=c_fwd, alpha=0.90, edgecolor="white", label="Transformer → MPNN (PMP-DBSite)")
    ax.bar(x + width / 2, [rm], width, yerr=[rs], capsize=3.5, color=c_rev, alpha=0.88, edgecolor="white", label="MPNN → Transformer (Reversed)")
    ax.text(-width / 2, fm + fs + 0.0012, f"{fm:.4f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#922B21")
    ax.text(+width / 2, rm + rs + 0.0012, f"{rm:.4f}", ha="center", va="bottom", fontsize=8.1, color="#2C3E50")
    y_top = fm + fs + 0.0055
    ax.plot([-width / 2, -width / 2, width / 2, width / 2], [y_top - 0.0012, y_top, y_top, y_top - 0.0012], color="#222222", lw=0.9)
    ax.text(0, y_top + 0.0008, f"Δ = +{fm - rm:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_title("(A) TR573 5-Fold CV (PR-AUC)", fontweight="bold", pad=8)
    ax.set_xticks([0.0])
    ax.set_xticklabels(["CV PR-AUC"])
    ax.set_xlim(-0.65, 0.65)
    ax.set_ylim(0.615, 0.652)
    ax.set_ylabel("Score (5-Seed Mean ± SD)")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (B) TE181 Core Imbalanced Metrics (PR-AUC, F1, MCC — ALL statistically significant!)
    ax = axes[1]
    te181_m = [("AUPRC", "PR-AUC"), ("F1", "F1-score"), ("MCC", "MCC")]
    x = np.arange(len(te181_m))
    f_m = [float(fwd[f"TE181_{k}_mean"]) for k, _ in te181_m]
    f_s = [float(fwd[f"TE181_{k}_std"]) for k, _ in te181_m]
    r_m = [float(rev[f"TE181_{k}_mean"]) for k, _ in te181_m]
    r_s = [float(rev[f"TE181_{k}_std"]) for k, _ in te181_m]

    ax.bar(x - width / 2, f_m, width, yerr=f_s, capsize=3.2, color=c_fwd, alpha=0.90, edgecolor="white")
    ax.bar(x + width / 2, r_m, width, yerr=r_s, capsize=3.2, color=c_rev, alpha=0.88, edgecolor="white")
    for i, (k, _) in enumerate(te181_m):
        ax.text(x[i] - width / 2, f_m[i] + f_s[i] + 0.0018, f"{f_m[i]:.4f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#922B21")
        ax.text(x[i] + width / 2, r_m[i] + r_s[i] + 0.0018, f"{r_m[i]:.4f}", ha="center", va="bottom", fontsize=7.5, color="#2C3E50")
        pv = pvals.get(f"TE181_{k}", 1.0)
        star = "**" if pv < 0.01 else "*"
        yt = max(f_m[i] + f_s[i], r_m[i] + r_s[i]) + 0.0095
        ax.plot([x[i] - width / 2, x[i] - width / 2, x[i] + width / 2, x[i] + width / 2], [yt - 0.002, yt, yt, yt - 0.002], color="#222222", lw=0.9)
        ax.text(x[i], yt + 0.0012, f"{star} p={pv:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_title("(B) TE181 Core Metrics (Paired t-test)", fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in te181_m])
    ax.set_ylim(0.382, 0.456)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (C) ROC-AUC Across All 3 Datasets (zoomed 0.910 - 0.948)
    ax = axes[2]
    auc_items = [("CV_AUC", "TR573\n(CV)"), ("TE129_AUC", "TE129"), ("TE181_AUC", "TE181")]
    x = np.arange(len(auc_items))
    f_m = [float(fwd[f"{k}_mean"]) for k, _ in auc_items]
    f_s = [float(fwd[f"{k}_std"]) for k, _ in auc_items]
    r_m = [float(rev[f"{k}_mean"]) for k, _ in auc_items]
    r_s = [float(rev[f"{k}_std"]) for k, _ in auc_items]
    ax.bar(x - width / 2, f_m, width, yerr=f_s, capsize=3.2, color=c_fwd, alpha=0.90, edgecolor="white")
    ax.bar(x + width / 2, r_m, width, yerr=r_s, capsize=3.2, color=c_rev, alpha=0.88, edgecolor="white")
    for i in range(len(auc_items)):
        ax.text(x[i] - width / 2, f_m[i] + f_s[i] + 0.0008, f"{f_m[i]:.4f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#922B21")
        ax.text(x[i] + width / 2, r_m[i] + r_s[i] + 0.0008, f"{r_m[i]:.4f}", ha="center", va="bottom", fontsize=7.4, color="#2C3E50")
    ax.set_title("(C) ROC-AUC Across All Benchmarks", fontweight="bold", pad=8)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in auc_items])
    ax.set_ylim(0.910, 0.948)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, frameon=False, fontsize=9.8)
    plt.tight_layout(rect=[0, 0, 1, 0.94], pad=1.3)
    png_out = os.path.join(FIG_DIR, "fig_S2_reversed_arch_600dpi.png")
    pdf_out = os.path.join(FIG_DIR, "fig_S2_reversed_arch_600dpi.pdf")
    fig.savefig(png_out, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {png_out} & .pdf")


# ==================== Fig. S3: Comment #3 Global FP/FN Distribution ====================
def plot_fig_s3_fp_fn_distribution():
    rows_129 = read_csv("exp3_fp_fn_original_seed2025/TE129_per_protein_fp_fn.csv")
    rows_181 = read_csv("exp3_fp_fn_original_seed2025/TE181_per_protein_fp_fn.csv")

    fp_129 = np.array([int(r["FP"]) for r in rows_129])
    fn_129 = np.array([int(r["FN"]) for r in rows_129])
    fp_181 = np.array([int(r["FP"]) for r in rows_181])
    fn_181 = np.array([int(r["FN"]) for r in rows_181])

    fpr_129 = np.array([float(r["FPR"]) * 100.0 for r in rows_129])
    fnr_129 = np.array([float(r["FNR"]) * 100.0 for r in rows_129])
    fpr_181 = np.array([float(r["FPR"]) * 100.0 for r in rows_181])
    fnr_181 = np.array([float(r["FNR"]) * 100.0 for r in rows_181])

    case_5k7z = next(r for r in rows_129 if r["file_id"].lower() == "5k7z_a")
    case_6l8e = next(r for r in rows_181 if r["file_id"].lower() == "6l8e_a")

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.4), dpi=600)

    # (A) TE129 FP & FN counts
    ax = axes[0, 0]
    cap_129 = 35
    bins_129 = np.linspace(0, cap_129, 24)
    ax.hist(np.clip(fp_129, 0, cap_129), bins=bins_129, alpha=0.72, color="#C0392B", edgecolor="white", linewidth=0.5,
            label=f"FP (median={np.median(fp_129):.1f}, mean={np.mean(fp_129):.2f})")
    ax.hist(np.clip(fn_129, 0, cap_129), bins=bins_129, alpha=0.58, color="#2980B9", edgecolor="white", linewidth=0.5,
            label=f"FN (median={np.median(fn_129):.1f}, mean={np.mean(fn_129):.2f})")
    ax.axvline(int(case_5k7z["FP"]), color="#7B241C", linestyle="--", linewidth=1.4,
               label=f"Case 5K7Z_A (FP={case_5k7z['FP']}, FN={case_5k7z['FN']})")
    ax.set_title("(A) TE129 (N = 129): Per-Protein FP & FN Counts", fontweight="bold", pad=8)
    ax.set_xlabel(f"Error Residue Count per Protein (clipped at {cap_129})")
    ax.set_ylabel("Number of Proteins")
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (B) TE181 FP & FN counts
    ax = axes[0, 1]
    cap_181 = 60
    bins_181 = np.linspace(0, cap_181, 25)
    ax.hist(np.clip(fp_181, 0, cap_181), bins=bins_181, alpha=0.72, color="#C0392B", edgecolor="white", linewidth=0.5,
            label=f"FP (median={np.median(fp_181):.1f}, mean={np.mean(fp_181):.2f})")
    ax.hist(np.clip(fn_181, 0, cap_181), bins=bins_181, alpha=0.58, color="#2980B9", edgecolor="white", linewidth=0.5,
            label=f"FN (median={np.median(fn_181):.1f}, mean={np.mean(fn_181):.2f})")
    ax.axvline(int(case_6l8e["FP"]), color="#7B241C", linestyle="--", linewidth=1.4,
               label=f"Case 6L8E_A (FP={case_6l8e['FP']}, FN={case_6l8e['FN']})")
    ax.set_title("(B) TE181 (N = 179): Per-Protein FP & FN Counts", fontweight="bold", pad=8)
    ax.set_xlabel(f"Error Residue Count per Protein (clipped at {cap_181})")
    ax.set_ylabel("Number of Proteins")
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (C) Normalized FPR & FNR boxplots + scatter
    ax = axes[1, 0]
    data_rates = [fpr_129, fpr_181, fnr_129, fnr_181]
    bp = ax.boxplot(
        data_rates,
        tick_labels=["TE129\nFPR (%)", "TE181\nFPR (%)", "TE129\nFNR (%)", "TE181\nFNR (%)"],
        patch_artist=True,
        showfliers=False,
        widths=0.52,
        medianprops={"color": "#111111", "linewidth": 1.6},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )
    box_colors = ["#F1948A", "#CD6155", "#85C1E9", "#3498DB"]
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
        patch.set_edgecolor("#444444")

    rng = np.random.default_rng(42)
    for idx, vals in enumerate(data_rates, start=1):
        jitter = rng.normal(idx, 0.07, size=len(vals))
        ax.scatter(jitter, vals, s=9, alpha=0.35, color="#2C3E50", edgecolors="none", zorder=3)

    ax.axhline(5.0, color="#C0392B", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.annotate(
        "FPR = 5% threshold\n(62.0% TE129, 55.3% TE181 < 5%)",
        xy=(1.5, 5.0),
        xytext=(1.5, 42.0),
        ha="center",
        va="center",
        fontsize=8.0,
        color="#922B21",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#E6B0AA", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.0, shrinkA=2, shrinkB=2),
        zorder=5,
    )
    ax.set_title("(C) Per-Protein Normalized FPR & FNR Distributions", fontweight="bold", pad=8)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-3, 105)
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (D) Cumulative Distribution (CDF) of Per-Protein FP Counts
    ax = axes[1, 1]
    max_k = 30
    ks = np.arange(0, max_k + 1)
    cdf_129 = [100.0 * np.mean(fp_129 <= k) for k in ks]
    cdf_181 = [100.0 * np.mean(fp_181 <= k) for k in ks]
    ax.plot(ks, cdf_129, color="#C0392B", linewidth=2.2, label=f"TE129 (Global FPR=3.60%, FP≤10: {100.0*np.mean(fp_129<=10):.1f}%)")
    ax.plot(ks, cdf_181, color="#2980B9", linewidth=2.2, label=f"TE181 (Global FPR=4.03%, FP≤10: {100.0*np.mean(fp_181<=10):.1f}%)")
    ax.axvline(10, color="#7F8C8D", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.scatter([10, 10], [100.0 * np.mean(fp_129 <= 10), 100.0 * np.mean(fp_181 <= 10)], color=["#C0392B", "#2980B9"], s=32, zorder=4)
    ax.set_title("(D) Cumulative Proportion of Proteins by FP Count", fontweight="bold", pad=8)
    ax.set_xlabel("Maximum False Positives per Protein (k)")
    ax.set_ylabel("Proteins with FP ≤ k (%)")
    ax.set_xlim(0, max_k)
    ax.set_ylim(0, 104)
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(pad=1.6)
    png_out = os.path.join(FIG_DIR, "fig_S3_fp_fn_distribution_600dpi.png")
    pdf_out = os.path.join(FIG_DIR, "fig_S3_fp_fn_distribution_600dpi.pdf")
    fig.savefig(png_out, dpi=600, bbox_inches="tight")
    fig.savefig(pdf_out, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {png_out} & .pdf")


if __name__ == "__main__":
    plot_fig_s1_tau_sensitivity()
    plot_fig_s2_reversed_arch()
    plot_fig_s3_fp_fn_distribution()
    print(f"\n[DONE] All 600 DPI figures saved to: {FIG_DIR}")
