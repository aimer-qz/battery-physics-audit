#!/usr/bin/env python3
"""Bulletproof v2 Publication-Quality Vector Figure Generator (Elsevier JPS standard).

Loads strictly from verified v2 GPU results & Wave 4 unified 400/400 cloud results.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "axes.unicode_minus": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 9.3,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
PDF_DIR = ROOT / "paper" / "figures"
PNG_DIR = ROOT / "figures"

C_BLUE = "#0072B2"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_ORANGE = "#E69F00"
C_SKY = "#56B4E9"
C_PURPLE = "#CC79A7"
C_GREY = "#6E6E6E"
C_DARK = "#222222"


def _save_both(fig: plt.Figure, stem: str) -> None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(PDF_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(PNG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Saved {stem}.pdf & {stem}.png")


def _clean_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, linewidth=0.7)
        ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: Corpus Landscape + Module A Multi-Level Audit (w/ GT & Post-Hoc)
# ---------------------------------------------------------------------------
def plot_fig1(manifest: pd.DataFrame, traj_df: pd.DataFrame, gpu_sum: dict) -> None:
    fig = plt.figure(figsize=(14.0, 8.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.06], width_ratios=[1.05, 1.10], wspace=0.28, hspace=0.40)

    # Panel (a): 961-cell EOL & unified full-traj knees
    ax_a = fig.add_subplot(gs[0, 0])
    m_df = manifest.copy()
    m_df["knee_full"] = ((m_df["has_knee"] == 1) & (m_df["is_full_traj_valid"] == 1)).astype(int)
    chem_order = ["NMC", "LFP", "Zn-ion", "NCA", "Na-ion", "NMC_LCO", "LCO", "NMC_NCA"]
    chem_disp = ["NMC", "LFP", "Zn-ion", "NCA", "Na-ion", "NMC/LCO", "LCO", "NMC/NCA"]
    valid_m = m_df[m_df["is_eol_valid"] == 1]
    data_list = [valid_m[valid_m["chemistry_group"] == c]["eol_official"].values for c in chem_order]
    n_tot_c = [int((m_df["chemistry_group"] == c).sum()) for c in chem_order]
    n_knee_c = [int(m_df[(m_df["chemistry_group"] == c) & (m_df["knee_full"] == 1)].shape[0]) for c in chem_order]

    bp = ax_a.boxplot(
        data_list, positions=np.arange(len(chem_order)), widths=0.50, patch_artist=True, showfliers=False,
        medianprops={"color": C_DARK, "linewidth": 1.6}, whiskerprops={"color": C_GREY}, capprops={"color": C_GREY},
    )
    palette_c = [C_BLUE, C_GREEN, C_RED, C_ORANGE, C_PURPLE, C_SKY, "#8C564B", C_GREY]
    rng = np.random.default_rng(42)
    for idx, (patch, vals, col) in enumerate(zip(bp["boxes"], data_list, palette_c)):
        patch.set_facecolor(col); patch.set_alpha(0.30); patch.set_edgecolor(col); patch.set_linewidth(1.1)
        ax_a.scatter(idx + rng.normal(0, 0.08, size=len(vals)), vals, s=7, color=col, alpha=0.45, edgecolors="none", zorder=2)

    ax_a.set_yscale("log"); ax_a.set_ylim(25, 9500)
    ax_a.set_xticks(np.arange(len(chem_order)))
    ax_a.set_xticklabels([f"{d}\n({nt}|{nk})" for d, nt, nk in zip(chem_disp, n_tot_c, n_knee_c)], fontsize=7.5)
    ax_a.set_xlabel("Sub-Chemistry Family (Total Cells | Full-Traj. Knees)", fontsize=8.4)
    ax_a.set_ylabel("Cycle Life to 80% SOH (log scale)")
    ax_a.set_title("(a) 961-Cell Corpus (837 EOL, 578 Full-Traj. Knees)")
    _clean_ax(ax_a, "y")

    # Panel (b): Module A multi-level comparison incl. post-hoc monotonic & >1% PVR
    ax_b = fig.add_subplot(gs[0, 1])
    comp_models = [
        ("Chronos-Bolt-Mini", "Chronos\nRaw", C_ORANGE),
        ("Chronos-Bolt+CumMin", "Chronos\n+CumMin", C_SKY),
        ("MLP-Seq", "MLP\nRaw", C_RED),
        ("PatchTST-Seq", "Patch\nRaw", C_PURPLE),
        ("PatchTST-Seq+CumMin", "Patch\n+CumMin", "#8C564B"),
        ("M_dual-Extrap", "M_dual\nExtrap", C_GREY),
        ("Mono-PhysNet-Traj", "Mono-\nPhysNet", C_GREEN),
    ]
    l1 = traj_df[traj_df["eval_level"] == "L1_cell_random"].set_index("model")
    l4 = traj_df[traj_df["eval_level"] == "L4_macro_chemistry"].set_index("model")
    x = np.arange(len(comp_models)); w = 0.32
    maes_l1 = [float(l1.loc[m[0], "traj_mae_mean"]) for m in comp_models]
    maes_l4 = [float(l4.loc[m[0], "traj_mae_mean"]) for m in comp_models]
    pvr1 = [float(l1.loc[m[0], "pvr_cell_1pct"]) for m in comp_models]

    b1 = ax_b.bar(x - w / 2, maes_l1, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.6, label="L1 MAE (left)")
    b2 = ax_b.bar(x + w / 2, maes_l4, width=w, color=C_SKY, edgecolor=C_DARK, linewidth=0.6, label="L4 Macro MAE (left)")
    b1[-1].set_facecolor(C_GREEN); b2[-1].set_facecolor("#66C2A5")

    ax_b2 = ax_b.twinx()
    gt_pvr1 = float(l1.loc["Ground-Truth", "pvr_cell_1pct"])
    ax_b2.axhline(gt_pvr1, color=C_DARK, linestyle=":", linewidth=1.2, label=f"GT PVR-1% ({gt_pvr1:.2f}%)")
    lp = ax_b2.plot(x, pvr1, marker="o", color=C_RED, linewidth=1.8, markersize=5.5, label="L1 PVR-1% Rebound (right)")

    for idx_r, rect in enumerate(b1):
        ax_b.text(rect.get_x() + rect.get_width() * 0.45, rect.get_height() + 0.0007, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    for idx_r, rect in enumerate(b2):
        ax_b.text(rect.get_x() + rect.get_width() * 0.55, rect.get_height() + 0.0007, f"{rect.get_height():.3f}", ha="center", va="bottom", fontsize=5.8, rotation=90)

    ax_b.set_ylim(0, max(maes_l4) * 1.42)
    ax_b2.set_ylim(-6, 128)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([m[1] for m in comp_models], fontsize=7.6)
    ax_b.set_ylabel("64-Cycle Trajectory MAE (SOH)")
    ax_b2.set_ylabel("Macroscopic >1% SOH Rebound Rate (%)", color=C_RED)
    ax_b2.tick_params(axis="y", colors=C_RED)
    ax_b.set_title("(b) Module A: End-to-End Physics vs. Post-Hoc Projection (3-Seed)")
    ax_b.spines["top"].set_visible(False); ax_b2.spines["top"].set_visible(False)
    ax_b.grid(axis="y", linestyle="--", alpha=0.35, linewidth=0.7)
    h1, l_1 = ax_b.get_legend_handles_labels(); h2, l_2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l_1 + l_2, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.9, ncol=2)

    # Panels (c1) & (c2): Real cell trajectory rollouts incl. Chronos+CumMin flattening vs Mono-PhysNet
    ex_list = gpu_sum["module_a"]["examples"]
    ex_map = {ex["cell_id"]: ex for ex in ex_list}
    c1_ex = ex_map.get("CALB_0_B188", ex_list[0])
    c2_ex = ex_map.get("CALCE_CS2_34", ex_list[1] if len(ex_list) > 1 else ex_list[0])
    chosen = [
        (c1_ex, f"(c1) {c1_ex['cell_id']} ({c1_ex['chemistry_group']}): Rebound vs. CumMin Flattening", gs[1, 0]),
        (c2_ex, f"(c2) {c2_ex['cell_id']} ({c2_ex['chemistry_group']}): Preserved Decay Kinematics", gs[1, 1]),
    ]
    for idx_ex, (ex, title, cell_gs) in enumerate(chosen):
        ax = fig.add_subplot(cell_gs)
        cid = ex["cell_id"]
        hist = np.array(ex["hist_50"]); true_f = np.array(ex["true_64"])
        t_h = np.arange(1, len(hist) + 1); t_f = np.arange(len(hist) + 1, len(hist) + len(true_f) + 1)
        h_last = hist[-1]

        ax.plot(t_h, hist, color="#555555", linewidth=1.8, label="History (50 cyc)")
        ax.plot(np.r_[t_h[-1], t_f], np.r_[h_last, true_f], color=C_DARK, linewidth=2.3, label="Ground Truth")
        ax.axhline(h_last, color=C_GREY, linestyle=":", linewidth=0.9)

        p_patch = np.array(ex["preds"]["PatchTST-Seq"])
        p_chr = np.array(ex["preds"]["Chronos-Bolt-Mini"])
        p_ccum = np.array(ex["preds"]["Chronos-Bolt+CumMin"])
        p_mono = np.array(ex["preds"]["Mono-PhysNet-Traj"])

        ax.plot(np.r_[t_h[-1], t_f], np.r_[h_last, p_patch], color=C_RED, linewidth=1.4, linestyle="-.", label="PatchTST-Seq (Rebound)")
        ax.plot(np.r_[t_h[-1], t_f], np.r_[h_last, p_chr], color=C_PURPLE, linewidth=1.4, linestyle=":", label="Chronos-Raw (Rebound)")
        ax.plot(np.r_[t_h[-1], t_f], np.r_[h_last, p_ccum], color=C_SKY, linewidth=1.7, linestyle="--", label="Chronos+CumMin (Flat Clamp)")
        ax.plot(np.r_[t_h[-1], t_f], np.r_[h_last, p_mono], color=C_GREEN, linewidth=2.3, label="Mono-PhysNet-Traj (Ours)")

        up = np.maximum(h_last, np.maximum(p_patch, p_chr))
        ax.fill_between(t_f, h_last, up, where=up > h_last, color=C_RED, alpha=0.10)
        ax.axvline(len(hist), color=C_GREY, linestyle="--", linewidth=1.0)
        ax.set_xlabel("Cycle Number"); ax.set_ylabel("State of Health (SOH)"); ax.set_title(title)
        ymin = min(float(true_f.min()), float(p_mono.min())) - 0.008
        ymax = max(float(hist.max()), float(p_patch.max()), float(p_chr.max())) + 0.008
        ax.set_ylim(ymin, ymax)
        _clean_ax(ax, "y")
        if idx_ex == 0:
            ax.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.93, fontsize=7.0)

    _save_both(fig, "fig1_dataset_and_traj_audit")


# ---------------------------------------------------------------------------
# Figure 2: Track A Retrospective Identifiability vs Early Limitation
# ---------------------------------------------------------------------------
def plot_fig2(sum_a: dict, rec_a: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))
    fig.subplots_adjust(wspace=0.40)

    ax = axes[0]
    wins = sorted(sum_a["by_window"], key=lambda r: (9999 if r["n_win"] == 0 else r["n_win"]))
    labels = ["$N_0=20$" if r["n_win"] == 20 else ("Full" if r["n_win"] == 0 else f"{r['n_win']}") for r in wins]
    x = np.arange(len(wins))
    pv = [r["poly2_viol_pct"] for r in wins]
    bpv = [r["boot_poly2_viol_mean_pct"] for r in wins]
    mv = [r["mech_monotonic_viol_pct"] for r in wins]
    bic_win = [r["pct_dual_beats_sei_bic"] for r in wins]

    ax.plot(x, pv, marker="o", color=C_RED, linewidth=2.0, label="Poly2 Point Viol. (%)")
    ax.plot(x, bpv, marker="s", linestyle="--", color=C_ORANGE, linewidth=1.8, label="Poly2 Boot Mean (%)")
    ax.plot(x, mv, marker="^", color=C_GREEN, linewidth=2.2, label="Mechanistic (0.00%)")
    for xi, yv in zip(x, pv):
        ax.text(xi + (0.0 if xi < len(x) - 1 else 0.14), yv + 2.6, f"{yv:.1f}%", ha="center", va="bottom", fontsize=7.4, color=C_RED, fontweight="bold")
    ax_twin = ax.twinx()
    ax_twin.bar(x, bic_win, width=0.44, color=C_BLUE, alpha=0.18, edgecolor=C_BLUE, linewidth=0.8, label="$M_{dual}$ BIC Win (%)")
    ax_twin.set_ylim(0, 124); ax_twin.set_ylabel("$M_{\\mathrm{dual}}$ BIC Win (%)", color=C_BLUE)
    ax_twin.tick_params(axis="y", colors=C_BLUE); ax_twin.spines["top"].set_visible(False)
    ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylim(-4, 70)
    ax.set_xlabel("Observation Window $N_0$"); ax.set_ylabel("Monotonicity Violation Rate (%)")
    ax.set_title("(a) Poly2 Violations vs. $M_{\\mathrm{dual}}$ BIC Fit")
    _clean_ax(ax, "y")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax_twin.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.8, frameon=True, framealpha=0.92)

    # Panel (b): Retrospective full-curve fit vs early extrapolation failure!
    ax = axes[1]
    full_knee = rec_a[(rec_a["n_win"] == 0) & (rec_a["has_knee"] == 1) & (rec_a["is_eol_valid"] == 1)]
    kt = sum_a["full_traj_knee_audit"]
    w50_row = [r for r in sum_a["by_window"] if r["n_win"] == 50][0]
    m_labels = ["$M_{\\mathrm{sei}}$\n(Post)", "$M_{\\mathrm{lin}}$\n(Post)", "$M_{\\mathrm{pow}}$\n(Post)", "$M_{\\mathrm{dual}}$\n(Post)", "$M_{\\mathrm{dual}}$\n($N_0$=50)"]
    mapes_or_ov = [
        float(full_knee["sei_eol_ape_pct"].mean()),
        float(full_knee["lin_eol_ape_pct"].mean()),
        float(full_knee["pow_eol_ape_pct"].mean()),
        float(full_knee["dual_eol_ape_pct"].mean()),
        float("nan"),  # plot Over25 for all 5!
    ]
    overs = [
        100.0 * float(full_knee["sei_eol_over25"].mean()),
        100.0 * float(full_knee["lin_eol_over25"].mean()),
        100.0 * float(full_knee["pow_eol_over25"].mean()),
        100.0 * float(full_knee["dual_eol_over25"].mean()),
        float(w50_row["dual_over25_pct"]),
    ]
    xk = np.arange(5); wk = 0.36
    post_mapes = mapes_or_ov[:4]
    b_m = ax.bar(xk[:4] - wk / 2, post_mapes, width=wk, color=[C_RED, C_ORANGE, C_SKY, C_BLUE], edgecolor=C_DARK, linewidth=0.7, label="Post-Hoc Fit MAPE (%)")
    b_o = ax.bar(np.r_[xk[:4] + wk / 2, xk[4]], overs, width=wk, color=["#CCCCCC"]*4 + [C_PURPLE], hatch="//", edgecolor=C_DARK, linewidth=0.7, label="Over25 Risk (%)")
    for r in b_m:
        ax.text(r.get_x() + r.get_width() / 2 - 0.04, r.get_height() + 1.6, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    for r in b_o:
        ax.text(r.get_x() + r.get_width() / 2 + 0.04, r.get_height() + 1.6, f"{r.get_height():.1f}%", ha="center", va="bottom", fontsize=6.6)

    ax.text(
        0.52, 0.72,
        f"n = {int(kt['n_knee_cells'])} full-curve knees\nPost-hoc $\\neq$ prognosis:\nearly $N_0=50$ fails ({w50_row['dual_over25_pct']:.1f}% Over25)",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.2,
        bbox={"boxstyle": "round,pad=0.30", "facecolor": "#FFF8F0", "edgecolor": C_RED, "alpha": 0.95},
    )
    ax.set_xticks(xk); ax.set_xticklabels(m_labels, fontsize=7.6)
    ax.set_ylim(0, 114); ax.set_ylabel("Error / Overestimation Rate (%)")
    ax.set_title("(b) Retrospective Fit vs. Early Failure")
    _clean_ax(ax, "y"); ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.2)

    ax = axes[2]
    ksub = rec_a[(rec_a["n_win"] == 0) & (rec_a["has_knee"] == 1) & (rec_a["is_eol_valid"] == 1) & (rec_a["eol_official"] > 0)].copy()
    ksub["kratio"] = ksub["knee_cycle"] / ksub["eol_official"]
    chems_k = ["LFP", "NMC", "Zn-ion", "NCA", "LCO", "Na-ion"]
    keep = [(ch, ksub[ksub["chemistry_group"] == ch]["kratio"].dropna().values) for ch in chems_k if len(ksub[ksub["chemistry_group"] == ch]) >= 3]
    bp2 = ax.boxplot([v for _, v in keep], positions=np.arange(len(keep)), widths=0.48, patch_artist=True, showfliers=True,
                     flierprops={"marker": ".", "markersize": 4, "alpha": 0.45}, medianprops={"color": C_DARK, "linewidth": 1.6})
    for p, col in zip(bp2["boxes"], [C_GREEN, C_BLUE, C_RED, C_ORANGE, "#8C564B", C_PURPLE]):
        p.set_facecolor(col); p.set_alpha(0.38); p.set_edgecolor(col)
    top_y = max(float(np.max(v)) for _, v in keep)
    lbl_y = max(1.75, top_y + 0.18)
    for i, (_, v) in enumerate(keep):
        ax.text(i, lbl_y, f"{np.median(v):.2f}\n(n={len(v)})", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.axhline(1.0, color=C_GREY, linestyle=":", linewidth=1.0)
    ax.set_xticks(np.arange(len(keep))); ax.set_xticklabels([ch for ch, _ in keep], fontsize=7.8)
    ax.set_ylim(0.15, lbl_y + 0.45); ax.set_ylabel("Normalized Knee Onset ($N_{\\mathrm{knee}} / \\mathrm{EOL}_{80}$)")
    ax.set_title("(c) Bacon-Watts Knee Ratio by Chemistry")
    _clean_ax(ax, "y")

    _save_both(fig, "fig2_mechanistic_knee_inversion")


# ---------------------------------------------------------------------------
# Figure 3: Module B 5-Seed 4-Level OOD (incl. Disc75 & LightGBM-Q(opt))
# ---------------------------------------------------------------------------
def plot_fig3(eb_df: pd.DataFrame) -> None:
    sub = eb_df[eb_df["window_n0"] == 50].copy()
    models = [
        "Severson-ElasticNet", "Ridge-DEM+Mech", "LightGBM-Point", "LightGBM-Q(opt)",
        "MLP-Deep", "PatchTST-1D", "iTransformer-Tab", "Chronos-Bolt-ZS", "Mono-PhysNet", "Mono-PhysNet (ScaleFree)",
    ]
    short = ["Sev.\nENet", "Ridge", "LGBM\nPt", "LGBM\nQ(opt)", "MLP", "Patch\nTST", "iTransf.", "Chronos\nZS", "Mono-\nPhys.", "Mono-\nSF"]
    lvls = [
        ("L1_cell_random", "(a) L1: Cell-Random 5-Fold (5 Seeds, n=831)"),
        ("L2_cross_protocol", "(b) L2: Cross-Protocol Blind Split (5 Seeds)"),
        ("L3_cross_temp", "(c) L3: Cross-Temperature Blind Split (5 Seeds)"),
        ("L4_macro_chemistry", "(d) L4: Macro-Chemistry Leave-One-Out (4 Families)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 8.0))
    fig.subplots_adjust(wspace=0.18, hspace=0.36)
    x = np.arange(len(models)); w = 0.35

    for ax, (lvl, title) in zip(axes.flat, lvls):
        ldf = sub[sub["eval_level"] == lvl].set_index("model")
        raw_l = [float(ldf.loc[m, "raw_loss_k5"]) for m in models]
        iw_l = [float(ldf.loc[m, "iw5_loss_k5"]) for m in models]
        d75_l = [float(ldf.loc[m, "disc75_loss_k5"]) for m in models]
        dum_l = float(ldf.loc["Dummy-GeoMean", "raw_loss_k5"])

        b1 = ax.bar(x - w / 2, raw_l, width=w, color=C_RED, alpha=0.80, edgecolor=C_DARK, linewidth=0.5, label="Raw Model $L_5$")
        b2 = ax.bar(x + w / 2, iw_l, width=w, color=C_BLUE, alpha=0.88, edgecolor=C_DARK, linewidth=0.5, label="+ Exact IW-APCS $L_5$")
        ax.scatter(x, d75_l, marker="D", s=24, color=C_ORANGE, edgecolor=C_DARK, zorder=5, label="Fixed-Discount (0.75x)")
        b1[-2].set_hatch("//"); b1[-1].set_hatch("//")
        b2[-2].set_facecolor("#66C2A5"); b2[-1].set_facecolor(C_GREEN)

        ax.axhline(dum_l, color=C_GREY, linestyle="--", linewidth=1.1, label=f"Dummy ({dum_l:.2f})")
        ymax = max(max(raw_l), dum_l) * 1.28
        ax.set_ylim(0, ymax)
        for xi, rl, al in zip(x, raw_l, iw_l):
            ax.text(xi - w * 0.56, rl + ymax * 0.014, f"{rl:.2f}", ha="center", va="bottom", fontsize=5.7, color=C_RED)
            ax.text(xi + w * 0.56, al + ymax * 0.014, f"{al:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_DARK)

        ax.set_xticks(x); ax.set_xticklabels(short, fontsize=7.2)
        ax.set_ylabel("Asymmetric Warranty Loss $L_{\\kappa=5}$")
        ax.set_title(title)
        _clean_ax(ax, "y")
        if lvl == "L1_cell_random":
            ax.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.1, ncol=2)
        else:
            ax.legend([ax.lines[0]], [f"Dummy ({dum_l:.2f})"], loc="upper left", frameon=True, framealpha=0.9, fontsize=7.4)

    _save_both(fig, "fig3_ood_four_levels_benchmark")


# ---------------------------------------------------------------------------
# Figure 4: Cross-Chemistry Heatmap (4 Macro Families + 8 Sub & Excl. Zn-ion)
# ---------------------------------------------------------------------------
def plot_fig4(co_df: pd.DataFrame, eb_df: pd.DataFrame) -> None:
    models = [
        ("Ridge-DEM+Mech", "Ridge"),
        ("LightGBM-Point", "LGBM"),
        ("LightGBM-Q(opt)", "LGBM-Q"),
        ("MLP-Deep", "MLP"),
        ("PatchTST-1D", "PatchTST"),
        ("iTransformer-Tab", "iTransf."),
        ("Chronos-Bolt-ZS", "Chronos"),
        ("Mono-PhysNet", "Mono-Phys."),
        ("Mono-PhysNet (ScaleFree)", "Mono-SF"),
    ]
    co_m_sub = co_df[co_df["level"] == "L4_macro_chemistry"]
    co_m = co_m_sub.pivot(index="heldout_group", columns="model", values="raw_mape")
    n_m = co_m_sub.groupby("heldout_group")["n_cells"].first().to_dict()
    macro_rows = ["Layered_Oxide", "Olivine_LFP", "Zn_ion", "Na_ion"]
    macro_disp = {"Layered_Oxide": "Layered Oxide", "Olivine_LFP": "Olivine LFP", "Zn_ion": "Zn-ion", "Na_ion": "Na-ion"}
    w_m = np.array([float(n_m[g]) for g in macro_rows])
    sub_mat_m = co_m.loc[macro_rows, [m[0] for m in models]].values
    tot_row_m = np.average(sub_mat_m, axis=0, weights=w_m)[None, :]
    mat_m = np.vstack([sub_mat_m, tot_row_m])
    y_m = [f"{macro_disp[g]} ({int(n_m[g])})" for g in macro_rows] + [f"Overall Macro ({int(w_m.sum())})"]

    co_s_sub = co_df[co_df["level"] == "L4_sub_chemistry"]
    co_s = co_s_sub.pivot(index="heldout_group", columns="model", values="iw5_loss_k5")
    n_s = co_s_sub.groupby("heldout_group")["n_cells"].first().to_dict()
    sub_base = ["NMC", "LFP", "Zn-ion", "NCA", "Na-ion", "NMC_LCO", "LCO", "NMC_NCA"]
    sub_rows = sub_base + ["ALL_EXCL_ZN_ION"]
    sub_disp = {"NMC_LCO": "NMC/LCO", "NMC_NCA": "NMC/NCA", "ALL_EXCL_ZN_ION": "All excl. Zn-ion"}
    w_s = np.array([float(n_s[g]) for g in sub_base])
    sub_mat_s_base = co_s.loc[sub_base, [m[0] for m in models]].values
    tot_row_s = np.average(sub_mat_s_base, axis=0, weights=w_s)[None, :]
    mat_s = np.vstack([co_s.loc[sub_rows, [m[0] for m in models]].values, tot_row_s])
    y_s = [f"{sub_disp.get(g, g)} ({int(n_s[g])})" for g in sub_rows] + [f"Overall Sub ({int(w_s.sum())})"]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 5.5))
    fig.subplots_adjust(wspace=0.45)

    cfgs = [
        (axes[0], mat_m, y_m, "(a) 4 Macro-Family L4: Raw Point MAPE (%)", "YlOrRd", LogNorm(vmin=15.0, vmax=650.0), ".1f", "MAPE (%)"),
        (axes[1], mat_s, y_s, "(b) 8 Sub-Chemistries & Excl. Zn-ion: IW-APCS $L_5$", "PuBu", LogNorm(vmin=0.25, vmax=25.0), ".2f", "IW-APCS Loss ($L_5$)"),
    ]
    for ax, mat, ylbls, title, cmap_n, norm, fmt, cb_lbl in cfgs:
        im = ax.imshow(mat, cmap=cmap_n, norm=norm, aspect="auto")
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
        cbar.set_label(cb_lbl, fontsize=8.4)
        ax.set_xticks(np.arange(len(models))); ax.set_xticklabels([m[1] for m in models], rotation=24, ha="right", fontsize=8.0)
        ax.set_yticks(np.arange(len(ylbls))); ax.set_yticklabels(ylbls, fontsize=8.0)
        ax.set_title(title)
        lmin, lmax = np.log10(norm.vmin), np.log10(norm.vmax)
        for i in range(mat.shape[0]):
            rbest = int(np.argmin(mat[i]))
            for j in range(mat.shape[1]):
                v = mat[i, j]
                frac = (np.log10(max(norm.vmin, v)) - lmin) / (lmax - lmin)
                tcol = "white" if frac > 0.58 else C_DARK
                ax.text(j, i, format(v, fmt), ha="center", va="center", color=tcol, fontsize=7.6, fontweight=("bold" if j == rbest else "normal"))
                if j == rbest:
                    ax.add_patch(Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor=C_GREEN, linewidth=1.9))
        ax.spines["top"].set_visible(True); ax.spines["right"].set_visible(True)

    _save_both(fig, "fig4_cross_chemistry_heatmap")


# ---------------------------------------------------------------------------
# Figure 5: Calibration Frontier, Scale-Free DEM Ablation & Window N0 Curve
# ---------------------------------------------------------------------------
def plot_fig5(eb_df: pd.DataFrame, sum_v4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))
    fig.subplots_adjust(wspace=0.28)
    sub50 = eb_df[eb_df["window_n0"] == 50]

    # Panel (a): Calibration Pareto Shift (Raw -> Disc75 -> Flat90 -> IW-APCS) for main models
    ax = axes[0]
    models_a = [("Ridge-DEM+Mech", "Ridge"), ("LightGBM-Point", "LGBM"), ("iTransformer-Tab", "iTransf."), ("Chronos-Bolt-ZS", "Chronos"), ("Mono-PhysNet", "Mono-PhysNet")]
    for lvl, col, mk, tag in [("L1_cell_random", C_GREEN, "o", "L1"), ("L4_macro_chemistry", C_RED, "s", "L4-Macro")]:
        ldf = sub50[sub50["eval_level"] == lvl].set_index("model")
        for idx, (m, _) in enumerate(models_a):
            rc, rcv = float(ldf.loc[m, "raw_emp_cov"]), float(ldf.loc[m, "raw_cvar5_k5"])
            dc, dcv = float(ldf.loc[m, "disc75_emp_cov"]), float(ldf.loc[m, "disc75_cvar5_k5"])
            ic, icv = float(ldf.loc[m, "iw5_emp_cov"]), float(ldf.loc[m, "iw5_cvar5_k5"])
            ax.scatter(rc, rcv, color=col, facecolor="white", edgecolor=col, marker=mk, s=36, label=f"{tag} Raw" if idx == 0 else None)
            ax.scatter(dc, dcv, color=C_ORANGE, marker=mk, s=26, alpha=0.75, label="Disc75" if (idx == 0 and tag == "L1") else None)
            ax.scatter(ic, icv, color=col, marker=mk, s=48, label=f"{tag} +IW-APCS" if idx == 0 else None)
            ax.annotate("", xy=(ic, icv), xytext=(rc, rcv), arrowprops={"arrowstyle": "->", "color": col, "alpha": 0.40, "lw": 1.0})

    ax.axvline(83.3, color=C_BLUE, linestyle="--", linewidth=1.0, label="$\\tau_5 = \\kappa/(1+\\kappa) = 83.3\\%$")
    ax.set_yscale("log"); ax.set_xlim(25, 98); ax.set_xlabel("Empirical Safe Coverage $P(\\hat{y} \\leq y)$ (%)")
    ax.set_ylabel("Portfolio CVaR-5% Loss (log scale)")
    ax.set_title("(a) Coverage vs. CVaR-5% Shift ($\\kappa=5$)")
    _clean_ax(ax, "both"); ax.legend(loc="lower left", frameon=True, framealpha=0.93, fontsize=6.7, ncol=2)

    # Panel (b): Scale-Free DEM Ablation from Wave 4 cloud summary (all 5 eval levels)
    ax = axes[1]
    ab_df = pd.DataFrame(sum_v4["by_eval_level_and_ablation"])
    lvls_b = ["L1_cell_random", "L2_cross_protocol", "L3_cross_temp", "L4_macro_chemistry", "L4_sub_chemistry"]
    ldisp = ["L1\nCell", "L2\nProto", "L3\nTemp", "L4\nMacro", "L4\nSub"]
    ab_cfg = [("base_traj", "Base Traj (10d)", C_RED), ("dem_scalefree", "DEM ScaleFree (22d)", C_GREEN), ("dem_full", "DEM Full (25d)", C_BLUE), ("dem_plus_mech", "DEM+Mech (29d)", C_ORANGE)]
    xb = np.arange(len(lvls_b)); wb = 0.18
    for ia, (ak, albl, acol) in enumerate(ab_cfg):
        vals = [float(ab_df[(ab_df["eval_level"] == l) & (ab_df["ablation"] == ak)]["raw_rmsle_mean"].iloc[0]) for l in lvls_b]
        bars = ax.bar(xb + (ia - 1.5) * wb, vals, width=wb, color=acol, alpha=0.86, edgecolor=C_DARK, linewidth=0.5, label=albl)
        for rect, v in zip(bars, vals):
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, rotation=90)
    ax.set_xticks(xb); ax.set_xticklabels(ldisp, fontsize=7.8); ax.set_ylim(0, 1.98)
    ax.set_ylabel("Raw Log-Space Error RMSLE (Wave 4 Grid)")
    ax.set_title("(b) Scale-Free vs. Full DEM Feature Ablation")
    _clean_ax(ax, "y"); ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.6)

    # Panel (c): Window N0 sensitivity across 30, 50, 100 in L4-Macro & L1
    ax = axes[2]
    wins = [30, 50, 100]
    for m, col, ls, lbl in [("Mono-PhysNet", C_BLUE, "-", "Mono-PhysNet"), ("LightGBM-Q(opt)", C_GREEN, "--", "LightGBM-Q(opt)"), ("iTransformer-Tab", C_PURPLE, "-.", "iTransformer"), ("LightGBM-Point", C_RED, ":", "LightGBM-Pt")]:
        v_l4 = [float(eb_df[(eb_df["window_n0"] == w) & (eb_df["eval_level"] == "L4_macro_chemistry") & (eb_df["model"] == m)]["iw5_loss_k5"].iloc[0]) for w in wins]
        v_l1 = [float(eb_df[(eb_df["window_n0"] == w) & (eb_df["eval_level"] == "L1_cell_random") & (eb_df["model"] == m)]["iw5_loss_k5"].iloc[0]) for w in wins]
        ax.plot(wins, v_l4, marker="s", color=col, linestyle=ls, linewidth=1.9, label=f"{lbl} (L4)")
        ax.plot(wins, v_l1, marker="o", color=col, linestyle=ls, linewidth=1.1, alpha=0.55)
    ax.plot([], [], marker="o", color=C_GREY, linestyle="-", linewidth=1.1, alpha=0.55, label="Lower lines: L1 Cell")
    ax.set_xticks(wins); ax.set_xticklabels(["$N_0=30$", "$N_0=50$", "$N_0=100$"])
    ax.set_ylabel("Post-IW-APCS Warranty Loss $L_5$")
    ax.set_title("(c) Window Length Convergence (L4 Macro vs. L1)")
    _clean_ax(ax, "y"); ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=6.6)

    _save_both(fig, "fig5_apcs_plug_and_play_ablation")


# ---------------------------------------------------------------------------
# Figure 6: Wave 4 Exact Bayes IW-APCS vs Fixed-Discount & Flat-q90
# ---------------------------------------------------------------------------
def plot_fig6(sum_v4: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.7))
    fig.subplots_adjust(wspace=0.28)
    bk_list = sum_v4["by_kappa"]
    kappas = [int(r["kappa"]) for r in bk_list]
    xk = np.arange(len(kappas))

    # Panel (a): Adaptive q_shift vs Flat-q90 + Monotonic Over25 collapse
    ax = axes[0]
    qiw = [float(r["iw_q_shift_mean"]) for r in bk_list]
    qfl = [float(r["flat90_q_shift_mean"]) for r in bk_list]
    ov_iw = [float(r["iw_over25_mean"]) for r in bk_list]
    ov_raw = [float(r["raw_over25_mean"]) for r in bk_list]

    ax.plot(xk, qiw, marker="o", color=C_BLUE, linewidth=2.3, label="IW-APCS Shift $\\bar{q}^*_{\\kappa}$ (left)")
    ax.plot(xk, qfl, marker="^", linestyle="--", color=C_GREY, linewidth=1.8, label="Flat-q90 Fixed Shift (left)")
    for xi, qv in zip(xk, qiw):
        if xi == 0:
            ax.text(xi, qv - 0.10, f"{qv:.2f}", ha="center", va="top", fontsize=7.5, fontweight="bold", color=C_BLUE)
        else:
            ax.text(xi, qv + 0.08, f"{qv:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=C_BLUE)

    ax2 = ax.twinx()
    ax2.plot(xk, ov_iw, marker="s", color=C_GREEN, linewidth=2.1, label="IW-APCS Over25 (%, right)")
    ax2.plot(xk, ov_raw, marker="x", linestyle=":", color=C_RED, linewidth=1.6, label="Raw Over25 (%, right)")
    for xi, ov in zip(xk, ov_iw):
        if xi == 0:
            ax2.text(xi + 0.05, ov + 1.4, f"{ov:.1f}%", ha="left", va="bottom", fontsize=7.2, fontweight="bold", color=C_GREEN)
        else:
            ax2.text(xi, ov - 1.8, f"{ov:.1f}%", ha="center", va="top", fontsize=7.2, fontweight="bold", color=C_GREEN)

    ax.set_xticks(xk); ax.set_xticklabels([f"$\\kappa={k}$" for k in kappas])
    ax.set_ylim(0.5, 2.75); ax2.set_ylim(-5, 56)
    ax.set_xlabel("Asymmetric Overestimation Penalty $\\kappa$")
    ax.set_ylabel("Learned Conformal Shift (log cycles)", color=C_BLUE)
    ax2.set_ylabel("Over25 Hazard Rate (%)", color=C_GREEN)
    ax.set_title(f"(a) Adaptive Quantile Scaling ({sum_v4['shards_done']}/{sum_v4['shards_total']} Shards)")
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False); ax.grid(axis="y", linestyle="--", alpha=0.35)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=6.8, ncol=2)

    # Panel (b): Asymmetric Loss comparison: Raw vs Disc75 vs Flat-q90 vs IW-APCS
    ax = axes[1]
    l_raw = [float(r["raw_loss_mean"]) for r in bk_list]
    l_d75 = [float(r["disc75_loss_mean"]) for r in bk_list]
    l_f90 = [float(r["flat90_loss_mean"]) for r in bk_list]
    l_iw = [float(r["iw_loss_mean"]) for r in bk_list]
    wins_f90 = [float(r["det_win_vs_flat90_pct"]) for r in bk_list]

    ax.plot(xk, l_raw, marker="x", color=C_RED, linewidth=1.8, linestyle=":", label="Raw Ridge")
    ax.plot(xk, l_d75, marker="D", color=C_ORANGE, linewidth=1.8, linestyle="-.", label="Fixed-Discount (0.75x)")
    ax.plot(xk, l_f90, marker="^", color=C_GREY, linewidth=2.0, linestyle="--", label="Flat-q90 Conformal")
    ax.plot(xk, l_iw, marker="o", color=C_BLUE, linewidth=2.4, label="Exact IW-APCS (Ours)")

    for xi, vi, wf in zip(xk, l_iw, wins_f90):
        if kappas[xi] >= 5:
            ax.text(xi, vi * 0.72, f"{vi:.2f}\n(win {wf:.0f}%)", ha="center", va="top", fontsize=6.8, fontweight="bold", color=C_BLUE)

    ax.set_yscale("log"); ax.set_ylim(0.35, 28.0)
    ax.set_xticks(xk); ax.set_xticklabels([f"$\\kappa={k}$" for k in kappas])
    ax.set_xlabel("Asymmetric Overestimation Penalty $\\kappa$")
    ax.set_ylabel("Mean Asymmetric Warranty Loss $L_\\kappa$ (log scale)")
    ax.set_title(f"(b) IW-APCS vs. Strong Baselines ({sum_v4['total_portfolios_simulated']:,} Portfolios)")
    _clean_ax(ax, "y"); ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    _save_both(fig, "fig6_cloud_conformal_stress_grid")


def main() -> None:
    manifest = pd.read_csv(PROC / "cells_manifest.csv")
    traj_df = pd.read_csv(RESULTS / "gpu_v2_traj_audit.csv")
    eb_df = pd.read_csv(RESULTS / "gpu_v2_eol_benchmark.csv")
    co_df = pd.read_csv(RESULTS / "gpu_v2_chemistry_ood.csv")
    gpu_sum = json.loads((RESULTS / "gpu_v2_benchmark_summary.json").read_text(encoding="utf-8"))
    sum_a = json.loads((RESULTS / "cloud_v2_track_a_summary.json").read_text(encoding="utf-8"))
    rec_a = pd.read_csv(RESULTS / "cloud_v2_track_a_records.csv")
    sum_v4 = json.loads((RESULTS / "cloud_v4_iw_apcs_summary.json").read_text(encoding="utf-8"))

    plot_fig1(manifest, traj_df, gpu_sum)
    plot_fig2(sum_a, rec_a)
    plot_fig3(eb_df)
    plot_fig4(co_df, eb_df)
    plot_fig5(eb_df, sum_v4)
    plot_fig6(sum_v4)
    print("[DONE] All 6 v2 vector PDFs & PNGs generated.")


if __name__ == "__main__":
    main()
