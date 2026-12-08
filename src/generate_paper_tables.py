#!/usr/bin/env python3
"""Generate bulletproof v2 LaTeX tables & verified numbers manifest from v2 GPU & v4 Cloud datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
TABLES_DIR = ROOT / "paper" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def tex_escape(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("#", "\\#")
    )


def fmt_chem(c: str) -> str:
    mp = {
        "NMC_LCO": "NMC/LCO",
        "NMC_NCA": "NMC/NCA",
        "Layered_Oxide": "Layered Oxide",
        "Olivine_LFP": "Olivine (LFP)",
        "Na_ion": "Na-ion",
        "Zn_ion": "Zn-ion",
        "ALL_EXCL_ZN_ION": r"\textbf{All excl.\ Zn-ion}",
    }
    return mp.get(c, tex_escape(c))


def bold_if(txt: str, cond: bool) -> str:
    return f"\\textbf{{{txt}}}" if cond else txt


def generate_table1_datasets(manifest_df: pd.DataFrame) -> dict[str, Any]:
    ref_map = {
        "MATR": r"\cite{severson2019data,tan2025batterylife}",
        "HUST": r"\cite{ma2022hust,tan2025batterylife}",
        "SNL": r"\cite{preger2020degradation,tan2025batterylife}",
        "Tongji": r"\cite{zhu2022relaxation,tan2025batterylife}",
        "XJTU": r"\cite{wang2024pinn,tan2025batterylife}",
        "MICH": r"\cite{weng2021formation,tan2025batterylife}",
        "MICH_EXP": r"\cite{weng2021formation,tan2025batterylife}",
        "CALCE": r"\cite{zhang2024batteryml,tan2025batterylife}",
        "HNEI": r"\cite{zhang2024batteryml,tan2025batterylife}",
        "RWTH": r"\cite{zhang2024batteryml,tan2025batterylife}",
        "UL_PUR": r"\cite{zhang2024batteryml,tan2025batterylife}",
    }

    df = manifest_df.copy()
    # Unified full-trajectory knee definition: Knees are exclusively evaluated on full_traj_valid == 1
    df["knee_full"] = ((df["has_knee"] == 1) & (df["is_full_traj_valid"] == 1)).astype(int)

    grp = (
        df.groupby(["dataset", "chemistry_group"], as_index=False)
        .agg(
            total=("cell_id", "count"),
            eol=("is_eol_valid", "sum"),
            full=("is_full_traj_valid", "sum"),
            knee=("knee_full", "sum"),
            tmin=("temp_C", "min"),
            tmax=("temp_C", "max"),
            qmin=("nominal_capacity_Ah", "min"),
            qmax=("nominal_capacity_Ah", "max"),
        )
        .sort_values(["chemistry_group", "dataset"])
        .reset_index(drop=True)
    )

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Summary of the 16 curated multi-chemistry aging benchmarks (20 dataset--chemistry subsets, $N=961$ cells; 47 single-cycle glitches out of 795,918 cycles [0.0059\%] despiked). Bacon--Watts knees are counted strictly on complete full trajectories ($n=578$ knees; $n=555$ with confirmed 80\% SOH EOL labels), guaranteeing $\text{Knees} \le \text{Full Traj.}$ per row. Note: \texttt{CALB} ($n=27$, 58~Ah modules) yields 1 full trajectory because most cells contain sparse discrete checkup points.}",
        r"\label{tab:datasets}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrccc}",
        r"\toprule",
        r"Dataset & Chemistry & Total & Valid EOL & Full Traj. & Knees & Temp.\ ($^\circ$C) & Cap.\ (Ah) & Source \\",
        r"\midrule",
    ]

    for _, r in grp.iterrows():
        ds = str(r["dataset"])
        ch = fmt_chem(str(r["chemistry_group"]))
        tmin, tmax = float(r["tmin"]), float(r["tmax"])
        temp_str = f"{tmin:.0f}" if abs(tmin - tmax) < 0.1 else f"{tmin:.0f}--{tmax:.0f}"
        qmin, qmax = float(r["qmin"]), float(r["qmax"])
        if qmax < 0.01:
            cap_str = f"{qmin*1000:.2f}--{qmax*1000:.2f}~mAh"
        elif abs(qmin - qmax) < 1e-3:
            cap_str = f"{qmin:.2f}"
        else:
            cap_str = f"{qmin:.2f}--{qmax:.2f}"
        lines.append(
            f"\\texttt{{{tex_escape(ds)}}} & {ch} & {int(r['total'])} & {int(r['eol'])} & "
            f"{int(r['full'])} & {int(r['knee'])} & {temp_str} & {cap_str} & {ref_map.get(ds, r'\cite{tan2025batterylife}')} \\\\"
        )

    tot_n = int(len(df))
    tot_eol = int(df["is_eol_valid"].sum())
    tot_full = int(df["is_full_traj_valid"].sum())
    tot_knee = int(df["knee_full"].sum())
    lines.extend([
        r"\midrule",
        f"\\textbf{{Total (16 benchmarks)}} & \\textbf{{4 macro / 8 sub}} & \\textbf{{{tot_n}}} & "
        f"\\textbf{{{tot_eol}}} & \\textbf{{{tot_full}}} & \\textbf{{{tot_knee}}} & "
        r"\textbf{0--45} & \textbf{0.2~mAh--58~Ah} & -- \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ])
    (TABLES_DIR / "table1_datasets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "total_cells": tot_n,
        "valid_eol_cells": tot_eol,
        "valid_full_traj_cells": tot_full,
        "full_traj_knees": tot_knee,
        "full_traj_knees_with_eol": int(((df["knee_full"] == 1) & (df["is_eol_valid"] == 1)).sum()),
        "spikes_repaired": int(df["spike_repairs"].sum()),
        "total_cycles": int(df["n_cycles_recorded"].sum()),
    }


def generate_table2_traj_audit(traj_df: pd.DataFrame) -> dict[str, Any]:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Module A trajectory physical-consistency audit ($n=818$ full-trajectory cells, $N_0=50 \to H=64$, uniform 180-epoch budget across 3 random seeds). Alongside raw micro-rebound violations ($\Delta\widehat{S}_t > 10^{-4}$), we report macroscopic $>1\%$ SOH rebounds (\texttt{PVR-1\%}), median per-cell rebound, and strong post-hoc monotonic baselines (\texttt{+CumMin}, \texttt{+Isotonic}). Zero-training/zero-shot \texttt{M\_dual-Extrap} and \texttt{Chronos-Bolt} rows are fold-invariant across Panels~A--C.}",
        r"\label{tab:traj_audit}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & RMSE (Mean$\pm$Std) & MAE (Mean$\pm$Std) & PVR ($>10^{-4}$, \%) & PVR-1\% (\%) & Step Viol.\ (\%) & Med.\ MaxReb & Worst MaxReb \\",
        r"\midrule",
    ]
    lvl_titles = [
        ("L1_cell_random", r"\multicolumn{8}{l}{\textit{Panel A: L1 Cell-Random 5-Fold ($n=818$, label-free hash split)}} \\"),
        ("L2_cross_protocol", r"\multicolumn{8}{l}{\textit{Panel B: L2 Cross-Protocol Blind Split ($n=818$)}} \\"),
        ("L4_macro_chemistry", r"\multicolumn{8}{l}{\textit{Panel C: L4 Macro-Chemistry Leave-One-Family-Out ($n=818$, 4 macro families)}} \\"),
    ]
    model_order = [
        "Ground-Truth",
        "M_dual-Extrap",
        "Chronos-Bolt-Mini",
        "Chronos-Bolt+CumMin",
        "Chronos-Bolt+Isotonic",
        "MLP-Seq",
        "MLP-Seq+CumMin",
        "PatchTST-Seq",
        "PatchTST-Seq+CumMin",
        "Mono-PhysNet-Traj",
    ]

    for idx_l, (lvl, htex) in enumerate(lvl_titles):
        if idx_l > 0:
            lines.append(r"\midrule")
        lines.append(htex)
        lines.append(r"\midrule")
        sub = traj_df[traj_df["eval_level"] == lvl].set_index("model")
        non_gt = sub.drop(index=["Ground-Truth"])
        best_rmse = float(non_gt["traj_rmse_mean"].min())
        best_mae = float(non_gt["traj_mae_mean"].min())

        for m in model_order:
            r = sub.loc[m]
            disp = r"\textbf{\texttt{Mono-PhysNet-Traj}}" if m == "Mono-PhysNet-Traj" else f"\\texttt{{{tex_escape(m)}}}"
            if m == "Ground-Truth":
                lines.append(
                    f"\\textit{{{m}}} & -- & -- & {r['pvr_cell_pct']:.2f} & {r['pvr_cell_1pct']:.2f} & "
                    f"{r['pvr_step_pct']:.2f} & {r['med_max_rebound']:.5f} & {r['max_rebound']:.4f} \\\\"
                )
            else:
                r_str = f"{r['traj_rmse_mean']:.5f}" + (f"$\\pm${r['traj_rmse_std']:.5f}" if r["n_seeds"] > 1 else "")
                m_str = f"{r['traj_mae_mean']:.5f}" + (f"$\\pm${r['traj_mae_std']:.5f}" if r["n_seeds"] > 1 else "")
                lines.append(" & ".join([
                    disp,
                    bold_if(r_str, abs(r["traj_rmse_mean"] - best_rmse) < 1e-6),
                    bold_if(m_str, abs(r["traj_mae_mean"] - best_mae) < 1e-6),
                    f"{r['pvr_cell_pct']:.2f}",
                    f"{r['pvr_cell_1pct']:.2f}",
                    f"{r['pvr_step_pct']:.2f}",
                    f"{r['med_max_rebound']:.5f}",
                    f"{r['max_rebound']:.4f}",
                ]) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (TABLES_DIR / "table2_traj_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return traj_df.to_dict(orient="records")


def generate_table3_ood_main(eb_df: pd.DataFrame) -> dict[str, Any]:
    sub = eb_df[eb_df["window_n0"] == 50].copy()
    lvls = [
        ("L1_cell_random", r"\multicolumn{11}{l}{\textit{Panel A: L1 Cell-Random 5-Fold ($n=831$, 5 seeds, label-free hash)}} \\"),
        ("L2_cross_protocol", r"\multicolumn{11}{l}{\textit{Panel B: L2 Cross-Protocol Blind Split ($n=831$, 5 seeds)}} \\"),
        ("L3_cross_temp", r"\multicolumn{11}{l}{\textit{Panel C: L3 Cross-Temperature Blind Split ($n=831$, 5 seeds)}} \\"),
        ("L4_macro_chemistry", r"\multicolumn{11}{l}{\textit{Panel D: L4 Cross-Chemistry Macro-Family Leave-One-Out ($n=831$, 4 families, 5 seeds)}} \\"),
    ]
    models = [
        "Dummy-GeoMean",
        "Severson-ElasticNet",
        "Ridge-DEM+Mech",
        "Ridge (ScaleFree)",
        "LightGBM-Point",
        "LightGBM-Q(opt)",
        "MLP-Deep",
        "PatchTST-1D",
        "iTransformer-Tab",
        "Chronos-Bolt-ZS",
        "Mono-PhysNet (ScaleFree)",
        "Mono-PhysNet",
    ]
    comp_models = [m for m in models if m != "Dummy-GeoMean"]  # LightGBM-Q(opt) competes on equal footing!

    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{Module B 5-seed OOD early-life EOL benchmark ($N_0=50$, $n=831$, uniform 180-epoch neural budget). Both pointwise (\texttt{MAPE}, \texttt{MedAPE}, \texttt{RMSLE}, \texttt{Loss}$_5$) and group-nested Bayes-motivated \texttt{IW-APCS} ($\kappa=5$) results are reported alongside \texttt{Fixed-Discount(0.75)}. Here \texttt{Cov (\%)} denotes empirical one-sided safe coverage $P(\hat{y}\le y)$ under target quantile $\tau_5=83.3\%$ (typically $>90\%$ after importance weighting). All learned models including \texttt{LightGBM-Q(opt)} ($q=1/6$) compete on equal footing; best per panel (excl.\ Dummy) is boldfaced. Across the 11 learned models (excl.\ Dummy), post-\texttt{IW-APCS} arithmetic mean \texttt{Over25} rates are $2.84\%$ (\texttt{L1}, range $2.02\%$--$3.47\%$), $2.43\%$ (\texttt{L2}, $1.28\%$--$3.68\%$), $4.43\%$ (\texttt{L3}, $2.29\%$--$10.47\%$), and $4.66\%$ (\texttt{L4}, $1.81\%$--$8.66\%$).}",
        r"\label{tab:ood_main}",
        r"{\renewcommand{\arraystretch}{0.76}\setlength{\tabcolsep}{5.2pt}\setlength{\aboverulesep}{0.25ex}\setlength{\belowrulesep}{0.25ex}%",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{5}{c}{Raw Uncalibrated Model} & \multicolumn{1}{c}{\texttt{Disc75}} & \multicolumn{4}{c}{+ \texttt{IW-APCS} ($\kappa=5$)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-7}\cmidrule(lr){8-11}",
        r"Model & MAPE & MedAPE & RMSLE & Over25 & Loss$_5$ & Loss$_5$ & Over25 & Cov (\%) & Loss$_5$ & CVaR-5\% \\",
        r"\midrule",
    ]
    out_summary = {}

    for idx_l, (lvl, htex) in enumerate(lvls):
        if idx_l > 0:
            lines.append(r"\midrule")
        lines.append(htex)
        lines.append(r"\midrule")
        ldf = sub[sub["eval_level"] == lvl].set_index("model")
        csub = ldf.loc[comp_models]

        b_rmape = float(csub["raw_mape"].min())
        b_rmed = float(csub["raw_medape"].min())
        b_rrms = float(csub["raw_rmsle"].min())
        b_rov = float(csub["raw_over25"].min())
        b_rloss = float(csub["raw_loss_k5"].min())
        b_dloss = float(csub["disc75_loss_k5"].min())
        b_iov = float(csub["iw5_over25"].min())
        b_icov = float(csub["iw5_emp_cov"].max())
        b_iloss = float(csub["iw5_loss_k5"].min())
        b_icv = float(csub["iw5_cvar5_k5"].min())
        out_summary[lvl] = ldf.to_dict(orient="index")

        for m in models:
            r = ldf.loc[m]
            is_c = m in comp_models
            short_m = m.replace("Chronos-Bolt-ZS", "Chronos-ZS").replace("Severson-ElasticNet", "Severson-ENet").replace(" (ScaleFree)", "-SF")
            disp = r"\textbf{\texttt{" + tex_escape(short_m) + r"}}" if m == "Mono-PhysNet" else r"\texttt{" + tex_escape(short_m) + r"}"
            vals = [
                disp,
                bold_if(f"{r['raw_mape']:.2f}", is_c and abs(r["raw_mape"] - b_rmape) < 1e-6),
                bold_if(f"{r['raw_medape']:.2f}", is_c and abs(r["raw_medape"] - b_rmed) < 1e-6),
                bold_if(f"{r['raw_rmsle']:.3f}", is_c and abs(r["raw_rmsle"] - b_rrms) < 1e-6),
                bold_if(f"{r['raw_over25']:.2f}", is_c and abs(r["raw_over25"] - b_rov) < 1e-6),
                bold_if(f"{r['raw_loss_k5']:.3f}", is_c and abs(r["raw_loss_k5"] - b_rloss) < 1e-6),
                bold_if(f"{r['disc75_loss_k5']:.3f}", is_c and abs(r["disc75_loss_k5"] - b_dloss) < 1e-6),
                bold_if(f"{r['iw5_over25']:.2f}", is_c and abs(r["iw5_over25"] - b_iov) < 1e-6),
                bold_if(f"{r['iw5_emp_cov']:.1f}", is_c and abs(r["iw5_emp_cov"] - b_icov) < 1e-6),
                bold_if(f"{r['iw5_loss_k5']:.3f}", is_c and abs(r["iw5_loss_k5"] - b_iloss) < 1e-6),
                bold_if(f"{r['iw5_cvar5_k5']:.3f}", is_c and abs(r["iw5_cvar5_k5"] - b_icv) < 1e-6),
            ]
            lines.append(" & ".join(vals) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}%", r"}", r"\end{table}"])
    (TABLES_DIR / "table3_ood_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_summary


def generate_table4_cross_chem(co_df: pd.DataFrame, eb_df: pd.DataFrame) -> dict[str, Any]:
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
    macro_groups = ["Layered_Oxide", "Olivine_LFP", "Zn_ion", "Na_ion"]
    sub_groups = ["NMC", "LFP", "Zn-ion", "NCA", "Na-ion", "NMC_LCO", "LCO", "NMC_NCA", "ALL_EXCL_ZN_ION"]
    sub_base = ["NMC", "LFP", "Zn-ion", "NCA", "Na-ion", "NMC_LCO", "LCO", "NMC_NCA"]

    co_m = co_df[co_df["level"] == "L4_macro_chemistry"].set_index(["heldout_group", "model"])
    co_s = co_df[co_df["level"] == "L4_sub_chemistry"].set_index(["heldout_group", "model"])

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Cross-chemistry leave-one-out breakdown ($N_0=50$, 5-seed ensemble predictions) across both 4 true macro families (Panel~A) and 8 sub-chemistries (Panel~B, explicitly separating \textbf{All excl.\ Zn-ion} to avoid single-subset dominance), including scale-free \texttt{Mono-SF}. \textbf{Overall} rows report exact $n$-weighted averages of the ensemble subgroup metrics (slightly lower than Table~3 per-seed means by Jensen's inequality; aggregate MedAPE omitted as sample medians are non-additive).}",
        r"\label{tab:cross_chem}",
        r"{\setlength{\tabcolsep}{3.5pt}%",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lr" + "r" * len(models) + "}",
        r"\toprule",
        "Held-out Group & $n$ & " + " & ".join(f"\\texttt{{{m[1]}}}" for m in models) + r" \\",
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Panel A: Strict 4 Macro-Family Leave-One-Out --- Raw MAPE / (MedAPE) \%}} \\",
        r"\midrule",
    ]

    w_m_counts = np.array([float(co_m.loc[(g, models[0][0]), "n_cells"]) for g in macro_groups])
    for g in macro_groups:
        n_c = int(co_m.loc[(g, models[0][0]), "n_cells"])
        mapes = [float(co_m.loc[(g, m[0]), "raw_mape"]) for m in models]
        meds = [float(co_m.loc[(g, m[0]), "raw_medape"]) for m in models]
        b_m = min(mapes)
        cells = [bold_if(f"{v:.1f} ({mv:.1f})", abs(v - b_m) < 1e-6) for v, mv in zip(mapes, meds)]
        lines.append(f"{fmt_chem(g)} & {n_c} & " + " & ".join(cells) + r" \\")

    tot_mapes_m = [
        float(np.average([float(co_m.loc[(g, m[0]), "raw_mape"]) for g in macro_groups], weights=w_m_counts))
        for m in models
    ]
    b_tm = min(tot_mapes_m)
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Overall Macro L4}} & \\textbf{{{int(w_m_counts.sum())}}} & "
        + " & ".join(bold_if(f"{v:.1f} (--)", abs(v - b_tm) < 1e-6) for v in tot_mapes_m)
        + r" \\"
    )

    lines.extend([
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Panel B: 8 Sub-Chemistries --- Post-\texttt{IW-APCS} Loss$_5$ ($\downarrow$) \& Overall vs.\ Excl.\ Zn-ion}} \\",
        r"\midrule",
    ])
    for g in sub_groups:
        n_c = int(co_s.loc[(g, models[0][0]), "n_cells"])
        losses = [float(co_s.loc[(g, m[0]), "iw5_loss_k5"]) for m in models]
        b_l = min(losses)
        cells = [bold_if(f"{v:.3f}", abs(v - b_l) < 1e-6) for v in losses]
        lines.append(f"{fmt_chem(g)} & {n_c} & " + " & ".join(cells) + r" \\")

    w_s_counts = np.array([float(co_s.loc[(g, models[0][0]), "n_cells"]) for g in sub_base])
    tot_loss_s = [
        float(np.average([float(co_s.loc[(g, m[0]), "iw5_loss_k5"]) for g in sub_base], weights=w_s_counts))
        for m in models
    ]
    b_ls = min(tot_loss_s)
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Overall Sub L4}} & \\textbf{{{int(w_s_counts.sum())}}} & "
        + " & ".join(bold_if(f"{v:.3f}", abs(v - b_ls) < 1e-6) for v in tot_loss_s)
        + r" \\"
    )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}%", r"}", r"\end{table}"])
    (TABLES_DIR / "table4_cross_chemistry.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Export exact n-weighted ensemble comparison numbers cleanly
    excl_mapes = {m[0]: float(co_s.loc[("ALL_EXCL_ZN_ION", m[0]), "raw_mape"]) for m in models}
    excl_meds = {m[0]: float(co_s.loc[("ALL_EXCL_ZN_ION", m[0]), "raw_medape"]) for m in models}
    excl_losses = {m[0]: float(co_s.loc[("ALL_EXCL_ZN_ION", m[0]), "iw5_loss_k5"]) for m in models}
    sub_all_losses = dict(zip([m[0] for m in models], [round(v, 3) for v in tot_loss_s]))
    return {
        "macro_overall_mape": dict(zip([m[0] for m in models], [round(v, 2) for v in tot_mapes_m])),
        "sub_overall_iw5_loss": sub_all_losses,
        "excl_zn_mape": excl_mapes,
        "excl_zn_medape": excl_meds,
        "excl_zn_iw5_loss": excl_losses,
    }


def generate_table5_cloud_stress(sum_a: dict[str, Any], sum_v4: dict[str, Any]) -> None:
    sh_a_done, sh_a_tot = int(sum_a["shards_done"]), int(sum_a["shards_total"])
    rec_a = int(sum_a["records_count"])
    sh_4_done, sh_4_tot = int(sum_v4["shards_done"]), int(sum_v4["shards_total"])
    rec_4 = int(sum_v4["records_count"])
    port_4 = int(sum_v4["total_portfolios_simulated"])

    pooled_reds = []
    for bk in sum_v4["by_kappa"]:
        pr = 100.0 * (float(bk["flat90_loss_mean"]) - float(bk["iw_loss_mean"])) / max(1e-9, float(bk["flat90_loss_mean"]))
        pooled_reds.append(f"{pr:+.2f}\\%")
    pooled_str = ", ".join(pooled_reds)

    port_4_tex = f"{port_4:,}".replace(",", "{,}")
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Large-scale C++17 cloud audits across 961-cell corpus. "
            f"Panel~A reports Track~A retrospective mechanistic identifiability and early-window ($N_0 \\le 100$) extrapolation limitations ({sh_a_done}/{sh_a_tot} shards, {rec_a:,} jobs $\\times$ 250 bootstraps); $N_{{\\text{{fit}}}} / N_{{\\text{{EOL}}}}$ separates the trajectory-fitting sample count from the valid-EOL subset serving as the denominator for EOL \\texttt{{Over25}} metrics. "
            f"Panels~B--C report Wave~4 population-level Bayes \\texttt{{IW-APCS}} stress grid ({sh_4_done}/{sh_4_tot} shards, {rec_4:,} configs $= 5\\text{{ levels}} \\times 4\\text{{ windows}} \\times 4\\text{{ ablations}} \\times 6\\,\\kappa \\times 1{{,}}000$ portfolios $= {port_4_tex}$ portfolios) against \\texttt{{Disc75}} and \\texttt{{Flat-q90}}. "
            f"In Panel~B, \\texttt{{Cfg.\\ Red.\\ / Flat90}} reports the equal-weight mean of per-configuration relative loss reductions across the 80 configs per $\\kappa$ (preventing extreme OOD loss dominance); by contrast, pooled-mean loss changes (comparing the \\texttt{{IW-APCS Loss}} and \\texttt{{Flat90 Loss}} columns directly) across $\\kappa=\\{{1,2,3,5,10,20\\}}$ are {pooled_str}. Best loss per row is boldfaced.}}"
        ),
        r"\label{tab:cloud_stress}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textit{Panel A: Track A Poly2 Monotonicity Violation \& Mechanistic Identifiability Audit (400/400 Shards)}} \\",
        r"\midrule",
        r"Window $N_0$ & $N_{\text{fit}} / N_{\text{EOL}}$ & Poly2 Viol.\ (\%) & Boot Viol.\ (\%) & Mech.\ Viol.\ (\%) & $M_{\text{dual}}$ BIC Win (\%) & $M_{\text{sei}}$ RMSE & $M_{\text{dual}}$ RMSE & $M_{\text{dual}}$ Over25 (\%) \\",
        r"\midrule",
    ]
    win_rows = sorted(sum_a["by_window"], key=lambda x: (9999 if x["n_win"] == 0 else x["n_win"]))
    for w in win_rows:
        nw = int(w["n_win"])
        label = r"Full (post-hoc)" if nw == 0 else f"$N_0={nw}$ (pred.)"
        lines.append(
            f"{label} & {int(w['n_cells'])} / {int(w['n_eol_eval'])} & {w['poly2_viol_pct']:.2f} & {w['boot_poly2_viol_mean_pct']:.2f} & "
            f"{w['mech_monotonic_viol_pct']:.2f} & {w['pct_dual_beats_sei_bic']:.2f} & "
            f"{w['sei_rmse_mean']:.5f} & {w['dual_rmse_mean']:.5f} & {w['dual_over25_pct']:.2f} \\\\"
        )

    kt = sum_a["full_traj_knee_audit"]
    early_ov = [float(w["dual_over25_pct"]) for w in sum_a["by_window"] if int(w["n_win"]) > 0]
    ov_min, ov_max = min(early_ov), max(early_ov)
    lines.extend([
        r"\midrule",
        (
            f"\\multicolumn{{9}}{{l}}{{Post-hoc retrospective fit on $n={int(kt['n_knee_cells'])}$ confirmed-knee full curves: "
            f"$M_{{\\text{{sei}}}}$ MAPE $= {kt['sei_mape_on_knee']:.2f}\\%$ vs.\\ $M_{{\\text{{dual}}}}$ MAPE $= {kt['dual_mape_on_knee']:.2f}\\%$ "
            f"(not early prognosis; early $N_0\\le 100$ extrapolation yields ${ov_min:.1f}\\%$--${ov_max:.1f}\\%$ Over25).}} \\\\"
        ),
        r"\midrule",
        (
            f"\\multicolumn{{9}}{{l}}{{\\textit{{Panel B: Wave 4 Population-Level Bayes \\texttt{{IW-APCS}} Stress Grid Across $\\kappa$ ({sh_4_done}/{sh_4_tot} Shards, {rec_4:,} Configs)}}}} \\\\"
        ),
        r"\midrule",
        r"Penalty $\kappa$ & $\bar{q}^*_{\kappa}$ & Raw Loss & Disc75 Loss & Flat90 Loss & \texttt{IW-APCS} Loss & Cfg.\ Red.\ / Flat90 & Det.\ Win / Flat90 & \texttt{IW} Over25 (\%) \\",
        r"\midrule",
    ])

    for bk in sum_v4["by_kappa"]:
        kval = int(bk["kappa"])
        r_l = float(bk["raw_loss_mean"])
        d_l = float(bk["disc75_loss_mean"])
        f_l = float(bk["flat90_loss_mean"])
        i_l = float(bk["iw_loss_mean"])
        best_l = min(r_l, d_l, f_l, i_l)
        lines.append(
            f"$\\kappa={kval}$ & {bk['iw_q_shift_mean']:.3f} & "
            f"{bold_if(f'{r_l:.3f}', abs(r_l - best_l) < 1e-6)} & "
            f"{bold_if(f'{d_l:.3f}', abs(d_l - best_l) < 1e-6)} & "
            f"{bold_if(f'{f_l:.3f}', abs(f_l - best_l) < 1e-6)} & "
            f"{bold_if(f'{i_l:.3f}', abs(i_l - best_l) < 1e-6)} & "
            f"{bk['loss_red_vs_flat90_pct']:+.2f}\\% & "
            f"{bk['det_win_vs_flat90_pct']:.1f}\\% & {bk['iw_over25_mean']:.2f} \\\\"
        )

    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel C: Scale-Free vs.\ Full Feature Ablation (Wave 4 Group-Nested Ridge Grid)}} \\",
        r"\midrule",
        r"Eval Level & Ablation & Configs & Raw MAPE & Raw MedAPE & Raw RMSLE & \texttt{IW} Over25 & \texttt{IW} Cov (\%) & Loss Red.\ ($\kappa\ge3$) \\",
        r"\midrule",
    ])
    for ab in sum_v4["by_eval_level_and_ablation"]:
        lvl_s = str(ab["eval_level"]).replace("_cell_random", ": Cell").replace("_cross_protocol", ": Proto").replace("_cross_temp", ": Temp").replace("_macro_chemistry", ": Macro").replace("_sub_chemistry", ": Sub")
        ab_t = r"\texttt{" + tex_escape(str(ab["ablation"])) + "}"
        lines.append(
            f"{lvl_s} & {ab_t} & {int(ab['n_configs'])} & {ab['raw_mape_mean']:.2f} & "
            f"{ab['raw_medape_mean']:.2f} & {ab['raw_rmsle_mean']:.3f} & {ab['iw_over25_mean']:.2f} & "
            f"{ab['iw_emp_cov_mean']:.1f} & \\textbf{{{ab['loss_red_vs_raw_k_ge3_pct']:.2f}\\%}} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (TABLES_DIR / "table5_cloud_stress.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    manifest_df = pd.read_csv(PROC_DIR / "cells_manifest.csv")
    traj_df = pd.read_csv(RESULTS_DIR / "gpu_v2_traj_audit.csv")
    eb_df = pd.read_csv(RESULTS_DIR / "gpu_v2_eol_benchmark.csv")
    co_df = pd.read_csv(RESULTS_DIR / "gpu_v2_chemistry_ood.csv")
    sum_a = json.loads((RESULTS_DIR / "cloud_v2_track_a_summary.json").read_text(encoding="utf-8"))
    sum_v4 = json.loads((RESULTS_DIR / "cloud_v4_iw_apcs_summary.json").read_text(encoding="utf-8"))

    m1 = generate_table1_datasets(manifest_df)
    m2 = generate_table2_traj_audit(traj_df)
    m3 = generate_table3_ood_main(eb_df)
    m4 = generate_table4_cross_chem(co_df, eb_df)
    generate_table5_cloud_stress(sum_a, sum_v4)

    manifest_out = {
        "datasets": m1,
        "traj_audit": m2,
        "ood_n0_50": m3,
        "cross_chem_n0_50": m4,
        "cloud_track_a": sum_a,
        "cloud_wave4_iw_apcs": sum_v4,
    }
    (RESULTS_DIR / "paper_numbers_manifest_v2.json").write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[OK] Generated bulletproof v2 LaTeX tables & paper_numbers_manifest_v2.json")


if __name__ == "__main__":
    main()
