#!/usr/bin/env python3
"""Generate V2 LaTeX tables & verified numbers manifest from full V2 GPU & local/Wave4 results."""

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

    tot_n = int(len(df))
    tot_eol = int(df["is_eol_valid"].sum())
    tot_full = int(df["is_full_traj_valid"].sum())
    tot_knee = int(df["knee_full"].sum())
    tot_knee_eol = int(((df["knee_full"] == 1) & (df["is_eol_valid"] == 1)).sum())
    tot_spikes = int(df["spike_repairs"].sum()) if "spike_repairs" in df.columns else 0
    tot_cycles = int(df["n_cycles_recorded"].sum()) if "n_cycles_recorded" in df.columns else 0
    spike_pct = (100.0 * tot_spikes / max(1, tot_cycles))

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            f"\\caption{{Summary of the 16 curated multi-chemistry aging benchmarks (20 dataset--chemistry subsets, $N={tot_n}$ cells; "
            f"{tot_spikes} isolated single-cycle glitches out of {tot_cycles:,} cycles [{spike_pct:.4f}\\%] repaired via two-neighbor linear averages). "
            f"All temperatures reflect official README nominal ambient chamber temperatures ($T_{{\\text{{ambient}}}}$). "
            f"Bacon--Watts knees are counted strictly on complete full trajectories ($n={tot_knee}$ knees; $n={tot_knee_eol}$ with confirmed 80\\% SOH EOL labels), "
            f"guaranteeing $\\text{{Knees}} \\le \\text{{Full Traj.}}$ per row.}}"
        ),
        r"\label{tab:datasets}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrccc}",
        r"\toprule",
        r"Dataset & Chemistry & Total & Valid EOL & Full Traj. & Knees & $T_{\text{ambient}}$ ($^\circ$C) & Cap.\ (Ah) & Source \\",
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

    t_all_min = float(df["temp_C"].min())
    t_all_max = float(df["temp_C"].max())
    lines.extend([
        r"\midrule",
        f"\\textbf{{Total (16 benchmarks)}} & \\textbf{{4 macro / 8 sub}} & \\textbf{{{tot_n}}} & "
        f"\\textbf{{{tot_eol}}} & \\textbf{{{tot_full}}} & \\textbf{{{tot_knee}}} & "
        f"\\textbf{{{t_all_min:.0f}--{t_all_max:.0f}}} & \\textbf{{0.2~mAh--58~Ah}} & -- \\\\",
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
        "full_traj_knees_with_eol": tot_knee_eol,
        "spikes_repaired": tot_spikes,
        "total_cycles": tot_cycles,
    }


def generate_table2_traj_audit(traj_df: pd.DataFrame) -> dict[str, Any]:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Module A trajectory physical-consistency audit ($n=818$ full-trajectory cells, $N_0=50 \to H=64$, uniform 180-epoch budget across 3 random seeds). Alongside micro-rebound violations ($\Delta\widehat{S}_t > 10^{-4}$), we report macroscopic $>1\%$ SOH rebounds (\texttt{PVR-1\%}), median per-cell rebound, worst-seed rebound (\texttt{Worst MaxReb}), post-hoc monotonic projections (\texttt{+CumMin}, \texttt{+Isotonic}), and the no-physics monotonic ablation (\texttt{Mono-NoPhys-Traj}). Best RMSE/MAE per panel is boldfaced.}",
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
        "MLP-Seq+Isotonic",
        "PatchTST-Seq",
        "PatchTST-Seq+CumMin",
        "PatchTST-Seq+Isotonic",
        "Mono-NoPhys-Traj",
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
            disp = f"\\texttt{{{tex_escape(m)}}}"
            if m == "Ground-Truth":
                lines.append(
                    f"\\textit{{{m}}} & -- & -- & {r['pvr_cell_pct']:.2f} & {r['pvr_cell_1pct']:.2f} & "
                    f"{r['pvr_step_pct']:.2f} & {r['med_max_rebound']:.5f} & {r['max_rebound_worst']:.4f} \\\\"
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
                    f"{r['max_rebound_worst']:.4f}",
                ]) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (TABLES_DIR / "table2_traj_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return traj_df.to_dict(orient="records")


def generate_table3_ood_main(eb_df: pd.DataFrame) -> dict[str, Any]:
    sub = eb_df[eb_df["window_n0"] == 50].copy()
    lvls = [
        ("L1_cell_random", r"\multicolumn{15}{l}{\textit{Panel A: L1 Cell-Random 5-Fold ($n=831$, label-free hash)}} \\"),
        ("L2_cross_protocol", r"\multicolumn{15}{l}{\textit{Panel B: L2 Cross-Protocol Blind Split ($n=831$)}} \\"),
        ("L3_cross_temp", r"\multicolumn{15}{l}{\textit{Panel C: L3 Cross-Temperature Blind Split ($n=831$)}} \\"),
        ("L4_macro_chemistry", r"\multicolumn{15}{l}{\textit{Panel D: L4 Cross-Chemistry Macro-Family Leave-One-Out ($n=831$, 4 families)}} \\"),
        ("L4_sub_chemistry", r"\multicolumn{15}{l}{\textit{Panel E: L4 Sub-Chemistry Leave-One-Out ($n=831$, 8 sub-chemistries)}} \\"),
        ("L4_lodo_dataset", r"\multicolumn{15}{l}{\textit{Panel F: L4 Leave-One-Dataset-Out ($n=831$, 16 datasets)}} \\"),
    ]
    models = [
        "Dummy-GeoMean",
        "Severson-ElasticNet",
        "Ridge-DEM+Mech",
        "Ridge (ScaleFree)",
        "LightGBM-Point",
        "LightGBM-Q(unweighted)",
        "LightGBM-Q(1/Y-wt)",
        "MLP-Deep",
        "PatchTST-1D",
        "iTransformer-Tab",
        "Chronos-Bolt-ForecastStats+DEM4+Ridge",
        "Mono-PhysNet (ScaleFree)",
        "Mono-PhysNet",
    ]
    comp_models = [m for m in models if m != "Dummy-GeoMean"]

    ov_stats: dict[str, tuple[float, float, float]] = {}
    for lvl, _ in lvls:
        c_df = sub[(sub["eval_level"] == lvl) & (sub["model"].isin(comp_models))]
        ov_stats[lvl] = (
            float(c_df["iw5_over25"].mean()),
            float(c_df["iw5_over25"].min()),
            float(c_df["iw5_over25"].max()),
        )

    lines_part1 = [
        r"\begin{table}[p]",
        r"\centering",
        (
            r"\caption{Module B OOD early-life EOL benchmark ($N_0=50$, $n=831$, uniform 180-epoch neural budget; 5 seeds for stochastic models, 1 seed for deterministic baselines \texttt{Dummy}, \texttt{Severson-ENet}, \texttt{Ridge}, and \texttt{Chronos-FStats+DEM4}). "
            r"Here \texttt{Chronos-FStats+DEM4} denotes \texttt{Chronos-Bolt-ForecastStats+}\allowbreak\texttt{DEM4+Ridge} (6 zero-shot rollout summary statistics + 4 scalar DEM descriptors), and \texttt{PatchTST-1D} consumes causal sequence length $50$ alongside tabular features. "
            r"We report raw pointwise metrics, calibration baselines (\texttt{Disc75}, \texttt{Flat90}, numerical \texttt{Direct-OOF}), and \texttt{IW-APCS} ($\kappa=5$, target $\tau_5=83.3\%$). "
            r"Across the 12 learned models (excl.\ Dummy), mean post-\texttt{IW-APCS} \texttt{Over25} rates are "
            f"${ov_stats['L1_cell_random'][0]:.2f}\\%$ (\\texttt{{L1}}, {ov_stats['L1_cell_random'][1]:.2f}\\%--{ov_stats['L1_cell_random'][2]:.2f}\\%), "
            f"${ov_stats['L2_cross_protocol'][0]:.2f}\\%$ (\\texttt{{L2}}, {ov_stats['L2_cross_protocol'][1]:.2f}\\%--{ov_stats['L2_cross_protocol'][2]:.2f}\\%), "
            f"${ov_stats['L3_cross_temp'][0]:.2f}\\%$ (\\texttt{{L3}}, {ov_stats['L3_cross_temp'][1]:.2f}\\%--{ov_stats['L3_cross_temp'][2]:.2f}\\%), "
            f"${ov_stats['L4_macro_chemistry'][0]:.2f}\\%$ (\\texttt{{L4-Macro}}, {ov_stats['L4_macro_chemistry'][1]:.2f}\\%--{ov_stats['L4_macro_chemistry'][2]:.2f}\\%), "
            f"${ov_stats['L4_sub_chemistry'][0]:.2f}\\%$ (\\texttt{{L4-Sub}}, {ov_stats['L4_sub_chemistry'][1]:.2f}\\%--{ov_stats['L4_sub_chemistry'][2]:.2f}\\%), and "
            f"${ov_stats['L4_lodo_dataset'][0]:.2f}\\%$ (\\texttt{{L4-LODO}}, {ov_stats['L4_lodo_dataset'][1]:.2f}\\%--{ov_stats['L4_lodo_dataset'][2]:.2f}\\%). Best per panel (excl.\\ Dummy) is boldfaced. Panels~A--C report \\texttt{{L1}}--\\texttt{{L3}}; Panels~D--F (\\texttt{{L4}}) continue on the next page.}}"
        ),
        r"\label{tab:ood_main}",
        r"{\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{2.8pt}\setlength{\aboverulesep}{0.25ex}\setlength{\belowrulesep}{0.25ex}%",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{5}{c}{Raw Uncalibrated Model} & \multicolumn{3}{c}{Calib.\ Baselines ($L_5$)} & \multicolumn{6}{c}{+ \texttt{IW-APCS} ($\kappa=5$)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-15}",
        r"Model & MAPE & MedAPE & RMSLE & Over25 & $L_5$ & \texttt{Disc75} & \texttt{Flat90} & \texttt{Direct} & MAPE & MedAPE & Over25 & Cov (\%) & $L_5$ & CVaR-5\% \\",
        r"\midrule",
    ]
    lines_part2 = [
        r"\begin{table}[p]",
        r"\addtocounter{table}{-1}",
        r"\centering",
        r"\caption{Module B OOD early-life EOL benchmark (continued): severe cross-chemistry and leave-one-dataset-out regimes (\texttt{L4-Macro}, \texttt{L4-Sub}, and \texttt{L4-LODO}, $N_0=50$, $n=831$). Best per panel (excl.\ Dummy) is boldfaced.}",
        r"{\renewcommand{\arraystretch}{0.92}\setlength{\tabcolsep}{2.8pt}\setlength{\aboverulesep}{0.25ex}\setlength{\belowrulesep}{0.25ex}%",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrrrrr}",
        r"\toprule",
        r"& \multicolumn{5}{c}{Raw Uncalibrated Model} & \multicolumn{3}{c}{Calib.\ Baselines ($L_5$)} & \multicolumn{6}{c}{+ \texttt{IW-APCS} ($\kappa=5$)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-15}",
        r"Model & MAPE & MedAPE & RMSLE & Over25 & $L_5$ & \texttt{Disc75} & \texttt{Flat90} & \texttt{Direct} & MAPE & MedAPE & Over25 & Cov (\%) & $L_5$ & CVaR-5\% \\",
        r"\midrule",
    ]
    out_summary = {}

    for idx_l, (lvl, htex) in enumerate(lvls):
        target_lines = lines_part1 if idx_l < 3 else lines_part2
        local_idx = idx_l if idx_l < 3 else idx_l - 3
        if local_idx > 0:
            target_lines.append(r"\midrule")
        target_lines.append(htex)
        target_lines.append(r"\midrule")
        ldf = sub[sub["eval_level"] == lvl].set_index("model")
        csub = ldf.loc[comp_models]

        b = {
            "raw_mape": float(csub["raw_mape"].min()),
            "raw_medape": float(csub["raw_medape"].min()),
            "raw_rmsle": float(csub["raw_rmsle"].min()),
            "raw_over25": float(csub["raw_over25"].min()),
            "raw_loss_k5": float(csub["raw_loss_k5"].min()),
            "disc75_loss_k5": float(csub["disc75_loss_k5"].min()),
            "flat90_loss_k5": float(csub["flat90_loss_k5"].min()),
            "dro5_loss_k5": float(csub["dro5_loss_k5"].min()),
            "iw5_mape": float(csub["iw5_mape"].min()),
            "iw5_medape": float(csub["iw5_medape"].min()),
            "iw5_over25": float(csub["iw5_over25"].min()),
            "iw5_emp_cov": float(csub["iw5_emp_cov"].max()),
            "iw5_loss_k5": float(csub["iw5_loss_k5"].min()),
            "iw5_cvar5_k5": float(csub["iw5_cvar5_k5"].min()),
        }
        out_summary[lvl] = ldf.to_dict(orient="index")

        for m in models:
            r = ldf.loc[m]
            is_c = m in comp_models
            short_m = (
                m.replace("Chronos-Bolt-ForecastStats+DEM4+Ridge", "Chronos-FStats+DEM4")
                .replace("Severson-ElasticNet", "Severson-ENet")
                .replace("LightGBM-Q(unweighted)", "LGBM-Q(unw)")
                .replace("LightGBM-Q(1/Y-wt)", "LGBM-Q(1/Y)")
                .replace(" (ScaleFree)", "-SF")
            )
            disp = r"\textbf{\texttt{" + tex_escape(short_m) + r"}}" if "Mono-PhysNet" in m else r"\texttt{" + tex_escape(short_m) + r"}"
            vals = [
                disp,
                bold_if(f"{r['raw_mape']:.2f}", is_c and abs(r["raw_mape"] - b["raw_mape"]) < 1e-6),
                bold_if(f"{r['raw_medape']:.2f}", is_c and abs(r["raw_medape"] - b["raw_medape"]) < 1e-6),
                bold_if(f"{r['raw_rmsle']:.3f}", is_c and abs(r["raw_rmsle"] - b["raw_rmsle"]) < 1e-6),
                bold_if(f"{r['raw_over25']:.2f}", is_c and abs(r["raw_over25"] - b["raw_over25"]) < 1e-6),
                bold_if(f"{r['raw_loss_k5']:.3f}", is_c and abs(r["raw_loss_k5"] - b["raw_loss_k5"]) < 1e-6),
                bold_if(f"{r['disc75_loss_k5']:.3f}", is_c and abs(r["disc75_loss_k5"] - b["disc75_loss_k5"]) < 1e-6),
                bold_if(f"{r['flat90_loss_k5']:.3f}", is_c and abs(r["flat90_loss_k5"] - b["flat90_loss_k5"]) < 1e-6),
                bold_if(f"{r['dro5_loss_k5']:.3f}", is_c and abs(r["dro5_loss_k5"] - b["dro5_loss_k5"]) < 1e-6),
                bold_if(f"{r['iw5_mape']:.2f}", is_c and abs(r["iw5_mape"] - b["iw5_mape"]) < 1e-6),
                bold_if(f"{r['iw5_medape']:.2f}", is_c and abs(r["iw5_medape"] - b["iw5_medape"]) < 1e-6),
                bold_if(f"{r['iw5_over25']:.2f}", is_c and abs(r["iw5_over25"] - b["iw5_over25"]) < 1e-6),
                bold_if(f"{r['iw5_emp_cov']:.1f}", is_c and abs(r["iw5_emp_cov"] - b["iw5_emp_cov"]) < 1e-6),
                bold_if(f"{r['iw5_loss_k5']:.3f}", is_c and abs(r["iw5_loss_k5"] - b["iw5_loss_k5"]) < 1e-6),
                bold_if(f"{r['iw5_cvar5_k5']:.3f}", is_c and abs(r["iw5_cvar5_k5"] - b["iw5_cvar5_k5"]) < 1e-6),
            ]
            target_lines.append(" & ".join(vals) + r" \\")

    lines_part1.extend([r"\bottomrule", r"\end{tabular}%", r"}%", r"}", r"\end{table}"])
    lines_part2.extend([r"\bottomrule", r"\end{tabular}%", r"}%", r"}", r"\end{table}"])
    (TABLES_DIR / "table3_ood_main.tex").write_text("\n".join(lines_part1 + [""] + lines_part2) + "\n", encoding="utf-8")
    return out_summary


def generate_table4_cross_chem(co_df: pd.DataFrame, eb_df: pd.DataFrame) -> dict[str, Any]:
    models = [
        ("Ridge-DEM+Mech", "Ridge"),
        ("LightGBM-Point", "LGBM"),
        ("LightGBM-Q(unweighted)", "LGBM-Q(u)"),
        ("LightGBM-Q(1/Y-wt)", "LGBM-Q(w)"),
        ("MLP-Deep", "MLP"),
        ("PatchTST-1D", "PatchTST"),
        ("iTransformer-Tab", "iTransf."),
        ("Chronos-Bolt-ForecastStats+DEM4+Ridge", "Chronos-FS"),
        ("Mono-PhysNet", "Mono-Phys."),
        ("Mono-PhysNet (ScaleFree)", "Mono-SF"),
    ]
    macro_groups = ["Layered_Oxide", "Olivine_LFP", "Zn_ion", "Na_ion"]
    sub_groups = ["NMC", "LFP", "Zn-ion", "NCA", "Na-ion", "NMC_LCO", "LCO", "NMC_NCA", "ALL_EXCL_ZN_ION"]
    sub_base = ["NMC", "LFP", "Zn-ion", "NCA", "Na-ion", "NMC_LCO", "LCO", "NMC_NCA"]

    co_m = co_df[co_df["level"] == "L4_macro_chemistry"].set_index(["heldout_group", "model"])
    co_s = co_df[co_df["level"] == "L4_sub_chemistry"].set_index(["heldout_group", "model"])

    lines = [
        r"\begin{table}[p]",
        r"\centering",
        r"\caption{Cross-chemistry leave-one-out breakdown ($N_0=50$, per-seed averaged metrics matching Table~\ref{tab:ood_main}) across 4 true macro families (Panels~A1--A2) and 8 sub-chemistries (Panels~B1--B2, explicitly separating \textbf{All excl.\ Zn-ion}, $n=718$). Both uncalibrated \texttt{Raw} and post-\texttt{IW-APCS} results are reported. \textbf{Overall} rows report exact $n$-weighted averages matching Table~\ref{tab:ood_main} within rounding.}",
        r"\label{tab:cross_chem}",
        r"{\renewcommand{\arraystretch}{0.76}\setlength{\tabcolsep}{3.2pt}%",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lr" + "r" * len(models) + "}",
        r"\toprule",
        "Held-out Group & $n$ & " + " & ".join(f"\\texttt{{{m[1]}}}" for m in models) + r" \\",
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Panel A1: 4 Macro-Family L4 --- Raw Pointwise MAPE / (MedAPE) \% ($\downarrow$)}} \\",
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
        r"\multicolumn{12}{l}{\textit{Panel A2: 4 Macro-Family L4 --- Post-\texttt{IW-APCS} Loss$_5$ ($\downarrow$)}} \\",
        r"\midrule",
    ])
    for g in macro_groups:
        n_c = int(co_m.loc[(g, models[0][0]), "n_cells"])
        losses = [float(co_m.loc[(g, m[0]), "iw5_loss_k5"]) for m in models]
        b_l = min(losses)
        cells = [bold_if(f"{v:.3f}", abs(v - b_l) < 1e-6) for v in losses]
        lines.append(f"{fmt_chem(g)} & {n_c} & " + " & ".join(cells) + r" \\")

    tot_loss_m = [
        float(np.average([float(co_m.loc[(g, m[0]), "iw5_loss_k5"]) for g in macro_groups], weights=w_m_counts))
        for m in models
    ]
    b_lm = min(tot_loss_m)
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Overall Macro L4}} & \\textbf{{{int(w_m_counts.sum())}}} & "
        + " & ".join(bold_if(f"{v:.3f}", abs(v - b_lm) < 1e-6) for v in tot_loss_m)
        + r" \\"
    )

    w_s_counts = np.array([float(co_s.loc[(g, models[0][0]), "n_cells"]) for g in sub_base])
    lines.extend([
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Panel B1: 8 Sub-Chemistries --- Raw Pointwise MAPE \% ($\downarrow$) \& Excl.\ Zn-ion}} \\",
        r"\midrule",
    ])
    for g in sub_groups:
        n_c = int(co_s.loc[(g, models[0][0]), "n_cells"])
        mapes = [float(co_s.loc[(g, m[0]), "raw_mape"]) for m in models]
        b_m = min(mapes)
        cells = [bold_if(f"{v:.1f}", abs(v - b_m) < 1e-6) for v in mapes]
        lines.append(f"{fmt_chem(g)} & {n_c} & " + " & ".join(cells) + r" \\")
    tot_mapes_s = [
        float(np.average([float(co_s.loc[(g, m[0]), "raw_mape"]) for g in sub_base], weights=w_s_counts))
        for m in models
    ]
    b_tms = min(tot_mapes_s)
    lines.append(r"\midrule")
    lines.append(
        f"\\textbf{{Overall Sub L4}} & \\textbf{{{int(w_s_counts.sum())}}} & "
        + " & ".join(bold_if(f"{v:.1f}", abs(v - b_tms) < 1e-6) for v in tot_mapes_s)
        + r" \\"
    )

    lines.extend([
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Panel B2: 8 Sub-Chemistries --- Post-\texttt{IW-APCS} Loss$_5$ ($\downarrow$) \& Excl.\ Zn-ion}} \\",
        r"\midrule",
    ])
    for g in sub_groups:
        n_c = int(co_s.loc[(g, models[0][0]), "n_cells"])
        losses = [float(co_s.loc[(g, m[0]), "iw5_loss_k5"]) for m in models]
        b_l = min(losses)
        cells = [bold_if(f"{v:.3f}", abs(v - b_l) < 1e-6) for v in losses]
        lines.append(f"{fmt_chem(g)} & {n_c} & " + " & ".join(cells) + r" \\")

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

    return {
        "macro_overall_mape": dict(zip([m[0] for m in models], [round(v, 2) for v in tot_mapes_m])),
        "macro_overall_iw5_loss": dict(zip([m[0] for m in models], [round(v, 3) for v in tot_loss_m])),
        "sub_overall_mape": dict(zip([m[0] for m in models], [round(v, 2) for v in tot_mapes_s])),
        "sub_overall_iw5_loss": dict(zip([m[0] for m in models], [round(v, 3) for v in tot_loss_s])),
        "excl_zn_mape": {m[0]: float(co_s.loc[("ALL_EXCL_ZN_ION", m[0]), "raw_mape"]) for m in models},
        "excl_zn_medape": {m[0]: float(co_s.loc[("ALL_EXCL_ZN_ION", m[0]), "raw_medape"]) for m in models},
        "excl_zn_iw5_loss": {m[0]: float(co_s.loc[("ALL_EXCL_ZN_ION", m[0]), "iw5_loss_k5"]) for m in models},
    }


def generate_table5_cloud_stress(
    sum_a: dict[str, Any],
    rec_a: pd.DataFrame,
    ident_df: pd.DataFrame,
    sum_v4: dict[str, Any],
    w4_df: pd.DataFrame,
    eol_sens: dict[str, Any],
    v3_diag: dict[str, Any],
) -> None:
    rec_a_cnt = int(sum_a["records_count"])
    rec_4 = int(sum_v4["records_count"])
    iid_p = int(sum_v4["iid_portfolios_simulated"])
    corr_p = int(sum_v4["corr_portfolios_simulated"])
    tot_p = int(sum_v4["total_portfolios_simulated"])

    id_map = ident_df.set_index("n_win").to_dict(orient="index")
    ceil_map = v3_diag["track_a_ceiling_sensitivity"]

    pooled_reds = []
    for bk in sum_v4["by_kappa"]:
        pr = 100.0 * (float(bk["flat90_loss_mean"]) - float(bk["iw_loss_mean"])) / max(1e-9, float(bk["flat90_loss_mean"]))
        pooled_reds.append(f"{pr:+.2f}\\%")
    pooled_str = ", ".join(pooled_reds)

    lines = [
        r"\begin{table}[p]",
        r"\centering",
        (
            f"\\caption{{Large-scale mechanistic conditioning, Wave~4 stress grid, and EOL sensitivity audits. "
            f"Panel~A reports Track~A ({rec_a_cnt:,} jobs $\\times$ 250 parameter bootstraps, reusing the first {int(sum_a['n_boot_knee_noise_actual'])} perturbations on full curves for empirical knee-location stability; 548 evaluable cell-level perturbation intervals out of 555 knees), "
            f"including Jacobian condition number $\\text{{med}}(\\kappa(J_{{4p}}))$, numerical rank-deficiency rate, 20,000-cycle ceiling saturation (\\texttt{{20k Cap}}), \\texttt{{MedAPE}} (20k ceiling), and strict pre-knee $M_{{\\text{{dual}}}}$ MAPE. "
            f"Panel~B reports Wave~4 ({rec_4:,} Ridge configs across 6 discrete $\\kappa \\in \\{{1,2,3,5,10,20\\}}$; {iid_p:,} IID + {corr_p:,} dataset-clustered = {tot_p:,} simulation replicates). Pooled-mean reductions vs.\\ \\texttt{{Flat90}} are {pooled_str}. "
            f"Panel~C reports Wave~4 feature ablations and both available-case ($n=831/568/613$) and fixed-subset ($n={int(eol_sens['paired_common_subset']['n_cells'])}$, 5 Na-ion cells) EOL sensitivity.}}"
        ),
        r"\label{tab:cloud_stress}",
        r"{\renewcommand{\arraystretch}{0.88}\setlength{\tabcolsep}{2.8pt}%",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{12}{l}{\textit{Panel A: Track A Monotonicity, $(c,d)$ Conditioning \& Solver-Ceiling Audit}} \\",
        r"\midrule",
        r"Window $N_0$ & $N_{\text{fit}}/N_{\text{EOL}}$ & Poly2 Viol. & BndReb & BIC$>2$ & Med.\ $\kappa(J_{4p})$ & RankDef & 20k Cap & Pre-Knee & MedAPE & Over25 & $M_{\text{dual}}$ MAPE \\",
        r"\midrule",
    ]

    win_rows = sorted(sum_a["by_window"], key=lambda x: (9999 if x["n_win"] == 0 else x["n_win"]))
    for w in win_rows:
        nw = int(w["n_win"])
        label = r"Full (post-hoc)" if nw == 0 else f"$N_0={nw}$ (pred.)"
        idr = id_map[nw]
        cs = ceil_map[str(nw)]
        pre_str = "--" if nw == 0 or "strict_pre_knee_dual_mape" not in w else f"{w['strict_pre_knee_dual_mape']:.1f}\\%"
        lines.append(
            f"{label} & {int(w['n_cells'])} / {int(w['n_eol_eval'])} & {w['poly2_viol_pct']:.2f}\\% & "
            f"{w['mech_monotonic_viol_pct']:.2f}\\% & {w['pct_dual_beats_sei_bic_gt2']:.2f}\\% & "
            f"{idr['cond_4p_median']:.1e} & {idr['jacobian_rank_deficient_pct']:.1f}\\% & "
            f"{cs['pct_at_20k_cap']:.1f}\\% & {pre_str} & {cs['dual_medape_pct']:.1f}\\% & {w['dual_over25_pct']:.2f}\\% & {w['dual_mape']:.2f}\\% \\\\"
        )

    sub0_eol = rec_a[(rec_a["n_win"] == 0) & (rec_a["is_eol_valid"] == 1)]
    kt = sum_a["full_traj_knee_eol_audit"]
    lines.extend([
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Panel B: Wave 4 Nested-CV Stress Grid Across $\kappa$ (480 Configs; 480k IID + 480k Clustered Replicates)}} \\",
        r"\midrule",
        r"Penalty $\kappa$ & $\bar{q}^*_{\text{iw}}$ & Raw $L$ & Disc75 & Flat90 & Direct & \texttt{IW} $L$ & Red/F90 & IID CVaR5 & Corr CVaR5 & Early-Ret. & Win/F90 \\",
        r"\midrule",
    ])

    w4_k_grp = w4_df.groupby("kappa", sort=True)
    for bk in sum_v4["by_kappa"]:
        kval = int(bk["kappa"])
        wk = w4_k_grp.get_group(float(kval))
        r_l = float(bk["raw_loss_mean"])
        d_l = float(wk["disc75_asym_loss"].mean())
        f_l = float(bk["flat90_loss_mean"])
        dr_l = float(bk["dro_loss_mean"])
        i_l = float(bk["iw_loss_mean"])
        best_l = min(r_l, d_l, f_l, dr_l, i_l)
        erl = float(wk["iw_early_retire_loss"].mean())
        dw = float(bk["det_win_vs_flat90_pct"])
        lines.append(
            f"$\\kappa={kval}$ & {bk['iw_q_shift_mean']:.3f} & "
            f"{bold_if(f'{r_l:.3f}', abs(r_l - best_l) < 1e-6)} & "
            f"{bold_if(f'{d_l:.3f}', abs(d_l - best_l) < 1e-6)} & "
            f"{bold_if(f'{f_l:.3f}', abs(f_l - best_l) < 1e-6)} & "
            f"{bold_if(f'{dr_l:.3f}', abs(dr_l - best_l) < 1e-6)} & "
            f"{bold_if(f'{i_l:.3f}', abs(i_l - best_l) < 1e-6)} & "
            f"{bk['loss_red_vs_flat90_pct']:+.2f}\\% & "
            f"{bk['cvar_red_vs_raw_pct']:.2f}\\% & {bk['corr_cvar_red_vs_raw_pct']:.2f}\\% & {erl:.3f} & {dw:.1f}\\% \\\\"
        )

    lines.extend([
        r"\midrule",
        r"\multicolumn{12}{l}{\textit{Panel C: Wave 4 Feature Ablation (Selected Levels) \& Available vs.\ Paired EOL Definition Sensitivity ($N_0=50$)}} \\",
        r"\midrule",
        r"Eval / EOL & Ablation / Subset & Cfg/$n$ & MAPE & MedAPE & RMSLE & \texttt{IW} Ov25 & Cov (\%) & L1 Raw/IW & L4 Raw/IW & Red.\ ($\kappa{\ge}3$) & Mode \\",
        r"\midrule",
    ])
    for ab in sum_v4["by_eval_level_and_ablation"]:
        if str(ab["eval_level"]) not in ("L1_cell_random", "L3_cross_temp", "L4_macro_chemistry", "L4_sub_chemistry"):
            continue
        lvl_s = str(ab["eval_level"]).replace("_cell_random", ": Cell").replace("_cross_temp", ": Temp").replace("_macro_chemistry", ": Macro").replace("_sub_chemistry", ": Sub")
        ab_t = r"\texttt{" + tex_escape(str(ab["ablation"])) + "}"
        lines.append(
            f"{lvl_s} & {ab_t} & {int(ab['n_configs'])} & {ab['raw_mape_mean']:.2f} & "
            f"{ab['raw_medape_mean']:.2f} & {ab['raw_rmsle_mean']:.3f} & {ab['iw_over25_mean']:.2f} & "
            f"{ab['iw_emp_cov_mean']:.1f} & -- & -- & \\textbf{{{ab['loss_red_vs_raw_k_ge3_pct']:.2f}\\%}} & Ridge \\\\"
        )

    pa = eol_sens["per_definition_available"]
    pc = eol_sens["paired_common_subset"]
    for col, disp in [("eol_official", "Official EOL"), ("eol_80_nom", "80\\% Nominal"), ("eol_80_ref", "80\\% Reference")]:
        da = pa[col]
        lines.append(
            f"EOL (Avail.) & {disp} & {int(da['n_cells'])} & {da['L1_raw_mape']:.2f} & -- & -- & -- & -- & "
            f"{da['L1_raw_loss']:.3f} / {da['L1_iw_loss']:.3f} & {da['L4_macro_raw_loss']:.3f} / {da['L4_macro_iw_loss']:.3f} & -- & Avail. \\\\"
        )
    for col, disp in [("eol_official", "Official EOL"), ("eol_80_nom", "80\\% Nominal"), ("eol_80_ref", "80\\% Reference")]:
        dc = pc[col]
        lines.append(
            f"EOL (Paired) & {disp} & {int(dc['n_cells'])} & {dc['L1_raw_mape']:.2f} & -- & -- & -- & -- & "
            f"{dc['L1_raw_loss']:.3f} / {dc['L1_iw_loss']:.3f} & {dc['L4_macro_raw_loss']:.3f} / {dc['L4_macro_iw_loss']:.3f} & -- & Paired \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}%",
        r"}",
        r"\par\vspace{4pt}\noindent\begin{minipage}{\textwidth}\scriptsize",
        (
            f"\\textit{{Note (Panel~A post-hoc full-curve audit):}} All valid EOL ($n={len(sub0_eol)}$): $M_{{\\text{{sei}}}}$ MAPE $= {sub0_eol['sei_eol_ape_pct'].mean():.2f}\\%$, "
            f"$M_{{\\text{{dual}}}}$ MAPE $= {sub0_eol['dual_eol_ape_pct'].mean():.2f}\\%$ ({100.0*sub0_eol['dual_eol_over25'].mean():.2f}\\% Over25); "
            f"knee subgroup ($n={int(kt['n_knee_eol_cells'])}$, {int(kt['n_knee_ci_valid_denom'])} evaluable cell-level intervals): $M_{{\\text{{sei}}}}$ MAPE $= {kt['sei_mape_on_knee']:.2f}\\%$, "
            f"$M_{{\\text{{dual}}}}$ MAPE $= {kt['dual_mape_on_knee']:.2f}\\%$ ({kt['dual_over25_on_knee_pct']:.2f}\\% Over25, empirical knee-location stability $= {kt['knee_90ci_emp_coverage_pct']:.2f}\\%$)."
        ),
        r"\end{minipage}",
        r"\end{table}",
    ])
    (TABLES_DIR / "table5_cloud_stress.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_table6_stat_diagnostics(wil_df: pd.DataFrame) -> None:
    sub = wil_df[wil_df["model"].isin(["LightGBM-Point", "Mono-PhysNet"]) & wil_df["baseline"].isin(["raw", "flat90", "dro5"])].copy()
    lvl_order = [
        ("L1_cell_random", "L1 Cell"),
        ("L2_cross_protocol", "L2 Proto"),
        ("L3_cross_temp", "L3 Temp"),
        ("L4_macro_chemistry", "L4 Macro"),
        ("L4_sub_chemistry", "L4 Sub"),
        ("L4_lodo_dataset", "L4 LODO"),
    ]
    b_map = {"raw": "Raw", "flat90": "Flat90", "dro5": "Direct-OOF"}
    lines = [
        r"\begin{table}[p]",
        r"\centering",
        (
            r"\caption{Module B paired statistical diagnostics at $N_0=50$ ($n=831$, comparing \texttt{IW-APCS} against \texttt{Raw}, \texttt{Flat90}, and \texttt{Direct-OOF} for \texttt{LightGBM-Point} and heteroscedastic \texttt{Mono-PhysNet}). "
            r"Here $\Delta L_5 = L_{\text{IW}} - L_{\text{base}}$ ($<0$ favors \texttt{IW-APCS}), $d$ is paired Cohen's $d$, \texttt{Boot 95\% CI} and descriptive \texttt{Win\%} come from 1,000 dataset-clustered bootstrap replicates (individual 95\% intervals per comparison), $p_{\text{less}}$ is the one-sided Wilcoxon signed-rank test ($H_1: L_{\text{IW}} < L_{\text{base}}$), and $p_{\text{Holm}}$ is the two-sided Holm--Bonferroni adjusted $p$-value across the complete 20-comparison family per evaluation level (6 shown). "
            r"When $\Delta L_5 < 0$ coincides with $p_{\text{less}} \approx 1.0$, mean risk drops via upper-tail hazard suppression while typical cells incur conservative underestimation penalties (raising \texttt{MedAPE} by 16.40--25.38 pp across \texttt{L3}/\texttt{L4}).}"
        ),
        r"\label{tab:stat_diagnostics}",
        r"{\renewcommand{\arraystretch}{0.74}\setlength{\tabcolsep}{4.0pt}%",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lllrrrrrrr}",
        r"\toprule",
        r"Level & Model & Baseline & \texttt{IW} $L_5$ & Base $L_5$ & Mean $\Delta L_5$ & Cohen's $d$ & Cluster 95\% CI & Win\% & $p_{\text{less}}$ / $p_{\text{Holm}}$ \\",
        r"\midrule",
    ]
    idx_df = sub.set_index(["eval_level", "model", "baseline"])
    for il, (lvl, ldisp) in enumerate(lvl_order):
        if il > 0:
            lines.append(r"\midrule")
        for m in ("LightGBM-Point", "Mono-PhysNet"):
            for bk in ("raw", "flat90", "dro5"):
                r = idx_df.loc[(lvl, m, bk)]
                ci_s = f"[{r['cluster_boot_diff_ci95_lo']:+.3f}, {r['cluster_boot_diff_ci95_hi']:+.3f}]"
                d_s = "--" if int(r["is_degenerate_sd"]) == 1 else f"{r['cohen_d_paired']:+.3f}"
                p_s = f"{r['wilcoxon_p_less']:.2e} / {r['holm_p_two_sided']:.2e}"
                lines.append(
                    f"{ldisp} & \\texttt{{{tex_escape(m)}}} & \\texttt{{{b_map[bk]}}} & "
                    f"{r['iw_mean_loss']:.4f} & {r['base_mean_loss']:.4f} & {r['mean_diff']:+.4f} & "
                    f"{d_s} & {ci_s} & {r['cluster_boot_win_pct']:.1f} & {p_s} \\\\"
                )
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}%", r"}", r"\end{table}"])
    (TABLES_DIR / "table6_stat_diagnostics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    manifest_df = pd.read_csv(PROC_DIR / "cells_manifest.csv")
    traj_df = pd.read_csv(RESULTS_DIR / "gpu_v2_traj_audit.csv")
    eb_df = pd.read_csv(RESULTS_DIR / "gpu_v2_eol_benchmark.csv")
    co_df = pd.read_csv(RESULTS_DIR / "gpu_v2_chemistry_ood.csv")
    wil_df = pd.read_csv(RESULTS_DIR / "gpu_v2_wilcoxon.csv")
    sum_a = json.loads((RESULTS_DIR / "cloud_v2_track_a_summary.json").read_text(encoding="utf-8"))
    rec_a = pd.read_csv(RESULTS_DIR / "cloud_v2_track_a_records.csv")
    ident_df = pd.read_csv(RESULTS_DIR / "mechanistic_identifiability_audit.csv")
    sum_v4 = json.loads((RESULTS_DIR / "cloud_v4_iw_apcs_summary.json").read_text(encoding="utf-8"))
    w4_df = pd.read_csv(RESULTS_DIR / "cloud_v4_iw_apcs_records.csv")
    eol_sens = json.loads((RESULTS_DIR / "eol_definition_sensitivity.json").read_text(encoding="utf-8"))
    gpu_sum = json.loads((RESULTS_DIR / "gpu_v2_benchmark_summary.json").read_text(encoding="utf-8"))
    v3_diag = json.loads((RESULTS_DIR / "v3_extra_diagnostics.json").read_text(encoding="utf-8"))

    m1 = generate_table1_datasets(manifest_df)
    m2 = generate_table2_traj_audit(traj_df)
    m3 = generate_table3_ood_main(eb_df)
    m4 = generate_table4_cross_chem(co_df, eb_df)
    generate_table5_cloud_stress(sum_a, rec_a, ident_df, sum_v4, w4_df, eol_sens, v3_diag)
    generate_table6_stat_diagnostics(wil_df)

    manifest_out = {
        "datasets": m1,
        "traj_audit": m2,
        "traj_wilcoxon": gpu_sum["module_a"]["wilcoxon_tests"],
        "traj_gt_physics": gpu_sum["module_a"]["gt_physics"],
        "ood_n0_50": m3,
        "cross_chem_n0_50": m4,
        "wilcoxon_n0_50": wil_df.to_dict(orient="records"),
        "cloud_track_a": sum_a,
        "identifiability": ident_df.to_dict(orient="records"),
        "eol_sensitivity": eol_sens,
        "cloud_wave4_iw_apcs": sum_v4,
    }
    (RESULTS_DIR / "paper_numbers_manifest_v2.json").write_text(
        json.dumps(manifest_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[OK] Generated V2 LaTeX tables & paper_numbers_manifest_v2.json")


if __name__ == "__main__":
    main()
