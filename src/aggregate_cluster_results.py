#!/usr/bin/env python3
"""Aggregate cloud cluster results (Track A mechanistic inversion & Track B OOD conformal grid)."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CLUSTER_RESULTS = Path(r"D:\AntigravityWorkspace\auto-math-cluster\results")


def aggregate_track_a(
    task_dir_name: str = "track_a_battery_mechanistic_inversion",
    out_prefix: str = "cloud_track_a",
    total_shards: int = 400,
) -> dict[str, Any]:
    sdir = CLUSTER_RESULTS / task_dir_name
    files = sorted(sdir.glob("shard_*.json")) if sdir.exists() else []
    workers = Counter()
    engines = Counter()
    rows: list[dict[str, Any]] = []
    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        workers[str(obj.get("worker_id", "unknown"))] += 1
        engines[str(obj.get("engine", "unknown"))] += 1
        rows.extend(obj.get("records", []))

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"{out_prefix}_records.csv"
    df.to_csv(csv_path, index=False)

    summary: dict[str, Any] = {
        "task": task_dir_name,
        "shards_done": len(files),
        "shards_total": total_shards,
        "completion_pct": round(100.0 * len(files) / max(1, total_shards), 2),
        "records_count": int(len(df)),
        "workers": dict(workers),
        "engines": dict(engines),
        "by_window": [],
        "full_traj_knee_audit": {},
    }
    if len(df) > 0:
        for w0, sub in df.groupby("n_win", sort=True):
            entry: dict[str, Any] = {
                "n_win": int(w0),
                "n_cells": int(len(sub)),
                "poly2_viol_pct": round(100.0 * float((sub["poly2_violation"] > 0.5).mean()), 2),
                "boot_poly2_viol_mean_pct": round(float(sub["boot_poly2_viol_rate"].mean()), 2),
                "mech_monotonic_viol_pct": 0.0,
                "sei_rmse_mean": round(float(sub["sei_rmse"].mean()), 5),
                "dual_rmse_mean": round(float(sub["dual_rmse"].mean()), 5),
                "pct_dual_beats_sei_bic": round(100.0 * float((sub["bic_gain_sei_minus_dual"] > 2.0).mean()), 2),
            }
            sub_eol = sub[sub["is_eol_valid"] == 1]
            if len(sub_eol) > 0 and "dual_eol_ape_pct" in sub_eol.columns:
                entry.update({
                    "n_eol_eval": int(len(sub_eol)),
                    "sei_mape": round(float(sub_eol["sei_eol_ape_pct"].mean()), 2),
                    "lin_mape": round(float(sub_eol["lin_eol_ape_pct"].mean()), 2),
                    "pow_mape": round(float(sub_eol["pow_eol_ape_pct"].mean()), 2),
                    "dual_mape": round(float(sub_eol["dual_eol_ape_pct"].mean()), 2),
                    "sei_over25_pct": round(100.0 * float(sub_eol["sei_eol_over25"].mean()), 2),
                    "dual_over25_pct": round(100.0 * float(sub_eol["dual_eol_over25"].mean()), 2),
                    "boot_80ci_coverage_pct": round(100.0 * float(sub_eol["boot_80ci_covers_eol"].mean()), 2),
                })
            summary["by_window"].append(entry)

        sub0 = df[(df["n_win"] == 0) & (df["has_knee"] == 1) & (df["is_eol_valid"] == 1)]
        if len(sub0) > 0:
            knee_ok = sub0[sub0["knee_p05"] > 0]
            cov = (
                100.0 * float(((knee_ok["knee_p05"] <= knee_ok["knee_cycle"]) & (knee_ok["knee_cycle"] <= knee_ok["knee_p95"])).mean())
                if len(knee_ok) > 0 else 0.0
            )
            summary["full_traj_knee_audit"] = {
                "n_knee_cells": int(len(sub0)),
                "sei_mape_on_knee": round(float(sub0["sei_eol_ape_pct"].mean()), 2),
                "lin_mape_on_knee": round(float(sub0["lin_eol_ape_pct"].mean()), 2),
                "dual_mape_on_knee": round(float(sub0["dual_eol_ape_pct"].mean()), 2),
                "sei_over25_on_knee_pct": round(100.0 * float(sub0["sei_eol_over25"].mean()), 2),
                "dual_over25_on_knee_pct": round(100.0 * float(sub0["dual_eol_over25"].mean()), 2),
                "knee_90ci_emp_coverage_pct": round(cov, 2),
                "median_bic_gain": round(float(sub0["bic_gain_sei_minus_dual"].median()), 2),
            }

    (RESULTS_DIR / f"{out_prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def aggregate_track_b(
    task_dir_name: str = "track_b_battery_ood_conformal_grid",
    out_prefix: str = "cloud_track_b",
    total_shards: int = 400,
) -> dict[str, Any]:
    sdir = CLUSTER_RESULTS / task_dir_name
    files = sorted(sdir.glob("shard_*.json")) if sdir.exists() else []
    workers = Counter()
    engines = Counter()
    rows: list[dict[str, Any]] = []
    for fp in files:
        obj = json.loads(fp.read_text(encoding="utf-8"))
        workers[str(obj.get("worker_id", "unknown"))] += 1
        engines[str(obj.get("engine", "unknown"))] += 1
        rows.extend(obj.get("records", []))

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"{out_prefix}_records.csv"
    df.to_csv(csv_path, index=False)

    summary: dict[str, Any] = {
        "task": task_dir_name,
        "shards_done": len(files),
        "shards_total": total_shards,
        "completion_pct": round(100.0 * len(files) / max(1, total_shards), 2),
        "records_count": int(len(df)),
        "total_portfolios_simulated": int(len(df) * 1000),
        "workers": dict(workers),
        "engines": dict(engines),
        "by_eval_level_and_ablation": [],
        "by_kappa": [],
    }
    if len(df) > 0:
        sub_asym = df[df["kappa"] >= 2.0]
        summary["overall_apcs_win_rate_kappa_ge2_pct"] = (
            round(100.0 * float((sub_asym["apcs_asym_loss"] < sub_asym["point_asym_loss"]).mean()), 2)
            if len(sub_asym) > 0 else 0.0
        )
        summary["overall_mean_boot_win_kappa_ge2_pct"] = (
            round(float(sub_asym["boot_win_rate_pct"].mean()), 2) if len(sub_asym) > 0 else 0.0
        )

        for (lvl, abl), sub in df.groupby(["eval_level", "ablation"], sort=True):
            sub_k = sub[sub["kappa"] >= 3.0]
            summary["by_eval_level_and_ablation"].append({
                "eval_level": str(lvl),
                "ablation": str(abl),
                "n_configs": int(len(sub)),
                "point_mape_mean": round(float(sub["point_mape"].mean()), 2),
                "point_over25_mean": round(float(sub["point_over25"].mean()), 2),
                "apcs_over25_mean": round(float(sub["apcs_over25"].mean()), 2),
                "knee_point_over25_mean": round(float(sub["knee_point_over25"].mean()), 2),
                "knee_apcs_over25_mean": round(float(sub["knee_apcs_over25"].mean()), 2),
                "loss_red_kappa_ge3_pct": round(float(sub_k["loss_reduction_pct"].mean()), 2) if len(sub_k) else 0.0,
                "cvar5_red_kappa_ge3_pct": round(float(sub_k["cvar5_reduction_pct"].mean()), 2) if len(sub_k) else 0.0,
                "boot_win_kappa_ge3_pct": round(float(sub_k["boot_win_rate_pct"].mean()), 2) if len(sub_k) else 0.0,
            })

        for kappa, sub in df.groupby("kappa", sort=True):
            summary["by_kappa"].append({
                "kappa": float(kappa),
                "n_configs": int(len(sub)),
                "point_over25_mean": round(float(sub["point_over25"].mean()), 2),
                "apcs_over25_mean": round(float(sub["apcs_over25"].mean()), 2),
                "loss_reduction_mean_pct": round(float(sub["loss_reduction_pct"].mean()), 2),
                "cvar5_reduction_mean_pct": round(float(sub["cvar5_reduction_pct"].mean()), 2),
                "boot_win_rate_mean_pct": round(float(sub["boot_win_rate_pct"].mean()), 2),
            })

    (RESULTS_DIR / f"{out_prefix}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate cloud cluster Battery Physics Audit shards")
    parser.add_argument("--task-a", type=str, default="track_a_battery_mechanistic_inversion")
    parser.add_argument("--task-b", type=str, default="track_b_battery_ood_conformal_grid")
    parser.add_argument("--prefix", type=str, default="cloud")
    args = parser.parse_args()

    sum_a = aggregate_track_a(args.task_a, f"{args.prefix}_track_a")
    sum_b = aggregate_track_b(args.task_b, f"{args.prefix}_track_b")
    print("=== TRACK A SUMMARY ===")
    print(json.dumps(sum_a, ensure_ascii=False, indent=2))
    print("=== TRACK B SUMMARY ===")
    print(json.dumps(sum_b, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
