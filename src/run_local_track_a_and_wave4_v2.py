#!/usr/bin/env python3
"""Local multi-core Track A (mechanistic inversion, identifiability, EOL sensitivity)
& Wave 4 (480-config IW-APCS + Direct-OOF-RiskOpt + correlated/early-retirement stress) runner.

All early-window evaluations strictly consume causal prefix `cell["soh_prefix_by_w"][str(w)]`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
RESULTS_DIR = PROJECT_ROOT / "results"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import battery_cluster_core_v2 as core

MACRO_MAP = {
    "NMC": "Layered_Oxide",
    "NCA": "Layered_Oxide",
    "LCO": "Layered_Oxide",
    "NMC_LCO": "Layered_Oxide",
    "NMC_NCA": "Layered_Oxide",
    "LFP": "Olivine_LFP",
    "Na-ion": "Na_ion",
    "Zn-ion": "Zn_ion",
}


def _check_dual_extrap_monotonic_violation(
    soh_prefix: list[float], s0_fit: float, da: float, dc: float, dd: float
) -> tuple[bool, float, int]:
    """Verify fixed 200-step M_dual extrapolation monotonicity and boundary rebound using exact fitted s0."""
    m = len(soh_prefix)
    n_extrap = 200
    s0 = float(s0_fit)
    first_pred = s0 - da * math.sqrt(m + 1) - dc * (math.exp(min(12.0, dd * (m + 1) / 1000.0)) - 1.0)
    boundary_rebound = max(0.0, first_pred - float(soh_prefix[-1]))
    viol = boundary_rebound > 1e-9
    prev = first_pred
    for k in range(m + 2, m + n_extrap + 1):
        cur = s0 - da * math.sqrt(k) - dc * (math.exp(min(12.0, dd * k / 1000.0)) - 1.0)
        if cur - prev > 1e-9:
            viol = True
        prev = cur
    return viol, round(boundary_rebound, 8), n_extrap


def _compute_jacobian_cond_cd(m: int, da: float, dc: float, dd: float) -> tuple[float, float, int, int]:
    """Compute condition number of 4-param Jacobian [1, -sqrt(t), -(exp(dt)-1), -c*t*exp(dt)] and (c,d) sub-block."""
    t = np.arange(1, m + 1, dtype=np.float64)
    t_k = t / 1000.0
    z = dd * t_k
    exp_dt = np.exp(np.clip(z, 0.0, 12.0))
    sat_mask = ((z > 0.0) & (z < 12.0)).astype(np.float64)
    j0 = np.ones(m, dtype=np.float64)
    j1 = -np.sqrt(t)
    j2 = -(exp_dt - 1.0)
    j3 = -dc * t_k * exp_dt * sat_mask
    J = np.vstack([j0, j1, j2, j3]).T
    svals = np.linalg.svd(J, compute_uv=False)
    cond_full = float(svals[0] / max(1e-12, svals[-1]))
    cond_capped = 1 if cond_full >= 1e12 else 0
    rank_def = 1 if int(np.linalg.matrix_rank(J)) < 4 else 0
    J_cd = np.vstack([j2, j3]).T
    s_cd = np.linalg.svd(J_cd, compute_uv=False)
    cond_cd = float(s_cd[0] / max(1e-12, s_cd[-1]))
    return min(cond_full, 1e12), min(cond_cd, 1e12), cond_capped, rank_def


def _track_a_cell_task(args: tuple[dict[str, Any], int, int, int]) -> dict[str, Any]:
    cell, n_win, n_boot, seed = args
    if n_win == 0:
        seq = [float(x) for x in cell["soh_curve"]]
    else:
        seq = [float(x) for x in cell["soh_prefix_by_w"][str(n_win)]]
        assert len(seq) == n_win, f"Expected prefix len {n_win}, got {len(seq)} for {cell['cell_id']}"
    eff_win = len(seq)
    inv = core.invert_trajectory_mechanistic(seq, n_win=n_win, n_boot=n_boot, seed=seed)
    mech_viol, boundary_reb, n_extrap = _check_dual_extrap_monotonic_violation(
        seq, inv["dual_s0"], inv["dual_a"], inv["dual_c"], inv["dual_d"]
    )
    cond_full, cond_cd, cond_capped, rank_def = _compute_jacobian_cond_cd(
        eff_win, inv["dual_a"], inv["dual_c"], inv["dual_d"]
    )

    eol_off = int(cell["eol_official"])
    is_eol = int(cell["is_eol_valid"]) == 1 and eol_off > n_win
    rec: dict[str, Any] = {
        "cell_id": cell["cell_id"],
        "dataset": cell["dataset"],
        "chemistry_group": cell["chemistry_group"],
        "n_win": n_win,
        "eff_len": eff_win,
        "is_eol_valid": 1 if is_eol else 0,
        "is_full_traj_valid": int(cell["is_full_traj_valid"]),
        "has_knee": int(cell["has_knee"]),
        "knee_cycle": int(cell["knee_cycle"]),
        "is_strict_pre_knee": 1 if (n_win > 0 and int(cell["has_knee"]) == 1 and int(cell["knee_cycle"]) > eff_win) else 0,
        "eol_official": eol_off,
        "poly2_violation": float(inv["poly2_violation"]),
        "boot_poly2_viol_rate": float(inv["boot_poly2_viol_rate"]),
        "mech_monotonic_viol": 1.0 if mech_viol else 0.0,
        "mech_boundary_rebound": boundary_reb,
        "mech_n_extrap_steps": n_extrap,
        "sei_rmse": float(inv["sei_rmse"]),
        "lin_rmse": float(inv["lin_rmse"]),
        "pow_rmse": float(inv["pow_rmse"]),
        "dual_rmse": float(inv["dual_rmse"]),
        "bic_sei": float(inv["bic_sei"]),
        "bic_dual": float(inv["bic_dual"]),
        "bic_gain_sei_minus_dual": round(float(inv["bic_sei"] - inv["bic_dual"]), 4),
        "dual_a": float(inv["dual_a"]),
        "dual_c": float(inv["dual_c"]),
        "dual_d": float(inv["dual_d"]),
        "cond_jacobian_4p": round(cond_full, 2),
        "cond_jacobian_cd": round(cond_cd, 2),
        "cond_jacobian_capped": cond_capped,
        "jacobian_rank_deficient": rank_def,
        "knee_p05": float(inv["knee_p05"]),
        "knee_p50": float(inv["knee_p50"]),
        "knee_p95": float(inv["knee_p95"]),
    }
    if is_eol:
        def ape(p: float) -> float:
            return round(100.0 * abs(p - eol_off) / max(1.0, eol_off), 3)
        rec.update({
            "sei_eol": float(inv["sei_eol"]),
            "lin_eol": float(inv["lin_eol"]),
            "pow_eol": float(inv["pow_eol"]),
            "dual_eol": float(inv["dual_eol"]),
            "sei_eol_ape_pct": ape(inv["sei_eol"]),
            "lin_eol_ape_pct": ape(inv["lin_eol"]),
            "pow_eol_ape_pct": ape(inv["pow_eol"]),
            "dual_eol_ape_pct": ape(inv["dual_eol"]),
            "sei_eol_over25": 1 if inv["sei_eol"] > 1.25 * eol_off else 0,
            "dual_eol_over25": 1 if inv["dual_eol"] > 1.25 * eol_off else 0,
            "boot_80ci_covers_eol": 1 if (inv["dual_boot_p10"] <= eol_off <= inv["dual_boot_p90"]) else 0,
        })
    return rec


def run_track_a_local(
    pack: dict[str, Any], out_dir: Path, workers: int = 8, smoke: bool = False
) -> dict[str, Any]:
    t0 = time.time()
    n_boot = 25 if smoke else 250
    windows = [0, 50] if smoke else [0, 20, 30, 50, 75, 100]
    full_cells = [c for c in pack["cells"] if c["is_full_traj_valid"] == 1]
    if smoke:
        full_cells = full_cells[:30]

    tasks = []
    for w0 in windows:
        for idx, c in enumerate(full_cells):
            if w0 == 0 or str(w0) in c.get("soh_prefix_by_w", {}):
                tasks.append((c, w0, n_boot, 4200 + w0 * 1000 + idx))

    print(f"[Track A v2] Running {len(tasks)} tasks (n_boot={n_boot}, workers={workers})...", flush=True)
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for t in tasks:
            rows.append(_track_a_cell_task(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_track_a_cell_task, tasks, chunksize=8):
                rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cloud_v2_track_a_records.csv", index=False)

    # Identifiability audit CSV
    ident_rows = []
    for w0, sub in df.groupby("n_win", sort=True):
        ident_rows.append({
            "n_win": int(w0),
            "n_cells": int(len(sub)),
            "cond_4p_median": round(float(sub["cond_jacobian_4p"].median()), 1),
            "cond_4p_p90": round(float(sub["cond_jacobian_4p"].quantile(0.9)), 1),
            "cond_4p_capped_pct": round(100.0 * float(sub["cond_jacobian_capped"].mean()), 2),
            "jacobian_rank_deficient_pct": round(100.0 * float(sub["jacobian_rank_deficient"].mean()), 2),
            "cond_cd_median": round(float(sub["cond_jacobian_cd"].median()), 1),
            "dual_c_near_zero_pct": round(100.0 * float((sub["dual_c"] < 1e-6).mean()), 2),
            "dual_d_iqr": round(float(sub["dual_d"].quantile(0.75) - sub["dual_d"].quantile(0.25)), 3),
        })
    pd.DataFrame(ident_rows).to_csv(out_dir / "mechanistic_identifiability_audit.csv", index=False)

    by_window = []
    for w0, sub in df.groupby("n_win", sort=True):
        entry: dict[str, Any] = {
            "n_win": int(w0),
            "n_cells": int(len(sub)),
            "poly2_viol_pct": round(100.0 * float((sub["poly2_violation"] > 0.5).mean()), 2),
            "boot_poly2_viol_mean_pct": round(float(sub["boot_poly2_viol_rate"].mean()), 2),
            "mech_monotonic_viol_pct": round(100.0 * float(sub["mech_monotonic_viol"].mean()), 4),
            "sei_rmse_mean": round(float(sub["sei_rmse"].mean()), 5),
            "dual_rmse_mean": round(float(sub["dual_rmse"].mean()), 5),
            "pct_dual_beats_sei_bic_gt2": round(100.0 * float((sub["bic_gain_sei_minus_dual"] > 2.0).mean()), 2),
            "cond_4p_median": round(float(sub["cond_jacobian_4p"].median()), 1),
        }
        sub_eol = sub[sub["is_eol_valid"] == 1]
        if len(sub_eol) > 0:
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
            if w0 > 0:
                sub_pre = sub_eol[sub_eol["is_strict_pre_knee"] == 1]
                if len(sub_pre) > 0:
                    entry.update({
                        "n_strict_pre_knee_eol": int(len(sub_pre)),
                        "strict_pre_knee_sei_mape": round(float(sub_pre["sei_eol_ape_pct"].mean()), 2),
                        "strict_pre_knee_dual_mape": round(float(sub_pre["dual_eol_ape_pct"].mean()), 2),
                    })
        by_window.append(entry)

    sub0_all = df[df["n_win"] == 0]
    sub0_eol = sub0_all[sub0_all["is_eol_valid"] == 1]
    sub0_knee_all = sub0_all[sub0_all["has_knee"] == 1]
    sub0_knee_eol = sub0_knee_all[sub0_knee_all["is_eol_valid"] == 1]
    knee_ok = sub0_knee_eol[sub0_knee_eol["knee_p05"] > 0]
    if len(sub0_knee_eol) > 0:
        assert len(knee_ok) > 0, "Expected non-zero valid knee bootstrap CIs for n_win=0"
    cov_knee = (
        round(100.0 * float(((knee_ok["knee_p05"] <= knee_ok["knee_cycle"]) & (knee_ok["knee_cycle"] <= knee_ok["knee_p95"])).mean()), 2)
        if len(knee_ok) > 0 else None
    )

    summary = {
        "task": "local_v2_track_a",
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_boot_param": n_boot,
        "n_boot_knee_noise_actual": min(60, n_boot),
        "records_count": int(len(df)),
        "by_window": by_window,
        "identifiability": ident_rows,
        "full_traj_all_valid": {
            "n_cells": int(len(sub0_all)),
            "n_full_traj_eol_valid": int(len(sub0_eol)),
            "n_knee_cells": int(len(sub0_knee_all)),
            "pct_dual_beats_sei_bic_gt2": round(100.0 * float((sub0_all["bic_gain_sei_minus_dual"] > 2.0).mean()), 2) if len(sub0_all) else 0.0,
        },
        "full_traj_knee_eol_audit": {
            "n_knee_eol_cells": int(len(sub0_knee_eol)),
            "n_knee_ci_valid_denom": int(len(knee_ok)),
            "sei_mape_on_knee": round(float(sub0_knee_eol["sei_eol_ape_pct"].mean()), 2) if len(sub0_knee_eol) else 0.0,
            "lin_mape_on_knee": round(float(sub0_knee_eol["lin_eol_ape_pct"].mean()), 2) if len(sub0_knee_eol) else 0.0,
            "dual_mape_on_knee": round(float(sub0_knee_eol["dual_eol_ape_pct"].mean()), 2) if len(sub0_knee_eol) else 0.0,
            "sei_over25_on_knee_pct": round(100.0 * float(sub0_knee_eol["sei_eol_over25"].mean()), 2) if len(sub0_knee_eol) else 0.0,
            "dual_over25_on_knee_pct": round(100.0 * float(sub0_knee_eol["dual_eol_over25"].mean()), 2) if len(sub0_knee_eol) else 0.0,
            "knee_90ci_emp_coverage_pct": cov_knee,
            "median_bic_gain": round(float(sub0_knee_eol["bic_gain_sei_minus_dual"].median()), 2) if len(sub0_knee_eol) else 0.0,
        },
    }
    (out_dir / "cloud_v2_track_a_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Track A v2] Done in {time.time()-t0:.1f}s -> {len(df)} records.", flush=True)
    return summary


def run_eol_sensitivity(pack: dict[str, Any], manifest_path: Path, out_dir: Path) -> dict[str, Any]:
    """P0-02: Compare Ridge OOD + IW-APCS at N0=50 across eol_official, eol_80_nom, and eol_80_ref."""
    man = pd.read_csv(manifest_path).set_index("cell_id")
    cells = [c for c in pack["cells"] if c["is_eol_valid"] == 1 and "50" in c["dem_by_w"]]

    def _eval_subset(sub: list[dict[str, Any]], y_list: list[float]) -> dict[str, Any]:
        X_rows = [[float(v) for v in c["dem_by_w"]["50"]] for c in sub]
        is_k = [int(c["has_knee"]) if c["is_full_traj_valid"] == 1 else 0 for c in sub]
        ds_names = [c["dataset"] for c in sub]
        folds_l1 = [core.stable_hash_int(c["cell_id"]) % 5 for c in sub]
        grps_l1 = list(range(len(sub)))
        out_l1 = _wave4_eval_one_cfg(("L1_cell_random", 50, "DEM_Only", 5.0, X_rows, y_list, folds_l1, grps_l1, is_k, ds_names, 5))
        chems = sorted({MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"]) for c in sub})
        cmap = {ch: i for i, ch in enumerate(chems)}
        folds_l4 = [cmap[MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"])] for c in sub]
        grps_l4 = [core.stable_hash_int(f"{c['dataset']}|{c['chemistry_group']}") % 10000 for c in sub]
        out_l4 = _wave4_eval_one_cfg(("L4_macro_chemistry", 50, "DEM_Only", 5.0, X_rows, y_list, folds_l4, grps_l4, is_k, ds_names, len(chems)))
        return {
            "n_cells": len(sub),
            "L1_raw_mape": out_l1["raw_mape"],
            "L1_raw_loss": out_l1["raw_asym_loss"],
            "L1_iw_loss": out_l1["iw_asym_loss"],
            "L4_macro_raw_mape": out_l4["raw_mape"],
            "L4_macro_raw_loss": out_l4["raw_asym_loss"],
            "L4_macro_iw_loss": out_l4["iw_asym_loss"],
        }

    per_def: dict[str, Any] = {}
    for col in ("eol_official", "eol_80_nom", "eol_80_ref"):
        sub, y_list = [], []
        for c in cells:
            yv = int(man.loc[c["cell_id"], col])
            if yv > 50:
                sub.append(c)
                y_list.append(float(yv))
        per_def[col] = _eval_subset(sub, y_list)

    common_sub = [
        c for c in cells
        if all(int(man.loc[c["cell_id"], col]) > 50 for col in ("eol_official", "eol_80_nom", "eol_80_ref"))
    ]
    paired_common: dict[str, Any] = {}
    for col in ("eol_official", "eol_80_nom", "eol_80_ref"):
        y_comm = [float(int(man.loc[c["cell_id"], col])) for c in common_sub]
        paired_common[col] = _eval_subset(common_sub, y_comm)

    res = {
        "per_definition_available": per_def,
        "paired_common_subset": {"n_cells": len(common_sub), **paired_common},
    }
    (out_dir / "eol_definition_sensitivity.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    return res


def _build_folds_and_groups(cells: list[dict[str, Any]], lvl: str) -> tuple[list[int], list[int], int]:
    if lvl == "L1_cell_random":
        return [core.stable_hash_int(c["cell_id"]) % 5 for c in cells], list(range(len(cells))), 5
    if lvl == "L2_cross_protocol":
        protos = sorted({c["protocol_key"] for c in cells})
        pmap = {p: core.stable_hash_int(p) % min(6, max(4, len(protos))) for p in protos}
        return [pmap[c["protocol_key"]] for c in cells], [core.stable_hash_int(c["protocol_key"]) % 10000 for c in cells], max(pmap.values()) + 1
    if lvl == "L3_cross_temp":
        def tb(t: float) -> int:
            return 0 if t <= 15.0 else (2 if t >= 33.0 else 1)
        raw = [tb(float(c["temp_C"])) for c in cells]
        uniq = sorted(set(raw))
        rm = {b: i for i, b in enumerate(uniq)}
        return [rm[b] for b in raw], [core.stable_hash_int(f"{c['dataset']}|{tb(float(c['temp_C']))}") % 10000 for c in cells], len(uniq)
    if lvl == "L4_macro_chemistry":
        ms = sorted({MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"]) for c in cells})
        mm = {m: i for i, m in enumerate(ms)}
        return [mm[MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"])] for c in cells], [core.stable_hash_int(f"{c['dataset']}|{c['chemistry_group']}") % 10000 for c in cells], len(ms)
    if lvl == "L4_sub_chemistry":
        cs = sorted({c["chemistry_group"] for c in cells})
        cm = {ch: i for i, ch in enumerate(cs)}
        return [cm[c["chemistry_group"]] for c in cells], [core.stable_hash_int(f"{c['dataset']}|{c['chemistry_group']}") % 10000 for c in cells], len(cs)
    raise ValueError(lvl)


def _fit_ridge_pred_py(X_rows: list[list[float]], y_eol: list[float], tr_idx: list[int], te_idx: list[int], lam: float) -> list[float] | None:
    nf = len(X_rows[0])
    D = nf + 1
    nt = len(tr_idx)
    if nt < 4:
        return None
    mu = [sum(X_rows[i][j] for i in tr_idx) / nt for j in range(nf)]
    sd = [max(1e-5, math.sqrt(sum((X_rows[i][j] - mu[j]) ** 2 for i in tr_idx) / nt)) for j in range(nf)]
    A = [[0.0] * D for _ in range(D)]
    b = [0.0] * D
    for i in tr_idx:
        yt = math.log(max(10.0, y_eol[i]))
        row = [max(-8.0, min(8.0, (X_rows[i][j] - mu[j]) / sd[j])) for j in range(nf)] + [1.0]
        for r in range(D):
            b[r] += row[r] * yt
            for c in range(D):
                A[r][c] += row[r] * row[c]
    for j in range(nf):
        A[j][j] += lam
    A[D - 1][D - 1] += 1e-8
    w = core.solve_pd_py(D, A, b)
    if w is None:
        return None
    return [
        max(2.3, min(9.5, w[D - 1] + sum(w[j] * max(-8.0, min(8.0, (X_rows[i][j] - mu[j]) / sd[j])) for j in range(nf))))
        for i in te_idx
    ]


def _wave4_eval_one_cfg(args: tuple[Any, ...]) -> dict[str, Any]:
    lvl, w0, abl, kappa, X_rows, y_eol, folds, grps, is_k, ds_names, n_folds = args
    n = len(X_rows)
    lambdas = (0.05, 0.5, 2.5, 12.0, 50.0)
    p_raw = [0.0] * n
    p_disc = [0.0] * n
    p_f90 = [0.0] * n
    p_dro = [0.0] * n
    p_iw = [0.0] * n
    ev_mask = [False] * n
    n_clipped_tot, n_total_tot = 0.0, 0.0
    zero_clamps, zero_shifts = [], []
    fb_cnt, empty_oof_cnt, skipped_cnt = 0, 0, 0
    iwq_sum, f90q_sum, droq_sum, f_used = 0.0, 0.0, 0.0, 0

    def _select_lam_cv(idx_pool: list[int], use_grp_flag: bool) -> float:
        best_l, best_m = 2.5, 1e30
        for lam in lambdas:
            mse_a, cnt_a = 0.0, 0
            for inf_k in range(3):
                s_tr, s_va = [], []
                for kp, idx in enumerate(idx_pool):
                    bkt = (abs(grps[idx]) % 3) if use_grp_flag else (kp % 3)
                    (s_va if bkt == inf_k else s_tr).append(idx)
                if len(s_tr) < 4 or not s_va:
                    continue
                pva = _fit_ridge_pred_py(X_rows, y_eol, s_tr, s_va, lam)
                if pva is None:
                    continue
                for ic, pl in zip(s_va, pva):
                    e = pl - math.log(max(10.0, y_eol[ic]))
                    mse_a += e * e
                    cnt_a += 1
            if cnt_a > 0 and (mse_a / cnt_a) < best_m:
                best_m, best_l = mse_a / cnt_a, lam
        return best_l

    for f in range(n_folds):
        tr_idx = [i for i in range(n) if folds[i] != f]
        te_idx = [i for i in range(n) if folds[i] == f]
        if not te_idx or len(tr_idx) < 8:
            skipped_cnt += 1
            continue
        use_grp = len({grps[i] for i in tr_idx}) >= 4

        # Independent nested OOF residuals: tune lambda strictly inside each sub_tr
        oof_res: list[float] = []
        oof_preds_log: list[float] = []
        oof_y_log: list[float] = []
        for inf in range(4):
            sub_tr, sub_cal = [], []
            for kp, idx in enumerate(tr_idx):
                bkt = (abs(grps[idx]) % 4) if use_grp else (kp % 4)
                (sub_cal if bkt == inf else sub_tr).append(idx)
            if len(sub_tr) < 4 or not sub_cal:
                continue
            sub_use_grp = len({grps[i] for i in sub_tr}) >= 3
            lam_inf = _select_lam_cv(sub_tr, sub_use_grp)
            pcal = _fit_ridge_pred_py(X_rows, y_eol, sub_tr, sub_cal, lam_inf)
            if pcal is None:
                continue
            for ic, pl in zip(sub_cal, pcal):
                yl = math.log(max(10.0, y_eol[ic]))
                oof_res.append(pl - yl)
                oof_preds_log.append(pl)
                oof_y_log.append(yl)

        best_lam_outer = _select_lam_cv(tr_idx, use_grp)
        te_log = _fit_ridge_pred_py(X_rows, y_eol, tr_idx, te_idx, best_lam_outer)
        if te_log is None:
            skipped_cnt += 1
            continue
        if not use_grp:
            fb_cnt += 1
        if oof_res:
            diag = core.iw_apcs_shift_with_diag(oof_res, None, kappa)
            q_iw = diag["q_shift"]
            n_clipped_tot += diag["n_clipped"]
            n_total_tot += diag["n_total"]
            zero_clamps.append(diag["zero_clamp_triggered"])
            zero_shifts.append(diag["zero_shift"])
            q_f90 = max(0.0, core.percentile_linear(oof_res, 90.0))
            q_dro = core.direct_oof_risk_opt_shift(
                oof_res, None, kappa, oof_preds_log=oof_preds_log, oof_y_log=oof_y_log
            )
        else:
            empty_oof_cnt += 1
            q_iw = q_f90 = q_dro = 0.0
        for idx, tl in zip(te_idx, te_log):
            re = math.exp(tl)
            p_raw[idx] = re
            p_disc[idx] = re * 0.75
            p_f90[idx] = math.exp(max(2.0, min(9.5, tl - q_f90)))
            p_dro[idx] = math.exp(max(2.0, min(9.5, tl - q_dro)))
            p_iw[idx] = math.exp(max(2.0, min(9.5, tl - q_iw)))
            ev_mask[idx] = True
        iwq_sum += q_iw
        f90q_sum += q_f90
        droq_sum += q_dro
        f_used += 1

    ev = [i for i in range(n) if ev_mask[i]]
    ne = len(ev)

    def aloss(p: float, y: float) -> float:
        r = (p - y) / max(1.0, y)
        return kappa * r if r > 0.0 else -r

    def early_retire_loss(p: float, y: float) -> float:
        return max(0.0, (y - p) / max(1.0, y))

    def metrics(preds: list[float]) -> dict[str, Any]:
        apes = [100.0 * abs(preds[i] - y_eol[i]) / y_eol[i] for i in ev]
        le2 = [(math.log(max(1.0, preds[i])) - math.log(max(1.0, y_eol[i]))) ** 2 for i in ev]
        ov25 = 100.0 * sum(1.0 for i in ev if preds[i] > 1.25 * y_eol[i]) / ne
        cov = 100.0 * sum(1.0 for i in ev if preds[i] <= y_eol[i] * 1.0001) / ne
        losses = [aloss(preds[i], y_eol[i]) for i in ev]
        erl = sum(early_retire_loss(preds[i], y_eol[i]) for i in ev) / ne
        under_pct = 100.0 * sum(1.0 for i in ev if preds[i] < 0.75 * y_eol[i]) / ne
        return {
            "mape": sum(apes) / ne, "medape": core.percentile_linear(apes, 50.0),
            "rmsle": math.sqrt(sum(le2) / ne), "ov25": ov25, "cov": cov,
            "under25": under_pct, "loss": sum(losses) / ne, "losses": losses,
            "early_retire_loss": erl,
        }

    mr, md, mf, mdro, miw = metrics(p_raw), metrics(p_disc), metrics(p_f90), metrics(p_dro), metrics(p_iw)

    # IID & Dataset-Clustered Correlated Portfolio CVaR5
    rng = random.Random(42 + int(kappa * 10) + w0)
    bsz = min(50, ne)
    ds_groups: dict[str, list[int]] = {}
    for pos, idx in enumerate(ev):
        ds_groups.setdefault(ds_names[idx], []).append(pos)
    ds_keys = sorted(ds_groups.keys())
    ds_weights = [len(ds_groups[k]) for k in ds_keys]

    br, bd, bf, bdro, biw = [], [], [], [], []
    cr, cdro, ciw = [], [], []
    wr = wd = wf = wdro = cwdro = 0
    for _ in range(1000):
        idxs = [rng.randrange(ne) for _ in range(bsz)]
        lr = sum(mr["losses"][j] for j in idxs) / bsz
        ld = sum(md["losses"][j] for j in idxs) / bsz
        lf = sum(mf["losses"][j] for j in idxs) / bsz
        ldro = sum(mdro["losses"][j] for j in idxs) / bsz
        liw = sum(miw["losses"][j] for j in idxs) / bsz
        br.append(lr); bd.append(ld); bf.append(lf); bdro.append(ldro); biw.append(liw)
        if liw < lr: wr += 1
        if liw < ld: wd += 1
        if liw < lf: wf += 1
        if liw < ldro: wdro += 1

        # Correlated portfolio: draw 5 dataset clusters weighted by dataset size (intra-dataset correlation)
        c_idxs = []
        for dkey in rng.choices(ds_keys, weights=ds_weights, k=5):
            glist = ds_groups[dkey]
            c_idxs.extend([rng.choice(glist) for _k in range(10)])
        clr = sum(mr["losses"][j] for j in c_idxs) / len(c_idxs)
        cldro = sum(mdro["losses"][j] for j in c_idxs) / len(c_idxs)
        cliw = sum(miw["losses"][j] for j in c_idxs) / len(c_idxs)
        cr.append(clr); cdro.append(cldro); ciw.append(cliw)
        if cliw < cldro:
            cwdro += 1

    def cvar5(arr: list[float]) -> float:
        s = sorted(arr)
        k5 = max(1, int(math.floor(0.05 * len(s))))
        return sum(s[-k5:]) / k5

    c_raw_cvar, c_dro_cvar, c_iw_cvar = cvar5(cr), cvar5(cdro), cvar5(ciw)
    r_cvar, dro_cvar, iw_cvar = cvar5(br), cvar5(bdro), cvar5(biw)
    return {
        "eval_level": lvl, "window_n0": w0, "ablation": abl, "kappa": kappa, "n_evaluated": ne,
        "n_effective_folds": f_used,
        "iw_q_shift_avg": round(iwq_sum / max(1, f_used), 4),
        "flat90_q_shift_avg": round(f90q_sum / max(1, f_used), 4),
        "dro_q_shift_avg": round(droq_sum / max(1, f_used), 4),
        "clip_frac": round(n_clipped_tot / max(1.0, n_total_tot), 5) if n_total_tot > 0 else 0.0,
        "zero_clamp_frac": round(sum(zero_clamps) / max(1, len(zero_clamps)), 4) if zero_clamps else 0.0,
        "zero_shift_frac": round(sum(zero_shifts) / max(1, len(zero_shifts)), 4) if zero_shifts else 0.0,
        "group_fallback_fold_frac": round(fb_cnt / max(1, f_used), 4),
        "empty_oof_fold_frac": round(empty_oof_cnt / max(1, f_used), 4),
        "skipped_fold_frac": round(skipped_cnt / max(1, n_folds), 4),
        "raw_mape": round(mr["mape"], 2), "raw_medape": round(mr["medape"], 2), "raw_rmsle": round(mr["rmsle"], 4),
        "raw_over25": round(mr["ov25"], 2), "disc75_over25": round(md["ov25"], 2),
        "flat90_over25": round(mf["ov25"], 2), "dro_over25": round(mdro["ov25"], 2),
        "iw_over25": round(miw["ov25"], 2), "iw_under25": round(miw["under25"], 2),
        "iw_emp_cov": round(miw["cov"], 2), "flat90_emp_cov": round(mf["cov"], 2), "dro_emp_cov": round(mdro["cov"], 2),
        "raw_early_retire_loss": round(mr["early_retire_loss"], 4),
        "flat90_early_retire_loss": round(mf["early_retire_loss"], 4),
        "dro_early_retire_loss": round(mdro["early_retire_loss"], 4),
        "iw_early_retire_loss": round(miw["early_retire_loss"], 4),
        "raw_asym_loss": round(mr["loss"], 4), "disc75_asym_loss": round(md["loss"], 4),
        "flat90_asym_loss": round(mf["loss"], 4), "dro_asym_loss": round(mdro["loss"], 4),
        "iw_asym_loss": round(miw["loss"], 4),
        "loss_red_vs_raw_pct": round(100.0 * (mr["loss"] - miw["loss"]) / max(1e-9, mr["loss"]), 2),
        "loss_red_vs_disc75_pct": round(100.0 * (md["loss"] - miw["loss"]) / max(1e-9, md["loss"]), 2),
        "loss_red_vs_flat90_pct": round(100.0 * (mf["loss"] - miw["loss"]) / max(1e-9, mf["loss"]), 2),
        "loss_red_vs_dro_pct": round(100.0 * (mdro["loss"] - miw["loss"]) / max(1e-9, mdro["loss"]), 2),
        "raw_cvar5": round(r_cvar, 4), "dro_cvar5": round(dro_cvar, 4), "iw_cvar5": round(iw_cvar, 4),
        "cvar_red_vs_raw_pct": round(100.0 * (r_cvar - iw_cvar) / max(1e-9, r_cvar), 2),
        "cvar_red_vs_dro_pct": round(100.0 * (dro_cvar - iw_cvar) / max(1e-9, dro_cvar), 2),
        "corr_raw_cvar5": round(c_raw_cvar, 4), "corr_dro_cvar5": round(c_dro_cvar, 4), "corr_iw_cvar5": round(c_iw_cvar, 4),
        "corr_cvar_red_vs_raw_pct": round(100.0 * (c_raw_cvar - c_iw_cvar) / max(1e-9, c_raw_cvar), 2),
        "corr_cvar_red_vs_dro_pct": round(100.0 * (c_dro_cvar - c_iw_cvar) / max(1e-9, c_dro_cvar), 2),
        "corr_boot_win_vs_dro_pct": round(100.0 * cwdro / 1000.0, 2),
        "det_win_vs_raw": 1 if miw["loss"] < mr["loss"] else 0,
        "det_win_vs_disc75": 1 if miw["loss"] < md["loss"] else 0,
        "det_win_vs_flat90": 1 if miw["loss"] < mf["loss"] else 0,
        "det_win_vs_dro": 1 if miw["loss"] < mdro["loss"] else 0,
        "boot_win_vs_raw_pct": round(100.0 * wr / 1000.0, 2),
        "boot_win_vs_disc75_pct": round(100.0 * wd / 1000.0, 2),
        "boot_win_vs_flat90_pct": round(100.0 * wf / 1000.0, 2),
        "boot_win_vs_dro_pct": round(100.0 * wdro / 1000.0, 2),
    }


def run_wave4_local(pack: dict[str, Any], out_dir: Path, workers: int = 8, smoke: bool = False) -> dict[str, Any]:
    t0 = time.time()
    feat_names = pack["feature_names"]
    sf_exclude = {"v_span", "chg_c_rate", "dis_c_rate"}
    sf_idx = [i for i, fn in enumerate(feat_names) if fn not in sf_exclude]
    base_idx = [i for i, fn in enumerate(feat_names) if fn in set(pack["baseline_feature_names"])]

    windows = [50] if smoke else [20, 30, 50, 100]
    levels = ["L1_cell_random", "L4_macro_chemistry"] if smoke else ["L1_cell_random", "L2_cross_protocol", "L3_cross_temp", "L4_macro_chemistry", "L4_sub_chemistry"]
    ablations = ["Baseline", "DEM_ScaleFree"] if smoke else ["Baseline", "DEM_Only", "DEM_Mech", "DEM_ScaleFree"]
    kappas = [5.0] if smoke else [1.0, 2.0, 3.0, 5.0, 10.0, 20.0]

    tasks = []
    for w0 in windows:
        wk = str(w0)
        cells = [c for c in pack["cells"] if c["is_eol_valid"] == 1 and int(c["eol_official"]) > w0 and wk in c["dem_by_w"]]
        y_eol = [float(c["eol_official"]) for c in cells]
        is_k = [int(c["has_knee"]) if c["is_full_traj_valid"] == 1 else 0 for c in cells]
        ds_names = [c["dataset"] for c in cells]

        # Precompute strict causal mechanistic priors for DEM_Mech / DEM_ScaleFree
        mech_priors = []
        for c in cells:
            pref = [float(x) for x in c["soh_prefix_by_w"][wk]]
            inv = core.invert_trajectory_mechanistic(pref, n_win=w0, n_boot=0, seed=42)
            mech_priors.append([
                max(3.4, min(8.5, math.log(max(30.0, inv["dual_eol"])))),
                max(3.4, min(8.5, math.log(max(30.0, inv["pow_eol"])))),
                max(0.0, min(5.0, inv["dual_c"] * 100.0)),
                max(-30.0, min(30.0, inv["bic_sei"] - inv["bic_dual"])),
            ])

        x_by_abl = {
            "Baseline": [[float(c["dem_by_w"][wk][j]) for j in base_idx] for c in cells],
            "DEM_Only": [[float(v) for v in c["dem_by_w"][wk]] for c in cells],
            "DEM_Mech": [[float(v) for v in c["dem_by_w"][wk]] + mp for c, mp in zip(cells, mech_priors)],
            "DEM_ScaleFree": [[float(c["dem_by_w"][wk][j]) for j in sf_idx] + mp for c, mp in zip(cells, mech_priors)],
        }
        for lvl in levels:
            folds, grps, n_folds = _build_folds_and_groups(cells, lvl)
            for abl in ablations:
                for kappa in kappas:
                    tasks.append((lvl, w0, abl, kappa, x_by_abl[abl], y_eol, folds, grps, is_k, ds_names, n_folds))

    print(f"[Wave 4 v2] Running {len(tasks)} configs (workers={workers})...", flush=True)
    rows: list[dict[str, Any]] = []
    if workers <= 1:
        for t in tasks:
            rows.append(_wave4_eval_one_cfg(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_wave4_eval_one_cfg, tasks, chunksize=4):
                rows.append(r)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "cloud_v4_iw_apcs_records.csv", index=False)

    by_kappa = []
    for k, grp in df.groupby("kappa", sort=True):
        by_kappa.append({
            "kappa": float(k),
            "n_configs": int(len(grp)),
            "iw_q_shift_mean": round(float(grp["iw_q_shift_avg"].mean()), 4),
            "flat90_q_shift_mean": round(float(grp["flat90_q_shift_avg"].mean()), 4),
            "dro_q_shift_mean": round(float(grp["dro_q_shift_avg"].mean()), 4),
            "raw_over25_mean": round(float(grp["raw_over25"].mean()), 2),
            "disc75_over25_mean": round(float(grp["disc75_over25"].mean()), 2),
            "flat90_over25_mean": round(float(grp["flat90_over25"].mean()), 2),
            "dro_over25_mean": round(float(grp["dro_over25"].mean()), 2),
            "iw_over25_mean": round(float(grp["iw_over25"].mean()), 2),
            "iw_under25_mean": round(float(grp["iw_under25"].mean()), 2),
            "iw_emp_cov_mean": round(float(grp["iw_emp_cov"].mean()), 2),
            "raw_loss_mean": round(float(grp["raw_asym_loss"].mean()), 4),
            "flat90_loss_mean": round(float(grp["flat90_asym_loss"].mean()), 4),
            "dro_loss_mean": round(float(grp["dro_asym_loss"].mean()), 4),
            "iw_loss_mean": round(float(grp["iw_asym_loss"].mean()), 4),
            "loss_red_vs_raw_pct": round(float(grp["loss_red_vs_raw_pct"].mean()), 2),
            "loss_red_vs_disc75_pct": round(float(grp["loss_red_vs_disc75_pct"].mean()), 2),
            "loss_red_vs_flat90_pct": round(float(grp["loss_red_vs_flat90_pct"].mean()), 2),
            "loss_red_vs_dro_pct": round(float(grp["loss_red_vs_dro_pct"].mean()), 2),
            "cvar_red_vs_raw_pct": round(float(grp["cvar_red_vs_raw_pct"].mean()), 2),
            "corr_cvar_red_vs_raw_pct": round(float(grp["corr_cvar_red_vs_raw_pct"].mean()), 2),
            "det_win_vs_raw_pct": round(100.0 * float(grp["det_win_vs_raw"].mean()), 2),
            "det_win_vs_flat90_pct": round(100.0 * float(grp["det_win_vs_flat90"].mean()), 2),
            "det_win_vs_dro_pct": round(100.0 * float(grp["det_win_vs_dro"].mean()), 2),
        })

    by_ablation = []
    for (lvl, abl), grp in df.groupby(["eval_level", "ablation"], sort=True):
        g_ge3 = grp[grp["kappa"] >= 3.0]
        by_ablation.append({
            "eval_level": str(lvl), "ablation": str(abl), "n_configs": int(len(grp)),
            "raw_mape_mean": round(float(grp["raw_mape"].mean()), 2),
            "raw_medape_mean": round(float(grp["raw_medape"].mean()), 2),
            "raw_rmsle_mean": round(float(grp["raw_rmsle"].mean()), 4),
            "raw_over25_mean": round(float(grp["raw_over25"].mean()), 2),
            "iw_over25_mean": round(float(grp["iw_over25"].mean()), 2),
            "iw_emp_cov_mean": round(float(grp["iw_emp_cov"].mean()), 2),
            "loss_red_vs_raw_k_ge3_pct": round(float(g_ge3["loss_red_vs_raw_pct"].mean()), 2) if len(g_ge3) else 0.0,
            "boot_win_vs_raw_k_ge3_pct": round(float(g_ge3["boot_win_vs_raw_pct"].mean()), 2) if len(g_ge3) else 0.0,
        })

    summary = {
        "task": "local_v4_iw_apcs_unified",
        "elapsed_seconds": round(time.time() - t0, 2),
        "records_count": int(len(df)),
        "iid_portfolios_simulated": int(len(df) * 1000),
        "corr_portfolios_simulated": int(len(df) * 1000),
        "total_portfolios_simulated": int(len(df) * 2000),
        "mean_clip_frac": round(float(df["clip_frac"].mean()), 5),
        "mean_zero_clamp_frac": round(float(df["zero_clamp_frac"].mean()), 4),
        "mean_zero_shift_frac": round(float(df["zero_shift_frac"].mean()), 4),
        "mean_group_fallback_fold_frac": round(float(df["group_fallback_fold_frac"].mean()), 4),
        "mean_empty_oof_fold_frac": round(float(df["empty_oof_fold_frac"].mean()), 4),
        "mean_skipped_fold_frac": round(float(df["skipped_fold_frac"].mean()), 4),
        "by_kappa": by_kappa,
        "by_eval_level_and_ablation": by_ablation,
    }
    (out_dir / "cloud_v4_iw_apcs_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Wave 4 v2] Done in {time.time()-t0:.1f}s -> {len(df)} configs.", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Local Track A + Wave 4 v2 Audit Runner")
    parser.add_argument("--pack", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "battery_audit_pack_v2.zlib"))
    parser.add_argument("--manifest", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "cells_manifest.csv"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(r"C:\Users\77331\.gemini\antigravity\brain\0d7dd5ad-3489-4219-9fc5-4e65b266c50e\scratch\smoke_out")
        if args.smoke_test else RESULTS_DIR
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    pack = core.load_battery_pack(Path(args.pack))
    print(f"[Local Track A + Wave 4] Backend={core.active_backend_name()} | smoke={args.smoke_test}", flush=True)
    run_track_a_local(pack, out_dir, workers=args.workers, smoke=args.smoke_test)
    run_eol_sensitivity(pack, Path(args.manifest), out_dir)
    run_wave4_local(pack, out_dir, workers=args.workers, smoke=args.smoke_test)


if __name__ == "__main__":
    main()
