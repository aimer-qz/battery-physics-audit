#!/usr/bin/env python3
"""Download BatteryLife v12 (Zenodo 19688272) real cell datasets and extract
dimensionless electrochemical manifold (DEM) features + full SOH/knee curves.

Generates:
  - data/processed/cells_manifest.csv
  - data/processed/early_features_w{20,30,50,75,100}.csv
  - data/processed/soh_curves.json.gz
  - data/processed/battery_audit_pack.zlib  (compact pack for auto-math-cluster)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
CACHE_DIR = PROC_DIR / "dataset_cache"
CLUSTER_DATA_DIR = Path(r"D:\AntigravityWorkspace\auto-math-cluster\data")

ZENODO_BASE = "https://zenodo.org/api/records/19688272/files"

TIER1_ZIPS: dict[str, str] = {
    "Life_labels.zip": "Life%20labels.zip",
    "READMEs.zip": "READMEs.zip",
    "UL_PUR.zip": "UL_PUR.zip",
    "CALB.zip": "CALB.zip",
    "HNEI.zip": "HNEI.zip",
    "MICH_EXP.zip": "MICH_EXP.zip",
    "CALCE.zip": "CALCE.zip",
    "SNL.zip": "SNL.zip",
    "MICH.zip": "MICH.zip",
    "NA-ion.zip": "NA-ion.zip",
    "XJTU.zip": "XJTU.zip",
}

TIER2_ZIPS: dict[str, str] = {
    "ZN-coin.zip": "ZN-coin.zip",
    "RWTH.zip": "RWTH.zip",
    "Stanford.zip": "Stanford.zip",
    "HUST.zip": "HUST.zip",
    "Tongji.zip": "Tongji.zip",
    "SDU.zip": "SDU.zip",
    "MATR.zip": "MATR.zip",
}

EARLY_WINDOWS = (20, 30, 50, 75, 100)

DATASET_DEFAULT_TEMP: dict[str, float] = {
    "CALCE": 25.0,
    "HNEI": 25.0,
    "HUST": 30.0,
    "MATR": 30.0,
    "RWTH": 25.0,
    "Stanford": 30.0,
    "Stanford_2": 30.0,
    "UL_PUR": 23.0,
    "XJTU": 20.0,
    "ZN-coin": 25.0,
    "NA-ion": 25.0,
    "MICH": 25.0,
    "MICH_EXP": 25.0,
}


def verify_zip_readable(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 100:
        return False
    try:
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            return len(names) > 0
    except Exception:
        return False


def download_one_zip(local_name: str, remote_key: str, force: bool = False) -> tuple[str, bool, str]:
    dest = RAW_DIR / local_name
    if not force and verify_zip_readable(dest):
        return local_name, True, f"cached ({dest.stat().st_size / 1e6:.2f} MB)"

    url = f"{ZENODO_BASE}/{remote_key}/content"
    part = RAW_DIR / f"{local_name}.part"
    if force and part.exists():
        part.unlink()

    t0 = time.time()
    cmd = [
        "curl.exe",
        "-fL",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--connect-timeout",
        "20",
        "-C",
        "-",
        "-o",
        str(part),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        # Retry from scratch if resume offset failed (HTTP 416)
        if part.exists():
            part.unlink()
        cmd_fresh = [
            "curl.exe",
            "-fL",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "--connect-timeout",
            "20",
            "-o",
            str(part),
            url,
        ]
        proc = subprocess.run(cmd_fresh, capture_output=True, text=True)
        if proc.returncode != 0:
            return local_name, False, f"curl failed ({proc.returncode}): {proc.stderr.strip()[-240:]}"

    if not verify_zip_readable(part):
        return local_name, False, "downloaded file failed zipfile verification"

    if dest.exists():
        dest.unlink()
    part.replace(dest)
    dt = time.time() - t0
    sz_mb = dest.stat().st_size / 1e6
    return local_name, True, f"downloaded {sz_mb:.2f} MB in {dt:.1f}s ({sz_mb / max(dt, 0.1):.2f} MB/s)"


def download_tier(tier: int, max_workers: int = 3, force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    targets = dict(TIER1_ZIPS)
    if tier >= 2:
        targets.update(TIER2_ZIPS)

    print(f"[download] Preparing {len(targets)} archives for Tier-{tier} (workers={max_workers})...")
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(download_one_zip, k, v, force): k for k, v in targets.items()}
        for fut in as_completed(futs):
            name, ok, msg = fut.result()
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] {name:16s} -> {msg}", flush=True)
            if not ok:
                raise RuntimeError(f"Download failed for {name}: {msg}")


def load_all_life_labels(labels_zip: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    with zipfile.ZipFile(labels_zip) as zf:
        for n in zf.namelist():
            if not n.endswith(".json"):
                continue
            d = json.loads(zf.read(n).decode("utf-8"))
            base = Path(n).name.replace("_labels.json", "")
            out[base] = {str(k): int(v) for k, v in d.items()}
    return out


def load_readme_temp_maps(readmes_zip: Path) -> dict[str, dict[str, float]]:
    """Parse per-cell ambient temperature tables from official READMEs.zip."""
    na_map: dict[str, float] = {}
    zn_map: dict[str, float] = {}
    if not readmes_zip.exists():
        return {"NA-ion": na_map, "ZN-coin": zn_map}

    with zipfile.ZipFile(readmes_zip) as zf:
        if "READMEs/NA-ion_README.md" in zf.namelist():
            na_txt = zf.read("READMEs/NA-ion_README.md").decode("utf-8", "ignore")
            for fn, temp_s in re.findall(r"\|\s*([^|\s]+\.xlsx)\s*\|\s*[^|]+?\s*\|\s*(\d+(?:\.\d+)?)\s*\|", na_txt):
                stem = fn[:-5] if fn.endswith(".xlsx") else fn
                na_map[f"NA-ion_{stem}.pkl"] = float(temp_s)

        if "READMEs/ZN-coin_README.md" in zf.namelist():
            zn_txt = zf.read("READMEs/ZN-coin_README.md").decode("utf-8", "ignore")
            zn_code = {1: 25.0, 2: 30.0, 3: 40.0}
            for fn, code_s in re.findall(
                r"\|\s*(ZN-coin_[^|\s]+\.pkl)\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*\d+\s*\|\s*(\d+)\s*\|",
                zn_txt,
            ):
                temp_v = zn_code.get(int(code_s), 25.0)
                zn_map[fn] = temp_v
                # Handle filename variant ZN-coin_2_432-1_... -> ZN-coin_432-1_...
                if fn.startswith("ZN-coin_432-"):
                    zn_map[fn.replace("ZN-coin_432-", "ZN-coin_2_432-", 1)] = temp_v
    return {"NA-ion": na_map, "ZN-coin": zn_map}


def infer_chemistry_group(dataset: str, fname: str, cathode: str | None, anode: str | None) -> str:
    txt = f"{dataset} {fname} {cathode or ''} {anode or ''}".upper()
    if "NA-ION" in txt or dataset.upper() == "NA-ION":
        return "Na-ion"
    if "ZN-COIN" in txt or dataset.upper() == "ZN-COIN" or "ZN" in (anode or "").upper():
        return "Zn-ion"
    if dataset.upper() == "TONGJI":
        if fname.upper().startswith("TONGJI1"):
            return "NCA"
        if fname.upper().startswith("TONGJI2"):
            return "NMC"
        if fname.upper().startswith("TONGJI3"):
            return "NMC_NCA"
        return "NMC"
    if "LFP" in txt or "LIFEPO4" in txt or "LITHIUM-IRON-PHOSPHATE" in txt or "IRON PHOSPHATE" in txt:
        return "LFP"
    if "NCA" in txt or "NI0.8CO0.15AL" in txt or "NI0.81CO0.14AL" in txt or "NI0.86CO0.11AL" in txt:
        return "NCA"
    if ("NMC" in txt or "NCM" in txt or "NI0.84" in txt or "NI0.5" in txt or "NI0.4" in txt) and (
        "LCO" in txt or "LICOO2" in txt
    ):
        return "NMC_LCO"
    if "HNEI" in dataset.upper() or "UL_PUR" in dataset.upper():
        if "NCA" in fname.upper():
            return "NCA"
        return "NMC_LCO"
    if "CALCE" in dataset.upper() or ("LCO" in txt and "NMC" not in txt):
        return "LCO"
    if "NMC" in txt or "NCM" in txt or dataset.upper() in {"CALB", "MICH", "MICH_EXP", "XJTU", "STANFORD", "SDU", "RWTH"}:
        return "NMC"
    if dataset.upper() in {"MATR", "HUST"}:
        return "LFP"
    return "Other"


def infer_temperature_c(
    dataset: str,
    fname: str,
    cycle_data: list[dict[str, Any]],
    readme_temp_maps: dict[str, dict[str, float]] | None = None,
) -> float:
    """Infer nominal ambient chamber temperature (deg C) from official metadata."""
    # Fixed-ambient-chamber datasets per official BatteryLife READMEs
    fixed_ambient: dict[str, float] = {
        "CALCE": 25.0,
        "HNEI": 25.0,
        "HUST": 30.0,
        "MATR": 30.0,
        "RWTH": 25.0,
        "SDU": 25.0,
        "Stanford": 30.0,
        "Stanford_2": 30.0,
        "UL_PUR": 23.0,
        "XJTU": 20.0,
    }
    if dataset in fixed_ambient:
        return fixed_ambient[dataset]

    if dataset == "CALB":
        m_calb = re.match(r"CALB_(-?\d+)_", fname)
        if m_calb:
            return float(m_calb.group(1))
        return 25.0

    if dataset == "Tongji":
        m_tj = re.search(r"CY(\d{2})-", fname)
        if m_tj:
            return float(m_tj.group(1))
        return 25.0

    if dataset in {"MICH", "MICH_EXP", "SNL"}:
        # Match temperature token immediately following chemistry token, never cell ID (02C..17C) or trailing C-rate
        m_chem = re.search(r"_(?:NMC|LFP|NCA|LCO|NMC_LCO)_(-?\d{1,2})C_", fname)
        if m_chem:
            return float(m_chem.group(1))
        return DATASET_DEFAULT_TEMP.get(dataset, 25.0)

    if dataset == "NA-ion":
        if readme_temp_maps and fname in readme_temp_maps.get("NA-ion", {}):
            return float(readme_temp_maps["NA-ion"][fname])
        m_na = re.match(r"NA-ion_\d{4}-(\d{2})_", fname)
        if m_na:
            return float(m_na.group(1))
        return 25.0

    if dataset == "ZN-coin":
        if readme_temp_maps and fname in readme_temp_maps.get("ZN-coin", {}):
            return float(readme_temp_maps["ZN-coin"][fname])
        return 25.0

    return DATASET_DEFAULT_TEMP.get(dataset, 25.0)


def lookup_eol_label(dataset: str, fname: str, labels_by_ds: dict[str, dict[str, int]]) -> int | None:
    ds_key_candidates = [dataset]
    if dataset in {"MICH", "MICH_EXP"}:
        ds_key_candidates.extend(["MICH", "MICH_EXP", "total_MICH"])
    elif dataset == "UL_PUR":
        ds_key_candidates.append("UL-PUR")
    elif dataset == "ISU_ILCC":
        ds_key_candidates.append("ISU-ILCC")

    fname_variants = [fname, fname.replace("--", "-#")]
    if dataset == "MICH_EXP" and not fname.startswith("S"):
        fname_variants.append("S" + fname)

    for dk in ds_key_candidates:
        mp = labels_by_ds.get(dk, {})
        for fv in fname_variants:
            if fv in mp:
                return int(mp[fv])
    return None


def _clean_1d(arr: Any) -> np.ndarray:
    if arr is None:
        return np.array([], dtype=float)
    a = np.asarray(arr, dtype=float)
    return a


def _longest_true_run(mask: np.ndarray) -> tuple[int, int] | None:
    if mask.size == 0 or not np.any(mask):
        return None
    idx = np.flatnonzero(mask)
    splits = np.where(np.diff(idx) > 1)[0] + 1
    groups = np.split(idx, splits)
    best = max(groups, key=len)
    if len(best) < 5:
        return None
    return int(best[0]), int(best[-1]) + 1


def extract_cycle_segments(c: dict[str, Any], q_nom: float) -> dict[str, Any] | None:
    v = _clean_1d(c.get("voltage_in_V"))
    i = _clean_1d(c.get("current_in_A"))
    qc = _clean_1d(c.get("charge_capacity_in_Ah"))
    qd = _clean_1d(c.get("discharge_capacity_in_Ah"))
    t = _clean_1d(c.get("time_in_s"))
    n = min(len(v), len(i), len(qd))
    if n < 10:
        return None

    v = v[:n]
    i = i[:n]
    qd = qd[:n]
    qc = qc[:n] if len(qc) >= n else np.zeros(n, dtype=float)
    t = t[:n] if len(t) >= n else np.arange(n, dtype=float)

    finite = np.isfinite(v) & np.isfinite(i) & np.isfinite(qd) & np.isfinite(qc)
    if np.sum(finite) < 10:
        return None
    v, i, qc, qd, t = v[finite], i[finite], qc[finite], qd[finite], t[finite]

    i_thr = max(0.015 * q_nom, 1e-6)
    dis_run = _longest_true_run(i < -i_thr)
    chg_run = _longest_true_run(i > i_thr)

    q_dis_scalar = np.nan
    valid_qd_all = qd[qd >= 0.0]
    if valid_qd_all.size >= 3:
        q_dis_scalar = float(np.percentile(valid_qd_all, 99.5))

    dis_v, dis_q, dis_i, dis_t = np.array([]), np.array([]), np.array([]), np.array([])
    if dis_run is not None:
        s, e = dis_run
        dis_v = v[s:e]
        dis_q = qd[s:e]
        dis_i = i[s:e]
        dis_t = t[s:e]

    q_chg_scalar = np.nan
    valid_qc_all = qc[qc >= 0.0]
    if valid_qc_all.size >= 3:
        q_chg_scalar = float(np.percentile(valid_qc_all, 99.5))

    chg_v, chg_q, chg_i, chg_t = np.array([]), np.array([]), np.array([]), np.array([])
    if chg_run is not None:
        s, e = chg_run
        chg_v = v[s:e]
        chg_q = qc[s:e]
        chg_i = i[s:e]
        chg_t = t[s:e]

    if not np.isfinite(q_dis_scalar) or q_dis_scalar <= 0.0:
        return None

    return {
        "q_dis": q_dis_scalar,
        "q_chg": q_chg_scalar if np.isfinite(q_chg_scalar) and q_chg_scalar > 0 else q_dis_scalar,
        "dis_v": dis_v,
        "dis_q": dis_q,
        "dis_i": dis_i,
        "dis_t": dis_t,
        "chg_v": chg_v,
        "chg_q": chg_q,
        "chg_i": chg_i,
        "chg_t": chg_t,
    }


def despike_capacity_series(q: np.ndarray) -> tuple[np.ndarray, int]:
    arr = q.copy()
    n = len(arr)
    if n < 5:
        return arr, 0
    repairs = 0
    for idx in range(1, n - 1):
        med_nb = 0.5 * (arr[idx - 1] + arr[idx + 1])
        if med_nb > 1e-6 and abs(arr[idx] - med_nb) / med_nb > 0.15:
            if abs(arr[idx + 1] - arr[idx - 1]) / med_nb < 0.10:
                arr[idx] = med_nb
                repairs += 1
    return arr, repairs


def detect_knee_bacon_watts(soh: np.ndarray) -> tuple[int, int, float, float]:
    """Fit piecewise continuous 2-segment linear model to find knee-onset cycle."""
    n = len(soh)
    if n < 50:
        return 0, -1, 1.0, 0.0
    fade = (1.0 - float(np.min(soh[-5:]))) * 100.0
    if fade < 10.0:
        return 0, -1, 1.0, 0.0

    x = np.arange(n, dtype=float)
    # Baseline 1-segment OLS
    A1 = np.vstack([np.ones(n), x]).T
    coef1, _, _, _ = np.linalg.lstsq(A1, soh, rcond=None)
    sse1 = float(np.sum((soh - A1 @ coef1) ** 2))
    if sse1 <= 1e-12:
        return 0, -1, 1.0, 0.0

    k_lo = max(15, int(0.15 * n))
    k_hi = min(n - 15, int(0.85 * n))
    if k_hi <= k_lo:
        return 0, -1, 1.0, 0.0

    best_sse = sse1
    best_k = -1
    best_s1 = 0.0
    best_s2 = 0.0
    for k in range(k_lo, k_hi + 1):
        hinge = np.maximum(0.0, x - float(k))
        A2 = np.vstack([np.ones(n), x, hinge]).T
        coef2, _, _, _ = np.linalg.lstsq(A2, soh, rcond=None)
        sse2 = float(np.sum((soh - A2 @ coef2) ** 2))
        s1 = float(coef2[1])
        s2 = float(coef2[1] + coef2[2])
        if s2 < -1e-5 and s1 <= 5e-4 and (-s2) > 1.5 * max(1e-5, -s1):
            if sse2 < best_sse:
                best_sse = sse2
                best_k = k
                best_s1 = s1
                best_s2 = s2

    if best_k < 0:
        return 0, -1, 1.0, 0.0

    rel_gain = (sse1 - best_sse) / sse1
    if rel_gain < 0.25:
        return 0, -1, 1.0, float(rel_gain)

    sev = (-best_s2) / max(1e-5, -best_s1)
    return 1, int(best_k + 1), round(float(sev), 3), round(float(rel_gain), 4)


def interp_qv_curve(dis_v: np.ndarray, dis_q: np.ndarray, v_min: float, v_max: float, q_nom: float, v_grid: np.ndarray) -> np.ndarray | None:
    if len(dis_v) < 8 or len(dis_q) < 8:
        return None
    v_norm = (dis_v - v_min) / max(1e-4, v_max - v_min)
    q_norm = (dis_q - np.min(dis_q)) / max(1e-4, q_nom)
    mask = np.isfinite(v_norm) & np.isfinite(q_norm)
    if np.sum(mask) < 8:
        return None
    vn = v_norm[mask]
    qn = q_norm[mask]
    # Sort by descending voltage -> ascending normalized voltage
    order = np.argsort(vn)
    vn_s = vn[order]
    qn_s = qn[order]
    # Deduplicate monotonic voltage
    uniq_v, uniq_idx = np.unique(np.round(vn_s, 5), return_index=True)
    if len(uniq_v) < 8:
        return None
    uniq_q = qn_s[uniq_idx]
    if uniq_v[0] > 0.25 or uniq_v[-1] < 0.75:
        return None
    return np.interp(v_grid, uniq_v, uniq_q, left=uniq_q[0], right=uniq_q[-1])


def smooth_ic(q_grid: np.ndarray, dv: float) -> np.ndarray:
    # Finite difference dQ/dV with small Gaussian smoothing
    dqdv = np.gradient(q_grid, dv)
    kernel = np.array([0.06, 0.24, 0.40, 0.24, 0.06], dtype=float)
    return np.convolve(np.abs(dqdv), kernel, mode="same")


def _cycle_energy_and_mean_v(v: np.ndarray, q: np.ndarray, v_min: float, v_max: float) -> tuple[float, float]:
    if len(v) < 5 or len(q) < 5:
        return np.nan, np.nan
    q_rel = np.maximum(0.0, q - q[0]) if q[0] < q[-1] else np.maximum(0.0, np.max(q) - q)
    # Trapezoidal integration of V dQ; handle both increasing and decreasing Q
    order = np.argsort(q)
    qs = q[order]
    vs = v[order]
    dq = np.diff(qs)
    valid = dq >= 0.0
    if not np.any(valid):
        return np.nan, np.nan
    e_wh = float(np.sum(0.5 * (vs[1:][valid] + vs[:-1][valid]) * dq[valid]))
    v_mean_norm = (float(np.mean(v)) - v_min) / max(1e-4, v_max - v_min)
    return e_wh, v_mean_norm


def extract_dem_features_for_window(
    window_n0: int,
    soh: np.ndarray,
    q_dis_arr: np.ndarray,
    q_chg_arr: np.ndarray,
    segs: list[dict[str, Any]],
    v_min: float,
    v_max: float,
    q_nom: float,
    temp_c: float,
    chg_c_rate: float,
    dis_c_rate: float,
) -> dict[str, float]:
    n_idx = np.arange(1, window_n0 + 1, dtype=float)
    s_w = soh[:window_n0]
    soh_init = float(np.mean(s_w[: min(3, window_n0)]))
    soh_end = float(np.mean(s_w[max(0, window_n0 - 3) : window_n0]))
    delta_soh = soh_end - soh_init

    ds = s_w - soh_init
    sqrt_n = np.sqrt(n_idx) - 1.0
    denom_sei = float(np.sum(sqrt_n ** 2))
    k_sei = float(np.sum(sqrt_n * ds) / denom_sei) if denom_sei > 1e-12 else 0.0
    k_lin = float(np.polyfit(n_idx, s_w, 1)[0])
    half = window_n0 // 2
    k_early = float(np.polyfit(n_idx[:half], s_w[:half], 1)[0])
    k_late = float(np.polyfit(n_idx[half:], s_w[half:], 1)[0])
    accel_slope = k_late - k_early

    # Dimensionless Delta Q(v_tilde) & IC features
    v_grid = np.linspace(0.10, 0.90, 80)
    dv = float(v_grid[1] - v_grid[0])
    c0_center = min(5, max(2, window_n0 // 5))
    c0_indices = [idx for idx in range(max(1, c0_center - 1), min(window_n0 - 2, c0_center + 2))]
    c1_indices = [idx for idx in range(max(c0_center + 1, window_n0 - 3), window_n0)]

    def mean_qv(idxs: list[int]) -> np.ndarray | None:
        curves = []
        for ii in idxs:
            if ii < len(segs) and segs[ii] is not None:
                c_qv = interp_qv_curve(segs[ii]["dis_v"], segs[ii]["dis_q"], v_min, v_max, q_nom, v_grid)
                if c_qv is not None:
                    curves.append(c_qv)
        if not curves:
            return None
        return np.mean(np.vstack(curves), axis=0)

    qv0 = mean_qv(c0_indices)
    qv1 = mean_qv(c1_indices)

    if qv0 is not None and qv1 is not None:
        dq = qv1 - qv0
        var_dq = float(np.var(dq))
        log10_var_dq = float(np.log10(max(var_dq, 1e-12)))
        mean_dq = float(np.mean(dq))
        min_dq = float(np.min(dq))
        std_dq = float(np.std(dq))
        skew_dq = float(np.mean(((dq - mean_dq) / max(std_dq, 1e-6)) ** 3))
        l2_dq = float(np.sqrt(np.mean(dq ** 2)))

        ic0 = smooth_ic(qv0, dv)
        ic1 = smooth_ic(qv1, dv)
        p0 = int(np.argmax(ic0))
        p1 = int(np.argmax(ic1))
        ic_peak_v_shift = float(v_grid[p1] - v_grid[p0])
        ic_peak_h_ratio = float(ic1[p1] / max(1e-6, ic0[p0]))
        ic_l2_diff = float(np.sqrt(np.mean((ic1 - ic0) ** 2)))
        ic_area_ratio = float(np.sum(ic1) / max(1e-6, np.sum(ic0)))
    else:
        log10_var_dq = -6.0
        mean_dq = delta_soh
        min_dq = delta_soh
        skew_dq = 0.0
        l2_dq = abs(delta_soh)
        ic_peak_v_shift = 0.0
        ic_peak_h_ratio = 1.0 + delta_soh
        ic_l2_diff = 0.0
        ic_area_ratio = 1.0 + delta_soh

    # Thermodynamic efficiency & hysteresis
    ce_list, ee_list, hyst_list, cyc_x = [], [], [], []
    for ii in range(window_n0):
        qc_val = q_chg_arr[ii]
        qd_val = q_dis_arr[ii]
        ce = float(np.clip(qd_val / max(1e-6, qc_val), 0.5, 1.05))
        ce_list.append(ce)
        if ii < len(segs) and segs[ii] is not None:
            e_dis, vm_dis = _cycle_energy_and_mean_v(segs[ii]["dis_v"], segs[ii]["dis_q"], v_min, v_max)
            e_chg, vm_chg = _cycle_energy_and_mean_v(segs[ii]["chg_v"], segs[ii]["chg_q"], v_min, v_max)
            if np.isfinite(e_dis) and np.isfinite(e_chg) and e_chg > 1e-6:
                ee_list.append(float(np.clip(e_dis / e_chg, 0.4, 1.02)))
            else:
                ee_list.append(np.nan)
            if np.isfinite(vm_dis) and np.isfinite(vm_chg):
                hyst_list.append(float(np.clip(vm_chg - vm_dis, 0.0, 0.6)))
            else:
                hyst_list.append(np.nan)
        else:
            ee_list.append(np.nan)
            hyst_list.append(np.nan)
        cyc_x.append(float(ii + 1))

    ce_arr = np.asarray(ce_list, dtype=float)
    ce_mean = float(np.mean(ce_arr))
    ce_slope = float(np.polyfit(cyc_x, ce_arr, 1)[0])

    ee_arr = np.asarray(ee_list, dtype=float)
    ee_fin = np.isfinite(ee_arr)
    if np.sum(ee_fin) >= 5:
        ee_mean = float(np.mean(ee_arr[ee_fin]))
        ee_slope = float(np.polyfit(np.asarray(cyc_x)[ee_fin], ee_arr[ee_fin], 1)[0])
    else:
        ee_mean, ee_slope = 0.90, 0.0

    hyst_arr = np.asarray(hyst_list, dtype=float)
    h_fin = np.isfinite(hyst_arr)
    if np.sum(h_fin) >= 5:
        v_hyst_mean = float(np.mean(hyst_arr[h_fin]))
        v_hyst_slope = float(np.polyfit(np.asarray(cyc_x)[h_fin], hyst_arr[h_fin], 1)[0])
    else:
        v_hyst_mean, v_hyst_slope = 0.05, 0.0

    return {
        "soh_init": round(soh_init, 6),
        "soh_end": round(soh_end, 6),
        "delta_soh": round(delta_soh, 6),
        "k_sei": round(k_sei, 7),
        "k_lin": round(k_lin, 7),
        "accel_slope": round(accel_slope, 7),
        "log10_var_dq": round(log10_var_dq, 5),
        "mean_dq": round(mean_dq, 6),
        "min_dq": round(min_dq, 6),
        "skew_dq": round(skew_dq, 5),
        "l2_dq": round(l2_dq, 6),
        "ic_peak_v_shift": round(ic_peak_v_shift, 5),
        "ic_peak_h_ratio": round(ic_peak_h_ratio, 5),
        "ic_l2_diff": round(ic_l2_diff, 5),
        "ic_area_ratio": round(ic_area_ratio, 5),
        "ce_mean": round(ce_mean, 6),
        "ce_slope": round(ce_slope, 7),
        "ee_mean": round(ee_mean, 6),
        "ee_slope": round(ee_slope, 7),
        "v_hyst_mean": round(v_hyst_mean, 6),
        "v_hyst_slope": round(v_hyst_slope, 7),
        "temp_norm": round((temp_c - 25.0) / 20.0, 4),
        "chg_c_rate": round(chg_c_rate, 4),
        "dis_c_rate": round(dis_c_rate, 4),
        "v_span": round(v_max - v_min, 4),
    }


def process_one_pkl_payload(
    args: tuple[str, str, bytes, int | None, dict[str, dict[str, float]] | None],
) -> dict[str, Any] | None:
    dataset, pkl_name, raw_bytes, eol_official, readme_temp_maps = args
    try:
        obj = pickle.loads(raw_bytes)
    except Exception:
        return None
    if not isinstance(obj, dict) or not obj.get("cycle_data"):
        return None

    cd = obj["cycle_data"]
    fname = Path(pkl_name).name
    cell_id = fname[:-4] if fname.endswith(".pkl") else fname

    if fname.startswith("RWTH"):
        q_nom = 1.85
    elif fname.startswith("SNL_18650_NCA_25C_20-80"):
        q_nom = 3.2
    else:
        raw_nom = obj.get("nominal_capacity_in_Ah")
        q_nom = float(raw_nom) if raw_nom is not None and float(raw_nom) > 0 else 0.0

    # Provisional nominal capacity if missing
    if q_nom <= 0.0:
        cand_qs = []
        for c in cd[: min(5, len(cd))]:
            qd = _clean_1d(c.get("discharge_capacity_in_Ah"))
            qd = qd[np.isfinite(qd) & (qd > 0)]
            if qd.size > 0:
                cand_qs.append(float(np.percentile(qd, 99.5)))
        if not cand_qs:
            return None
        q_nom = float(np.median(cand_qs))

    segs: list[dict[str, Any] | None] = []
    q_dis_raw: list[float] = []
    q_chg_raw: list[float] = []
    v_samples: list[float] = []
    chg_c_vals: list[float] = []
    dis_c_vals: list[float] = []

    for c_idx, c in enumerate(cd):
        seg = extract_cycle_segments(c, q_nom)
        if seg is None:
            continue
        q_dis_raw.append(seg["q_dis"])
        q_chg_raw.append(seg["q_chg"])
        # Keep raw curve arrays only for first 105 cycles to save RAM
        if len(segs) < 105:
            segs.append(seg)
        else:
            segs.append(None)
        if c_idx < 5:
            if seg["dis_v"].size > 0:
                v_samples.extend([float(np.min(seg["dis_v"])), float(np.max(seg["dis_v"]))])
            if seg["chg_v"].size > 0:
                v_samples.extend([float(np.min(seg["chg_v"])), float(np.max(seg["chg_v"]))])
            if seg["chg_i"].size > 0:
                chg_c_vals.append(float(np.percentile(np.abs(seg["chg_i"]), 90) / q_nom))
            if seg["dis_i"].size > 0:
                dis_c_vals.append(float(np.percentile(np.abs(seg["dis_i"]), 90) / q_nom))

    n_valid = len(q_dis_raw)
    if n_valid < 15:
        return None

    q_dis_arr, repairs = despike_capacity_series(np.asarray(q_dis_raw, dtype=float))
    q_chg_arr, _ = despike_capacity_series(np.asarray(q_chg_raw, dtype=float))
    if dataset == "ZN-coin" and n_valid >= 12:
        q_ref = float(np.median(q_dis_arr[7:12]))
    else:
        q_ref = float(np.median(q_dis_arr[: min(5, n_valid)]))
    if q_ref <= 1e-6:
        return None

    soh = q_dis_arr / q_ref
    v_min_meta = obj.get("min_voltage_limit_in_V")
    v_max_meta = obj.get("max_voltage_limit_in_V")
    v_min = float(v_min_meta) if v_min_meta is not None else (float(min(v_samples)) if v_samples else 2.5)
    v_max = float(v_max_meta) if v_max_meta is not None else (float(max(v_samples)) if v_samples else 4.2)
    if v_max - v_min < 0.3:
        v_min = float(min(v_samples)) if v_samples else 2.5
        v_max = float(max(v_samples)) if v_samples else 4.2
    if v_max - v_min < 0.2:
        v_min, v_max = 2.5, 4.2

    chem = infer_chemistry_group(dataset, fname, obj.get("cathode_material"), obj.get("anode_material"))
    temp_c = infer_temperature_c(dataset, fname, cd, readme_temp_maps)
    chg_c = float(np.median(chg_c_vals)) if chg_c_vals else 1.0
    dis_c = float(np.median(dis_c_vals)) if dis_c_vals else 1.0
    protocol_key = f"{dataset}_{chem}_T{int(round(temp_c))}_C{round(chg_c, 1)}_{round(dis_c, 1)}"

    fade_pct = (1.0 - float(np.min(soh[-min(5, n_valid) :]))) * 100.0
    idx_80_nom = int(np.argmax(q_dis_arr <= 0.80 * q_nom) + 1) if np.any(q_dis_arr <= 0.80 * q_nom) else -1
    idx_80_ref = int(np.argmax(soh <= 0.80) + 1) if np.any(soh <= 0.80) else -1

    is_eol_valid = 1 if (eol_official is not None and eol_official >= 25 and n_valid >= 20) else 0
    is_full_traj_valid = 0
    if n_valid >= 80 and fade_pct >= 10.0:
        if eol_official is None or n_valid >= int(0.85 * eol_official):
            is_full_traj_valid = 1

    has_knee, knee_cycle, knee_sev, knee_r2_gain = detect_knee_bacon_watts(soh)
    denom_eol = float(eol_official) if (eol_official is not None and eol_official > 0) else float(n_valid)
    knee_ratio = round(knee_cycle / denom_eol, 4) if has_knee else -1.0

    # Extract strictly causal DEM features & SOH prefix per early window (despike & normalize on prefix [:w0] only)
    q_dis_raw_np = np.asarray(q_dis_raw, dtype=float)
    q_chg_raw_np = np.asarray(q_chg_raw, dtype=float)
    dem_windows: dict[int, dict[str, float]] = {}
    soh_prefix_by_w: dict[int, list[float]] = {}
    for w0 in EARLY_WINDOWS:
        if n_valid >= w0 and (eol_official is None or eol_official > w0):
            q_dis_w, _ = despike_capacity_series(q_dis_raw_np[:w0])
            q_chg_w, _ = despike_capacity_series(q_chg_raw_np[:w0])
            if dataset == "ZN-coin" and w0 >= 12:
                q_ref_w = float(np.median(q_dis_w[7:12]))
            else:
                q_ref_w = float(np.median(q_dis_w[: min(5, w0)]))
            soh_w = q_dis_w / max(q_ref_w, 1e-6)
            soh_prefix_by_w[w0] = [round(float(x), 5) for x in soh_w]
            dem_windows[w0] = extract_dem_features_for_window(
                w0, soh_w, q_dis_w, q_chg_w, segs[:w0], v_min, v_max, q_nom, temp_c, chg_c, dis_c
            )

    manifest = {
        "cell_id": cell_id,
        "dataset": dataset,
        "file_name": fname,
        "chemistry_group": chem,
        "cathode_material": str(obj.get("cathode_material") or ""),
        "anode_material": str(obj.get("anode_material") or ""),
        "form_factor": str(obj.get("form_factor") or ""),
        "temp_C": round(temp_c, 1),
        "nominal_capacity_Ah": round(q_nom, 4),
        "q_ref_Ah": round(q_ref, 4),
        "v_min": round(v_min, 3),
        "v_max": round(v_max, 3),
        "chg_c_rate": round(chg_c, 3),
        "dis_c_rate": round(dis_c, 3),
        "protocol_key": protocol_key,
        "n_cycles_recorded": n_valid,
        "spike_repairs": repairs,
        "eol_official": int(eol_official) if eol_official is not None else -1,
        "eol_80_nom": idx_80_nom,
        "eol_80_ref": idx_80_ref,
        "fade_pct": round(fade_pct, 2),
        "is_eol_valid": is_eol_valid,
        "is_full_traj_valid": is_full_traj_valid,
        "has_knee": has_knee,
        "knee_cycle": knee_cycle,
        "knee_ratio": knee_ratio,
        "knee_severity": knee_sev,
        "knee_sse_gain": knee_r2_gain,
    }
    return {
        "manifest": manifest,
        "soh_curve": [round(float(x), 5) for x in soh],
        "soh_prefix_by_w": soh_prefix_by_w,
        "dem_windows": dem_windows,
    }


def extract_datasets(tier: int, workers_proc: int = 8, rebuild_cache: bool = False) -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    labels_by_ds = load_all_life_labels(RAW_DIR / "Life_labels.zip")
    readme_temp_maps = load_readme_temp_maps(RAW_DIR / "READMEs.zip")
    zips = dict(TIER1_ZIPS)
    if tier >= 2:
        zips.update(TIER2_ZIPS)

    dataset_zips = [(k[:-4], RAW_DIR / k) for k in zips if k not in {"Life_labels.zip", "READMEs.zip"}]
    t0 = time.time()
    parsed: list[dict[str, Any]] = []
    batch_size = 4

    for ds_name, zpath in dataset_zips:
        cache_fp = CACHE_DIR / f"{ds_name}.json.gz"
        if not rebuild_cache and cache_fp.exists():
            with gzip.open(cache_fp, "rt", encoding="utf-8") as cf:
                ds_parsed = json.load(cf)
            for rec in ds_parsed:
                rec["dem_windows"] = {int(k): v for k, v in rec.get("dem_windows", {}).items()}
                rec["soh_prefix_by_w"] = {int(k): v for k, v in rec.get("soh_prefix_by_w", {}).items()}
            parsed.extend(ds_parsed)
            print(f"[extract] Cached {ds_name:12s} -> {len(ds_parsed):4d} cells", flush=True)
            continue

        if not zpath.exists():
            print(f"[extract] Warning: missing {zpath}, skipping", flush=True)
            continue

        ds_t0 = time.time()
        ds_parsed: list[dict[str, Any]] = []
        with zipfile.ZipFile(zpath) as zf:
            pnames = sorted([n for n in zf.namelist() if n.endswith(".pkl")])
            n_total_ds = len(pnames)
            for s_idx in range(0, n_total_ds, batch_size):
                batch_names = pnames[s_idx : s_idx + batch_size]
                batch_tasks = []
                for pn in batch_names:
                    fname = Path(pn).name
                    eol = lookup_eol_label(ds_name, fname, labels_by_ds)
                    batch_tasks.append((ds_name, pn, zf.read(pn), eol, readme_temp_maps))
                if workers_proc <= 1:
                    for task in batch_tasks:
                        res = process_one_pkl_payload(task)
                        if res is not None:
                            ds_parsed.append(res)
                else:
                    with ProcessPoolExecutor(max_workers=workers_proc) as ex:
                        for res in ex.map(process_one_pkl_payload, batch_tasks, chunksize=1):
                            if res is not None:
                                ds_parsed.append(res)
                del batch_tasks
        with gzip.open(cache_fp, "wt", encoding="utf-8") as cf:
            json.dump(ds_parsed, cf)
        parsed.extend(ds_parsed)
        print(f"[extract] Parsed {ds_name:12s} -> {len(ds_parsed):4d}/{n_total_ds:4d} cells in {time.time() - ds_t0:.1f}s", flush=True)

    parsed.sort(key=lambda r: (r["manifest"]["dataset"], r["manifest"]["cell_id"]))
    print(f"[extract] Total {len(parsed)} valid cells assembled in {time.time() - t0:.1f}s.", flush=True)

    df_man = pd.DataFrame([r["manifest"] for r in parsed])
    man_path = PROC_DIR / "cells_manifest.csv"
    df_man.to_csv(man_path, index=False)

    # Save per-window DEM tables
    for w0 in EARLY_WINDOWS:
        rows = []
        for r in parsed:
            m = r["manifest"]
            if w0 in r["dem_windows"] and m["is_eol_valid"] == 1:
                row = {
                    "cell_id": m["cell_id"],
                    "dataset": m["dataset"],
                    "chemistry_group": m["chemistry_group"],
                    "temp_C": m["temp_C"],
                    "protocol_key": m["protocol_key"],
                    "eol_official": m["eol_official"],
                    "has_knee": m["has_knee"],
                    "knee_cycle": m["knee_cycle"],
                    "knee_ratio": m["knee_ratio"],
                    "is_full_traj_valid": m["is_full_traj_valid"],
                }
                row.update(r["dem_windows"][w0])
                rows.append(row)
        df_w = pd.DataFrame(rows)
        df_w.to_csv(PROC_DIR / f"early_features_w{w0}.csv", index=False)
        print(f"  [window w={w0:3d}] valid_eol_cells={len(df_w)}", flush=True)

    # Save full SOH curves gzip JSON
    curves_map = {r["manifest"]["cell_id"]: r["soh_curve"] for r in parsed}
    with gzip.open(PROC_DIR / "soh_curves.json.gz", "wt", encoding="utf-8") as f:
        json.dump(curves_map, f)

    # Build compact cluster pack (< 10 MB zlib)
    feature_names = list(next(iter(parsed[0]["dem_windows"].values())).keys()) if parsed and parsed[0]["dem_windows"] else []
    if not feature_names:
        for r in parsed:
            if r["dem_windows"]:
                feature_names = list(next(iter(r["dem_windows"].values())).keys())
                break

    pack_cells = []
    for r in parsed:
        m = r["manifest"]
        # Store SOH as integer 1e-4 units to minimize zlib size
        soh_q = [int(round(v * 10000.0)) for v in r["soh_curve"]]
        win_feats = {}
        for w0, feats in r["dem_windows"].items():
            win_feats[str(w0)] = [feats[fn] for fn in feature_names]
        soh_pref_q = {
            str(w0): [int(round(v * 10000.0)) for v in arr]
            for w0, arr in r.get("soh_prefix_by_w", {}).items()
        }
        pack_cells.append({
            "cell_id": m["cell_id"],
            "dataset": m["dataset"],
            "chemistry_group": m["chemistry_group"],
            "temp_C": m["temp_C"],
            "chg_c_rate": m["chg_c_rate"],
            "dis_c_rate": m["dis_c_rate"],
            "protocol_key": m["protocol_key"],
            "eol_official": m["eol_official"],
            "is_eol_valid": m["is_eol_valid"],
            "is_full_traj_valid": m["is_full_traj_valid"],
            "has_knee": m["has_knee"],
            "knee_cycle": m["knee_cycle"],
            "knee_ratio": m["knee_ratio"],
            "soh_1e4": soh_q,
            "soh_prefix_1e4_by_w": soh_pref_q,
            "dem_by_w": win_feats,
        })

    pack_obj = {
        "version": 1,
        "tier": tier,
        "early_windows": list(EARLY_WINDOWS),
        "feature_names": feature_names,
        "baseline_feature_names": [
            "soh_init", "soh_end", "delta_soh", "k_sei", "k_lin", "accel_slope",
            "temp_norm", "chg_c_rate", "dis_c_rate", "v_span",
        ],
        "cells": pack_cells,
    }
    import zlib
    blob = zlib.compress(json.dumps(pack_obj, separators=(",", ":")).encode("utf-8"), level=9)
    pack_name = "battery_audit_pack.zlib" if tier == 1 else "battery_audit_pack_v2.zlib"
    pack_path = PROC_DIR / pack_name
    pack_path.write_bytes(blob)
    if CLUSTER_DATA_DIR.exists():
        shutil.copy2(pack_path, CLUSTER_DATA_DIR / pack_name)

    print("\n=== SUMMARY ===")
    print(f"Total valid cells parsed   : {len(df_man)}")
    print(f"is_eol_valid == 1          : {int((df_man['is_eol_valid'] == 1).sum())}")
    print(f"is_full_traj_valid == 1    : {int((df_man['is_full_traj_valid'] == 1).sum())}")
    print(f"Detected knee cells        : {int((df_man['has_knee'] == 1).sum())}")
    print("By chemistry_group:")
    print(df_man.groupby("chemistry_group")[["is_eol_valid", "is_full_traj_valid", "has_knee"]].sum())
    print(f"Cluster pack size          : {len(blob) / 1e6:.3f} MB -> {pack_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & extract BatteryLife v12 real cell datasets")
    parser.add_argument("--tier", type=int, default=1, choices=[1, 2])
    parser.add_argument("--dl-workers", type=int, default=3)
    parser.add_argument("--proc-workers", type=int, default=8)
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--force-download", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        download_tier(args.tier, max_workers=args.dl_workers, force=args.force_download)
    if not args.download_only:
        extract_datasets(args.tier, workers_proc=args.proc_workers, rebuild_cache=args.rebuild_cache)


if __name__ == "__main__":
    main()
