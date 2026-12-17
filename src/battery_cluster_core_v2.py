#!/usr/bin/env python3
"""Self-contained v2 physical inversion & Importance-Weighted Asymmetric Conformal (IW-APCS) core.

Automatically compiles sibling `battery_core_v2.cpp` via `g++ -O3 -std=c++17 -shared` when available,
and falls back to a 1:1 mathematically equivalent pure Python stdlib implementation otherwise.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import zlib
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
CPP_SRC_PATH = SRC_DIR / "battery_core_v2.cpp"


def load_battery_pack(pack_path: Path | None = None) -> dict[str, Any]:
    candidates = []
    if pack_path is not None:
        candidates.append(pack_path)
    candidates.extend([
        SRC_DIR.parent / "data" / "processed" / "battery_audit_pack_v2.zlib",
        SRC_DIR.parent / "data" / "battery_audit_pack_v2.zlib",
    ])
    for p in candidates:
        if p.exists():
            raw = json.loads(zlib.decompress(p.read_bytes()).decode("utf-8"))
            for cell in raw["cells"]:
                cell["soh_curve"] = [v / 10000.0 for v in cell["soh_1e4"]]
                if "soh_prefix_1e4_by_w" in cell:
                    cell["soh_prefix_by_w"] = {
                        str(k): [x / 10000.0 for x in v]
                        for k, v in cell["soh_prefix_1e4_by_w"].items()
                    }
            return raw
    raise FileNotFoundError(f"battery_audit_pack_v2.zlib not found in {candidates}")


def stable_hash_int(key: str) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)


def percentile_linear(values: list[float], q_pct: float) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    s = sorted(values)
    if n == 1:
        return s[0]
    pos = (n - 1) * (q_pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return s[lo]
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def weighted_quantile_pairs(vw: list[tuple[float, float]], tau_prob: float) -> float:
    """Weighted quantile Q_tau over (value, non-negative weight) pairs."""
    if not vw:
        return 0.0
    svw = sorted(vw, key=lambda t: t[0])
    tot_w = sum(max(0.0, w) for _, w in svw)
    if tot_w <= 1e-12:
        return svw[-1][0]
    target = max(0.0, min(1.0, tau_prob)) * tot_w
    acc = 0.0
    for val, w in svw:
        acc += max(0.0, w)
        if acc >= target:
            return val
    return svw[-1][0]


def iw_apcs_shift_with_diag(
    oof_log_errs: list[float],
    oof_scales: list[float] | None,
    kappa: float,
) -> dict[str, float]:
    """Compute IW-APCS log-space safety shift alongside truncation/clamp diagnostics."""
    if not oof_log_errs:
        return {
            "q_shift": 0.0,
            "clip_frac": 0.0,
            "n_clipped": 0.0,
            "n_total": 0.0,
            "zero_clamp_triggered": 0.0,
            "zero_shift": 1.0,
        }
    tau = float(kappa) / (1.0 + float(kappa))
    n = len(oof_log_errs)
    clipped = 0
    if oof_scales is None:
        vw = []
        for e in oof_log_errs:
            ef = float(e)
            if ef < -4.0 or ef > 4.0:
                clipped += 1
            r = math.exp(max(-4.0, min(4.0, ef)))
            vw.append((r, r))
        r_star = weighted_quantile_pairs(vw, tau)
        raw_q = math.log(max(1e-6, r_star))
        q_shift = max(0.0, raw_q)
        return {
            "q_shift": q_shift,
            "clip_frac": float(clipped) / n,
            "n_clipped": float(clipped),
            "n_total": float(n),
            "zero_clamp_triggered": 1.0 if raw_q < 0.0 else 0.0,
            "zero_shift": 1.0 if q_shift == 0.0 else 0.0,
        }

    vw_h = []
    for e, sig in zip(oof_log_errs, oof_scales):
        ef = float(e)
        sf = max(1e-4, float(sig))
        s_raw = ef / sf
        if ef < -4.0 or ef > 4.0 or s_raw < -10.0 or s_raw > 10.0:
            clipped += 1
        s_val = max(-10.0, min(10.0, s_raw))
        r_val = math.exp(max(-4.0, min(4.0, ef)))
        vw_h.append((s_val, sf * r_val))
    raw_q = weighted_quantile_pairs(vw_h, tau)
    q_shift = max(0.0, raw_q)
    return {
        "q_shift": q_shift,
        "clip_frac": float(clipped) / n,
        "n_clipped": float(clipped),
        "n_total": float(n),
        "zero_clamp_triggered": 1.0 if raw_q < 0.0 else 0.0,
        "zero_shift": 1.0 if q_shift == 0.0 else 0.0,
    }


def iw_apcs_shift_from_residuals(
    oof_log_errs: list[float],
    oof_scales: list[float] | None,
    kappa: float,
) -> float:
    """Compute IW-APCS log-space safety shift q_iw >= 0 (exact homoscedastic analytical; approximate heteroscedastic weighted-quantile)."""
    return iw_apcs_shift_with_diag(oof_log_errs, oof_scales, kappa)["q_shift"]


def direct_oof_risk_opt_shift(
    oof_log_errs: list[float],
    oof_scales: list[float] | None,
    kappa: float,
    oof_preds_log: list[float] | None = None,
    oof_y_log: list[float] | None = None,
) -> float:
    """Numerically minimize empirical OOF asymmetric loss L_kappa over q in [0, 2.5]."""
    if not oof_log_errs:
        return 0.0
    n = len(oof_log_errs)
    scales = [max(1e-4, float(s)) for s in oof_scales] if oof_scales is not None else [1.0] * n
    errs = [float(e) for e in oof_log_errs]
    use_clipped_log = oof_preds_log is not None and oof_y_log is not None and len(oof_preds_log) == n and len(oof_y_log) == n
    mus = [float(v) for v in oof_preds_log] if use_clipped_log else []
    ys = [float(v) for v in oof_y_log] if use_clipped_log else []
    k = float(kappa)

    def eval_q(q: float) -> float:
        tot = 0.0
        if use_clipped_log:
            for mu, y_l, sg in zip(mus, ys, scales):
                pred_log = max(2.0, min(9.5, mu - q * sg))
                r = math.exp(pred_log - y_l) - 1.0
                tot += (k * r) if r > 0.0 else (-r)
        else:
            for e, sg in zip(errs, scales):
                r = math.exp(max(-6.0, min(6.0, e - q * sg))) - 1.0
                tot += (k * r) if r > 0.0 else (-r)
        return tot / n

    best_q = 0.0
    best_l = eval_q(0.0)
    # Coarse grid step 0.005 on [0.0, 2.5]
    for step in range(1, 501):
        q = step * 0.005
        loss = eval_q(q)
        if loss < best_l:
            best_l = loss
            best_q = q
    # Local refinement around best_q (+/- 0.01 at 0.0005 resolution)
    lo = max(0.0, best_q - 0.01)
    hi = min(2.5, best_q + 0.01)
    q = lo
    while q <= hi + 1e-9:
        loss = eval_q(q)
        if loss < best_l:
            best_l = loss
            best_q = q
        q += 0.0005
    return max(0.0, best_q)


_CPP_LIB: Any = None
_CPP_CHECKED: bool = False


def _get_cpp_lib():
    global _CPP_LIB, _CPP_CHECKED
    if _CPP_CHECKED:
        return _CPP_LIB
    _CPP_CHECKED = True

    gpp = shutil.which("g++")
    if not gpp or not CPP_SRC_PATH.exists():
        return None
    try:
        bin_dir = Path(tempfile.gettempdir()) / "battery_cluster_bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        ext = ".dll" if os.name == "nt" else ".so"
        lib_path = bin_dir / f"battery_core_v2{ext}"
        if (not lib_path.exists()) or (CPP_SRC_PATH.stat().st_mtime > lib_path.stat().st_mtime):
            lib_tmp = bin_dir / f"battery_core_v2_{os.getpid()}{ext}"
            cmd = [gpp, "-O3", "-std=c++17", "-shared"]
            if os.name != "nt":
                cmd.append("-fPIC")
            cmd.extend([str(CPP_SRC_PATH), "-o", str(lib_tmp)])
            proc = subprocess.run(cmd, capture_output=True, text=True)
            if proc.returncode == 0 and lib_tmp.exists():
                try:
                    lib_tmp.replace(lib_path)
                except OSError:
                    pass
            else:
                return None

        lib = ctypes.CDLL(str(lib_path))
        lib.invert_trajectory_mechanistic_c.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_uint64, ctypes.POINTER(ctypes.c_double),
        ]
        lib.invert_trajectory_mechanistic_c.restype = ctypes.c_int

        lib.evaluate_ood_conformal_v2_c.argtypes = [
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.evaluate_ood_conformal_v2_c.restype = ctypes.c_int
        _CPP_LIB = lib
    except Exception:
        _CPP_LIB = None
    return _CPP_LIB


def active_backend_name(force_python: bool = False) -> str:
    if not force_python and _get_cpp_lib() is not None:
        return "cpp17_v2_shared"
    return "python_stdlib_v2"


# ---------------------------------------------------------------------------
# Pure Python stdlib 1:1 fallback helpers
# ---------------------------------------------------------------------------
def _fit_1basis_py(y: list[float], basis: list[float]) -> tuple[float, float, float]:
    n = len(y)
    my = sum(y) / n
    mb = sum(basis) / n
    num = sum((b - mb) * (my - yi) for b, yi in zip(basis, y))
    den = sum((b - mb) ** 2 for b in basis)
    a = max(1e-7, num / den) if den > 1e-14 else 1e-6
    s0 = max(0.85, min(1.15, my + a * mb))
    num2 = sum(b * (s0 - yi) for b, yi in zip(basis, y))
    den2 = sum(b * b for b in basis)
    if den2 > 1e-14:
        a = max(1e-7, num2 / den2)
    sse = sum((yi - (s0 - a * b)) ** 2 for yi, b in zip(y, basis))
    return s0, a, sse


def _solve_3x3_py(A: list[list[float]], b: list[float]) -> list[float] | None:
    M = [A[r][:] + [b[r]] for r in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-13:
            return None
        M[col], M[piv] = M[piv], M[col]
        inv = 1.0 / M[col][col]
        for c in range(col, 4):
            M[col][c] *= inv
        for r in range(3):
            if r == col:
                continue
            f = M[r][col]
            for c in range(col, 4):
                M[r][c] -= f * M[col][c]
    return [M[r][3] for r in range(3)]


def _poly2_viol_py(y: list[float]) -> bool:
    n = len(y)
    horizon_max = min(3000, max(n + 200, 3 * n))
    G = [[0.0] * 3 for _ in range(3)]
    rhs = [0.0] * 3
    for i, yi in enumerate(y):
        x = (i + 1) / 100.0
        f = (1.0, x, x * x)
        for r in range(3):
            rhs[r] += f[r] * yi
            for c in range(3):
                G[r][c] += f[r] * f[c]
    G[2][2] += 1e-10
    coef = _solve_3x3_py(G, rhs)
    if coef is None:
        return False
    x_lo = (n + 1) / 100.0
    x_hi = horizon_max / 100.0
    return (coef[1] + 2.0 * coef[2] * x_lo) > 1e-5 or (coef[1] + 2.0 * coef[2] * x_hi) > 1e-5


def solve_pd_py(d: int, A: list[list[float]], b: list[float]) -> list[float] | None:
    L = [[0.0] * d for _ in range(d)]
    for i in range(d):
        for j in range(i + 1):
            s = A[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                if s <= 1e-13:
                    return None
                L[i][j] = math.sqrt(s)
            else:
                L[i][j] = s / L[j][j]
    y = [0.0] * d
    for i in range(d):
        y[i] = (b[i] - sum(L[i][k] * y[k] for k in range(i))) / L[i][i]
    x = [0.0] * d
    for i in range(d - 1, -1, -1):
        x[i] = (y[i] - sum(L[k][i] * x[k] for k in range(i + 1, d))) / L[i][i]
    return x


def invert_trajectory_mechanistic(
    soh_prefix: list[float],
    n_win: int = 50,
    n_boot: int = 250,
    seed: int = 42,
    force_python: bool = False,
) -> dict[str, float]:
    """Invert mechanistic models strictly on observed prefix soh_prefix[:n_win]."""
    lib = None if force_python else _get_cpp_lib()
    n_total = len(soh_prefix)
    if lib is not None:
        arr = (ctypes.c_double * n_total)(*soh_prefix)
        out = (ctypes.c_double * 25)()
        rc = lib.invert_trajectory_mechanistic_c(arr, n_total, int(n_win), int(n_boot), ctypes.c_uint64(seed), out)
        if rc == 0:
            keys = [
                "sei_eol", "lin_eol", "pow_eol", "dual_eol",
                "sei_rmse", "lin_rmse", "pow_rmse", "dual_rmse",
                "bic_sei", "bic_dual", "dual_a", "dual_c", "dual_d", "pow_b",
                "poly2_violation", "dual_boot_p10", "dual_boot_p50", "dual_boot_p90",
                "sei_boot_p50", "pow_boot_p50", "boot_poly2_viol_rate",
                "knee_p05", "knee_p50", "knee_p95", "dual_s0",
            ]
            return {k: round(float(v), 10 if k in ("dual_a", "dual_c", "dual_d", "dual_s0") else 6) for k, v in zip(keys, list(out))}

    m = n_total if (n_win <= 0 or n_win > n_total) else n_win
    y = list(soh_prefix[:m])
    b_sqrt = [math.sqrt(i + 1) for i in range(m)]
    b_lin = [float(i + 1) for i in range(m)]

    def fit_one(yv: list[float]):
        s0_s, a_s, sse_s = _fit_1basis_py(yv, b_sqrt)
        sei_eol = 1.0 if s0_s <= 0.80 else min(20000.0, max(1.0, ((s0_s - 0.80) / a_s) ** 2))
        s0_l, a_l, sse_l = _fit_1basis_py(yv, b_lin)
        lin_eol = 1.0 if s0_l <= 0.80 else min(20000.0, max(1.0, (s0_l - 0.80) / a_l))

        best_p = (1.0, 1e-4, 1e30, 1.0)
        for gi in range(46):
            b = 0.25 + 0.05 * gi
            bp = [(i + 1) ** b for i in range(m)]
            s0p, ap, ssep = _fit_1basis_py(yv, bp)
            if ssep < best_p[2]:
                best_p = (s0p, ap, ssep, b)
        pow_eol = 1.0 if best_p[0] <= 0.80 else min(20000.0, max(1.0, ((best_p[0] - 0.80) / best_p[1]) ** (1.0 / best_p[3])))

        best_d = (1.0, 0.0, 0.0, 1.0, 1e30)
        for gi in range(28):
            d = 0.2 + 0.28 * gi
            b2 = [math.exp(min(12.0, d * (i + 1) / 1000.0)) - 1.0 for i in range(m)]
            G = [[0.0] * 3 for _ in range(3)]
            rhs = [0.0] * 3
            for i in range(m):
                f = (1.0, -b_sqrt[i], -b2[i])
                for r in range(3):
                    rhs[r] += f[r] * yv[i]
                    for c in range(3):
                        G[r][c] += f[r] * f[c]
            G[1][1] += 1e-11
            G[2][2] += 1e-11
            sol = _solve_3x3_py(G, rhs)
            cand = None
            if sol and sol[1] >= 0.0 and sol[2] >= 0.0 and 0.85 <= sol[0] <= 1.15 and (sol[1] + sol[2]) > 1e-8:
                sse = sum((yv[i] - (sol[0] - sol[1] * b_sqrt[i] - sol[2] * b2[i])) ** 2 for i in range(m))
                cand = (sol[0], sol[1], sol[2], d, sse)
            if cand is None:
                s01, a1, sse1 = _fit_1basis_py(yv, b_sqrt)
                s02, c2, sse2 = _fit_1basis_py(yv, b2)
                cand = (s01, a1, 0.0, d, sse1) if sse1 <= sse2 else (s02, 0.0, c2, d, sse2)
            if cand[4] < best_d[4]:
                best_d = cand

        s0d, da, dc, dd, dual_sse = best_d
        if s0d <= 0.80:
            dual_eol = 1.0
        else:
            lo, hi = 1.0, 20000.0
            if s0d - da * math.sqrt(hi) - dc * (math.exp(min(15.0, dd * hi / 1000.0)) - 1.0) > 0.80:
                dual_eol = 20000.0
            else:
                for _ in range(42):
                    mid = 0.5 * (lo + hi)
                    val = s0d - da * math.sqrt(mid) - dc * (math.exp(min(15.0, dd * mid / 1000.0)) - 1.0)
                    if val > 0.80:
                        lo = mid
                    else:
                        hi = mid
                dual_eol = 0.5 * (lo + hi)

        return sei_eol, lin_eol, pow_eol, dual_eol, sse_s, sse_l, best_p[2], dual_sse, best_p[3], da, dc, dd, s0d

    se, le, pe, de, ss, sl, sp, sd, bb, da, dc, dd, s0d = fit_one(y)
    bic_sei = m * math.log(max(1e-12, ss / m)) + 2.0 * math.log(m)
    bic_dual = m * math.log(max(1e-12, sd / m)) + 4.0 * math.log(m)
    sigma = max(2e-4, min(0.025, math.sqrt(max(1e-10, sd / max(1, m - 4)))))

    def _detect_knee_bw_py(yv: list[float]) -> int:
        nv = len(yv)
        if nv < 50:
            return -1
        tail_min = min(yv[-5:])
        if (1.0 - tail_min) * 100.0 < 10.0:
            return -1
        sx = 0.5 * (nv - 1) * nv
        sxx = (nv - 1) * nv * (2 * nv - 1) / 6.0
        sy = sum(yv)
        sxy = sum(i * yv[i] for i in range(nv))
        syy = sum(yv[i] * yv[i] for i in range(nv))
        den1 = nv * sxx - sx * sx
        if abs(den1) <= 1e-12:
            return -1
        c1_b = (nv * sxy - sx * sy) / den1
        c0_b = (sy - c1_b * sx) / nv
        sse1 = max(0.0, syy - c0_b * sy - c1_b * sxy)
        if sse1 <= 1e-12:
            return -1
        k_lo = max(15, int(0.15 * nv))
        k_hi = min(nv - 15, int(0.85 * nv))
        if k_hi <= k_lo:
            return -1
        best_sse = sse1
        best_k = -1
        # Suffix moments for i >= k: cnt, sum(i), sum(i^2), sum(y), sum(i*y)
        sc = 0
        sx_s = 0.0
        sxx_s = 0.0
        sy_s = 0.0
        sxy_s = 0.0
        for idx in range(nv - 1, k_hi, -1):
            yi = yv[idx]
            sc += 1
            sx_s += idx
            sxx_s += idx * idx
            sy_s += yi
            sxy_s += idx * yi
        for k in range(k_hi, k_lo - 1, -1):
            yk = yv[k]
            sc += 1
            sx_s += k
            sxx_s += k * k
            sy_s += yk
            sxy_s += k * yk
            kf = float(k)
            sh = sx_s - kf * sc
            sxh = sxx_s - kf * sx_s
            shh = sxx_s - 2.0 * kf * sx_s + kf * kf * sc
            shy = sxy_s - kf * sy_s
            # Solve 3x3 normal equations for [c0, c1, c2]
            m00, m01, m02 = float(nv), sx, sh
            m11, m12, m22 = sxx, sxh, shh
            rhs0, rhs1, rhs2 = sy, sxy, shy
            det = (
                m00 * (m11 * m22 - m12 * m12)
                - m01 * (m01 * m22 - m12 * m02)
                + m02 * (m01 * m12 - m11 * m02)
            )
            if abs(det) <= 1e-12:
                continue
            c0 = (rhs0 * (m11 * m22 - m12 * m12) - m01 * (rhs1 * m22 - m12 * rhs2) + m02 * (rhs1 * m12 - m11 * rhs2)) / det
            c1 = (m00 * (rhs1 * m22 - m12 * rhs2) - rhs0 * (m01 * m22 - m12 * m02) + m02 * (m01 * rhs2 - rhs1 * m02)) / det
            c2 = (m00 * (m11 * rhs2 - rhs1 * m12) - m01 * (m01 * rhs2 - rhs1 * m02) + rhs0 * (m01 * m12 - m11 * m02)) / det
            s1 = c1
            s2 = c1 + c2
            if s2 < -1e-5 and s1 <= 5e-4 and (-s2) > 1.5 * max(1e-5, -s1):
                sse2 = max(0.0, syy - (c0 * rhs0 + c1 * rhs1 + c2 * rhs2))
                if sse2 < best_sse:
                    best_sse = sse2
                    best_k = k
        if best_k < 0:
            return -1
        if (sse1 - best_sse) / sse1 < 0.25:
            return -1
        return int(best_k + 1)

    rng = random.Random(seed)
    b_dual, b_sei, b_pow, b_knee = [], [], [], []
    viol_cnt = 0
    for bi in range(n_boot):
        yb = [max(0.1, min(1.25, yi + rng.gauss(0.0, sigma))) for yi in y]
        bse, _, bpe, bde, *_ = fit_one(yb)
        b_dual.append(bde)
        b_sei.append(bse)
        b_pow.append(bpe)
        if n_win <= 0 and bi < 60:
            kb = _detect_knee_bw_py(yb)
            if kb > 0:
                b_knee.append(float(kb))
        if _poly2_viol_py(yb):
            viol_cnt += 1

    return {
        "sei_eol": round(se, 4),
        "lin_eol": round(le, 4),
        "pow_eol": round(pe, 4),
        "dual_eol": round(de, 4),
        "sei_rmse": round(math.sqrt(ss / m), 6),
        "lin_rmse": round(math.sqrt(sl / m), 6),
        "pow_rmse": round(math.sqrt(sp / m), 6),
        "dual_rmse": round(math.sqrt(sd / m), 6),
        "bic_sei": round(bic_sei, 4),
        "bic_dual": round(bic_dual, 4),
        "dual_a": round(da, 10),
        "dual_c": round(dc, 10),
        "dual_d": round(dd, 10),
        "dual_s0": round(s0d, 10),
        "pow_b": round(bb, 4),
        "poly2_violation": 1.0 if _poly2_viol_py(y) else 0.0,
        "dual_boot_p10": round(percentile_linear(b_dual, 10.0), 4) if n_boot > 0 else round(de, 4),
        "dual_boot_p50": round(percentile_linear(b_dual, 50.0), 4) if n_boot > 0 else round(de, 4),
        "dual_boot_p90": round(percentile_linear(b_dual, 90.0), 4) if n_boot > 0 else round(de, 4),
        "sei_boot_p50": round(percentile_linear(b_sei, 50.0), 4) if n_boot > 0 else round(se, 4),
        "pow_boot_p50": round(percentile_linear(b_pow, 50.0), 4) if n_boot > 0 else round(pe, 4),
        "boot_poly2_viol_rate": round(100.0 * viol_cnt / max(1, n_boot), 2) if n_boot > 0 else (100.0 if _poly2_viol_py(y) else 0.0),
        "knee_p05": round(percentile_linear(b_knee, 5.0), 4) if b_knee else -1.0,
        "knee_p50": round(percentile_linear(b_knee, 50.0), 4) if b_knee else -1.0,
        "knee_p95": round(percentile_linear(b_knee, 95.0), 4) if b_knee else -1.0,
    }


def evaluate_ood_conformal_v2(
    X_rows: list[list[float]],
    y_eol: list[float],
    fold_ids: list[int],
    cal_group_ids: list[int],
    is_knee: list[int],
    n_folds: int,
    kappa: float,
    fixed_disc: float = 0.75,
    n_boot: int = 1000,
    seed: int = 42,
    force_python: bool = False,
) -> dict[str, float]:
    """Run Group-Aware Nested OOF Ridge + IW-APCS + Fixed-Discount(0.75) + Flat-q90 comparisons."""
    n_samples = len(X_rows)
    n_features = len(X_rows[0])
    keys = [
        "raw_mape", "raw_medape", "raw_rmsle", "raw_over25", "raw_emp_cov", "raw_asym_loss", "raw_cvar5",
        "disc75_mape", "disc75_over25", "disc75_emp_cov", "disc75_asym_loss", "disc75_cvar5",
        "flat90_mape", "flat90_over25", "flat90_emp_cov", "flat90_asym_loss", "flat90_cvar5",
        "iw_mape", "iw_medape", "iw_rmsle", "iw_over25", "iw_emp_cov", "iw_asym_loss", "iw_cvar5",
        "raw_knee_ov25", "iw_knee_ov25", "knee_loss_red_pct",
        "iw_q_shift_avg", "flat90_q_shift_avg",
        "boot_win_vs_raw_pct", "boot_win_vs_disc75_pct", "boot_win_vs_flat90_pct",
        "dummy_mape", "dummy_asym_loss", "best_lambda_avg", "n_evaluated",
    ]
    lib = None if force_python else _get_cpp_lib()
    if lib is not None:
        flat = []
        for row in X_rows:
            flat.extend(row)
        arr_x = (ctypes.c_double * len(flat))(*flat)
        arr_y = (ctypes.c_double * n_samples)(*y_eol)
        arr_f = (ctypes.c_int * n_samples)(*fold_ids)
        arr_g = (ctypes.c_int * n_samples)(*cal_group_ids)
        arr_k = (ctypes.c_int * n_samples)(*is_knee)
        out = (ctypes.c_double * 36)()
        rc = lib.evaluate_ood_conformal_v2_c(
            arr_x, arr_y, arr_f, arr_g, arr_k,
            n_samples, n_features, n_folds,
            float(kappa), float(fixed_disc), int(n_boot), ctypes.c_uint64(seed), out,
        )
        if rc == 0:
            return {k: round(float(v), 4) for k, v in zip(keys, list(out))}

    # Pure Python stdlib fallback
    D = n_features + 1
    lambdas = (0.05, 0.5, 2.5, 12.0, 50.0)
    p_raw = [0.0] * n_samples
    p_disc = [0.0] * n_samples
    p_flat90 = [0.0] * n_samples
    p_iw = [0.0] * n_samples
    p_dummy = [0.0] * n_samples
    evaluated = [0] * n_samples

    def fit_pred(tr_idx: list[int], te_idx: list[int], lam: float) -> list[float] | None:
        nt = len(tr_idx)
        if nt < 4:
            return None
        mu = [sum(X_rows[i][j] for i in tr_idx) / nt for j in range(n_features)]
        sd = [max(1e-5, math.sqrt(sum((X_rows[i][j] - mu[j]) ** 2 for i in tr_idx) / nt)) for j in range(n_features)]
        A = [[0.0] * D for _ in range(D)]
        b = [0.0] * D
        for i in tr_idx:
            yt = math.log(max(10.0, y_eol[i]))
            row = [max(-8.0, min(8.0, (X_rows[i][j] - mu[j]) / sd[j])) for j in range(n_features)] + [1.0]
            for r in range(D):
                b[r] += row[r] * yt
                for c in range(D):
                    A[r][c] += row[r] * row[c]
        for j in range(n_features):
            A[j][j] += lam
        A[D - 1][D - 1] += 1e-8
        w = solve_pd_py(D, A, b)
        if w is None:
            return None
        return [
            max(2.3, min(9.5, w[D - 1] + sum(w[j] * max(-8.0, min(8.0, (X_rows[i][j] - mu[j]) / sd[j])) for j in range(n_features))))
            for i in te_idx
        ]

    lam_sum, iwq_sum, flq_sum, f_used = 0.0, 0.0, 0.0, 0
    for f in range(n_folds):
        tr_idx = [i for i in range(n_samples) if fold_ids[i] != f]
        te_idx = [i for i in range(n_samples) if fold_ids[i] == f]
        if not te_idx or len(tr_idx) < 8:
            continue
        uniq_g = {cal_group_ids[i] for i in tr_idx}
        use_group = len(uniq_g) >= 4
        best_lam, best_mse, best_res = 2.5, 1e30, []
        for lam in lambdas:
            mse_acc, cnt_acc, rlist = 0.0, 0, []
            for inf in range(4):
                sub_tr, sub_cal = [], []
                for k_pos, idx in enumerate(tr_idx):
                    bkt = (abs(cal_group_ids[idx]) % 4) if use_group else (k_pos % 4)
                    if bkt == inf:
                        sub_cal.append(idx)
                    else:
                        sub_tr.append(idx)
                if len(sub_tr) < 4 or not sub_cal:
                    continue
                pcal = fit_pred(sub_tr, sub_cal, lam)
                if pcal is None:
                    continue
                for idx_c, pl in zip(sub_cal, pcal):
                    err = pl - math.log(max(10.0, y_eol[idx_c]))
                    mse_acc += err * err
                    cnt_acc += 1
                    rlist.append(err)
            if cnt_acc > 0 and (mse_acc / cnt_acc) < best_mse:
                best_mse, best_lam, best_res = mse_acc / cnt_acc, lam, rlist

        te_log = fit_pred(tr_idx, te_idx, best_lam)
        if te_log is None:
            continue
        q_flat90 = max(0.0, percentile_linear(best_res, 90.0)) if best_res else 0.0
        q_iw = iw_apcs_shift_from_residuals(best_res, None, kappa) if best_res else 0.0
        d_val = math.exp(sum(math.log(max(10.0, y_eol[i])) for i in tr_idx) / len(tr_idx))
        for i, tl in zip(te_idx, te_log):
            raw_e = math.exp(tl)
            p_raw[i] = raw_e
            p_disc[i] = raw_e * fixed_disc
            p_flat90[i] = math.exp(max(2.0, min(9.5, tl - q_flat90)))
            p_iw[i] = math.exp(max(2.0, min(9.5, tl - q_iw)))
            p_dummy[i] = d_val
            evaluated[i] = 1
        lam_sum += best_lam
        iwq_sum += q_iw
        flq_sum += q_flat90
        f_used += 1

    ev = [i for i in range(n_samples) if evaluated[i]]
    ne = len(ev)
    if ne < 5:
        raise RuntimeError("Too few evaluated samples")

    def aloss(p: float, y: float) -> float:
        r = (p - y) / max(1.0, y)
        return kappa * r if r > 0.0 else -r

    def eval_vec(preds: list[float]):
        apes = [100.0 * abs(preds[i] - y_eol[i]) / y_eol[i] for i in ev]
        le2 = [(math.log(max(1.0, preds[i])) - math.log(max(1.0, y_eol[i]))) ** 2 for i in ev]
        ov25 = 100.0 * sum(1.0 for i in ev if preds[i] > 1.25 * y_eol[i]) / ne
        cov = 100.0 * sum(1.0 for i in ev if preds[i] <= y_eol[i] * 1.0001) / ne
        losses = [aloss(preds[i], y_eol[i]) for i in ev]
        return {
            "mape": sum(apes) / ne,
            "medape": percentile_linear(apes, 50.0),
            "rmsle": math.sqrt(sum(le2) / ne),
            "ov25": ov25,
            "cov": cov,
            "loss": sum(losses) / ne,
            "losses": losses,
        }

    sr, sd_s, sf, si, sdum = eval_vec(p_raw), eval_vec(p_disc), eval_vec(p_flat90), eval_vec(p_iw), eval_vec(p_dummy)
    k_ev = [i for i in ev if is_knee[i]]

    rng = random.Random(seed)
    bsz = min(50, ne)
    br, bd, bf, bi_v = [], [], [], []
    wr, wd, wf = 0, 0, 0
    for _ in range(n_boot):
        idxs = [rng.randrange(ne) for _ in range(bsz)]
        mr = sum(sr["losses"][j] for j in idxs) / bsz
        md = sum(sd_s["losses"][j] for j in idxs) / bsz
        mf = sum(sf["losses"][j] for j in idxs) / bsz
        mi = sum(si["losses"][j] for j in idxs) / bsz
        br.append(mr); bd.append(md); bf.append(mf); bi_v.append(mi)
        if mi < mr: wr += 1
        if mi < md: wd += 1
        if mi < mf: wf += 1

    def cvar5(arr: list[float]) -> float:
        s = sorted(arr)
        k5 = max(1, int(math.floor(0.05 * len(s))))
        return sum(s[-k5:]) / k5

    kp_loss = sum(aloss(p_raw[i], y_eol[i]) for i in k_ev)
    kiw_loss = sum(aloss(p_iw[i], y_eol[i]) for i in k_ev)

    raw_out = [
        sr["mape"], sr["medape"], sr["rmsle"], sr["ov25"], sr["cov"], sr["loss"], cvar5(br),
        sd_s["mape"], sd_s["ov25"], sd_s["cov"], sd_s["loss"], cvar5(bd),
        sf["mape"], sf["ov25"], sf["cov"], sf["loss"], cvar5(bf),
        si["mape"], si["medape"], si["rmsle"], si["ov25"], si["cov"], si["loss"], cvar5(bi_v),
        100.0 * sum(1.0 for i in k_ev if p_raw[i] > 1.25 * y_eol[i]) / len(k_ev) if k_ev else -1.0,
        100.0 * sum(1.0 for i in k_ev if p_iw[i] > 1.25 * y_eol[i]) / len(k_ev) if k_ev else -1.0,
        100.0 * (kp_loss - kiw_loss) / kp_loss if (k_ev and kp_loss > 1e-9) else 0.0,
        iwq_sum / max(1, f_used), flq_sum / max(1, f_used),
        100.0 * wr / max(1, n_boot), 100.0 * wd / max(1, n_boot), 100.0 * wf / max(1, n_boot),
        sdum["mape"], sdum["loss"], lam_sum / max(1, f_used), float(ne),
    ]
    return {k: round(float(v), 4) for k, v in zip(keys, raw_out)}
