#!/usr/bin/env python3
"""Bulletproof v2 RTX 5060 GPU Benchmark & Audit Suite for Multi-Chemistry Battery Prognosis.

Key methodological upgrades addressing rigorous peer-review standards:
1. Unified full-trajectory knee definition (only is_full_traj_valid == 1 -> 578 knees; 555 w/ EOL).
2. Zero label leakage everywhere:
   - L1 uses pure md5(cell_id) hashing (never sorted by eol_official).
   - Mechanistic inversion priors explicitly receive prefix cell["soh_prefix_by_w"][str(w0)].
   - Nested OOF conformal calibration strictly uses group-aware splits (cal_group_ids).
3. Importance-Weighted Conformal Calibration (IW-APCS) for relative-error loss L_kappa:
   - Exact homoscedastic analytical weighted quantile (tau_kappa = kappa / (1 + kappa)), approximate heteroscedastic
     weighted-quantile calibration, and bounded numerical Direct-OOF optimization alongside Fixed-Discount(0.75) and Flat-q90.
4. Strict experimental fairness & statistical rigor:
   - Uniform 180-epoch CosineAnnealingLR training across ALL supervised neural baselines.
   - Multi-seed evaluation (5 seeds on N0=50 main protocol; 3 seeds on N0=30/100 and Module A).
   - Module A includes Ground Truth noise/rebound audit (>1e-4 & >0.01), M_dual extrap,
     and post-hoc monotonic baselines (+CumMin, +IsotonicRegression) across L1, L2, and L4-Macro.
   - Module B includes Severson-ElasticNet, native LightGBM-Q(opt), 4-macro-family L4_macro_chemistry,
     8-sub-chemistry L4_sub_chemistry (both All and Excl. Zn-ion), DEM-ScaleFree ablation,
     robust log/median metrics (MedAPE, RMSLE), and paired Wilcoxon tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any
import warnings
import zlib

warnings.filterwarnings("ignore")

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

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


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not np.isfinite(d).all():
        return float("nan"), float("nan"), float("nan")
    if np.all(d == 0.0):
        return 1.0, 1.0, 1.0
    _, p_less = wilcoxon(d, alternative="less")
    _, p_greater = wilcoxon(d, alternative="greater")
    _, p_two = wilcoxon(d, alternative="two-sided")
    return float(p_less), float(p_greater), float(p_two)


def assign_folds_and_cal_groups(cells: list[dict[str, Any]], eval_level: str) -> tuple[np.ndarray, np.ndarray, int]:
    if eval_level == "L1_cell_random":
        folds = np.array([core.stable_hash_int(c["cell_id"]) % 5 for c in cells], dtype=int)
        cgrps = np.arange(len(cells), dtype=int)
        return folds, cgrps, 5

    if eval_level == "L2_cross_protocol":
        protos = sorted({c["protocol_key"] for c in cells})
        p_map = {p: core.stable_hash_int(p) % min(6, max(4, len(protos))) for p in protos}
        folds = np.array([p_map[c["protocol_key"]] for c in cells], dtype=int)
        cgrps = np.array([core.stable_hash_int(c["protocol_key"]) % 10000 for c in cells], dtype=int)
        return folds, cgrps, int(folds.max() + 1)

    if eval_level == "L3_cross_temp":
        def tbin(t: float) -> int:
            return 0 if t <= 15.0 else (2 if t >= 33.0 else 1)
        raw = [tbin(float(c["temp_C"])) for c in cells]
        uniq = sorted(set(raw))
        remap = {b: i for i, b in enumerate(uniq)}
        folds = np.array([remap[b] for b in raw], dtype=int)
        cgrps = np.array([core.stable_hash_int(f"{c['dataset']}|{tbin(float(c['temp_C']))}") % 10000 for c in cells], dtype=int)
        return folds, cgrps, len(uniq)

    if eval_level == "L4_macro_chemistry":
        macros = sorted({MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"]) for c in cells})
        mmap = {m: i for i, m in enumerate(macros)}
        folds = np.array([mmap[MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"])] for c in cells], dtype=int)
        cgrps = np.array([core.stable_hash_int(f"{c['dataset']}|{c['chemistry_group']}") % 10000 for c in cells], dtype=int)
        return folds, cgrps, len(macros)

    if eval_level == "L4_sub_chemistry":
        chems = sorted({c["chemistry_group"] for c in cells})
        cmap = {ch: i for i, ch in enumerate(chems)}
        folds = np.array([cmap[c["chemistry_group"]] for c in cells], dtype=int)
        cgrps = np.array([core.stable_hash_int(f"{c['dataset']}|{c['chemistry_group']}") % 10000 for c in cells], dtype=int)
        return folds, cgrps, len(chems)

    if eval_level == "L4_lodo_dataset":
        dss = sorted({c["dataset"] for c in cells})
        dmap = {d: i for i, d in enumerate(dss)}
        folds = np.array([dmap[c["dataset"]] for c in cells], dtype=int)
        cgrps = np.array([dmap[c["dataset"]] for c in cells], dtype=int)
        return folds, cgrps, len(dss)

    raise ValueError(eval_level)


def get_causal_prefix(cell: dict[str, Any], w0: int) -> list[float]:
    """Strictly read causal prefix SOH[:w0] computed from prefix-only despiking & normalization."""
    pref_map = cell.get("soh_prefix_by_w")
    if pref_map is None or str(w0) not in pref_map:
        raise KeyError(f"Missing strict causal soh_prefix_by_w['{w0}'] for cell {cell.get('cell_id')}")
    pref = pref_map[str(w0)]
    if len(pref) != w0:
        raise ValueError(f"Causal prefix length mismatch for {cell.get('cell_id')}: expected {w0}, got {len(pref)}")
    return [float(x) for x in pref]


def get_mech_priors(cell: dict[str, Any], w0: int, cache: dict[tuple[str, int], list[float]]) -> list[float]:
    key = (cell["cell_id"], w0)
    if key in cache:
        return cache[key]
    prefix = get_causal_prefix(cell, w0)
    inv = core.invert_trajectory_mechanistic(prefix, n_win=w0, n_boot=0, seed=42)
    pri = [
        float(np.clip(math.log(max(30.0, inv["dual_eol"])), 3.4, 8.5)),
        float(np.clip(math.log(max(30.0, inv["pow_eol"])), 3.4, 8.5)),
        float(np.clip(inv["dual_c"] * 100.0, 0.0, 5.0)),
        float(np.clip(inv["bic_sei"] - inv["bic_dual"], -30.0, 30.0)),
    ]
    cache[key] = pri
    return pri


def run_chronos_batch(pipe: Any, histories: list[list[float]], pred_len: int = 64) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q10_all, q50_all, q90_all = [], [], []
    bsz = 64
    for i in range(0, len(histories), bsz):
        batch_t = [torch.tensor(h, dtype=torch.float32) for h in histories[i : i + bsz]]
        q, _ = pipe.predict_quantiles(inputs=batch_t, prediction_length=pred_len, quantile_levels=[0.1, 0.5, 0.9])
        q_np = q.detach().cpu().numpy()
        q10_all.append(q_np[:, :, 0])
        q50_all.append(q_np[:, :, 1])
        q90_all.append(q_np[:, :, 2])
    return np.vstack(q10_all), np.vstack(q50_all), np.vstack(q90_all)


# ---------------------------------------------------------------------------
# Neural Architectures (Uniform 180-epoch CosineAnnealingLR budget)
# ---------------------------------------------------------------------------
class MLPSeqNet(nn.Module):
    def __init__(self, in_dim: int, horizon: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(128, horizon),
        )

    def forward(self, seq: torch.Tensor, dem: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([seq, dem], dim=-1))


class PatchTSTSeqNet(nn.Module):
    def __init__(self, seq_len: int, dem_dim: int, horizon: int = 64, patch_len: int = 5) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = seq_len // patch_len
        d_model = 64
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128, dropout=0.10, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(self.n_patches * d_model + dem_dim, 128), nn.GELU(), nn.Linear(128, horizon))

    def forward(self, seq: torch.Tensor, dem: torch.Tensor) -> torch.Tensor:
        b = seq.size(0)
        x = seq[:, : self.n_patches * self.patch_len].reshape(b, self.n_patches, self.patch_len)
        z = self.encoder(self.patch_proj(x) + self.pos_emb).reshape(b, -1)
        return self.head(torch.cat([z, dem], dim=-1))


class MonoPhysNetTraj(nn.Module):
    """Hard monotonic dual-mechanism base + cumulative non-negative residual anchored <= S(N0)."""

    def __init__(self, dem_dim: int, seq_len: int = 50, horizon: int = 64) -> None:
        super().__init__()
        self.n0 = float(seq_len)
        self.horizon = horizon
        in_d = seq_len + dem_dim
        self.phys_head = nn.Sequential(nn.Linear(in_d, 96), nn.GELU(), nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 4))
        self.res_head = nn.Sequential(nn.Linear(in_d, 64), nn.GELU(), nn.Linear(64, horizon))
        steps = torch.arange(1, horizon + 1, dtype=torch.float32)
        self.register_buffer("dsqrt", torch.sqrt(self.n0 + steps) - math.sqrt(self.n0))
        self.register_buffer("t_cur", (self.n0 + steps) / 1000.0)
        self.register_buffer("t_0", torch.tensor(self.n0 / 1000.0, dtype=torch.float32))

    def forward(self, seq: torch.Tensor, dem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_end = seq[:, -1:]
        inp = torch.cat([seq, dem], dim=-1)
        p = self.phys_head(inp)
        a = 0.025 * F.softplus(p[:, 0:1])
        c = 0.040 * F.softplus(p[:, 1:2])
        d = 0.20 + 6.0 * torch.sigmoid(p[:, 2:3])
        # Anchor strictly <= s_end so even step k=1 guarantees S_hat(N0+1) <= S(N0)
        s_anchor = s_end - 0.005 * F.softplus(p[:, 3:4] - 3.0)

        exp_term = torch.exp(torch.clamp(d * self.t_cur.unsqueeze(0), max=10.0)) - torch.exp(d * self.t_0)
        s_phys = s_anchor - a * self.dsqrt.unsqueeze(0) - c * exp_term
        delta_res = 0.004 * F.softplus(self.res_head(inp) - 2.5)
        pred = s_phys - torch.cumsum(delta_res, dim=-1)
        return pred, delta_res


class MonoNoPhysTraj(nn.Module):
    """Monotonic ablation without dual-mechanism physics backbone: anchored minus cumsum residual."""

    def __init__(self, dem_dim: int, seq_len: int = 50, horizon: int = 64) -> None:
        super().__init__()
        in_d = seq_len + dem_dim
        self.anchor_head = nn.Sequential(nn.Linear(in_d, 64), nn.GELU(), nn.Linear(64, 1))
        self.res_head = nn.Sequential(nn.Linear(in_d, 64), nn.GELU(), nn.Linear(64, horizon))

    def forward(self, seq: torch.Tensor, dem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_end = seq[:, -1:]
        inp = torch.cat([seq, dem], dim=-1)
        s_anchor = s_end - 0.005 * F.softplus(self.anchor_head(inp) - 3.0)
        delta_res = 0.004 * F.softplus(self.res_head(inp) - 2.5)
        pred = s_anchor - torch.cumsum(delta_res, dim=-1)
        return pred, delta_res


class MLPDeepEOL(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, 96)
        self.b1 = nn.Sequential(nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 96))
        self.b2 = nn.Sequential(nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 96))
        self.out = nn.Linear(96, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.b1(h)
        h = h + self.b2(h)
        return self.out(F.gelu(h)).squeeze(-1)


class PatchTSTEOL(nn.Module):
    def __init__(self, seq_len: int, tab_dim: int, patch_len: int = 5) -> None:
        super().__init__()
        self.patch_len = patch_len
        self.n_patches = max(1, seq_len // patch_len)
        d_model = 48
        self.proj = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=96, dropout=0.15, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(nn.Linear(d_model + tab_dim, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 1))

    def forward(self, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        b = seq.size(0)
        x = seq[:, : self.n_patches * self.patch_len].reshape(b, self.n_patches, self.patch_len)
        z = self.encoder(self.proj(x) + self.pos).mean(dim=1)
        return self.head(torch.cat([z, tab], dim=-1)).squeeze(-1)


class iTransformerTabEOL(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        d_model = 32
        self.tok_w = nn.Parameter(torch.randn(1, n_features, d_model) * 0.05)
        self.tok_b = nn.Parameter(torch.zeros(1, n_features, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.15, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = x.unsqueeze(-1) * self.tok_w + self.tok_b
        return self.head(self.encoder(tokens).mean(dim=1)).squeeze(-1)


class MonoPhysNetEOL(nn.Module):
    """Feature-as-Token attention + dual-pathway positive rate decomposition + heteroscedastic scale."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        d_model = 32
        self.tok_w = nn.Parameter(torch.randn(1, in_dim, d_model) * 0.05)
        self.tok_b = nn.Parameter(torch.zeros(1, in_dim, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=64, dropout=0.15, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.norm = nn.LayerNorm(d_model)
        self.diff_rate_head = nn.Linear(d_model, 1)
        self.accel_gate_head = nn.Linear(d_model, 1)
        self.accel_rate_head = nn.Linear(d_model, 1)
        self.sigma_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = x.unsqueeze(-1) * self.tok_w + self.tok_b
        z = self.norm(self.encoder(tokens).mean(dim=1))
        r_diff = 1e-3 * F.softplus(self.diff_rate_head(z) - 0.5).squeeze(-1) + 2e-5
        g_knee = torch.sigmoid(self.accel_gate_head(z)).squeeze(-1)
        r_accel = 2e-3 * F.softplus(self.accel_rate_head(z) - 1.5).squeeze(-1)
        r_eff = r_diff + g_knee * r_accel
        mu = math.log(0.20) - torch.log(r_eff)
        sigma = F.softplus(self.sigma_head(z)).squeeze(-1) + 0.08
        return mu, sigma


# ---------------------------------------------------------------------------
# Module A Execution (Multi-seed, Multi-level, Post-Hoc Monotonic Baselines)
# ---------------------------------------------------------------------------
def audit_trajectory_physics(pred_traj: np.ndarray, last_hist: np.ndarray) -> dict[str, float]:
    full = np.concatenate([last_hist[:, None], pred_traj], axis=1)
    diffs = np.diff(full, axis=1)
    reb_1e4 = diffs > 1e-4
    reb_1pct = diffs > 0.01  # macroscopic >1% SOH jump beyond cycling measurement ripple
    running_min = np.minimum.accumulate(full, axis=1)
    cell_max_reb = np.max(full - running_min, axis=1)
    return {
        "pvr_cell_pct": round(100.0 * float(np.mean(np.any(reb_1e4, axis=1))), 2),
        "pvr_cell_1pct": round(100.0 * float(np.mean(np.any(reb_1pct, axis=1))), 2),
        "pvr_step_pct": round(100.0 * float(np.mean(reb_1e4)), 2),
        "med_max_rebound": round(float(np.median(cell_max_reb)), 5),
        "max_rebound": round(float(np.max(cell_max_reb)), 5),
        "mean_rebound": round(float(np.mean(cell_max_reb)), 5),
    }


def apply_cummin_projection(pred_traj: np.ndarray, last_hist: np.ndarray) -> np.ndarray:
    anchored = np.minimum(pred_traj, last_hist[:, None])
    return np.minimum.accumulate(anchored, axis=1)


def apply_isotonic_projection(pred_traj: np.ndarray, last_hist: np.ndarray) -> np.ndarray:
    out = np.zeros_like(pred_traj)
    x_grid = np.arange(pred_traj.shape[1], dtype=float)
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip")
    for i in range(len(pred_traj)):
        fit_y = iso.fit_transform(x_grid, pred_traj[i])
        out[i] = np.minimum(fit_y, last_hist[i])
    return out


def compute_mdual_traj_extrap(seq_in: np.ndarray, n0: int, horizon: int) -> np.ndarray:
    preds = np.zeros((len(seq_in), horizon), dtype=np.float32)
    steps = np.arange(1, horizon + 1, dtype=float)
    sqrt_fut = np.sqrt(n0 + steps)
    for i, seq in enumerate(seq_in):
        inv = core.invert_trajectory_mechanistic(seq.tolist(), n_win=n0, n_boot=0, seed=42)
        a, c, d = inv["dual_a"], inv["dual_c"], inv["dual_d"]
        s0_fit = float(inv["dual_s0"])
        e_fut = np.exp(np.clip(d * (n0 + steps) / 1000.0, 0.0, 12.0)) - 1.0
        traj = s0_fit - a * sqrt_fut - c * e_fut
        # Guarantee anchored downward progression relative to seq[-1]
        shift = max(0.0, float(traj[0]) - float(seq[-1]))
        preds[i] = np.minimum.accumulate(np.minimum(traj - shift, float(seq[-1])))
    return preds


def run_module_a_trajectory(
    pack: dict[str, Any],
    pipe: Any,
    device: torch.device,
    n0: int = 50,
    horizon: int = 64,
    seeds: list[int] = [42, 102, 202],
    epochs_a: int = 180,
    eval_levels_a: tuple[str, ...] = ("L1_cell_random", "L2_cross_protocol", "L4_macro_chemistry"),
    out_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    w_key = str(n0)
    eligible = [
        c for c in pack["cells"]
        if c["is_full_traj_valid"] == 1 and len(c["soh_curve"]) >= (n0 + horizon) and w_key in c["dem_by_w"]
    ]
    print(f"\n[Module A v2] N0={n0} -> H={horizon} | eligible={len(eligible)} | seeds={seeds} | epochs={epochs_a}", flush=True)

    seq_in = np.array([get_causal_prefix(c, n0) for c in eligible], dtype=np.float32)
    seq_tgt = np.array([c["soh_curve"][n0 : n0 + horizon] for c in eligible], dtype=np.float32)
    dem_arr = np.array([c["dem_by_w"][w_key] for c in eligible], dtype=np.float32)
    last_hist = seq_in[:, -1]

    # Deterministic models computed once per cell
    _, chronos_q50, _ = run_chronos_batch(pipe, [row.tolist() for row in seq_in], pred_len=horizon)
    chronos_raw = chronos_q50.astype(np.float32)
    chronos_cum = apply_cummin_projection(chronos_raw, last_hist)
    chronos_iso = apply_isotonic_projection(chronos_raw, last_hist)
    mdual_traj = compute_mdual_traj_extrap(seq_in, n0, horizon)
    gt_phys = audit_trajectory_physics(seq_tgt, last_hist)

    all_rows = []
    examples_l1 = []
    stat_tests = []

    for lvl in eval_levels_a:
        folds, _, n_folds = assign_folds_and_cal_groups(eligible, lvl)
        print(f"  [Module A] Level={lvl} (folds={n_folds})", flush=True)

        # Store per-seed metrics
        per_seed_preds: dict[str, list[np.ndarray]] = {
            "MLP-Seq": [], "MLP-Seq+CumMin": [], "MLP-Seq+Isotonic": [],
            "PatchTST-Seq": [], "PatchTST-Seq+CumMin": [], "PatchTST-Seq+Isotonic": [],
            "Mono-NoPhys-Traj": [],
            "Mono-PhysNet-Traj": [],
        }

        for s_idx, base_seed in enumerate(seeds):
            p_mlp = np.zeros_like(seq_tgt)
            p_ptst = np.zeros_like(seq_tgt)
            p_nophys = np.zeros_like(seq_tgt)
            p_mono = np.zeros_like(seq_tgt)

            for f in range(n_folds):
                tr = folds != f
                te = folds == f
                if np.sum(te) == 0 or np.sum(tr) < 12:
                    continue
                mu_d = dem_arr[tr].mean(axis=0, keepdims=True)
                sd_d = np.maximum(1e-5, dem_arr[tr].std(axis=0, keepdims=True))
                d_tr = torch.tensor(np.clip((dem_arr[tr] - mu_d) / sd_d, -8.0, 8.0), dtype=torch.float32, device=device)
                d_te = torch.tensor(np.clip((dem_arr[te] - mu_d) / sd_d, -8.0, 8.0), dtype=torch.float32, device=device)
                x_tr = torch.tensor(seq_in[tr], dtype=torch.float32, device=device)
                x_te = torch.tensor(seq_in[te], dtype=torch.float32, device=device)
                y_tr = torch.tensor(seq_tgt[tr], dtype=torch.float32, device=device)

                # 1. MLP-Seq
                set_all_seeds(base_seed + 100 + f)
                mlp = MLPSeqNet(n0 + dem_arr.shape[1], horizon).to(device)
                opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_a)
                mlp.train()
                for _ in range(epochs_a):
                    opt.zero_grad()
                    loss = F.mse_loss(mlp(x_tr, d_tr), y_tr)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mlp.parameters(), 2.0)
                    opt.step()
                    sched.step()
                mlp.eval()
                with torch.no_grad():
                    p_mlp[te] = mlp(x_te, d_te).cpu().numpy()

                # 2. PatchTST-Seq
                set_all_seeds(base_seed + 200 + f)
                ptst = PatchTSTSeqNet(n0, dem_arr.shape[1], horizon, patch_len=5).to(device)
                opt = torch.optim.AdamW(ptst.parameters(), lr=3e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_a)
                ptst.train()
                for _ in range(epochs_a):
                    opt.zero_grad()
                    loss = F.mse_loss(ptst(x_tr, d_tr), y_tr)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(ptst.parameters(), 2.0)
                    opt.step()
                    sched.step()
                ptst.eval()
                with torch.no_grad():
                    p_ptst[te] = ptst(x_te, d_te).cpu().numpy()

                # 3. Mono-NoPhys-Traj (ablation without physics backbone)
                set_all_seeds(base_seed + 250 + f)
                npnet = MonoNoPhysTraj(dem_arr.shape[1], seq_len=n0, horizon=horizon).to(device)
                opt = torch.optim.AdamW(npnet.parameters(), lr=3e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_a)
                npnet.train()
                for _ in range(epochs_a):
                    opt.zero_grad()
                    yp, dres = npnet(x_tr, d_tr)
                    loss = F.mse_loss(yp, y_tr) + 0.02 * torch.mean(dres)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(npnet.parameters(), 2.0)
                    opt.step()
                    sched.step()
                npnet.eval()
                with torch.no_grad():
                    yp_np, _ = npnet(x_te, d_te)
                    p_nophys[te] = yp_np.cpu().numpy()

                # 4. Mono-PhysNet-Traj (identical epochs & same Seq+DEM input)
                set_all_seeds(base_seed + 300 + f)
                mnet = MonoPhysNetTraj(dem_arr.shape[1], seq_len=n0, horizon=horizon).to(device)
                opt = torch.optim.AdamW(mnet.parameters(), lr=3e-3, weight_decay=1e-4)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs_a)
                mnet.train()
                for _ in range(epochs_a):
                    opt.zero_grad()
                    yp, dres = mnet(x_tr, d_tr)
                    loss = F.mse_loss(yp, y_tr) + 0.02 * torch.mean(dres)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(mnet.parameters(), 2.0)
                    opt.step()
                    sched.step()
                mnet.eval()
                with torch.no_grad():
                    yp_te, _ = mnet(x_te, d_te)
                    p_mono[te] = yp_te.cpu().numpy()

            per_seed_preds["MLP-Seq"].append(p_mlp)
            per_seed_preds["MLP-Seq+CumMin"].append(apply_cummin_projection(p_mlp, last_hist))
            per_seed_preds["MLP-Seq+Isotonic"].append(apply_isotonic_projection(p_mlp, last_hist))
            per_seed_preds["PatchTST-Seq"].append(p_ptst)
            per_seed_preds["PatchTST-Seq+CumMin"].append(apply_cummin_projection(p_ptst, last_hist))
            per_seed_preds["PatchTST-Seq+Isotonic"].append(apply_isotonic_projection(p_ptst, last_hist))
            per_seed_preds["Mono-NoPhys-Traj"].append(p_nophys)
            per_seed_preds["Mono-PhysNet-Traj"].append(p_mono)

        # Evaluate deterministic & multi-seed models
        det_models = [
            ("Ground-Truth", seq_tgt),
            ("M_dual-Extrap", mdual_traj),
            ("Chronos-Bolt-Mini", chronos_raw),
            ("Chronos-Bolt+CumMin", chronos_cum),
            ("Chronos-Bolt+Isotonic", chronos_iso),
        ]
        for mname, parr in det_models:
            rmse = float(np.sqrt(np.mean((parr - seq_tgt) ** 2)))
            mae = float(np.mean(np.abs(parr - seq_tgt)))
            phys = audit_trajectory_physics(parr, last_hist)
            all_rows.append({
                "eval_level": lvl, "model": mname, "n_cells": len(eligible), "n_seeds": 1,
                "traj_rmse_mean": round(rmse, 5), "traj_rmse_std": 0.0,
                "traj_mae_mean": round(mae, 5), "traj_mae_std": 0.0, **phys,
                "max_rebound_worst": phys["max_rebound"],
            })

        # Multi-seed models
        for mname, plist in per_seed_preds.items():
            rmses = [float(np.sqrt(np.mean((pa - seq_tgt) ** 2))) for pa in plist]
            maes = [float(np.mean(np.abs(pa - seq_tgt))) for pa in plist]
            # Average physics across seeds + explicit worst-seed max_rebound
            phys_list = [audit_trajectory_physics(pa, last_hist) for pa in plist]
            phys_avg = {k: round(float(np.mean([ph[k] for ph in phys_list])), 5 if "rebound" in k else 2) for k in phys_list[0]}
            all_rows.append({
                "eval_level": lvl, "model": mname, "n_cells": len(eligible), "n_seeds": len(seeds),
                "traj_rmse_mean": round(float(np.mean(rmses)), 5),
                "traj_rmse_std": round(float(np.std(rmses)), 5),
                "traj_mae_mean": round(float(np.mean(maes)), 5),
                "traj_mae_std": round(float(np.std(maes)), 5),
                **phys_avg,
                "max_rebound_worst": round(float(max(ph["max_rebound"] for ph in phys_list)), 5),
            })

        # Paired Wilcoxon test using seed-averaged per-cell MAE vectors (matches traj_mae_mean)
        def _per_cell_mae(plist: list[np.ndarray]) -> np.ndarray:
            return np.mean([np.mean(np.abs(pa - seq_tgt), axis=1) for pa in plist], axis=0)

        mae_mono_cell = _per_cell_mae(per_seed_preds["Mono-PhysNet-Traj"])
        for comp_name, mae_comp_cell in [
            ("MLP-Seq+CumMin", _per_cell_mae(per_seed_preds["MLP-Seq+CumMin"])),
            ("MLP-Seq+Isotonic", _per_cell_mae(per_seed_preds["MLP-Seq+Isotonic"])),
            ("PatchTST-Seq+CumMin", _per_cell_mae(per_seed_preds["PatchTST-Seq+CumMin"])),
            ("PatchTST-Seq+Isotonic", _per_cell_mae(per_seed_preds["PatchTST-Seq+Isotonic"])),
            ("Mono-NoPhys-Traj", _per_cell_mae(per_seed_preds["Mono-NoPhys-Traj"])),
            ("Chronos-Bolt+CumMin", np.mean(np.abs(chronos_cum - seq_tgt), axis=1)),
            ("Chronos-Bolt+Isotonic", np.mean(np.abs(chronos_iso - seq_tgt), axis=1)),
            ("M_dual-Extrap", np.mean(np.abs(mdual_traj - seq_tgt), axis=1)),
        ]:
            p_less, p_greater, p_two = _safe_wilcoxon(mae_mono_cell, mae_comp_cell)
            stat_tests.append({
                "eval_level": lvl,
                "comparison": f"Mono-PhysNet-Traj vs {comp_name} (cell MAE)",
                "mono_mean_mae": round(float(np.mean(mae_mono_cell)), 5),
                "comp_mean_mae": round(float(np.mean(mae_comp_cell)), 5),
                "mean_mae_diff": round(float(np.mean(mae_mono_cell - mae_comp_cell)), 6),
                "wilcoxon_p_less": float(p_less),
                "wilcoxon_p_greater": float(p_greater),
                "wilcoxon_p_two_sided": float(p_two),
            })

        if lvl == "L1_cell_random":
            # Save representative plotting examples (using seed 0 predictions)
            target_ids = {"CALB_0_B188", "CALCE_CS2_34", "CALCE_CS2_35"}
            for idx, c in enumerate(eligible):
                if c["cell_id"] in target_ids or len(examples_l1) < 4:
                    if c["cell_id"] in {e["cell_id"] for e in examples_l1}:
                        continue
                    examples_l1.append({
                        "cell_id": c["cell_id"],
                        "chemistry_group": c["chemistry_group"],
                        "dataset": c["dataset"],
                        "hist_50": [round(float(v), 5) for v in seq_in[idx]],
                        "true_64": [round(float(v), 5) for v in seq_tgt[idx]],
                        "preds": {
                            "Chronos-Bolt-Mini": [round(float(v), 5) for v in chronos_raw[idx]],
                            "Chronos-Bolt+CumMin": [round(float(v), 5) for v in chronos_cum[idx]],
                            "MLP-Seq": [round(float(v), 5) for v in per_seed_preds["MLP-Seq"][0][idx]],
                            "PatchTST-Seq": [round(float(v), 5) for v in per_seed_preds["PatchTST-Seq"][0][idx]],
                            "Mono-NoPhys-Traj": [round(float(v), 5) for v in per_seed_preds["Mono-NoPhys-Traj"][0][idx]],
                            "Mono-PhysNet-Traj": [round(float(v), 5) for v in per_seed_preds["Mono-PhysNet-Traj"][0][idx]],
                        },
                    })
                    if len(examples_l1) >= 6:
                        break

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_rows).to_csv(out_dir / "gpu_v2_traj_audit.csv", index=False)
    print(f"  [OK] Saved {out_dir / 'gpu_v2_traj_audit.csv'} ({len(all_rows)} rows)", flush=True)
    return {"metrics": all_rows, "examples": examples_l1, "wilcoxon_tests": stat_tests, "gt_physics": gt_phys}


# ---------------------------------------------------------------------------
# Module B Execution (5-seed main, Uniform 180-epoch budget, Group-Aware IW-APCS)
# ---------------------------------------------------------------------------
def _fit_ridge_group_cv(
    X_tr: np.ndarray, y_log_tr: np.ndarray, cgrp_tr: np.ndarray, X_te: np.ndarray
) -> np.ndarray:
    use_g = len(set(cgrp_tr.tolist())) >= 4
    best_lam, best_mse = 2.5, 1e30
    for lam in (0.05, 0.5, 2.5, 12.0, 50.0):
        sq, cnt = 0.0, 0
        for inf in range(4):
            mask_val = (np.abs(cgrp_tr) % 4 == inf) if use_g else (np.arange(len(X_tr)) % 4 == inf)
            mask_tr = ~mask_val
            if np.sum(mask_tr) < 5 or np.sum(mask_val) == 0:
                continue
            mu_i = X_tr[mask_tr].mean(axis=0, keepdims=True)
            sd_i = np.maximum(1e-5, X_tr[mask_tr].std(axis=0, keepdims=True))
            Z_sub_tr = np.hstack([np.clip((X_tr[mask_tr] - mu_i) / sd_i, -8.0, 8.0), np.ones((int(np.sum(mask_tr)), 1))])
            Z_sub_val = np.hstack([np.clip((X_tr[mask_val] - mu_i) / sd_i, -8.0, 8.0), np.ones((int(np.sum(mask_val)), 1))])
            reg = np.eye(Z_sub_tr.shape[1]) * lam
            reg[-1, -1] = 1e-8
            w = np.linalg.solve(Z_sub_tr.T @ Z_sub_tr + reg, Z_sub_tr.T @ y_log_tr[mask_tr])
            err = np.clip(Z_sub_val @ w, 2.3, 9.5) - y_log_tr[mask_val]
            sq += float(np.sum(err ** 2))
            cnt += len(err)
        if cnt > 0 and sq / cnt < best_mse:
            best_mse, best_lam = sq / cnt, lam

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(1e-5, X_tr.std(axis=0, keepdims=True))
    Z_tr = np.hstack([np.clip((X_tr - mu) / sd, -8.0, 8.0), np.ones((len(X_tr), 1))])
    Z_te = np.hstack([np.clip((X_te - mu) / sd, -8.0, 8.0), np.ones((len(X_te), 1))])
    reg = np.eye(Z_tr.shape[1]) * best_lam
    reg[-1, -1] = 1e-8
    w = np.linalg.solve(Z_tr.T @ Z_tr + reg, Z_tr.T @ y_log_tr)
    return np.clip(Z_te @ w, 2.3, 9.5)


def _train_gpu_eol(
    model_name: str,
    X_tr: np.ndarray,
    seq_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seq_te: np.ndarray,
    device: torch.device,
    seed: int,
    epochs: int = 180,
) -> tuple[np.ndarray, np.ndarray]:
    set_all_seeds(seed)
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(1e-5, X_tr.std(axis=0, keepdims=True))
    xt_tr = torch.tensor(np.clip((X_tr - mu_x) / sd_x, -8.0, 8.0), dtype=torch.float32, device=device)
    xt_te = torch.tensor(np.clip((X_te - mu_x) / sd_x, -8.0, 8.0), dtype=torch.float32, device=device)
    st_tr = torch.tensor(seq_tr, dtype=torch.float32, device=device)
    st_te = torch.tensor(seq_te, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=device)

    in_dim = X_tr.shape[1]
    base_name = model_name.replace(" (ScaleFree)", "")
    lr = 3.5e-3

    if base_name == "MLP-Deep":
        net = MLPDeepEOL(in_dim).to(device)
    elif base_name == "PatchTST-1D":
        net = PatchTSTEOL(seq_tr.shape[1], in_dim, patch_len=5).to(device)
    elif base_name == "iTransformer-Tab":
        net = iTransformerTabEOL(in_dim).to(device)
    elif base_name == "Mono-PhysNet":
        net = MonoPhysNetEOL(in_dim).to(device)
    else:
        raise ValueError(model_name)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        if base_name == "PatchTST-1D":
            loss = F.mse_loss(net(st_tr, xt_tr), yt)
        elif base_name == "Mono-PhysNet":
            mu_p, sig_p = net(xt_tr)
            loss = torch.mean(0.5 * torch.log(sig_p ** 2) + 0.5 * ((yt - mu_p) / sig_p) ** 2)
        else:
            loss = F.mse_loss(net(xt_tr), yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        if base_name == "PatchTST-1D":
            m_te = net(st_te, xt_te).cpu().numpy()
            s_te = np.ones_like(m_te)
        elif base_name == "Mono-PhysNet":
            me, se = net(xt_te)
            m_te, s_te = me.cpu().numpy(), se.cpu().numpy()
        else:
            m_te = net(xt_te).cpu().numpy()
            s_te = np.ones_like(m_te)
    return np.clip(m_te, 2.3, 9.5), s_te


def _predict_classical(
    model_name: str,
    X_tr: np.ndarray, X_dq_tr: np.ndarray, X_ch_tr: np.ndarray, cgrp_tr: np.ndarray, y_tr: np.ndarray,
    X_te: np.ndarray, X_dq_te: np.ndarray, X_ch_te: np.ndarray,
    seed: int, q_opt: float = 0.1667,
) -> np.ndarray:
    if model_name == "Dummy-GeoMean":
        return np.full(len(X_te), float(np.mean(y_tr)), dtype=float)
    if model_name == "Severson-ElasticNet":
        gs_en = GridSearchCV(
            make_pipeline(StandardScaler(), ElasticNet(max_iter=2000, random_state=seed)),
            param_grid={
                "elasticnet__l1_ratio": [0.1, 0.5, 0.9],
                "elasticnet__alpha": np.logspace(-4, 0, 12).tolist(),
            },
            cv=3,
            n_jobs=4,
        )
        gs_en.fit(X_dq_tr, y_tr)
        return np.clip(gs_en.predict(X_dq_te), 2.3, 9.5)
    if model_name in ("Ridge-DEM+Mech", "Ridge (ScaleFree)"):
        return _fit_ridge_group_cv(X_tr, y_tr, cgrp_tr, X_te)
    if model_name == "Chronos-Bolt-ForecastStats+DEM4+Ridge":
        return _fit_ridge_group_cv(X_ch_tr, y_tr, cgrp_tr, X_ch_te)
    if model_name in ("LightGBM-Point", "LightGBM-Q(unweighted)", "LightGBM-Q(1/Y-wt)"):
        min_child = max(3, min(8, len(X_tr) // 12))
        params: dict[str, Any] = {
            "n_estimators": 140,
            "learning_rate": 0.045,
            "num_leaves": 15,
            "min_child_samples": min_child,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": seed,
            "n_jobs": 4,
            "verbose": -1,
        }
        if model_name == "LightGBM-Q(unweighted)":
            params["objective"] = "quantile"
            params["alpha"] = q_opt
            reg = lgb.LGBMRegressor(**params)
            reg.fit(X_tr, y_tr)
            return np.clip(reg.predict(X_te), 2.3, 9.5)
        if model_name == "LightGBM-Q(1/Y-wt)":
            params["objective"] = "quantile"
            params["alpha"] = q_opt
            y_raw_tr = np.exp(y_tr)
            sw_tr = 1.0 / np.maximum(10.0, y_raw_tr)
            sw_tr = sw_tr / float(np.mean(sw_tr))
            reg = lgb.LGBMRegressor(**params)
            reg.fit(X_tr, y_tr_raw := y_raw_tr, sample_weight=sw_tr)
            return np.clip(np.log(np.maximum(10.0, reg.predict(X_te))), 2.3, 9.5)
        reg = lgb.LGBMRegressor(**params)
        reg.fit(X_tr, y_tr)
        return np.clip(reg.predict(X_te), 2.3, 9.5)
    raise ValueError(model_name)


def compute_metrics_v2(
    pred_eol: np.ndarray, true_eol: np.ndarray, is_knee: np.ndarray, kappa: float = 5.0, seed: int = 42
) -> dict[str, float]:
    rel = (pred_eol - true_eol) / np.maximum(1.0, true_eol)
    apes = 100.0 * np.abs(rel)
    le = np.log(np.maximum(1.0, pred_eol)) - np.log(np.maximum(1.0, true_eol))
    loss_vec = np.where(rel > 0.0, kappa * rel, -rel)
    k_mask = is_knee == 1

    rng = np.random.default_rng(seed)
    ne = len(loss_vec)
    bsz = min(50, ne)
    draws = rng.integers(0, ne, size=(1000, bsz))
    port_losses = np.sort(loss_vec[draws].mean(axis=1))
    k5 = max(1, int(math.floor(0.05 * 1000)))

    return {
        "mape": float(np.mean(apes)),
        "medape": float(np.median(apes)),
        "rmsle": float(np.sqrt(np.mean(le ** 2))),
        "acc15": float(100.0 * np.mean(apes <= 15.0)),
        "over25": float(100.0 * np.mean(pred_eol > 1.25 * true_eol)),
        "knee_over25": float(100.0 * np.mean(pred_eol[k_mask] > 1.25 * true_eol[k_mask])) if np.any(k_mask) else -1.0,
        "emp_cov": float(100.0 * np.mean(pred_eol <= true_eol * 1.0001)),
        "asym_loss": float(np.mean(loss_vec)),
        "cvar5": float(np.mean(port_losses[-k5:])),
        "loss_vec": loss_vec,
    }


def _cluster_bootstrap_diff(
    lv_iw: np.ndarray, lv_base: np.ndarray, clusters: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Dataset-clustered bootstrap of paired loss difference (iw - base; <0 means IW better)."""
    uniq = sorted(set(clusters.tolist()))
    if len(uniq) <= 1:
        return float("nan"), float("nan"), float("nan")
    grp_diffs = [lv_iw[clusters == g] - lv_base[clusters == g] for g in uniq]
    grp_sums = np.array([float(np.sum(d)) for d in grp_diffs], dtype=float)
    grp_cnts = np.array([len(d) for d in grp_diffs], dtype=float)
    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot_means = np.sum(grp_sums[idx_mat], axis=1) / np.maximum(1.0, np.sum(grp_cnts[idx_mat], axis=1))
    win_pct = round(100.0 * float(np.mean(boot_means < 0.0)), 2)
    ci_lo = round(float(np.percentile(boot_means, 2.5)), 8)
    ci_hi = round(float(np.percentile(boot_means, 97.5)), 8)
    return win_pct, ci_lo, ci_hi


def run_module_b_ood(
    pack: dict[str, Any],
    pipe: Any,
    device: torch.device,
    windows: list[int] = [30, 50, 100],
    epochs_override: int | None = None,
    eval_levels_override: tuple[str, ...] | None = None,
    seeds_override: list[int] | None = None,
    out_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    mech_cache: dict[tuple[str, int], list[float]] = {}
    feat_names = pack["feature_names"]
    dq_ic_indices = [i for i in range(6, 15)]  # 9-dim Delta Q(V) + IC deformation features (Severson baseline)
    sf_exclude = {"v_span", "chg_c_rate", "dis_c_rate"}
    sf_indices = [i for i, fn in enumerate(feat_names) if fn not in sf_exclude]

    neural_models = {"MLP-Deep", "PatchTST-1D", "iTransformer-Tab", "Mono-PhysNet", "Mono-PhysNet (ScaleFree)"}
    all_models = [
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
        "Mono-PhysNet",
        "Mono-PhysNet (ScaleFree)",
    ]
    n_epochs = epochs_override if epochs_override is not None else 180

    main_rows: list[dict[str, Any]] = []
    chem_rows: list[dict[str, Any]] = []
    wilcoxon_rows: list[dict[str, Any]] = []

    for w0 in windows:
        w_key = str(w0)
        valid_cells = [
            c for c in pack["cells"]
            if c["is_eol_valid"] == 1 and int(c["eol_official"]) > w0 and w_key in c["dem_by_w"]
        ]
        # N0=50 runs 5 seeds across all 6 evaluation levels (incl. L4_lodo_dataset); N0=30/100 run 3 seeds across key levels
        if eval_levels_override is not None:
            eval_levels = eval_levels_override
        elif w0 == 50:
            eval_levels = ("L1_cell_random", "L2_cross_protocol", "L3_cross_temp", "L4_macro_chemistry", "L4_sub_chemistry", "L4_lodo_dataset")
        else:
            eval_levels = ("L1_cell_random", "L2_cross_protocol", "L3_cross_temp", "L4_macro_chemistry")

        if seeds_override is not None:
            seeds = seeds_override
        elif w0 == 50:
            seeds = [42, 102, 202, 302, 402]
        else:
            seeds = [42, 102, 202]

        print(f"\n[Module B v2] Window N0={w0} | valid={len(valid_cells)} | seeds={len(seeds)} | levels={len(eval_levels)} | epochs={n_epochs}", flush=True)

        seq_arr = np.array([get_causal_prefix(c, w0) for c in valid_cells], dtype=np.float32)
        q10_c, q50_c, q90_c = run_chronos_batch(pipe, [r.tolist() for r in seq_arr], pred_len=64)

        x_tab_list, x_sf_list, x_dq_list, x_ch_list = [], [], [], []
        y_eol = np.array([float(c["eol_official"]) for c in valid_cells], dtype=float)
        y_log = np.log(np.maximum(10.0, y_eol))
        # Unified knee definition: only full trajectories have confirmed Bacon-Watts knees
        is_knee = np.array([int(c["has_knee"]) if c["is_full_traj_valid"] == 1 else 0 for c in valid_cells], dtype=int)
        sub_chems = np.array([c["chemistry_group"] for c in valid_cells])
        macro_chems = np.array([MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"]) for c in valid_cells])
        datasets_arr = np.array([c["dataset"] for c in valid_cells])
        temp_bins_arr = np.array([
            "low_le15" if float(c["temp_C"]) <= 15.0 else ("high_ge33" if float(c["temp_C"]) >= 33.0 else "mid_15_33")
            for c in valid_cells
        ])

        for i, c in enumerate(valid_cells):
            dem = [float(v) for v in c["dem_by_w"][w_key]]
            pri = get_mech_priors(c, w0, mech_cache)
            x_tab_list.append(dem + pri)
            x_sf_list.append([dem[j] for j in sf_indices] + pri)
            x_dq_list.append([dem[j] for j in dq_ic_indices])

            q50_i = q50_c[i]
            spread_end = float(np.mean(q90_c[i, -8:] - q10_c[i, -8:]))
            drop_pred = float(seq_arr[i, -1] - q50_i[-1])
            slope_pred = float((q50_i[-1] - q50_i[0]) / 63.0)
            viol_steps = float(np.sum(np.diff(np.concatenate([[seq_arr[i, -1]], q50_i])) > 1e-4))
            x_ch_list.append([
                float(q50_i[-1]), drop_pred, slope_pred, spread_end, float(np.min(q50_i)), viol_steps,
                dem[-4], dem[-3], dem[-2], dem[-1],
            ])

        X_tab = np.array(x_tab_list, dtype=np.float32)
        X_sf = np.array(x_sf_list, dtype=np.float32)
        X_dq = np.array(x_dq_list, dtype=np.float32)
        X_ch = np.array(x_ch_list, dtype=np.float32)
        n_samples = len(valid_cells)

        for lvl in eval_levels:
            folds, cgrps, n_folds = assign_folds_and_cal_groups(valid_cells, lvl)
            print(f"  Eval={lvl:20s} (folds={n_folds})", flush=True)

            # Store seed-averaged per-cell predictions and loss vectors at N0=50 for paired tests
            mean_cell_preds: dict[str, dict[str, np.ndarray]] = {}
            mean_cell_losses: dict[str, dict[str, np.ndarray]] = {}

            for mname in all_models:
                # Classical deterministic models run once; LightGBM & Neural run all seeds
                m_seeds = [seeds[0]] if mname in ("Dummy-GeoMean", "Severson-ElasticNet", "Ridge-DEM+Mech", "Ridge (ScaleFree)", "Chronos-Bolt-ForecastStats+DEM4+Ridge") else seeds
                X_use = X_sf if "ScaleFree" in mname else X_tab
                is_hetero = "Mono-PhysNet" in mname
                is_qopt = mname in ("LightGBM-Q(unweighted)", "LightGBM-Q(1/Y-wt)")
                if mname == "Dummy-GeoMean":
                    in_dim_val = 0
                elif mname == "Severson-ElasticNet":
                    in_dim_val = int(X_dq.shape[1])
                elif mname == "Chronos-Bolt-ForecastStats+DEM4+Ridge":
                    in_dim_val = int(X_ch.shape[1])
                else:
                    in_dim_val = int(X_use.shape[1])

                seed_records_k5: list[dict[str, Any]] = []
                seed_records_k2: list[dict[str, Any]] = []
                seed_records_k10: list[dict[str, Any]] = []
                subgroup_seed_records: dict[str, list[dict[str, dict[str, float]]]] = {}
                raw_pred_acc = np.zeros(n_samples, dtype=float)
                iw5_pred_acc = np.zeros(n_samples, dtype=float)
                disc5_pred_acc = np.zeros(n_samples, dtype=float)
                flat5_pred_acc = np.zeros(n_samples, dtype=float)
                dro5_pred_acc = np.zeros(n_samples, dtype=float)
                loss_acc: dict[str, np.ndarray] = {
                    b: np.zeros(n_samples, dtype=float) for b in ("raw", "disc75", "flat90", "dro5", "iw")
                }
                n_clipped_tot = 0.0
                n_total_tot = 0.0
                zero_clamps: list[float] = []

                for s_idx, base_seed in enumerate(m_seeds):
                    raw_log = np.zeros(n_samples, dtype=float)
                    raw_sig = np.ones(n_samples, dtype=float)
                    iw2_log = np.zeros(n_samples, dtype=float)
                    iw5_log = np.zeros(n_samples, dtype=float)
                    iw10_log = np.zeros(n_samples, dtype=float)
                    flat90_log = np.zeros(n_samples, dtype=float)
                    dro5_log = np.zeros(n_samples, dtype=float)
                    qopt_k2_raw_log = np.zeros(n_samples, dtype=float)
                    qopt_k10_raw_log = np.zeros(n_samples, dtype=float)
                    evaluated = np.zeros(n_samples, dtype=bool)

                    for f in range(n_folds):
                        tr_idx = np.flatnonzero(folds != f)
                        te_idx = np.flatnonzero(folds == f)
                        if len(te_idx) == 0 or len(tr_idx) < 12:
                            continue

                        # Group-aware 3-fold inner OOF conformal residuals strictly inside outer train fold
                        oof_errs: list[float] = []
                        oof_sigs: list[float] = []
                        oof_preds_log: list[float] = []
                        oof_y_log: list[float] = []
                        oof_errs_k2: list[float] = []
                        oof_errs_k10: list[float] = []
                        if mname != "Dummy-GeoMean":
                            tr_cgrps = cgrps[tr_idx]
                            use_grp = len(set(tr_cgrps.tolist())) >= 3
                            for inf in range(3):
                                cal_mask = (np.abs(tr_cgrps) % 3 == inf) if use_grp else (np.arange(len(tr_idx)) % 3 == inf)
                                tr_sub_mask = ~cal_mask
                                s_tr = tr_idx[tr_sub_mask]
                                s_cal = tr_idx[cal_mask]
                                if len(s_tr) < 8 or len(s_cal) == 0:
                                    continue
                                if mname in neural_models:
                                    c_mu, c_sig = _train_gpu_eol(
                                        mname, X_use[s_tr], seq_arr[s_tr], y_log[s_tr],
                                        X_use[s_cal], seq_arr[s_cal], device=device, seed=base_seed + f * 30 + inf, epochs=n_epochs,
                                    )
                                else:
                                    c_mu = _predict_classical(
                                        mname, X_use[s_tr], X_dq[s_tr], X_ch[s_tr], cgrps[s_tr], y_log[s_tr],
                                        X_use[s_cal], X_dq[s_cal], X_ch[s_cal], seed=base_seed + f * 30 + inf, q_opt=0.1667,
                                    )
                                    c_sig = np.ones_like(c_mu)
                                    if is_qopt:
                                        c_mu_k2 = _predict_classical(
                                            mname, X_use[s_tr], X_dq[s_tr], X_ch[s_tr], cgrps[s_tr], y_log[s_tr],
                                            X_use[s_cal], X_dq[s_cal], X_ch[s_cal], seed=base_seed + 500 + f * 30 + inf, q_opt=1.0 / 3.0,
                                        )
                                        c_mu_k10 = _predict_classical(
                                            mname, X_use[s_tr], X_dq[s_tr], X_ch[s_tr], cgrps[s_tr], y_log[s_tr],
                                            X_use[s_cal], X_dq[s_cal], X_ch[s_cal], seed=base_seed + 1000 + f * 30 + inf, q_opt=1.0 / 11.0,
                                        )
                                        oof_errs_k2.extend((c_mu_k2 - y_log[s_cal]).tolist())
                                        oof_errs_k10.extend((c_mu_k10 - y_log[s_cal]).tolist())
                                oof_errs.extend((c_mu - y_log[s_cal]).tolist())
                                oof_sigs.extend(c_sig.tolist())
                                oof_preds_log.extend(c_mu.tolist())
                                oof_y_log.extend(y_log[s_cal].tolist())

                        # Outer fold fit
                        if mname in neural_models:
                            te_mu, te_sig = _train_gpu_eol(
                                mname, X_use[tr_idx], seq_arr[tr_idx], y_log[tr_idx],
                                X_use[te_idx], seq_arr[te_idx], device=device, seed=base_seed + 1000 + f, epochs=n_epochs,
                            )
                        else:
                            te_mu = _predict_classical(
                                mname, X_use[tr_idx], X_dq[tr_idx], X_ch[tr_idx], cgrps[tr_idx], y_log[tr_idx],
                                X_use[te_idx], X_dq[te_idx], X_ch[te_idx], seed=base_seed + 1000 + f, q_opt=0.1667,
                            )
                            te_sig = np.ones_like(te_mu)
                            if is_qopt:
                                qopt_k2_raw_log[te_idx] = _predict_classical(
                                    mname, X_use[tr_idx], X_dq[tr_idx], X_ch[tr_idx], cgrps[tr_idx], y_log[tr_idx],
                                    X_use[te_idx], X_dq[te_idx], X_ch[te_idx], seed=base_seed + 1500 + f, q_opt=1.0 / 3.0,
                                )
                                qopt_k10_raw_log[te_idx] = _predict_classical(
                                    mname, X_use[tr_idx], X_dq[tr_idx], X_ch[tr_idx], cgrps[tr_idx], y_log[tr_idx],
                                    X_use[te_idx], X_dq[te_idx], X_ch[te_idx], seed=base_seed + 2000 + f, q_opt=1.0 / 11.0,
                                )

                        raw_log[te_idx] = te_mu
                        raw_sig[te_idx] = te_sig
                        evaluated[te_idx] = True

                        scales_arg = oof_sigs if is_hetero else None
                        if oof_errs:
                            q_iw2 = core.iw_apcs_shift_from_residuals(oof_errs_k2 if is_qopt else oof_errs, scales_arg, kappa=2.0)
                            diag5 = core.iw_apcs_shift_with_diag(oof_errs, scales_arg, kappa=5.0)
                            q_iw5 = diag5["q_shift"]
                            n_clipped_tot += diag5["n_clipped"]
                            n_total_tot += diag5["n_total"]
                            zero_clamps.append(diag5["zero_clamp_triggered"])
                            q_iw10 = core.iw_apcs_shift_from_residuals(oof_errs_k10 if is_qopt else oof_errs, scales_arg, kappa=10.0)
                            std_scores = [(e / max(1e-4, sg)) if is_hetero else e for e, sg in zip(oof_errs, oof_sigs)]
                            q_flat90 = max(0.0, core.percentile_linear(std_scores, 90.0))
                            q_dro5 = core.direct_oof_risk_opt_shift(
                                oof_errs, scales_arg, kappa=5.0,
                                oof_preds_log=oof_preds_log, oof_y_log=oof_y_log,
                            )
                        else:
                            q_iw2 = q_iw5 = q_iw10 = q_flat90 = q_dro5 = 0.0

                        mu_k2 = qopt_k2_raw_log[te_idx] if is_qopt else te_mu
                        mu_k10 = qopt_k10_raw_log[te_idx] if is_qopt else te_mu
                        iw2_log[te_idx] = np.clip(mu_k2 - q_iw2 * te_sig, 2.0, 9.5)
                        iw5_log[te_idx] = np.clip(te_mu - q_iw5 * te_sig, 2.0, 9.5)
                        iw10_log[te_idx] = np.clip(mu_k10 - q_iw10 * te_sig, 2.0, 9.5)
                        flat90_log[te_idx] = np.clip(te_mu - q_flat90 * te_sig, 2.0, 9.5)
                        dro5_log[te_idx] = np.clip(te_mu - q_dro5 * te_sig, 2.0, 9.5)

                    ev = np.flatnonzero(evaluated)
                    raw_eol = np.exp(raw_log[ev])
                    disc75_eol = raw_eol * 0.75
                    flat90_eol = np.exp(flat90_log[ev])
                    dro5_eol = np.exp(dro5_log[ev])
                    iw2_eol = np.exp(iw2_log[ev])
                    iw5_eol = np.exp(iw5_log[ev])
                    iw10_eol = np.exp(iw10_log[ev])
                    tru_ev = y_eol[ev]
                    k_ev = is_knee[ev]

                    raw_pred_acc[ev] += raw_eol / len(m_seeds)
                    iw5_pred_acc[ev] += iw5_eol / len(m_seeds)
                    disc5_pred_acc[ev] += disc75_eol / len(m_seeds)
                    flat5_pred_acc[ev] += flat90_eol / len(m_seeds)
                    dro5_pred_acc[ev] += dro5_eol / len(m_seeds)

                    seed_eval = base_seed + 7000 + w0
                    mk5_raw = compute_metrics_v2(raw_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    mk5_d75 = compute_metrics_v2(disc75_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    mk5_f90 = compute_metrics_v2(flat90_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    mk5_dro = compute_metrics_v2(dro5_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    mk5_iw = compute_metrics_v2(iw5_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    seed_records_k5.append({"raw": mk5_raw, "disc75": mk5_d75, "flat90": mk5_f90, "dro5": mk5_dro, "iw": mk5_iw})
                    for bkey, mk_obj in (("raw", mk5_raw), ("disc75", mk5_d75), ("flat90", mk5_f90), ("dro5", mk5_dro), ("iw", mk5_iw)):
                        loss_acc[bkey][ev] += mk_obj["loss_vec"] / len(m_seeds)

                    r2_arr = np.exp(qopt_k2_raw_log[ev]) if is_qopt else raw_eol
                    mk2_raw = compute_metrics_v2(r2_arr, tru_ev, k_ev, kappa=2.0, seed=seed_eval)
                    mk2_iw = compute_metrics_v2(iw2_eol, tru_ev, k_ev, kappa=2.0, seed=seed_eval)
                    seed_records_k2.append({"raw": mk2_raw, "iw": mk2_iw})

                    r10_arr = np.exp(qopt_k10_raw_log[ev]) if is_qopt else raw_eol
                    mk10_raw = compute_metrics_v2(r10_arr, tru_ev, k_ev, kappa=10.0, seed=seed_eval)
                    mk10_iw = compute_metrics_v2(iw10_eol, tru_ev, k_ev, kappa=10.0, seed=seed_eval)
                    seed_records_k10.append({"raw": mk10_raw, "iw": mk10_iw})

                    # Per-seed subgroup evaluation (consistent with main_rows & Wilcoxon)
                    if w0 == 50 and lvl in ("L3_cross_temp", "L4_macro_chemistry", "L4_sub_chemistry"):
                        if lvl == "L3_cross_temp":
                            grp_arr = temp_bins_arr[ev]
                        elif lvl == "L4_macro_chemistry":
                            grp_arr = macro_chems[ev]
                        else:
                            grp_arr = sub_chems[ev]
                        for grp_val in sorted(set(grp_arr.tolist())):
                            gmask = grp_arr == grp_val
                            subgroup_seed_records.setdefault(grp_val, []).append({
                                "raw": compute_metrics_v2(raw_eol[gmask], tru_ev[gmask], k_ev[gmask], kappa=5.0, seed=seed_eval + 900),
                                "flat90": compute_metrics_v2(flat90_eol[gmask], tru_ev[gmask], k_ev[gmask], kappa=5.0, seed=seed_eval + 900),
                                "dro5": compute_metrics_v2(dro5_eol[gmask], tru_ev[gmask], k_ev[gmask], kappa=5.0, seed=seed_eval + 900),
                                "iw": compute_metrics_v2(iw5_eol[gmask], tru_ev[gmask], k_ev[gmask], kappa=5.0, seed=seed_eval + 900),
                            })
                        if lvl == "L4_sub_chemistry":
                            nz_mask = sub_chems[ev] != "Zn-ion"
                            subgroup_seed_records.setdefault("ALL_EXCL_ZN_ION", []).append({
                                "raw": compute_metrics_v2(raw_eol[nz_mask], tru_ev[nz_mask], k_ev[nz_mask], kappa=5.0, seed=seed_eval + 901),
                                "flat90": compute_metrics_v2(flat90_eol[nz_mask], tru_ev[nz_mask], k_ev[nz_mask], kappa=5.0, seed=seed_eval + 901),
                                "dro5": compute_metrics_v2(dro5_eol[nz_mask], tru_ev[nz_mask], k_ev[nz_mask], kappa=5.0, seed=seed_eval + 901),
                                "iw": compute_metrics_v2(iw5_eol[nz_mask], tru_ev[nz_mask], k_ev[nz_mask], kappa=5.0, seed=seed_eval + 901),
                            })

                # Aggregate Mean & Std across seeds
                def agg(recs, branch, metric, dec=2):
                    vals = [r[branch][metric] for r in recs]
                    return round(float(np.mean(vals)), dec), round(float(np.std(vals)), dec)

                rm_m, rm_s = agg(seed_records_k5, "raw", "mape", 2)
                rmed_m, _ = agg(seed_records_k5, "raw", "medape", 2)
                rrms_m, _ = agg(seed_records_k5, "raw", "rmsle", 4)
                racc_m, _ = agg(seed_records_k5, "raw", "acc15", 2)
                rov_m, _ = agg(seed_records_k5, "raw", "over25", 2)
                rcov_m, _ = agg(seed_records_k5, "raw", "emp_cov", 2)
                rloss_m, rloss_s = agg(seed_records_k5, "raw", "asym_loss", 4)
                rcvar_m, _ = agg(seed_records_k5, "raw", "cvar5", 4)

                d75_loss_m, _ = agg(seed_records_k5, "disc75", "asym_loss", 4)
                d75_ov_m, _ = agg(seed_records_k5, "disc75", "over25", 2)
                d75_cov_m, _ = agg(seed_records_k5, "disc75", "emp_cov", 2)
                d75_cvar_m, _ = agg(seed_records_k5, "disc75", "cvar5", 4)

                f90_m, _ = agg(seed_records_k5, "flat90", "mape", 2)
                f90_med_m, _ = agg(seed_records_k5, "flat90", "medape", 2)
                f90_loss_m, _ = agg(seed_records_k5, "flat90", "asym_loss", 4)
                f90_ov_m, _ = agg(seed_records_k5, "flat90", "over25", 2)
                f90_cov_m, _ = agg(seed_records_k5, "flat90", "emp_cov", 2)
                f90_cvar_m, _ = agg(seed_records_k5, "flat90", "cvar5", 4)

                dro_m, _ = agg(seed_records_k5, "dro5", "mape", 2)
                dro_med_m, _ = agg(seed_records_k5, "dro5", "medape", 2)
                dro_loss_m, _ = agg(seed_records_k5, "dro5", "asym_loss", 4)
                dro_ov_m, _ = agg(seed_records_k5, "dro5", "over25", 2)
                dro_cov_m, _ = agg(seed_records_k5, "dro5", "emp_cov", 2)
                dro_cvar_m, _ = agg(seed_records_k5, "dro5", "cvar5", 4)

                iw_m, _ = agg(seed_records_k5, "iw", "mape", 2)
                iw_med_m, _ = agg(seed_records_k5, "iw", "medape", 2)
                iw_rms_m, _ = agg(seed_records_k5, "iw", "rmsle", 4)
                iw_ov_m, _ = agg(seed_records_k5, "iw", "over25", 2)
                iw_kov_m, _ = agg(seed_records_k5, "iw", "knee_over25", 2)
                iw_cov_m, _ = agg(seed_records_k5, "iw", "emp_cov", 2)
                iw_loss_m, iw_loss_s = agg(seed_records_k5, "iw", "asym_loss", 4)
                iw_cvar_m, _ = agg(seed_records_k5, "iw", "cvar5", 4)

                k2_raw_l, _ = agg(seed_records_k2, "raw", "asym_loss", 4)
                k2_iw_l, _ = agg(seed_records_k2, "iw", "asym_loss", 4)
                k10_raw_l, _ = agg(seed_records_k10, "raw", "asym_loss", 4)
                k10_iw_l, _ = agg(seed_records_k10, "iw", "asym_loss", 4)

                main_rows.append({
                    "window_n0": w0, "eval_level": lvl, "model": mname, "input_dim": in_dim_val,
                    "seq_len": w0 if mname == "PatchTST-1D" else 0,
                    "n_evaluated": int(n_samples), "n_seeds": len(m_seeds),
                    "raw_mape": rm_m, "raw_mape_std": rm_s, "raw_medape": rmed_m, "raw_rmsle": rrms_m,
                    "raw_acc15": racc_m, "raw_over25": rov_m, "raw_emp_cov": rcov_m,
                    "raw_loss_k5": rloss_m, "raw_loss_k5_std": rloss_s, "raw_cvar5_k5": rcvar_m,
                    "disc75_over25": d75_ov_m, "disc75_emp_cov": d75_cov_m, "disc75_loss_k5": d75_loss_m, "disc75_cvar5_k5": d75_cvar_m,
                    "flat90_mape": f90_m, "flat90_medape": f90_med_m,
                    "flat90_over25": f90_ov_m, "flat90_emp_cov": f90_cov_m, "flat90_loss_k5": f90_loss_m, "flat90_cvar5_k5": f90_cvar_m,
                    "dro5_mape": dro_m, "dro5_medape": dro_med_m,
                    "dro5_over25": dro_ov_m, "dro5_emp_cov": dro_cov_m, "dro5_loss_k5": dro_loss_m, "dro5_cvar5_k5": dro_cvar_m,
                    "iw5_mape": iw_m, "iw5_medape": iw_med_m, "iw5_rmsle": iw_rms_m,
                    "iw5_over25": iw_ov_m, "iw5_knee_over25": iw_kov_m, "iw5_emp_cov": iw_cov_m,
                    "iw5_loss_k5": iw_loss_m, "iw5_loss_k5_std": iw_loss_s, "iw5_cvar5_k5": iw_cvar_m,
                    "iw_red_vs_raw_pct": round(100.0 * (rloss_m - iw_loss_m) / max(1e-9, rloss_m), 2),
                    "iw_red_vs_disc75_pct": round(100.0 * (d75_loss_m - iw_loss_m) / max(1e-9, d75_loss_m), 2),
                    "iw_red_vs_flat90_pct": round(100.0 * (f90_loss_m - iw_loss_m) / max(1e-9, f90_loss_m), 2),
                    "iw_red_vs_dro5_pct": round(100.0 * (dro_loss_m - iw_loss_m) / max(1e-9, dro_loss_m), 2),
                    "iw_clip_frac": round(n_clipped_tot / max(1.0, n_total_tot), 5) if n_total_tot > 0 else 0.0,
                    "iw_zero_clamp_frac": round(float(np.mean(zero_clamps)), 4) if zero_clamps else 0.0,
                    "raw_loss_k2": k2_raw_l, "iw2_loss_k2": k2_iw_l,
                    "raw_loss_k10": k10_raw_l, "iw10_loss_k10": k10_iw_l,
                })

                mean_cell_preds[mname] = {
                    "raw": raw_pred_acc, "iw5": iw5_pred_acc, "disc75": disc5_pred_acc,
                    "flat90": flat5_pred_acc, "dro5": dro5_pred_acc,
                }
                mean_cell_losses[mname] = loss_acc

                # Subgroup breakdown for L3_cross_temp, L4_macro_chemistry, L4_sub_chemistry at N0=50 (seed-averaged)
                if w0 == 50 and lvl in ("L3_cross_temp", "L4_macro_chemistry", "L4_sub_chemistry"):
                    grp_counts = (
                        temp_bins_arr if lvl == "L3_cross_temp"
                        else (macro_chems if lvl == "L4_macro_chemistry" else sub_chems)
                    )
                    for grp_val, recs in subgroup_seed_records.items():
                        n_grp = int(np.sum(sub_chems != "Zn-ion")) if grp_val == "ALL_EXCL_ZN_ION" else int(np.sum(grp_counts == grp_val))
                        chem_rows.append({
                            "level": lvl, "heldout_group": grp_val, "model": mname, "n_cells": n_grp,
                            "raw_mape": agg(recs, "raw", "mape", 2)[0],
                            "raw_medape": agg(recs, "raw", "medape", 2)[0],
                            "raw_rmsle": agg(recs, "raw", "rmsle", 4)[0],
                            "raw_over25": agg(recs, "raw", "over25", 2)[0],
                            "raw_loss_k5": agg(recs, "raw", "asym_loss", 4)[0],
                            "flat90_over25": agg(recs, "flat90", "over25", 2)[0],
                            "flat90_loss_k5": agg(recs, "flat90", "asym_loss", 4)[0],
                            "dro5_over25": agg(recs, "dro5", "over25", 2)[0],
                            "dro5_loss_k5": agg(recs, "dro5", "asym_loss", 4)[0],
                            "iw5_mape": agg(recs, "iw", "mape", 2)[0],
                            "iw5_medape": agg(recs, "iw", "medape", 2)[0],
                            "iw5_rmsle": agg(recs, "iw", "rmsle", 4)[0],
                            "iw5_over25": agg(recs, "iw", "over25", 2)[0],
                            "iw5_emp_cov": agg(recs, "iw", "emp_cov", 2)[0],
                            "iw5_loss_k5": agg(recs, "iw", "asym_loss", 4)[0],
                        })

            # Paired Wilcoxon tests + dataset-clustered bootstrap at N0=50 using exact seed-averaged loss vectors
            if w0 == 50:
                lvl_rows: list[dict[str, Any]] = []
                for m_ref in ("LightGBM-Point", "iTransformer-Tab", "MLP-Deep", "Chronos-Bolt-ForecastStats+DEM4+Ridge", "Mono-PhysNet"):
                    lv_iw = mean_cell_losses[m_ref]["iw"]
                    for bkey in ("raw", "disc75", "flat90", "dro5"):
                        lv_base = mean_cell_losses[m_ref][bkey]
                        diff_vec = lv_iw - lv_base
                        sd_diff = float(np.std(diff_vec, ddof=1)) if len(diff_vec) > 1 else 0.0
                        if np.all(diff_vec == 0.0):
                            cohen_d = 0.0
                            is_deg_sd = 0
                        elif sd_diff <= 1e-12:
                            cohen_d = float("nan")
                            is_deg_sd = 1
                        else:
                            cohen_d = float(np.mean(diff_vec) / sd_diff)
                            is_deg_sd = 0
                        p_less, p_greater, p_two = _safe_wilcoxon(lv_iw, lv_base)
                        c_win, c_lo, c_hi = _cluster_bootstrap_diff(lv_iw, lv_base, datasets_arr, n_boot=1000, seed=42)
                        lvl_rows.append({
                            "eval_level": lvl, "model": m_ref, "baseline": bkey,
                            "iw_mean_loss": round(float(np.mean(lv_iw)), 8),
                            "base_mean_loss": round(float(np.mean(lv_base)), 8),
                            "mean_diff": round(float(np.mean(diff_vec)), 8),
                            "wilcoxon_p_less": float(p_less),
                            "wilcoxon_p_greater": float(p_greater),
                            "wilcoxon_p_two_sided": float(p_two),
                            "holm_p_two_sided": float("nan"),
                            "cohen_d_paired": round(cohen_d, 8) if np.isfinite(cohen_d) else float("nan"),
                            "is_degenerate_sd": is_deg_sd,
                            "cluster_boot_win_pct": c_win,
                            "cluster_boot_diff_ci95_lo": c_lo,
                            "cluster_boot_diff_ci95_hi": c_hi,
                        })
                # Holm-Bonferroni correction across tests within each eval_level
                finite_idx = [i for i, r in enumerate(lvl_rows) if np.isfinite(r["wilcoxon_p_two_sided"])]
                m_tests = len(finite_idx)
                if m_tests > 0:
                    sorted_idx = sorted(finite_idx, key=lambda idx: lvl_rows[idx]["wilcoxon_p_two_sided"])
                    prev_adj = 0.0
                    for rank, idx in enumerate(sorted_idx):
                        adj = min(1.0, (m_tests - rank) * lvl_rows[idx]["wilcoxon_p_two_sided"])
                        adj = max(prev_adj, adj)
                        prev_adj = adj
                        lvl_rows[idx]["holm_p_two_sided"] = float(adj)
                wilcoxon_rows.extend(lvl_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(main_rows).to_csv(out_dir / "gpu_v2_eol_benchmark.csv", index=False)
    pd.DataFrame(chem_rows).to_csv(out_dir / "gpu_v2_chemistry_ood.csv", index=False)
    pd.DataFrame(wilcoxon_rows).to_csv(out_dir / "gpu_v2_wilcoxon.csv", index=False)
    print(f"\n[OK] Saved {out_dir / 'gpu_v2_eol_benchmark.csv'} ({len(main_rows)} rows), {out_dir / 'gpu_v2_chemistry_ood.csv'} ({len(chem_rows)} rows)")
    return {"n_eol_rows": len(main_rows), "n_chem_rows": len(chem_rows), "wilcoxon": wilcoxon_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulletproof v2 RTX 5060 GPU Benchmark")
    parser.add_argument("--pack", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "battery_audit_pack_v2.zlib"))
    parser.add_argument("--smoke-test", action="store_true", help="Run fast 30s smoke test into scratch/smoke_out")
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir) if args.out_dir else (
        Path(r"C:\Users\77331\.gemini\antigravity\brain\0d7dd5ad-3489-4219-9fc5-4e65b266c50e\scratch\smoke_out")
        if args.smoke_test else RESULTS_DIR
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GPU v2 Benchmark] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | smoke={args.smoke_test}", flush=True)

    pack = core.load_battery_pack(Path(args.pack))
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-mini", device_map=str(device), dtype=torch.float32)

    if args.smoke_test:
        mod_a = run_module_a_trajectory(
            pack, pipe, device, n0=50, horizon=64, seeds=[42, 102], epochs_a=3,
            eval_levels_a=("L1_cell_random",), out_dir=out_dir,
        )
        mod_b = run_module_b_ood(
            pack, pipe, device, windows=[50], epochs_override=3,
            eval_levels_override=("L1_cell_random", "L3_cross_temp", "L4_lodo_dataset"),
            seeds_override=[42, 102], out_dir=out_dir,
        )
    else:
        ep = args.epochs_override if args.epochs_override is not None else 180
        mod_a = run_module_a_trajectory(pack, pipe, device, n0=50, horizon=64, seeds=[42, 102, 202], epochs_a=ep, out_dir=out_dir)
        mod_b = run_module_b_ood(pack, pipe, device, windows=[30, 50, 100], epochs_override=ep, out_dir=out_dir)

    summary = {
        "pack_path": args.pack,
        "n_total_cells": len(pack["cells"]),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "module_a": mod_a,
        "module_b": mod_b,
    }
    (out_dir / "gpu_v2_benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] GPU v2 Benchmark completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
