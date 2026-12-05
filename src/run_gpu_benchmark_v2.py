#!/usr/bin/env python3
"""Bulletproof v2 RTX 5060 GPU Benchmark & Audit Suite for Multi-Chemistry Battery Prognosis.

Key methodological upgrades addressing rigorous peer-review standards:
1. Unified full-trajectory knee definition (only is_full_traj_valid == 1 -> 578 knees; 555 w/ EOL).
2. Zero label leakage everywhere:
   - L1 uses pure md5(cell_id) hashing (never sorted by eol_official).
   - Mechanistic inversion priors explicitly receive prefix cell["soh_curve"][:w0].
   - Nested OOF conformal calibration strictly uses group-aware splits (cal_group_ids).
3. Exact Bayes Importance-Weighted Conformal Calibration (IW-APCS) for relative-error loss L_kappa:
   - Tau_kappa = kappa / (1 + kappa), evaluated alongside Fixed-Discount(0.75) and Flat-q90 baselines.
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
from sklearn.linear_model import ElasticNetCV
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

    raise ValueError(eval_level)


def get_mech_priors(cell: dict[str, Any], w0: int, cache: dict[tuple[str, int], list[float]]) -> list[float]:
    key = (cell["cell_id"], w0)
    if key in cache:
        return cache[key]
    # Explicitly slice prefix strictly up to observed cycle w0
    prefix = cell["soh_curve"][:w0]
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
        s0_fit = max(0.85, min(1.15, float(seq[0]) + a))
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
) -> dict[str, Any]:
    w_key = str(n0)
    eligible = [
        c for c in pack["cells"]
        if c["is_full_traj_valid"] == 1 and len(c["soh_curve"]) >= (n0 + horizon) and w_key in c["dem_by_w"]
    ]
    print(f"\n[Module A v2] N0={n0} -> H={horizon} | eligible={len(eligible)} | seeds={seeds}", flush=True)

    seq_in = np.array([c["soh_curve"][:n0] for c in eligible], dtype=np.float32)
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

    eval_levels_a = ("L1_cell_random", "L2_cross_protocol", "L4_macro_chemistry")
    all_rows = []
    examples_l1 = []
    stat_tests = []

    for lvl in eval_levels_a:
        folds, _, n_folds = assign_folds_and_cal_groups(eligible, lvl)
        print(f"  [Module A] Level={lvl} (folds={n_folds})", flush=True)

        # Store per-seed metrics
        per_seed_preds: dict[str, list[np.ndarray]] = {
            "MLP-Seq": [], "MLP-Seq+CumMin": [],
            "PatchTST-Seq": [], "PatchTST-Seq+CumMin": [],
            "Mono-PhysNet-Traj": [],
        }

        for s_idx, base_seed in enumerate(seeds):
            p_mlp = np.zeros_like(seq_tgt)
            p_ptst = np.zeros_like(seq_tgt)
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

                epochs_a = 180  # Strictly identical training epochs for all 3 neural networks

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

                # 3. Mono-PhysNet-Traj (identical epochs & same Seq+DEM input)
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
            per_seed_preds["PatchTST-Seq"].append(p_ptst)
            per_seed_preds["PatchTST-Seq+CumMin"].append(apply_cummin_projection(p_ptst, last_hist))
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
            })

        # Multi-seed models
        for mname, plist in per_seed_preds.items():
            rmses = [float(np.sqrt(np.mean((pa - seq_tgt) ** 2))) for pa in plist]
            maes = [float(np.mean(np.abs(pa - seq_tgt))) for pa in plist]
            # Average physics across seeds
            phys_list = [audit_trajectory_physics(pa, last_hist) for pa in plist]
            phys_avg = {k: round(float(np.mean([ph[k] for ph in phys_list])), 5 if "rebound" in k else 2) for k in phys_list[0]}
            all_rows.append({
                "eval_level": lvl, "model": mname, "n_cells": len(eligible), "n_seeds": len(seeds),
                "traj_rmse_mean": round(float(np.mean(rmses)), 5),
                "traj_rmse_std": round(float(np.std(rmses)), 5),
                "traj_mae_mean": round(float(np.mean(maes)), 5),
                "traj_mae_std": round(float(np.std(maes)), 5),
                **phys_avg,
            })

        # Paired Wilcoxon test comparing ensemble-mean Mono-PhysNet-Traj vs strongest post-hoc monotonic baselines
        mono_mean = np.mean(per_seed_preds["Mono-PhysNet-Traj"], axis=0)
        mlp_cum_mean = np.mean(per_seed_preds["MLP-Seq+CumMin"], axis=0)
        ptst_cum_mean = np.mean(per_seed_preds["PatchTST-Seq+CumMin"], axis=0)
        mae_mono_cell = np.mean(np.abs(mono_mean - seq_tgt), axis=1)
        for comp_name, comp_pred in [
            ("MLP-Seq+CumMin", mlp_cum_mean),
            ("PatchTST-Seq+CumMin", ptst_cum_mean),
            ("Chronos-Bolt+CumMin", chronos_cum),
            ("Chronos-Bolt+Isotonic", chronos_iso),
            ("M_dual-Extrap", mdual_traj),
        ]:
            mae_comp_cell = np.mean(np.abs(comp_pred - seq_tgt), axis=1)
            stat_w, p_val = wilcoxon(mae_mono_cell, mae_comp_cell, alternative="less")
            stat_tests.append({
                "eval_level": lvl,
                "comparison": f"Mono-PhysNet-Traj vs {comp_name} (cell MAE)",
                "mono_mean_mae": round(float(np.mean(mae_mono_cell)), 5),
                "comp_mean_mae": round(float(np.mean(mae_comp_cell)), 5),
                "wilcoxon_p": float(p_val),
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
                            "Mono-PhysNet-Traj": [round(float(v), 5) for v in per_seed_preds["Mono-PhysNet-Traj"][0][idx]],
                        },
                    })
                    if len(examples_l1) >= 6:
                        break

    pd.DataFrame(all_rows).to_csv(RESULTS_DIR / "gpu_v2_traj_audit.csv", index=False)
    print(f"  [OK] Saved gpu_v2_traj_audit.csv ({len(all_rows)} rows)", flush=True)
    return {"metrics": all_rows, "examples": examples_l1, "wilcoxon_tests": stat_tests, "gt_physics": gt_phys}


# ---------------------------------------------------------------------------
# Module B Execution (5-seed main, Uniform 180-epoch budget, Group-Aware IW-APCS)
# ---------------------------------------------------------------------------
def _fit_ridge_group_cv(
    X_tr: np.ndarray, y_log_tr: np.ndarray, cgrp_tr: np.ndarray, X_te: np.ndarray
) -> np.ndarray:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(1e-5, X_tr.std(axis=0, keepdims=True))
    Z_tr = np.hstack([np.clip((X_tr - mu) / sd, -8.0, 8.0), np.ones((len(X_tr), 1))])
    Z_te = np.hstack([np.clip((X_te - mu) / sd, -8.0, 8.0), np.ones((len(X_te), 1))])
    use_g = len(set(cgrp_tr.tolist())) >= 4
    best_lam, best_mse = 2.5, 1e30
    for lam in (0.05, 0.5, 2.5, 12.0, 50.0):
        sq, cnt = 0.0, 0
        for inf in range(4):
            mask_val = (np.abs(cgrp_tr) % 4 == inf) if use_g else (np.arange(len(X_tr)) % 4 == inf)
            mask_tr = ~mask_val
            if np.sum(mask_tr) < 5 or np.sum(mask_val) == 0:
                continue
            reg = np.eye(Z_tr.shape[1]) * lam
            reg[-1, -1] = 1e-8
            w = np.linalg.solve(Z_tr[mask_tr].T @ Z_tr[mask_tr] + reg, Z_tr[mask_tr].T @ y_log_tr[mask_tr])
            err = np.clip(Z_tr[mask_val] @ w, 2.3, 9.5) - y_log_tr[mask_val]
            sq += float(np.sum(err ** 2))
            cnt += len(err)
        if cnt > 0 and sq / cnt < best_mse:
            best_mse, best_lam = sq / cnt, lam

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
    epochs = 180  # Identical epochs across ALL neural baselines!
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
        mu = X_dq_tr.mean(axis=0, keepdims=True)
        sd = np.maximum(1e-5, X_dq_tr.std(axis=0, keepdims=True))
        Ztr = np.clip((X_dq_tr - mu) / sd, -8.0, 8.0)
        Zte = np.clip((X_dq_te - mu) / sd, -8.0, 8.0)
        en = ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=3, max_iter=2000, random_state=seed)
        en.fit(Ztr, y_tr)
        return np.clip(en.predict(Zte), 2.3, 9.5)
    if model_name in ("Ridge-DEM+Mech", "Ridge (ScaleFree)"):
        return _fit_ridge_group_cv(X_tr, y_tr, cgrp_tr, X_te)
    if model_name == "Chronos-Bolt-ZS":
        return _fit_ridge_group_cv(X_ch_tr, y_tr, cgrp_tr, X_ch_te)
    if model_name in ("LightGBM-Point", "LightGBM-Q(opt)"):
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
        if model_name == "LightGBM-Q(opt)":
            params["objective"] = "quantile"
            params["alpha"] = q_opt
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


def run_module_b_ood(
    pack: dict[str, Any],
    pipe: Any,
    device: torch.device,
    windows: list[int] = [30, 50, 100],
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
        "LightGBM-Q(opt)",
        "MLP-Deep",
        "PatchTST-1D",
        "iTransformer-Tab",
        "Chronos-Bolt-ZS",
        "Mono-PhysNet",
        "Mono-PhysNet (ScaleFree)",
    ]

    main_rows: list[dict[str, Any]] = []
    chem_rows: list[dict[str, Any]] = []
    wilcoxon_rows: list[dict[str, Any]] = []

    for w0 in windows:
        w_key = str(w0)
        valid_cells = [
            c for c in pack["cells"]
            if c["is_eol_valid"] == 1 and int(c["eol_official"]) > w0 and w_key in c["dem_by_w"]
        ]
        # N0=50 runs 5 seeds across all 5 evaluation levels; N0=30/100 run 3 seeds across key levels
        if w0 == 50:
            seeds = [42, 102, 202, 302, 402]
            eval_levels = ("L1_cell_random", "L2_cross_protocol", "L3_cross_temp", "L4_macro_chemistry", "L4_sub_chemistry")
        else:
            seeds = [42, 102, 202]
            eval_levels = ("L1_cell_random", "L2_cross_protocol", "L3_cross_temp", "L4_macro_chemistry")

        print(f"\n[Module B v2] Window N0={w0} | valid={len(valid_cells)} | seeds={len(seeds)} | levels={len(eval_levels)}", flush=True)

        seq_arr = np.array([c["soh_curve"][:w0] for c in valid_cells], dtype=np.float32)
        q10_c, q50_c, q90_c = run_chronos_batch(pipe, [r.tolist() for r in seq_arr], pred_len=64)

        x_tab_list, x_sf_list, x_dq_list, x_ch_list = [], [], [], []
        y_eol = np.array([float(c["eol_official"]) for c in valid_cells], dtype=float)
        y_log = np.log(np.maximum(10.0, y_eol))
        # Unified knee definition: only full trajectories have confirmed Bacon-Watts knees
        is_knee = np.array([int(c["has_knee"]) if c["is_full_traj_valid"] == 1 else 0 for c in valid_cells], dtype=int)
        sub_chems = np.array([c["chemistry_group"] for c in valid_cells])
        macro_chems = np.array([MACRO_MAP.get(c["chemistry_group"], c["chemistry_group"]) for c in valid_cells])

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

            # Store seed-averaged per-cell predictions at N0=50 for paired Wilcoxon tests
            mean_cell_preds: dict[str, dict[str, np.ndarray]] = {}

            for mname in all_models:
                # Classical deterministic models (Dummy, Ridge, Severson, Chronos) run once; LightGBM & Neural run all seeds
                m_seeds = [seeds[0]] if mname in ("Dummy-GeoMean", "Severson-ElasticNet", "Ridge-DEM+Mech", "Ridge (ScaleFree)", "Chronos-Bolt-ZS") else seeds
                X_use = X_sf if "ScaleFree" in mname else X_tab
                is_hetero = "Mono-PhysNet" in mname

                seed_records_k5: list[dict[str, Any]] = []
                seed_records_k2: list[dict[str, Any]] = []
                seed_records_k10: list[dict[str, Any]] = []
                raw_pred_acc = np.zeros(n_samples, dtype=float)
                iw5_pred_acc = np.zeros(n_samples, dtype=float)
                disc5_pred_acc = np.zeros(n_samples, dtype=float)
                flat5_pred_acc = np.zeros(n_samples, dtype=float)

                for s_idx, base_seed in enumerate(m_seeds):
                    raw_log = np.zeros(n_samples, dtype=float)
                    raw_sig = np.ones(n_samples, dtype=float)
                    iw2_log = np.zeros(n_samples, dtype=float)
                    iw5_log = np.zeros(n_samples, dtype=float)
                    iw10_log = np.zeros(n_samples, dtype=float)
                    flat90_log = np.zeros(n_samples, dtype=float)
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
                                        X_use[s_cal], seq_arr[s_cal], device=device, seed=base_seed + f * 30 + inf,
                                    )
                                else:
                                    c_mu = _predict_classical(
                                        mname, X_use[s_tr], X_dq[s_tr], X_ch[s_tr], cgrps[s_tr], y_log[s_tr],
                                        X_use[s_cal], X_dq[s_cal], X_ch[s_cal], seed=base_seed + f * 30 + inf, q_opt=0.1667,
                                    )
                                    c_sig = np.ones_like(c_mu)
                                oof_errs.extend((c_mu - y_log[s_cal]).tolist())
                                oof_sigs.extend(c_sig.tolist())

                        # Outer fold fit
                        if mname in neural_models:
                            te_mu, te_sig = _train_gpu_eol(
                                mname, X_use[tr_idx], seq_arr[tr_idx], y_log[tr_idx],
                                X_use[te_idx], seq_arr[te_idx], device=device, seed=base_seed + 1000 + f,
                            )
                        else:
                            te_mu = _predict_classical(
                                mname, X_use[tr_idx], X_dq[tr_idx], X_ch[tr_idx], cgrps[tr_idx], y_log[tr_idx],
                                X_use[te_idx], X_dq[te_idx], X_ch[te_idx], seed=base_seed + 1000 + f, q_opt=0.1667,
                            )
                            te_sig = np.ones_like(te_mu)
                            if mname == "LightGBM-Q(opt)":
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
                            q_iw2 = core.iw_apcs_shift_from_residuals(oof_errs, scales_arg, kappa=2.0)
                            q_iw5 = core.iw_apcs_shift_from_residuals(oof_errs, scales_arg, kappa=5.0)
                            q_iw10 = core.iw_apcs_shift_from_residuals(oof_errs, scales_arg, kappa=10.0)
                            std_scores = [(e / max(1e-4, sg)) if is_hetero else e for e, sg in zip(oof_errs, oof_sigs)]
                            q_flat90 = max(0.0, core.percentile_linear(std_scores, 90.0))
                        else:
                            q_iw2 = q_iw5 = q_iw10 = q_flat90 = 0.0

                        iw2_log[te_idx] = np.clip(te_mu - q_iw2 * te_sig, 2.0, 9.5)
                        iw5_log[te_idx] = np.clip(te_mu - q_iw5 * te_sig, 2.0, 9.5)
                        iw10_log[te_idx] = np.clip(te_mu - q_iw10 * te_sig, 2.0, 9.5)
                        flat90_log[te_idx] = np.clip(te_mu - q_flat90 * te_sig, 2.0, 9.5)

                    ev = np.flatnonzero(evaluated)
                    raw_eol = np.exp(raw_log[ev])
                    disc75_eol = raw_eol * 0.75
                    flat90_eol = np.exp(flat90_log[ev])
                    iw2_eol = np.exp(iw2_log[ev])
                    iw5_eol = np.exp(iw5_log[ev])
                    iw10_eol = np.exp(iw10_log[ev])
                    tru_ev = y_eol[ev]
                    k_ev = is_knee[ev]

                    raw_pred_acc[ev] += raw_eol / len(m_seeds)
                    iw5_pred_acc[ev] += iw5_eol / len(m_seeds)
                    disc5_pred_acc[ev] += disc75_eol / len(m_seeds)
                    flat5_pred_acc[ev] += flat90_eol / len(m_seeds)

                    seed_eval = base_seed + 7000 + w0
                    mk5_raw = compute_metrics_v2(raw_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    mk5_d75 = compute_metrics_v2(disc75_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    mk5_f90 = compute_metrics_v2(flat90_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    mk5_iw = compute_metrics_v2(iw5_eol, tru_ev, k_ev, kappa=5.0, seed=seed_eval)
                    seed_records_k5.append({"raw": mk5_raw, "disc75": mk5_d75, "flat90": mk5_f90, "iw": mk5_iw})

                    r2_arr = np.exp(qopt_k2_raw_log[ev]) if mname == "LightGBM-Q(opt)" else raw_eol
                    mk2_raw = compute_metrics_v2(r2_arr, tru_ev, k_ev, kappa=2.0, seed=seed_eval)
                    mk2_iw = compute_metrics_v2(iw2_eol, tru_ev, k_ev, kappa=2.0, seed=seed_eval)
                    seed_records_k2.append({"raw": mk2_raw, "iw": mk2_iw})

                    r10_arr = np.exp(qopt_k10_raw_log[ev]) if mname == "LightGBM-Q(opt)" else raw_eol
                    mk10_raw = compute_metrics_v2(r10_arr, tru_ev, k_ev, kappa=10.0, seed=seed_eval)
                    mk10_iw = compute_metrics_v2(iw10_eol, tru_ev, k_ev, kappa=10.0, seed=seed_eval)
                    seed_records_k10.append({"raw": mk10_raw, "iw": mk10_iw})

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

                f90_loss_m, _ = agg(seed_records_k5, "flat90", "asym_loss", 4)
                f90_ov_m, _ = agg(seed_records_k5, "flat90", "over25", 2)
                f90_cov_m, _ = agg(seed_records_k5, "flat90", "emp_cov", 2)
                f90_cvar_m, _ = agg(seed_records_k5, "flat90", "cvar5", 4)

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
                    "window_n0": w0, "eval_level": lvl, "model": mname,
                    "n_evaluated": int(n_samples), "n_seeds": len(m_seeds),
                    "raw_mape": rm_m, "raw_mape_std": rm_s, "raw_medape": rmed_m, "raw_rmsle": rrms_m,
                    "raw_acc15": racc_m, "raw_over25": rov_m, "raw_emp_cov": rcov_m,
                    "raw_loss_k5": rloss_m, "raw_loss_k5_std": rloss_s, "raw_cvar5_k5": rcvar_m,
                    "disc75_over25": d75_ov_m, "disc75_emp_cov": d75_cov_m, "disc75_loss_k5": d75_loss_m, "disc75_cvar5_k5": d75_cvar_m,
                    "flat90_over25": f90_ov_m, "flat90_emp_cov": f90_cov_m, "flat90_loss_k5": f90_loss_m, "flat90_cvar5_k5": f90_cvar_m,
                    "iw5_mape": iw_m, "iw5_medape": iw_med_m, "iw5_rmsle": iw_rms_m,
                    "iw5_over25": iw_ov_m, "iw5_knee_over25": iw_kov_m, "iw5_emp_cov": iw_cov_m,
                    "iw5_loss_k5": iw_loss_m, "iw5_loss_k5_std": iw_loss_s, "iw5_cvar5_k5": iw_cvar_m,
                    "iw_red_vs_raw_pct": round(100.0 * (rloss_m - iw_loss_m) / max(1e-9, rloss_m), 2),
                    "iw_red_vs_disc75_pct": round(100.0 * (d75_loss_m - iw_loss_m) / max(1e-9, d75_loss_m), 2),
                    "raw_loss_k2": k2_raw_l, "iw2_loss_k2": k2_iw_l,
                    "raw_loss_k10": k10_raw_l, "iw10_loss_k10": k10_iw_l,
                })

                mean_cell_preds[mname] = {
                    "raw": raw_pred_acc, "iw5": iw5_pred_acc, "disc75": disc5_pred_acc, "flat90": flat5_pred_acc
                }

                # Subgroup breakdown for L4 levels at N0=50
                if w0 == 50 and lvl in ("L4_macro_chemistry", "L4_sub_chemistry"):
                    grp_arr = macro_chems if lvl == "L4_macro_chemistry" else sub_chems
                    for grp_val in sorted(set(grp_arr.tolist())):
                        gmask = grp_arr == grp_val
                        mg_r = compute_metrics_v2(raw_pred_acc[gmask], y_eol[gmask], is_knee[gmask], kappa=5.0, seed=9000)
                        mg_iw = compute_metrics_v2(iw5_pred_acc[gmask], y_eol[gmask], is_knee[gmask], kappa=5.0, seed=9000)
                        chem_rows.append({
                            "level": lvl, "heldout_group": grp_val, "model": mname, "n_cells": int(np.sum(gmask)),
                            "raw_mape": round(mg_r["mape"], 2), "raw_medape": round(mg_r["medape"], 2),
                            "raw_rmsle": round(mg_r["rmsle"], 4), "raw_over25": round(mg_r["over25"], 2),
                            "raw_loss_k5": round(mg_r["asym_loss"], 4),
                            "iw5_mape": round(mg_iw["mape"], 2), "iw5_medape": round(mg_iw["medape"], 2),
                            "iw5_rmsle": round(mg_iw["rmsle"], 4), "iw5_over25": round(mg_iw["over25"], 2),
                            "iw5_emp_cov": round(mg_iw["emp_cov"], 2), "iw5_loss_k5": round(mg_iw["asym_loss"], 4),
                        })

                    # Explicit Excl. Zn-ion honest aggregate under L4_sub_chemistry
                    if lvl == "L4_sub_chemistry":
                        nz_mask = sub_chems != "Zn-ion"
                        mnz_r = compute_metrics_v2(raw_pred_acc[nz_mask], y_eol[nz_mask], is_knee[nz_mask], kappa=5.0, seed=9001)
                        mnz_iw = compute_metrics_v2(iw5_pred_acc[nz_mask], y_eol[nz_mask], is_knee[nz_mask], kappa=5.0, seed=9001)
                        chem_rows.append({
                            "level": lvl, "heldout_group": "ALL_EXCL_ZN_ION", "model": mname, "n_cells": int(np.sum(nz_mask)),
                            "raw_mape": round(mnz_r["mape"], 2), "raw_medape": round(mnz_r["medape"], 2),
                            "raw_rmsle": round(mnz_r["rmsle"], 4), "raw_over25": round(mnz_r["over25"], 2),
                            "raw_loss_k5": round(mnz_r["asym_loss"], 4),
                            "iw5_mape": round(mnz_iw["mape"], 2), "iw5_medape": round(mnz_iw["medape"], 2),
                            "iw5_rmsle": round(mnz_iw["rmsle"], 4), "iw5_over25": round(mnz_iw["over25"], 2),
                            "iw5_emp_cov": round(mnz_iw["emp_cov"], 2), "iw5_loss_k5": round(mnz_iw["asym_loss"], 4),
                        })

            # Paired Wilcoxon tests at N0=50 across models & calibration wrappers
            if w0 == 50:
                for m_ref in ("LightGBM-Point", "iTransformer-Tab", "MLP-Deep", "Chronos-Bolt-ZS", "Mono-PhysNet"):
                    p_obj = mean_cell_preds[m_ref]
                    lv_raw = compute_metrics_v2(p_obj["raw"], y_eol, is_knee, kappa=5.0, seed=1)["loss_vec"]
                    lv_d75 = compute_metrics_v2(p_obj["disc75"], y_eol, is_knee, kappa=5.0, seed=1)["loss_vec"]
                    lv_iw = compute_metrics_v2(p_obj["iw5"], y_eol, is_knee, kappa=5.0, seed=1)["loss_vec"]
                    _, p_raw = wilcoxon(lv_iw, lv_raw, alternative="less")
                    _, p_d75 = wilcoxon(lv_iw, lv_d75, alternative="less")
                    wilcoxon_rows.append({
                        "eval_level": lvl, "model": m_ref,
                        "iw_vs_raw_p": float(p_raw), "iw_vs_disc75_p": float(p_d75),
                    })

    pd.DataFrame(main_rows).to_csv(RESULTS_DIR / "gpu_v2_eol_benchmark.csv", index=False)
    pd.DataFrame(chem_rows).to_csv(RESULTS_DIR / "gpu_v2_chemistry_ood.csv", index=False)
    pd.DataFrame(wilcoxon_rows).to_csv(RESULTS_DIR / "gpu_v2_wilcoxon.csv", index=False)
    print(f"\n[OK] Saved gpu_v2_eol_benchmark.csv ({len(main_rows)} rows), gpu_v2_chemistry_ood.csv ({len(chem_rows)} rows)")
    return {"n_eol_rows": len(main_rows), "n_chem_rows": len(chem_rows), "wilcoxon": wilcoxon_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulletproof v2 RTX 5060 GPU Benchmark")
    parser.add_argument("--pack", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "battery_audit_pack_v2.zlib"))
    args = parser.parse_args()

    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GPU v2 Benchmark] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    pack = core.load_battery_pack(Path(args.pack))
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-mini", device_map=str(device), dtype=torch.float32)

    mod_a = run_module_a_trajectory(pack, pipe, device, n0=50, horizon=64, seeds=[42, 102, 202])
    mod_b = run_module_b_ood(pack, pipe, device, windows=[30, 50, 100])

    summary = {
        "pack_path": args.pack,
        "n_total_cells": len(pack["cells"]),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "module_a": mod_a,
        "module_b": mod_b,
    }
    (RESULTS_DIR / "gpu_v2_benchmark_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] GPU v2 Benchmark completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
