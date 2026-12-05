#!/usr/bin/env python3
"""RTX 5060 GPU Benchmark & Physics Consistency Audit for Multi-Chemistry Battery Life Prediction.

Module A: Future SOH Trajectory Physical Consistency Audit (N0=50 -> H=64 cycles, 5-fold CV)
  - Chronos-Bolt-Mini (Zero-Shot GPU)
  - MLP-Seq (PyTorch GPU, unconstrained)
  - PatchTST-Seq (PyTorch GPU, unconstrained)
  - Mono-PhysNet-Traj (PyTorch GPU, hard monotonic dual-mechanism + non-negative residual)

Module B: 4-Level Zero-Leakage OOD EOL Prediction (9 Models x Plug-and-Play APCS Conformal Shield)
  - Levels: L1_cell_random, L2_cross_protocol, L3_cross_temp, L4_cross_chemistry
  - Models: Dummy-GeoMean, Ridge-DEM+Mech, LightGBM-Point, LightGBM-Quantile(q10),
            MLP-Deep, PatchTST-1D, iTransformer-Tab, Chronos-Bolt-ZeroShot, Mono-PhysNet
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
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CLUSTER_SCRIPTS = Path(r"D:\AntigravityWorkspace\auto-math-cluster\scripts")
if str(CLUSTER_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(CLUSTER_SCRIPTS))

import battery_cluster_core as core

EVAL_LEVELS = ("L1_cell_random", "L2_cross_protocol", "L3_cross_temp", "L4_cross_chemistry")


def set_all_seeds(seed: int = 20261203) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pack(pack_path: Path) -> dict[str, Any]:
    raw = json.loads(zlib.decompress(pack_path.read_bytes()).decode("utf-8"))
    for cell in raw["cells"]:
        cell["soh_curve"] = [v / 10000.0 for v in cell["soh_1e4"]]
    return raw


def _stable_bucket(key: str, n_buckets: int) -> int:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % n_buckets


def assign_folds(cells: list[dict[str, Any]], eval_level: str) -> tuple[np.ndarray, int]:
    if eval_level == "L1_cell_random":
        ordered = sorted(range(len(cells)), key=lambda i: (cells[i]["chemistry_group"], cells[i]["eol_official"], cells[i]["cell_id"]))
        folds = np.zeros(len(cells), dtype=int)
        for rank, idx in enumerate(ordered):
            folds[idx] = rank % 5
        return folds, 5

    if eval_level == "L2_cross_protocol":
        protos = sorted({c["protocol_key"] for c in cells})
        p_map = {p: _stable_bucket(p, min(6, max(3, len(protos)))) for p in protos}
        folds = np.array([p_map[c["protocol_key"]] for c in cells], dtype=int)
        return folds, int(folds.max() + 1)

    if eval_level == "L3_cross_temp":
        def tbin(t: float) -> int:
            if t <= 15.0:
                return 0
            if t >= 33.0:
                return 2
            return 1
        raw = [tbin(float(c["temp_C"])) for c in cells]
        uniq = sorted(set(raw))
        remap = {b: i for i, b in enumerate(uniq)}
        folds = np.array([remap[b] for b in raw], dtype=int)
        return folds, len(uniq)

    if eval_level == "L4_cross_chemistry":
        chems = sorted({c["chemistry_group"] for c in cells})
        c_map = {ch: i for i, ch in enumerate(chems)}
        folds = np.array([c_map[c["chemistry_group"]] for c in cells], dtype=int)
        return folds, len(chems)

    raise ValueError(eval_level)


def get_mech_priors(cell: dict[str, Any], w0: int, cache: dict[tuple[str, int], list[float]]) -> list[float]:
    key = (cell["cell_id"], w0)
    if key in cache:
        return cache[key]
    inv = core.invert_trajectory_mechanistic(cell["soh_curve"], n_win=w0, n_boot=0, seed=42)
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
# Neural Models (PyTorch GPU)
# ---------------------------------------------------------------------------
class MLPSeqNet(nn.Module):
    def __init__(self, in_dim: int, horizon: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Dropout(0.10),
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
        self.head = nn.Sequential(
            nn.Linear(self.n_patches * d_model + dem_dim, 128),
            nn.GELU(),
            nn.Linear(128, horizon),
        )

    def forward(self, seq: torch.Tensor, dem: torch.Tensor) -> torch.Tensor:
        b = seq.size(0)
        x = seq[:, : self.n_patches * self.patch_len].reshape(b, self.n_patches, self.patch_len)
        z = self.patch_proj(x) + self.pos_emb
        z = self.encoder(z).reshape(b, -1)
        return self.head(torch.cat([z, dem], dim=-1))


class MonoPhysNetTraj(nn.Module):
    """Hard monotonic dual-mechanism electrochemical base + non-negative residual trajectory net."""

    def __init__(self, dem_dim: int, n0: int = 50, horizon: int = 64) -> None:
        super().__init__()
        self.n0 = float(n0)
        self.horizon = horizon
        self.phys_head = nn.Sequential(
            nn.Linear(dem_dim + 1, 96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.GELU(),
            nn.Linear(64, 4),
        )
        self.res_head = nn.Sequential(
            nn.Linear(dem_dim + 1, 64),
            nn.GELU(),
            nn.Linear(64, horizon),
        )
        steps = torch.arange(1, horizon + 1, dtype=torch.float32)
        self.register_buffer("dsqrt", torch.sqrt(self.n0 + steps) - math.sqrt(self.n0))
        self.register_buffer("t_cur", (self.n0 + steps) / 1000.0)
        self.register_buffer("t_0", torch.tensor(self.n0 / 1000.0, dtype=torch.float32))

    def forward(self, s_end: torch.Tensor, dem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inp = torch.cat([s_end.unsqueeze(-1), dem], dim=-1)
        p = self.phys_head(inp)
        # Strict non-negative physical decay parameters
        a = 0.025 * F.softplus(p[:, 0:1])
        c = 0.040 * F.softplus(p[:, 1:2])
        d = 0.20 + 6.0 * torch.sigmoid(p[:, 2:3])
        s_anchor = s_end.unsqueeze(-1) - 0.01 * F.softplus(p[:, 3:4] - 2.0)

        exp_term = torch.exp(torch.clamp(d * self.t_cur.unsqueeze(0), max=10.0)) - torch.exp(d * self.t_0)
        s_phys = s_anchor - a * self.dsqrt.unsqueeze(0) - c * exp_term

        delta_res = 0.004 * F.softplus(self.res_head(inp) - 2.5)
        cum_res = torch.cumsum(delta_res, dim=-1)
        pred = s_phys - cum_res
        return pred, delta_res


class MLPDeepEOL(nn.Module):
    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.in_proj = nn.Linear(in_dim, 96)
        self.block1 = nn.Sequential(nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 96))
        self.block2 = nn.Sequential(nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.15), nn.Linear(96, 96))
        self.out = nn.Linear(96, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = h + self.block1(h)
        h = h + self.block2(h)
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
        self.head = nn.Sequential(
            nn.Linear(d_model + tab_dim, 64),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(64, 1),
        )

    def forward(self, seq: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        b = seq.size(0)
        x = seq[:, : self.n_patches * self.patch_len].reshape(b, self.n_patches, self.patch_len)
        z = self.encoder(self.proj(x) + self.pos).mean(dim=1)
        return self.head(torch.cat([z, tab], dim=-1)).squeeze(-1)


class iTransformerTabEOL(nn.Module):
    """Feature-as-Token Transformer across dimensionless electrochemical manifold channels."""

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
        z = self.encoder(tokens).mean(dim=1)
        return self.head(z).squeeze(-1)


class MonoPhysNetEOL(nn.Module):
    """Cross-chemistry feature-attention dual-rate decomposition network + heteroscedastic head."""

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
        # Dual-pathway aging rate decomposition: r_eff = r_diff + gate_knee * r_accel
        self.diff_rate_head = nn.Linear(d_model, 1)
        self.accel_gate_head = nn.Linear(d_model, 1)
        self.accel_rate_head = nn.Linear(d_model, 1)
        self.sigma_head = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor, anchor_log: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = x.unsqueeze(-1) * self.tok_w + self.tok_b
        z = self.norm(self.encoder(tokens).mean(dim=1))
        # Base diffusion rate (centered around ~0.0006/cyc -> log(0.2/0.0006)=5.8 via bias init)
        r_diff = 1e-3 * F.softplus(self.diff_rate_head(z) - 0.5).squeeze(-1) + 2e-5
        g_knee = torch.sigmoid(self.accel_gate_head(z)).squeeze(-1)
        r_accel = 2e-3 * F.softplus(self.accel_rate_head(z) - 1.5).squeeze(-1)
        r_eff = r_diff + g_knee * r_accel
        mu = math.log(0.20) - torch.log(r_eff)
        sigma = F.softplus(self.sigma_head(z)).squeeze(-1) + 0.08
        return mu, sigma


# ---------------------------------------------------------------------------
# Module A Execution
# ---------------------------------------------------------------------------
def audit_trajectory_physics(pred_traj: np.ndarray, last_hist: np.ndarray) -> dict[str, float]:
    # pred_traj: [N, H], last_hist: [N]
    full = np.concatenate([last_hist[:, None], pred_traj], axis=1)
    diffs = np.diff(full, axis=1)  # positive diff > 1e-4 means unphysical capacity rebound
    rebound_mask = diffs > 1e-4
    pvr_cell = 100.0 * float(np.mean(np.any(rebound_mask, axis=1)))
    pvr_step = 100.0 * float(np.mean(rebound_mask))
    running_min = np.minimum.accumulate(full, axis=1)
    max_rebound = float(np.max(full - running_min))
    mean_rebound = float(np.mean(np.max(full - running_min, axis=1)))
    return {
        "pvr_cell_pct": round(pvr_cell, 2),
        "pvr_step_pct": round(pvr_step, 2),
        "max_rebound": round(max_rebound, 5),
        "mean_rebound": round(mean_rebound, 5),
    }


def run_module_a_trajectory(
    pack: dict[str, Any],
    pipe: Any,
    device: torch.device,
    n0: int = 50,
    horizon: int = 64,
    tag: str = "tier1",
) -> dict[str, Any]:
    w_key = str(n0)
    eligible = [
        c for c in pack["cells"]
        if c["is_full_traj_valid"] == 1 and len(c["soh_curve"]) >= (n0 + horizon) and w_key in c["dem_by_w"]
    ]
    print(f"\n[Module A] Trajectory Audit N0={n0} -> H={horizon} | eligible full-traj cells={len(eligible)}", flush=True)
    if len(eligible) < 15:
        raise RuntimeError("Too few full-trajectory cells for Module A")

    folds, n_folds = assign_folds(eligible, "L1_cell_random")
    seq_in = np.array([c["soh_curve"][:n0] for c in eligible], dtype=np.float32)
    seq_tgt = np.array([c["soh_curve"][n0 : n0 + horizon] for c in eligible], dtype=np.float32)
    dem_arr = np.array([c["dem_by_w"][w_key] for c in eligible], dtype=np.float32)
    last_hist = seq_in[:, -1]

    # 1. Zero-shot Chronos-Bolt-Mini
    _, chronos_q50, _ = run_chronos_batch(pipe, [row.tolist() for row in seq_in], pred_len=horizon)

    preds_by_model: dict[str, np.ndarray] = {
        "Chronos-Bolt-Mini": chronos_q50.astype(np.float32),
        "MLP-Seq": np.zeros_like(seq_tgt),
        "PatchTST-Seq": np.zeros_like(seq_tgt),
        "Mono-PhysNet-Traj": np.zeros_like(seq_tgt),
    }

    for f in range(n_folds):
        tr = folds != f
        te = folds == f
        mu_d = dem_arr[tr].mean(axis=0, keepdims=True)
        sd_d = np.maximum(1e-5, dem_arr[tr].std(axis=0, keepdims=True))
        d_tr = torch.tensor(np.clip((dem_arr[tr] - mu_d) / sd_d, -8.0, 8.0), dtype=torch.float32, device=device)
        d_te = torch.tensor(np.clip((dem_arr[te] - mu_d) / sd_d, -8.0, 8.0), dtype=torch.float32, device=device)
        x_tr = torch.tensor(seq_in[tr], dtype=torch.float32, device=device)
        x_te = torch.tensor(seq_in[te], dtype=torch.float32, device=device)
        y_tr = torch.tensor(seq_tgt[tr], dtype=torch.float32, device=device)
        s_end_tr = x_tr[:, -1]
        s_end_te = x_te[:, -1]

        # MLP-Seq
        set_all_seeds(1000 + f)
        mlp = MLPSeqNet(n0 + dem_arr.shape[1], horizon).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=3e-3, weight_decay=1e-4)
        mlp.train()
        for _ in range(160):
            opt.zero_grad()
            loss = F.mse_loss(mlp(x_tr, d_tr), y_tr)
            loss.backward()
            opt.step()
        mlp.eval()
        with torch.no_grad():
            preds_by_model["MLP-Seq"][te] = mlp(x_te, d_te).cpu().numpy()

        # PatchTST-Seq
        set_all_seeds(2000 + f)
        ptst = PatchTSTSeqNet(n0, dem_arr.shape[1], horizon, patch_len=5).to(device)
        opt = torch.optim.AdamW(ptst.parameters(), lr=2.5e-3, weight_decay=1e-4)
        ptst.train()
        for _ in range(180):
            opt.zero_grad()
            loss = F.mse_loss(ptst(x_tr, d_tr), y_tr)
            loss.backward()
            opt.step()
        ptst.eval()
        with torch.no_grad():
            preds_by_model["PatchTST-Seq"][te] = ptst(x_te, d_te).cpu().numpy()

        # Mono-PhysNet-Traj
        set_all_seeds(3000 + f)
        mnet = MonoPhysNetTraj(dem_arr.shape[1], n0=n0, horizon=horizon).to(device)
        opt = torch.optim.AdamW(mnet.parameters(), lr=4e-3, weight_decay=1e-4)
        mnet.train()
        for _ in range(220):
            opt.zero_grad()
            yp, dres = mnet(s_end_tr, d_tr)
            loss = F.mse_loss(yp, y_tr) + 0.02 * torch.mean(dres)
            loss.backward()
            opt.step()
        mnet.eval()
        with torch.no_grad():
            yp_te, _ = mnet(s_end_te, d_te)
            preds_by_model["Mono-PhysNet-Traj"][te] = yp_te.cpu().numpy()

    rows = []
    for mname, pred in preds_by_model.items():
        rmse = float(np.sqrt(np.mean((pred - seq_tgt) ** 2)))
        mae = float(np.mean(np.abs(pred - seq_tgt)))
        phys = audit_trajectory_physics(pred, last_hist)
        row = {
            "model": mname,
            "n_cells": len(eligible),
            "n0": n0,
            "horizon": horizon,
            "traj_rmse": round(rmse, 5),
            "traj_mae": round(mae, 5),
        }
        row.update(phys)
        rows.append(row)
        print(f"  {mname:20s} | RMSE={rmse:.5f} | MAE={mae:.5f} | PVR-Cell={phys['pvr_cell_pct']:5.1f}% | PVR-Step={phys['pvr_step_pct']:5.2f}% | MaxReb={phys['max_rebound']:.4f}")

    df_a = pd.DataFrame(rows)
    df_a.to_csv(RESULTS_DIR / f"gpu_traj_audit_{tag}.csv", index=False)

    # Save representative trajectories for plotting (up to 6 diverse cells)
    seen_chem = set()
    examples = []
    for idx, c in enumerate(eligible):
        ch = c["chemistry_group"]
        if ch not in seen_chem or len(examples) < 6:
            seen_chem.add(ch)
            examples.append({
                "cell_id": c["cell_id"],
                "chemistry_group": ch,
                "dataset": c["dataset"],
                "hist_50": [round(float(v), 5) for v in seq_in[idx]],
                "true_64": [round(float(v), 5) for v in seq_tgt[idx]],
                "preds": {mn: [round(float(v), 5) for v in arr[idx]] for mn, arr in preds_by_model.items()},
            })
        if len(examples) >= 6:
            break

    return {"metrics": rows, "examples": examples}


# ---------------------------------------------------------------------------
# Module B Execution
# ---------------------------------------------------------------------------
def _fit_ridge_predict(X_tr: np.ndarray, y_log_tr: np.ndarray, X_te: np.ndarray, lam: float) -> np.ndarray:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(1e-5, X_tr.std(axis=0, keepdims=True))
    Z_tr = np.clip((X_tr - mu) / sd, -8.0, 8.0)
    Z_te = np.clip((X_te - mu) / sd, -8.0, 8.0)
    Z_tr_b = np.hstack([Z_tr, np.ones((Z_tr.shape[0], 1), dtype=float)])
    Z_te_b = np.hstack([Z_te, np.ones((Z_te.shape[0], 1), dtype=float)])
    reg = np.eye(Z_tr_b.shape[1]) * lam
    reg[-1, -1] = 1e-8
    w = np.linalg.solve(Z_tr_b.T @ Z_tr_b + reg, Z_tr_b.T @ y_log_tr)
    return np.clip(Z_te_b @ w, 2.3, 9.5)


def _train_gpu_point_or_phys(
    model_name: str,
    X_tr: np.ndarray,
    seq_tr: np.ndarray,
    anch_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seq_te: np.ndarray,
    anch_te: np.ndarray,
    device: torch.device,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train one neural baseline on full-batch GPU tensors; returns (mu_tr, sig_tr, mu_te, sig_te)."""
    set_all_seeds(seed)
    mu_x = X_tr.mean(axis=0, keepdims=True)
    sd_x = np.maximum(1e-5, X_tr.std(axis=0, keepdims=True))
    xt_tr = torch.tensor(np.clip((X_tr - mu_x) / sd_x, -8.0, 8.0), dtype=torch.float32, device=device)
    xt_te = torch.tensor(np.clip((X_te - mu_x) / sd_x, -8.0, 8.0), dtype=torch.float32, device=device)
    st_tr = torch.tensor(seq_tr, dtype=torch.float32, device=device)
    st_te = torch.tensor(seq_te, dtype=torch.float32, device=device)
    at_tr = torch.tensor(anch_tr, dtype=torch.float32, device=device)
    at_te = torch.tensor(anch_te, dtype=torch.float32, device=device)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=device)

    in_dim = X_tr.shape[1]
    if model_name == "MLP-Deep":
        net = MLPDeepEOL(in_dim).to(device)
        epochs, lr = 140, 4e-3
    elif model_name == "PatchTST-1D":
        net = PatchTSTEOL(seq_tr.shape[1], in_dim, patch_len=5).to(device)
        epochs, lr = 140, 3e-3
    elif model_name == "iTransformer-Tab":
        net = iTransformerTabEOL(in_dim).to(device)
        epochs, lr = 140, 3e-3
    elif model_name == "Mono-PhysNet":
        net = MonoPhysNetEOL(in_dim).to(device)
        epochs, lr = 180, 3.5e-3
    else:
        raise ValueError(model_name)

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    net.train()
    for _ in range(epochs):
        opt.zero_grad()
        if model_name == "PatchTST-1D":
            pred = net(st_tr, xt_tr)
            loss = F.mse_loss(pred, yt)
        elif model_name == "Mono-PhysNet":
            mu_p, sig_p = net(xt_tr, at_tr)
            # Clean heteroscedastic Gaussian NLL (calibration handled strictly by APCS)
            nll = 0.5 * torch.log(sig_p ** 2) + 0.5 * ((yt - mu_p) / sig_p) ** 2
            loss = torch.mean(nll)
        else:
            pred = net(xt_tr)
            loss = F.mse_loss(pred, yt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.step()
        sched.step()

    net.eval()
    with torch.no_grad():
        if model_name == "PatchTST-1D":
            m_tr = net(st_tr, xt_tr).cpu().numpy()
            m_te = net(st_te, xt_te).cpu().numpy()
            s_tr = np.ones_like(m_tr)
            s_te = np.ones_like(m_te)
        elif model_name == "Mono-PhysNet":
            mt, st = net(xt_tr, at_tr)
            me, se = net(xt_te, at_te)
            m_tr, s_tr = mt.cpu().numpy(), st.cpu().numpy()
            m_te, s_te = me.cpu().numpy(), se.cpu().numpy()
        else:
            m_tr = net(xt_tr).cpu().numpy()
            m_te = net(xt_te).cpu().numpy()
            s_tr = np.ones_like(m_tr)
            s_te = np.ones_like(m_te)

    return np.clip(m_tr, 2.3, 9.5), s_tr, np.clip(m_te, 2.3, 9.5), s_te


def _predict_tabular_model(
    model_name: str,
    X_tr: np.ndarray,
    X_ch_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    X_ch_te: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    if model_name == "Dummy-GeoMean":
        return np.full(len(X_te), float(np.mean(y_tr)), dtype=float)
    if model_name == "Ridge-DEM+Mech":
        return _fit_ridge_predict(X_tr, y_tr, X_te, lam=5.0)
    if model_name == "Chronos-Bolt-ZeroShot":
        return _fit_ridge_predict(X_ch_tr, y_tr, X_ch_te, lam=3.0)
    if model_name in ("LightGBM-Point", "LightGBM-Quantile(q10)"):
        min_child = max(3, min(8, len(X_tr) // 12))
        params: dict[str, Any] = {
            "n_estimators": 110,
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_child_samples": min_child,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "random_state": seed,
            "n_jobs": 4,
            "verbose": -1,
        }
        if model_name == "LightGBM-Quantile(q10)":
            params["objective"] = "quantile"
            params["alpha"] = 0.10
        reg = lgb.LGBMRegressor(**params)
        reg.fit(X_tr, y_tr)
        return np.clip(reg.predict(X_te), 2.3, 9.5)
    raise ValueError(model_name)


def compute_eval_metrics(
    pred_eol: np.ndarray,
    true_eol: np.ndarray,
    is_knee: np.ndarray,
    kappa: float = 5.0,
    seed: int = 42,
) -> dict[str, float]:
    rel = (pred_eol - true_eol) / np.maximum(1.0, true_eol)
    mape = 100.0 * float(np.mean(np.abs(rel)))
    acc15 = 100.0 * float(np.mean(np.abs(rel) <= 0.15))
    over25 = 100.0 * float(np.mean(pred_eol > 1.25 * true_eol))
    cov = 100.0 * float(np.mean(pred_eol <= true_eol * 1.0001))

    loss_vec = np.where(rel > 0.0, kappa * rel, -rel)
    asym_loss = float(np.mean(loss_vec))

    k_mask = is_knee == 1
    knee_over25 = 100.0 * float(np.mean(pred_eol[k_mask] > 1.25 * true_eol[k_mask])) if np.any(k_mask) else -1.0

    # Portfolio CVaR-5% across 1,000 bootstrap draws
    rng = np.random.default_rng(seed)
    ne = len(loss_vec)
    bsz = min(50, ne)
    draws = rng.integers(0, ne, size=(1000, bsz))
    port_losses = np.sort(loss_vec[draws].mean(axis=1))
    k5 = max(1, int(math.floor(0.05 * 1000)))
    cvar5 = float(np.mean(port_losses[-k5:]))
    return {
        "mape": round(mape, 2),
        "acc15": round(acc15, 2),
        "over25": round(over25, 2),
        "knee_over25": round(knee_over25, 2),
        "emp_cov": round(cov, 2),
        f"asym_loss_k{int(kappa)}": round(asym_loss, 4),
        f"cvar5_k{int(kappa)}": round(cvar5, 4),
    }


def run_module_b_ood(
    pack: dict[str, Any],
    pipe: Any,
    device: torch.device,
    windows: list[int],
    tag: str = "tier1",
) -> dict[str, Any]:
    mech_cache: dict[tuple[str, int], list[float]] = {}
    all_rows: list[dict[str, Any]] = []
    chem_rows: list[dict[str, Any]] = []

    models = [
        "Dummy-GeoMean",
        "Ridge-DEM+Mech",
        "LightGBM-Point",
        "LightGBM-Quantile(q10)",
        "MLP-Deep",
        "PatchTST-1D",
        "iTransformer-Tab",
        "Chronos-Bolt-ZeroShot",
        "Mono-PhysNet",
    ]
    neural_models = {"MLP-Deep", "PatchTST-1D", "iTransformer-Tab", "Mono-PhysNet"}

    for w0 in windows:
        w_key = str(w0)
        valid_cells = [
            c for c in pack["cells"]
            if c["is_eol_valid"] == 1 and int(c["eol_official"]) > w0 and w_key in c["dem_by_w"]
        ]
        print(f"\n[Module B] Window N0={w0} | valid_cells={len(valid_cells)}", flush=True)
        if len(valid_cells) < 20:
            continue

        seq_arr = np.array([c["soh_curve"][:w0] for c in valid_cells], dtype=np.float32)
        q10_c, q50_c, q90_c = run_chronos_batch(pipe, [r.tolist() for r in seq_arr], pred_len=64)
        # Extract strictly causal Zero-Shot Chronos-Bolt features + 4 operating condition priors
        x_chronos_list = []
        x_tab_list = []
        anch_list = []
        y_eol = np.array([float(c["eol_official"]) for c in valid_cells], dtype=float)
        y_log = np.log(np.maximum(10.0, y_eol))
        is_knee = np.array([int(c["has_knee"]) for c in valid_cells], dtype=int)
        chems = np.array([c["chemistry_group"] for c in valid_cells])

        for i, c in enumerate(valid_cells):
            dem = [float(v) for v in c["dem_by_w"][w_key]]
            pri = get_mech_priors(c, w0, mech_cache)
            x_tab_list.append(dem + pri)
            anch_list.append(pri[0])  # log(dual_eol) clamped

            q50_i = q50_c[i]
            spread_end = float(np.mean(q90_c[i, -8:] - q10_c[i, -8:]))
            drop_pred = float(seq_arr[i, -1] - q50_i[-1])
            slope_pred = float((q50_i[-1] - q50_i[0]) / 63.0)
            viol_steps = float(np.sum(np.diff(np.concatenate([[seq_arr[i, -1]], q50_i])) > 1e-4))
            # Last 4 entries in dem are temp_norm, chg_c_rate, dis_c_rate, v_span
            x_chronos_list.append([
                float(q50_i[-1]),
                drop_pred,
                slope_pred,
                spread_end,
                float(np.min(q50_i)),
                viol_steps,
                dem[-4], dem[-3], dem[-2], dem[-1],
            ])

        X_tab = np.array(x_tab_list, dtype=np.float32)
        X_ch = np.array(x_chronos_list, dtype=np.float32)
        anch_arr = np.array(anch_list, dtype=np.float32)
        n_samples = len(valid_cells)

        for lvl in EVAL_LEVELS:
            folds, n_folds = assign_folds(valid_cells, lvl)
            print(f"  Eval={lvl:20s} (folds={n_folds})", flush=True)

            for mname in models:
                raw_pred_log = np.zeros(n_samples, dtype=float)
                raw_sig = np.ones(n_samples, dtype=float)
                apcs_k5_log = np.zeros(n_samples, dtype=float)
                apcs_k10_log = np.zeros(n_samples, dtype=float)
                evaluated = np.zeros(n_samples, dtype=bool)

                for f in range(n_folds):
                    tr_mask = folds != f
                    te_mask = folds == f
                    tr_idx = np.flatnonzero(tr_mask)
                    te_idx = np.flatnonzero(te_mask)
                    if len(te_idx) == 0 or len(tr_idx) < 12:
                        continue

                    # 3-fold inner OOF conformal residuals inside training fold (zero leakage!)
                    oof_scores = []
                    if mname != "Dummy-GeoMean":
                        for inf in range(3):
                            sub_tr_m = (np.arange(len(tr_idx)) % 3) != inf
                            sub_cal_m = ~sub_tr_m
                            s_tr = tr_idx[sub_tr_m]
                            s_cal = tr_idx[sub_cal_m]
                            if len(s_tr) < 8 or len(s_cal) == 0:
                                continue
                            if mname in neural_models:
                                _, _, cal_mu, cal_sig = _train_gpu_point_or_phys(
                                    mname,
                                    X_tab[s_tr], seq_arr[s_tr], anch_arr[s_tr], y_log[s_tr],
                                    X_tab[s_cal], seq_arr[s_cal], anch_arr[s_cal],
                                    device=device, seed=5000 + f * 10 + inf,
                                )
                            else:
                                cal_mu = _predict_tabular_model(
                                    mname, X_tab[s_tr], X_ch[s_tr], y_log[s_tr], X_tab[s_cal], X_ch[s_cal], seed=5000 + f * 10 + inf
                                )
                                cal_sig = np.ones_like(cal_mu)
                            scores = (cal_mu - y_log[s_cal]) / np.maximum(1e-4, cal_sig)
                            oof_scores.extend(scores.tolist())

                    # Full outer fold fit
                    if mname in neural_models:
                        _, _, te_mu, te_sig = _train_gpu_point_or_phys(
                            mname,
                            X_tab[tr_idx], seq_arr[tr_idx], anch_arr[tr_idx], y_log[tr_idx],
                            X_tab[te_idx], seq_arr[te_idx], anch_arr[te_idx],
                            device=device, seed=6000 + f,
                        )
                    else:
                        te_mu = _predict_tabular_model(
                            mname, X_tab[tr_idx], X_ch[tr_idx], y_log[tr_idx], X_tab[te_idx], X_ch[te_idx], seed=6000 + f
                        )
                        te_sig = np.ones_like(te_mu)

                    raw_pred_log[te_idx] = te_mu
                    raw_sig[te_idx] = te_sig

                    if oof_scores:
                        # alpha = 0.10 => target quantile = max(0.90, kappa/(1+kappa))
                        q5 = max(0.0, float(np.percentile(oof_scores, 90.0)))
                        q10 = max(0.0, float(np.percentile(oof_scores, 100.0 * (10.0 / 11.0))))
                    else:
                        q5, q10 = 0.0, 0.0

                    apcs_k5_log[te_idx] = np.clip(te_mu - q5 * te_sig, 2.0, 9.5)
                    apcs_k10_log[te_idx] = np.clip(te_mu - q10 * te_sig, 2.0, 9.5)
                    evaluated[te_idx] = True

                ev = np.flatnonzero(evaluated)
                if len(ev) < 10:
                    continue

                raw_eol = np.exp(raw_pred_log[ev])
                apcs5_eol = np.exp(apcs_k5_log[ev])
                apcs10_eol = np.exp(apcs_k10_log[ev])
                tru_ev = y_eol[ev]
                k_ev = is_knee[ev]

                m_raw5 = compute_eval_metrics(raw_eol, tru_ev, k_ev, kappa=5.0, seed=7000 + w0)
                m_apcs5 = compute_eval_metrics(apcs5_eol, tru_ev, k_ev, kappa=5.0, seed=7000 + w0)
                m_raw10 = compute_eval_metrics(raw_eol, tru_ev, k_ev, kappa=10.0, seed=7000 + w0)
                m_apcs10 = compute_eval_metrics(apcs10_eol, tru_ev, k_ev, kappa=10.0, seed=7000 + w0)

                loss_red5 = (
                    round(100.0 * (m_raw5["asym_loss_k5"] - m_apcs5["asym_loss_k5"]) / m_raw5["asym_loss_k5"], 2)
                    if m_raw5["asym_loss_k5"] > 1e-9 else 0.0
                )
                cvar_red5 = (
                    round(100.0 * (m_raw5["cvar5_k5"] - m_apcs5["cvar5_k5"]) / m_raw5["cvar5_k5"], 2)
                    if m_raw5["cvar5_k5"] > 1e-9 else 0.0
                )
                loss_red10 = (
                    round(100.0 * (m_raw10["asym_loss_k10"] - m_apcs10["asym_loss_k10"]) / m_raw10["asym_loss_k10"], 2)
                    if m_raw10["asym_loss_k10"] > 1e-9 else 0.0
                )

                row = {
                    "window_n0": w0,
                    "eval_level": lvl,
                    "model": mname,
                    "n_evaluated": int(len(ev)),
                    "raw_mape": m_raw5["mape"],
                    "raw_acc15": m_raw5["acc15"],
                    "raw_over25": m_raw5["over25"],
                    "raw_knee_over25": m_raw5["knee_over25"],
                    "raw_emp_cov": m_raw5["emp_cov"],
                    "raw_loss_k5": m_raw5["asym_loss_k5"],
                    "raw_cvar5_k5": m_raw5["cvar5_k5"],
                    "apcs5_mape": m_apcs5["mape"],
                    "apcs5_acc15": m_apcs5["acc15"],
                    "apcs5_over25": m_apcs5["over25"],
                    "apcs5_knee_over25": m_apcs5["knee_over25"],
                    "apcs5_emp_cov": m_apcs5["emp_cov"],
                    "apcs5_loss_k5": m_apcs5["asym_loss_k5"],
                    "apcs5_cvar5_k5": m_apcs5["cvar5_k5"],
                    "loss_red_k5_pct": loss_red5,
                    "cvar5_red_k5_pct": cvar_red5,
                    "raw_loss_k10": m_raw10["asym_loss_k10"],
                    "apcs10_over25": m_apcs10["over25"],
                    "apcs10_emp_cov": m_apcs10["emp_cov"],
                    "apcs10_loss_k10": m_apcs10["asym_loss_k10"],
                    "loss_red_k10_pct": loss_red10,
                }
                all_rows.append(row)

                if lvl == "L4_cross_chemistry":
                    ev_chems = chems[ev]
                    for ch_name in sorted(set(ev_chems.tolist())):
                        cmask = ev_chems == ch_name
                        if np.sum(cmask) < 3:
                            continue
                        cm_r = compute_eval_metrics(raw_eol[cmask], tru_ev[cmask], k_ev[cmask], kappa=5.0, seed=8000 + w0)
                        cm_a = compute_eval_metrics(apcs5_eol[cmask], tru_ev[cmask], k_ev[cmask], kappa=5.0, seed=8000 + w0)
                        chem_rows.append({
                            "window_n0": w0,
                            "heldout_chemistry": ch_name,
                            "model": mname,
                            "n_cells": int(np.sum(cmask)),
                            "raw_mape": cm_r["mape"],
                            "raw_over25": cm_r["over25"],
                            "raw_loss_k5": cm_r["asym_loss_k5"],
                            "apcs5_mape": cm_a["mape"],
                            "apcs5_over25": cm_a["over25"],
                            "apcs5_emp_cov": cm_a["emp_cov"],
                            "apcs5_loss_k5": cm_a["asym_loss_k5"],
                        })

    df_b = pd.DataFrame(all_rows)
    df_ch = pd.DataFrame(chem_rows)
    df_b.to_csv(RESULTS_DIR / f"gpu_eol_benchmark_{tag}.csv", index=False)
    df_ch.to_csv(RESULTS_DIR / f"gpu_chemistry_ood_{tag}.csv", index=False)

    # Print concise highlights for N0=50
    sub50 = df_b[df_b["window_n0"] == 50] if len(df_b) else df_b
    if len(sub50):
        print("\n=== N0=50 SUMMARY (Selected L2 & L4 OOD) ===")
        for lvl in ("L2_cross_protocol", "L4_cross_chemistry"):
            s = sub50[sub50["eval_level"] == lvl]
            print(f"--- {lvl} ---")
            for _, r in s.iterrows():
                print(
                    f"  {r['model']:22s} | RawMAPE={r['raw_mape']:6.1f}% Over25={r['raw_over25']:5.1f}% Loss5={r['raw_loss_k5']:5.2f} "
                    f"|| APCS5: Over25={r['apcs5_over25']:5.1f}% Cov={r['apcs5_emp_cov']:5.1f}% Loss5={r['apcs5_loss_k5']:5.2f} (-{r['loss_red_k5_pct']:.1f}%)"
                )

    return {"eol_rows": all_rows, "chemistry_rows": chem_rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="RTX 5060 GPU Benchmark for Battery Physics Audit")
    parser.add_argument("--pack", type=str, default=str(PROJECT_ROOT / "data" / "processed" / "battery_audit_pack.zlib"))
    parser.add_argument("--tag", type=str, default="tier1")
    parser.add_argument("--windows", type=int, nargs="+", default=[30, 50, 100])
    parser.add_argument("--traj-window", type=int, default=50)
    args = parser.parse_args()

    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[GPU Benchmark] Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}) | pack={args.pack}")

    pack = load_pack(Path(args.pack))
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-mini", device_map=str(device), dtype=torch.float32)

    mod_a = run_module_a_trajectory(pack, pipe, device, n0=args.traj_window, horizon=64, tag=args.tag)
    mod_b = run_module_b_ood(pack, pipe, device, windows=args.windows, tag=args.tag)

    summary = {
        "tag": args.tag,
        "pack_path": args.pack,
        "n_total_cells": len(pack["cells"]),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "elapsed_seconds": round(time.time() - t0, 2),
        "module_a_trajectory_audit": mod_a["metrics"],
        "module_a_examples": mod_a["examples"],
    }
    (RESULTS_DIR / f"gpu_benchmark_summary_{args.tag}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[DONE] GPU Benchmark ({args.tag}) completed in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
