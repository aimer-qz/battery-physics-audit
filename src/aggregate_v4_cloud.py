#!/usr/bin/env python3
"""Aggregate Wave 4 dual-node Exact Bayes IW-APCS shards (Part 1 + Part 2 -> unified 400 shards)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

CLUSTER_RES = Path(r"D:\AntigravityWorkspace\auto-math-cluster\results")
OUT_RES = Path(r"D:\AntigravityWorkspace\battery-physics-audit\results")
OUT_RES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    part_dirs = [
        ("part1", 0, CLUSTER_RES / "track_a_battery_iw_apcs_part1_v4"),
        ("part2", 200, CLUSTER_RES / "track_b_battery_iw_apcs_part2_v4"),
        ("part3", 300, CLUSTER_RES / "track_a_battery_iw_apcs_part3_v4"),
    ]
    rows: list[dict[str, Any]] = []
    seen_cfg: set[tuple[str, int, str, float]] = set()
    unique_global_shards: set[int] = set()
    part_unique_shards: dict[str, set[int]] = {"part1": set(), "part2": set(), "part3": set()}
    workers: dict[str, int] = {}
    engines: dict[str, int] = {}

    for tag, default_offset, d in part_dirs:
        if not d.exists():
            continue
        files = sorted(d.glob("shard_*.json"))
        for fp in files:
            obj = json.loads(fp.read_text(encoding="utf-8"))
            offset = int(obj.get("shard_offset_global", default_offset))
            stem_head = fp.stem.split("__")[0]
            try:
                local_idx = int(stem_head.replace("shard_", ""))
            except ValueError:
                local_idx = -1
            if local_idx >= 0:
                gid = offset + local_idx
                unique_global_shards.add(gid)
                part_unique_shards[tag].add(gid)

            eng = str(obj.get("engine", "unknown"))
            engines[eng] = engines.get(eng, 0) + 1
            wname = fp.stem.split("__")[-1] if "__" in fp.stem else "unknown"
            workers[wname] = workers.get(wname, 0) + 1
            for rec in obj.get("records", []):
                ckey = (str(rec["eval_level"]), int(rec["window_n0"]), str(rec["ablation"]), float(rec["kappa"]))
                if ckey not in seen_cfg:
                    seen_cfg.add(ckey)
                    rows.append(rec)

    shards_p1 = len(part_unique_shards["part1"])
    shards_p2 = len(part_unique_shards["part2"])
    shards_p3 = len(part_unique_shards["part3"])
    shards_done_unique = len(unique_global_shards)

    df = pd.DataFrame(rows)
    if df.empty:
        print("[WARN] No Wave 4 records found yet.")
        return

    df.to_csv(OUT_RES / "cloud_v4_iw_apcs_records.csv", index=False)

    by_kappa = []
    for k, grp in df.groupby("kappa"):
        by_kappa.append({
            "kappa": float(k),
            "n_configs": int(len(grp)),
            "iw_q_shift_mean": round(float(grp["iw_q_shift_avg"].mean()), 4),
            "flat90_q_shift_mean": round(float(grp["flat90_q_shift_avg"].mean()), 4),
            "raw_over25_mean": round(float(grp["raw_over25"].mean()), 2),
            "disc75_over25_mean": round(float(grp["disc75_over25"].mean()), 2),
            "flat90_over25_mean": round(float(grp["flat90_over25"].mean()), 2),
            "iw_over25_mean": round(float(grp["iw_over25"].mean()), 2),
            "iw_emp_cov_mean": round(float(grp["iw_emp_cov"].mean()), 2),
            "raw_loss_mean": round(float(grp["raw_asym_loss"].mean()), 4),
            "disc75_loss_mean": round(float(grp["disc75_asym_loss"].mean()), 4),
            "flat90_loss_mean": round(float(grp["flat90_asym_loss"].mean()), 4),
            "iw_loss_mean": round(float(grp["iw_asym_loss"].mean()), 4),
            "loss_red_vs_raw_pct": round(float(grp["loss_red_vs_raw_pct"].mean()), 2),
            "loss_red_vs_disc75_pct": round(float(grp["loss_red_vs_disc75_pct"].mean()), 2),
            "loss_red_vs_flat90_pct": round(float(grp["loss_red_vs_flat90_pct"].mean()), 2),
            "cvar_red_vs_raw_pct": round(float(grp["cvar_red_vs_raw_pct"].mean()), 2),
            "det_win_vs_raw_pct": round(100.0 * float(grp["det_win_vs_raw"].mean()), 2),
            "det_win_vs_disc75_pct": round(100.0 * float(grp["det_win_vs_disc75"].mean()), 2),
            "det_win_vs_flat90_pct": round(100.0 * float(grp["det_win_vs_flat90"].mean()), 2),
            "boot_win_vs_raw_mean_pct": round(float(grp["boot_win_vs_raw_pct"].mean()), 2),
            "boot_win_vs_disc75_mean_pct": round(float(grp["boot_win_vs_disc75_pct"].mean()), 2),
            "boot_win_vs_flat90_mean_pct": round(float(grp["boot_win_vs_flat90_pct"].mean()), 2),
        })

    by_ablation = []
    for (lvl, abl), grp in df.groupby(["eval_level", "ablation"]):
        g_ge3 = grp[grp["kappa"] >= 3.0]
        by_ablation.append({
            "eval_level": str(lvl),
            "ablation": str(abl),
            "n_configs": int(len(grp)),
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
        "task": "wave4_iw_apcs_unified",
        "loss_reduction_sign_convention": "positive_means_IW_APCS_has_lower_loss_than_baseline",
        "shards_part1": shards_p1,
        "shards_part2": shards_p2,
        "shards_part3": shards_p3,
        "shards_done": shards_done_unique,
        "shards_total": 400,
        "completion_pct": round(100.0 * min(400, shards_done_unique) / 400.0, 2),
        "records_count": int(len(df)),
        "total_portfolios_simulated": int(len(df) * 1000),
        "workers": workers,
        "engines": engines,
        "by_kappa": by_kappa,
        "by_eval_level_and_ablation": by_ablation,
    }
    (OUT_RES / "cloud_v4_iw_apcs_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[OK] Wave 4 unique_shards={shards_p1}+{shards_p2}+{shards_p3}={shards_done_unique}/400 | configs={len(df)} | engines={engines}")


if __name__ == "__main__":
    main()
