# Auditing Physical Consistency, Early-Life Extrapolation Limits, and Asymmetric Risk Calibration in Multi-Chemistry Battery Prognosis

Reproducible benchmark, C++17 mechanistic/conformal verification kernels, and cross-chemistry evaluation artifacts built on the public multi-chemistry cycling corpus **`BatteryLife v12`** (Zenodo Record [`19688272`](https://zenodo.org/records/19688272)).

## Benchmark Scope

- **Corpus Scale**: **961** real battery cells across **16** curated benchmarks (4 macro families, 8 sub-chemistries, `795,918` total cycles; 47 isolated single-cycle glitches repaired via two-neighbor linear averages) under official nominal ambient temperatures (`T_ambient`, `-5` to `45 °C`) and causal prefix truncation, yielding **837** valid official 80% SOH EOL cells, **835** complete trajectories, and **578** full-trajectory Bacon–Watts knees (**555** with valid EOL).
- **Six-Level Zero-Leakage Audit (`L1`–`L4-LODO`)**: Audits 64-cycle trajectory rollouts (`n=818`, 3 seeds) for non-monotonic rebounds (`PVR` / `PVR-1%`) alongside monotonic ablations (`Mono-PhysNet-Traj`, `Mono-NoPhys-Traj`, `+CumMin`, `+Isotonic`), and benchmarks 13 early-life EOL predictors (`N_0=50`, `n=831`) across random, cross-protocol, cross-temperature, cross-chemistry (macro & sub), and 16-dataset Leave-One-Dataset-Out (`L4-LODO`) splits.
- **Standalone C++17 Kernels ([`src/battery_core_v2.cpp`](src/battery_core_v2.cpp))**: Constrained dual-mechanism vs. SEI-only mechanistic fitting (`4,950` inversions with parameter bootstrap and Jacobian conditioning diagnostics across `N_0 = 0, 20, 30, 50, 75, 100`) and group-nested Importance-Weighted Residual Quantile Calibration (**IW-APCS**) validated over `480` nested Ridge configurations (**`960,000`** IID and dataset-clustered simulation replicates) plus available-case vs. paired EOL sensitivity.

## Repository Structure

```text
battery-physics-audit/
├── data/
│   ├── raw/                  # Local compressed BatteryLife archives (git-ignored)
│   └── processed/            # Cells manifest, early-cycle DEM features & cluster packs
├── src/
│   ├── download_and_extract.py          # Download Zenodo corpus & extract DEM/SOH features
│   ├── battery_core_v2.cpp              # C++17 mechanistic inversion & IW-APCS kernel
│   ├── battery_cluster_core_v2.py       # Python/ctypes driver for C++17 verification core
│   ├── run_gpu_benchmark.py             # Baseline benchmark suite
│   ├── run_gpu_benchmark_v2.py          # Full L1-L4 OOD + multi-seed trajectory benchmark
│   ├── run_local_track_a_and_wave4_v2.py # Local multi-worker driver for mechanistic conditioning & nested asymmetric risk grid
│   ├── aggregate_cluster_results.py     # Aggregate distributed mechanistic jobs
│   ├── aggregate_v4_cloud.py            # Aggregate nested IW-APCS sensitivity records
│   ├── generate_paper_tables.py         # Generate benchmark summary tables
│   └── plot_paper_figures_en.py         # Publication figure generator
├── results/                  # Verified CSV/JSON outputs & paper_numbers_manifest_v2.json
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt

# 1. Download BatteryLife v12 & extract Dimensionless Electrochemical Manifold (DEM) features
python src/download_and_extract.py

# 2. Run multi-chemistry L1-L4 OOD & trajectory benchmark
python src/run_gpu_benchmark_v2.py

# 3. Run mechanistic conditioning & nested asymmetric risk sensitivity grid
python src/run_local_track_a_and_wave4_v2.py --workers 8

# 4. Compile C++17 mechanistic/conformal verification core (optional standalone build)
g++ -O3 -std=c++17 -shared -fPIC src/battery_core_v2.cpp -o battery_core_v2.so
```

## License

Released under the [MIT License](LICENSE).
