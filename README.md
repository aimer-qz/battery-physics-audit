# Auditing Physical Consistency, Mechanistic Knee Identifiability, and Importance-Weighted Conformal Risk in Multi-Chemistry Battery Prognosis

Reproducible benchmark, C++17 mechanistic/conformal verification kernels, and cross-chemistry evaluation artifacts built on the public multi-chemistry cycling corpus **`BatteryLife v12`** (Zenodo Record [`19688272`](https://zenodo.org/records/19688272)).

## Benchmark Scope

- **Corpus Scale**: **961** real battery cells across **8** chemistries (`795,918` total cycles), including **837** valid End-of-Life (EOL) cells, **835** full-trajectory cells, and **578** detected degradation knees (`555` with valid EOL).
- **Physical Consistency Audit (`L1`–`L4` OOD)**: Audits point-prediction trajectories (`Chronos-Bolt-Mini`, `MLP-Seq`, `PatchTST-1D`, `iTransformer-Tab`, `LightGBM-Quantile`, `Ridge-DEM+Mech`, etc.) for non-monotonic capacity-fade rebounds (`PVR`), isotonic repair (`+CumMin` / `+Isotonic`), and early-window knee identifiability (`n_win = 0, 20, 30, 50, 75, 100` cycles).
- **Standalone C++17 Kernels ([`src/battery_core_v2.cpp`](src/battery_core_v2.cpp))**: Monotonic SEI vs. Dual-Mechanism mechanistic fitting, residual bootstrap (`5,488` jobs across `400/400` shards), and Bayesian Importance-Weighted Asymmetric Conformal Shield (**IW-APCS**) calibrated over `480` configurations (**`480,000` conformal portfolios** across `400/400` cloud shards).

## Repository Structure

```text
battery-physics-audit/
├── data/
│   ├── raw/                  # Local compressed BatteryLife archives (git-ignored)
│   └── processed/            # Cells manifest, early-cycle DEM features & cluster packs
├── src/
│   ├── download_and_extract.py      # Download Zenodo corpus & extract DEM/SOH features
│   ├── battery_core_v2.cpp          # C++17 mechanistic inversion & IW-APCS kernel
│   ├── battery_cluster_core_v2.py   # Python/ctypes driver for C++17 verification core
│   ├── run_gpu_benchmark.py         # Baseline benchmark suite
│   ├── run_gpu_benchmark_v2.py      # Full L1-L4 OOD + multi-seed trajectory benchmark
│   ├── aggregate_cluster_results.py # Aggregate distributed mechanistic jobs
│   ├── aggregate_v4_cloud.py        # Aggregate Wave 4 IW-APCS ablation records
│   ├── generate_paper_tables.py     # Generate benchmark summary tables
│   └── plot_paper_figures_en.py     # Publication figure generator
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

# 3. Compile C++17 mechanistic/conformal verification core (optional standalone build)
g++ -O3 -std=c++17 -shared -fPIC src/battery_core_v2.cpp -o battery_core_v2.so
```

## License

Released under the [MIT License](LICENSE).
