# TensorFinBench.jl — Preregistered Experimental Results Summary (v0.1.0)

All experiments were executed on a single-threaded BLAS configuration (`BLAS.set_num_threads(1)`, Julia 1.13.3, seed `20261228`) using the preregistered parameters in `experiments.toml`. Total end-to-end benchmark runtime: **72.88 seconds**.

## Key Empirical Findings

### 1. Topology & Coordinate Hierarchy (E1 — Scrambled Hierarchical 8D, `P1_arith`)
- **Fiedler ordering on 1D TT** reduces Gaussian mutual-information entanglement distance $I_{\text{dist}}$ by **60.4%** (`43.67 -> 17.31`), but global market-factor coupling keeps 1D TT bond dimensions pinned at `max_rank = 20` (`0.786–0.920 s`, `3.0M–3.9M` evaluations).
- **Hierarchical Binary TTN** on symmetric $C^{1/2}$ coordinates slashes function evaluations by **18–23×** (`168k–177k`) and build time by **22–24×** (`0.036–0.039 s`).
- **PCA coordinate transformation** is the single strongest compression lever: it collapses bond rank from `20` to `4–5`, reducing TTN build time to **1 ms** (`6,649` evaluations).

### 2. $(\rho, d)$ Discontinuity Phase Transition Map (E2)
- In PCA coordinates, **higher correlation improves tensor-network compressibility** by concentrating variance into the dominant market mode.
- **Breakdown regime:** Uncorrelated isotropic markets ($\rho = 0.0$) combined with discontinuous worst-of barrier payoffs (`P2_barrier`) trigger a sharp phase-transition collapse as dimension grows (`d=2: 5.46%`, `d=4: 22.7%`, `d=8: 100%` TT / `74.9%` TTN error).
- At crisis-level correlation ($\rho = 0.85$), $d=8$ `P2_barrier` error drops back to `2.79e-3` (TT) and `1.43e-5` (TTN, `11 ms`).

### 3. Frozen Empirical S&P 500 Regimes (E3 — 2017 Normal vs 2020 Crisis, $d=8$)
- Real market data confirms E2: stronger 2020 crisis market-mode dominance (67.0% variance in $\lambda_1$) reduces TT/TTN ranks on `P0` (`12 -> 4`) and `P1` (`19 -> 12`), with TTN building in **5–9 ms**.
- For single-shot pricing of `P1` and `P2`, digitally-shifted PCA-Sobol QMC (+ Kemna–Vorst CV on `P1`) remains the fastest and most accurate baseline (`1 ms` for `P1`, `26–51 ms` for `P2`).

### 4. Honest Offline + Online Amortization (E4 — Memoized Parametric Chebyshev-TT, $d=8$)
| Regime | Payoff | QMC-SOTA Query | Cheb-TT Offline (Unique Evals) | Cheb-TT Online Query | Online Speedup | Break-Even ($N_{\text{be}}$) | Test Rel. Error |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2017 Normal | `P1_arith` | 7.9 ms | 9.61 s (2,403) | 0.51 µs | 15,683× | **1,210** | `3.89e-5` |
| 2017 Normal | `P2_barrier` | 25.4 ms | 17.08 s (2,664) | 0.46 µs | 55,877× | **672** | `1.71e-4` |
| 2020 Crisis | `P1_arith` | 15.8 ms | 6.48 s (1,620) | 0.33 µs | 48,562× | **411** | `4.30e-4` |
| 2020 Crisis | `P2_barrier` | 51.4 ms | 18.32 s (2,835) | 0.49 µs | 105,535× | **357** | `3.55e-3` |

## Reproducibility
```bash
julia --project=. -e 'using Pkg; Pkg.test()'
julia --project=. scripts/run_benchmarks.jl
python3 scripts/plot_results.py
