# TensorFinBench.jl

A dependency-free, preregistered Julia benchmark suite comparing **Tensor Networks** (rank-adaptive 2-site DMRG TT-Cross, Hierarchical Binary Tree Tensor Networks, and Parametric Chebyshev-TT surrogates) against **Classical State-of-the-Art Quasi-Monte Carlo** (52-bit digitally-shifted PCA-Sobol QMC with unbiased leave-one-shift-out Kemna–Vorst control variates) for high-dimensional multi-asset derivative pricing.

All tensor algebra (`maxvol`, TT-SVD, TT-rounding, 2-site DMRG TT-Cross, Hierarchical TTN-Cross, Golub–Welsch quadrature, and Chebyshev spectral differentiation) is implemented directly on Julia's `LinearAlgebra` with single-threaded BLAS parity (`BLAS.set_num_threads(1)`).

---

## Key Empirical Findings (v0.1.0)

### 1. Topology & Coordinate Hierarchy (E1 — Scrambled Hierarchical 8D, Arithmetic Basket)
* **Fiedler spectral ordering** on 1D Tensor-Train reduces Gaussian mutual-information entanglement distance $I_{\text{dist}}$ by **60.4%** (`43.67 → 17.31`), but global market-factor coupling keeps 1D TT bond dimensions pinned at `max_rank = 20`.
* **Hierarchical Binary TTN** on symmetric $C^{1/2}$ coordinates cuts function evaluations by **18–23×** and wall-clock build time by **22–24×** (`0.036 s` vs `0.918 s`).
* **PCA coordinate transformation** collapses bond rank to `4–5`, reducing TTN build time to **1 ms** (`6,649` evaluations).

![E1 Topology Comparison](docs/figures/fig1_topology_e1.png)

### 2. $(\rho, d)$ Discontinuity Phase Transition Map (E2 & E5)
* In PCA coordinates, **higher correlation improves tensor-network compressibility** by concentrating variance into the dominant market mode.
* **Breakdown regime:** Uncorrelated isotropic markets ($\rho = 0.0$) combined with discontinuous worst-of barrier payoffs (`P2_barrier`) trigger a sharp phase-transition collapse (`d=2: 5.46%`, `d=4: 22.7%`, `d=8: 100%` TT / `74.9%` TTN error). At crisis-level correlation ($\rho = 0.85$), $d=8$ `P2_barrier` error drops back to `2.79e-3` (TT) and `1.43e-5` (TTN).
* At **$d = 16$** on frozen S&P 500 regimes (`E5`), TTN-PCA builds `P1_arith` in **14–139 ms** (`2.1e-4 – 6.6e-4` error), whereas on discontinuous `P2_barrier` classical PCA-Sobol QMC remains the reliable baseline (`403–439 ms`, `< 9e-4` error).

![E2 Phase Transition Map](docs/figures/fig2_phase_transition_e2.png)

### 3. Honest Offline + Online Amortization (E4 — Memoized Parametric Chebyshev-TT, $d=8$)

| Regime | Payoff | Target | QMC-SOTA Query | Cheb-TT Offline (Evals) | Online | Break-Even ($N_{\text{be}}$) | $M_{\text{test}}=200$ Rel. $L^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 2017 Normal | `P1_arith` | `1e-3` | 0.6 ms | 1.13 s (1,106) | 0.32 µs | **1,988** | `9.27e-4` |
| 2017 Normal | `P1_arith` | `1e-4` | 6.0 ms | 9.59 s (2,403) | 0.51 µs | **1,597** | `9.45e-5` |
| 2017 Normal | `P2_barrier` | `1e-3` | 12.8 ms | 17.05 s (2,664) | 0.45 µs | **1,328** | `1.29e-3` |
| 2020 Crisis | `P1_arith` | `1e-3` | 1.0 ms | 0.76 s (749) | 0.26 µs | **726** | `4.08e-4` |
| 2020 Crisis | `P1_arith` | `1e-4` | 15.9 ms | 6.45 s (1,620) | 0.32 µs | **406** | `3.48e-4` |
| 2020 Crisis | `P2_barrier` | `1e-3` | 25.8 ms | 18.37 s (2,835) | 0.49 µs | **711** | `2.20e-3` |

![E4 Amortization Curves](docs/figures/fig3_amortization_e4.png)

---

## Quickstart

```julia
using TensorFinBench

set_benchmark_threading!(blas_threads = 1)

emp = load_empirical_regime("normal_low_vol", 8)
model = MarketModel(S0 = fill(100.0, 8), sigma = emp.vols, r = 0.05, T = 1.0, corr = emp.corr)
p1 = ArithmeticBasketCall(100.0, 8)

res_qmc = price_qmc(model, p1; n_samples = 65_536, n_shifts = 16, use_cv = true)
res_ttn = price_ttn_quadrature(model, p1; n_quad = 16, coord_mode = :pca, tol = 1e-3, max_rank = 20)
```

Run the full quickstart script:
```bash
julia --project=. examples/quickstart.jl
```

## Reproducibility & Verification

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. scripts/run_benchmarks.jl
julia --project=. scripts/run_d16_scaling.jl
python3 scripts/plot_results.py
```

## Repository Structure

```text
TensorFinBench/
├── experiments.toml              # Preregistered protocol (tag: prereg-v0.1.0)
├── src/
│   ├── TensorFinBench.jl         # Module entrypoint and public exports
│   ├── models.jl                 # MarketModel, payoffs (P0/P1/P2), empirical loaders
│   ├── analytical.jl             # Black-Scholes & Kemna-Vorst closed-form price/Greeks
│   ├── classical_sota.jl         # Plain MC, 52-bit XOR PCA-Sobol QMC + LOO CV + CRN Greeks
│   ├── topology.jl               # Gaussian mutual information, Fiedler ordering, binary tree
│   ├── quadrature.jl             # Golub-Welsch Gauss-Hermite, 2-panel Gauss-Legendre, Chebyshev
│   ├── tt_cross.jl               # maxvol, TT-SVD/rounding, L2(N)-weighted 2-site DMRG TT-Cross
│   ├── ttn_cross.jl              # Hierarchical Binary Tree Tensor Network Cross
│   ├── parametric_tt.jl          # Memoized Parametric Chebyshev-TT + exact spectral Greeks
│   └── display.jl                # Base.show methods decoupled from computation
├── test/runtests.jl              # 252 unit & integration tests
├── examples/quickstart.jl        # End-to-end package usage example
├── data/                         # Frozen 2017 normal & 2020 crisis S&P 500 correlation matrices
├── scripts/                      # Empirical data builders, E1-E5 runners, plotting
└── docs/                         # Literature matrix, results summary, figures
```
