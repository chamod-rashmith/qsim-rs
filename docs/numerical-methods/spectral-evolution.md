# Spectral Time Evolution (`qsim-solvers`)

This document describes the mathematics, implementation details, error behavior, and scaling limits of [`EvolutionSolver`](../../crates/qsim-solvers/src/evolution.rs) and [`SpectralPropagator`](../../crates/qsim-solvers/src/exponential.rs).

## 1. Governing Equation

For a closed, finite-dimensional quantum system with a time-independent Hermitian Hamiltonian $\hat{H} = \hat{H}^\dagger$ and unit convention $\hbar$ (`Units`), state evolution obeys the time-dependent Schrödinger equation:

$$i \hbar \frac{\partial}{\partial t} |\psi(t)\rangle = \hat{H} |\psi(t)\rangle$$

Its exact formal solution for any sample time $t$ relative to initial time $t_0$ is:

$$|\psi(t)\rangle = \hat{U}(t - t_0) |\psi(t_0)\rangle = \exp\!\left(-\frac{i}{\hbar}\hat{H}(t - t_0)\right) |\psi(t_0)\rangle$$

## 2. Algorithm

1. **Symmetrized Spectral Decomposition (once per evolution):**  
   `qsim-math` validates Hermiticity, forms $\hat{H}_{\mathrm{sym}} = \frac{1}{2}(\hat{H} + \hat{H}^\dagger)$ with purely real diagonal entries, and computes the eigendecomposition via the private `faer` backend:
   $$\hat{H} = V \operatorname{diag}(E_0, \dots, E_{N-1}) V^\dagger, \qquad E_0 \le E_1 \le \dots \le E_{N-1}$$
2. **Eigenbasis Projection (once per evolution):**  
   $$c = V^\dagger |\psi(t_0)\rangle$$
3. **Phase Propagation (per sample time $t_k$, $k \ge 1$):**  
   At $k = 0$, the exact caller-supplied `initial_state` is retained without round-tripping through $V V^\dagger$. For each subsequent time $t_k$ with $\Delta t_k = t_k - t_0$:
   - Compute the dimensionless phase $\theta_j = -E_j \Delta t_k / \hbar$ and reject non-finite phases explicitly (`SolverError::NonFinitePhase`).
   - Evaluate $e^{i\theta_j} = \cos(\theta_j) + i\sin(\theta_j)$ using `f64::sin_cos` to preserve unit modulus accurately.
   - Transform back:
     $$|\psi(t_k)\rangle = V \left( e^{i\theta_j} c_j \right)_{j=0}^{N-1}$$
4. **Conservation Monitoring (no silent renormalization):**  
   Every snapshot records norm drift $\big|\langle\psi(t_k)|\psi(t_k)\rangle - 1\big|$ and energy drift $\big|\langle\hat{H}\rangle(t_k) - \langle\hat{H}\rangle(t_0)\big|$. Deviations exceeding `SolverConfig` thresholds fail explicitly with `NormDriftExceeded` or `EnergyDriftExceeded`.

## 3. Complexity & Scaling Boundaries

Let $N = \dim(\mathcal{H})$ and $M$ be the number of output time points:

| Operation | Time | Memory |
|---|---|---|
| Diagonalization (`SpectralPropagator::new`) | $O(N^3)$ | $O(N^2)$ |
| Initial projection ($V^\dagger |\psi_0\rangle$) | $O(N^2)$ | $O(N)$ |
| Each sample time ($V c(\Delta t)$) | $O(N^2)$ | $O(N)$ |
| Stored trajectory (`EvolutionResult`) | — | $O(M N)$ |
| Full dense matrix exponential (`operator_at`) | $O(N^3)$ | $O(N^2)$ |

Dense spectral diagonalization is ideal up to roughly $N \approx 2^{10}\text{–}2^{12}$ (subject to Phase 4 benchmarking). For larger sparse many-body systems, Phase 6 will introduce Krylov/Lanczos action-of-`expm` solvers behind the same `TimeEvolutionSolver` trait.

## 4. Numerical Precision Notes

- **Zero discretization error:** Accuracy does not depend on the time-grid spacing $\Delta t$.
- **Large time arguments ($|E_j \Delta t / \hbar| \gg 1$):** Range reduction in trigonometric evaluation (`sin_cos`) eventually amplifies tiny relative rounding error in $E_j$ into absolute phase error of order $\varepsilon_{\mathrm{mach}} |E_j \Delta t / \hbar|$.
- **SI units ($\hbar \approx 1.055 \times 10^{-34}\ \mathrm{J \cdot s}$):** When energies are on the order of $10^{-24}\ \mathrm{J}$, `Tolerance::DEFAULT` (`abs = 1e-12`) masks energy drift. Pass a purely relative tolerance (e.g., `Tolerance::new(0.0, 1e-11)?`) in `SolverConfig` when strict SI energy conservation checks are desired.
- **Matrix exponentials with real/positive $\alpha$:** `hermitian_matrix_exponential` also supports imaginary-time / thermal operators $e^{-\beta \hat{H}}$, failing explicitly if $\exp(\alpha \lambda_j)$ overflows `f64`.

## 5. Extension Path (Phases 5–6)

All future closed-system time-independent solvers (Padé scaling-and-squaring, Krylov/Lanczos) implement `TimeEvolutionSolver` and return the same `EvolutionResult` and `EvolutionDiagnostics` structures. Time-dependent Hamiltonians $\hat{H}(t)$ and open quantum systems (Lindblad master equation for density matrices $\rho$) will introduce dedicated traits in Phase 5 without altering `EvolutionSolver`.
