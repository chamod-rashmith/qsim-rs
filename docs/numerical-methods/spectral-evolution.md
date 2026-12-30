# Numerical Methods, Stability & Spectral Evolution

This document explains the numerical algorithms used across **QSim-RS `v0.1.0`**, how floating-point edge cases are handled, complexity and scaling limits, measured baseline timings, and how future solvers extend the framework.

---

## 1. Spectral Time Evolution (`qsim-solvers`)

[`EvolutionSolver`](../../crates/qsim-solvers/src/evolution.rs) (`SPECTRAL_SOLVER_NAME = "spectral-decomposition"`) and [`SpectralPropagator`](../../crates/qsim-solvers/src/exponential.rs) solve the time-independent Schrödinger equation:

$$i\hbar \frac{\partial}{\partial t}|\psi(t)\rangle = \hat{H}|\psi(t)\rangle \implies |\psi(t)\rangle = \exp\!\left(-\frac{i}{\hbar}\hat{H}(t - t_0)\right)|\psi(t_0)\rangle$$

### Step-by-Step Algorithm

1. **Space Check:** verify `hamiltonian.space() == initial_state.space()` (rejects both dimension mismatches and factorization mismatches such as $\mathcal{H}(4)$ vs. $\mathcal{H}(2 \otimes 2)$).
2. **Hermiticity Verification & Explicit Symmetrization (`DenseMatrix::hermitian_eigen`):**
   - Check squareness and `is_hermitian(tol)`.
   - Form the exact Hermitian average before diagonalization:
     $$(\hat{H}_{\mathrm{sym}})_{ij} = \begin{cases} \operatorname{Re}(H_{ii}) & i = j \\ \frac{1}{2}(H_{ij} + H_{ji}^*) & i \ne j \end{cases}$$
   - This is critical because `faer::linalg::solvers::SelfAdjointEigen::new(mat, Side::Lower)` only reads the lower triangle; symmetrizing ensures rounding noise between upper and lower triangles is averaged rather than discarded asymmetrically.
   - Check finiteness of every symmetrized entry.
3. **Deterministic Eigenpair Ordering:** sort the returned eigenpairs in nondecreasing order using `f64::total_cmp` so ground-state lookup (index `0`) is deterministic across runs and platforms.
4. **Eigenbasis Projection (once per evolution):**
   $$c = V^\dagger |\psi(t_0)\rangle$$
5. **Exact Initial Snapshot:** store `initial_state.clone()` directly at `states[0]` rather than round-tripping through $V V^\dagger$.
6. **Phase Propagation (per sample time $t_k$, $k \ge 1$):**
   - Compute elapsed time $\Delta t_k = t_k - t_0$.
   - Compute dimensionless phase $\theta_j = -E_j \Delta t_k / \hbar$; if non-finite, return `SolverError::NonFinitePhase`.
   - Evaluate $e^{i\theta_j} = \cos(\theta_j) + i\sin(\theta_j)$ using **`f64::sin_cos`** (`unitary_phase_factor`) rather than general complex `exp`, keeping $|e^{i\theta_j}| = 1$ to IEEE 754 precision.
   - Transform back: $|\psi(t_k)\rangle = V \left(e^{i\theta_j} c_j\right)_{j=0}^{N-1}$.
7. **Conservation Monitoring (no silent renormalization):**
   - Compute norm drift $\delta_N(t_k) = \big|\|\psi(t_k)\|_2^2 - 1\big|$. If `enforce_norm_conservation()` is enabled (default `true`) and $\delta_N(t_k) > \text{max\_norm\_drift}$ (default `DEFAULT_MAX_NORM_DRIFT = 1e-10`), return `SolverError::NormDriftExceeded`.
   - If the caller explicitly raises `max_norm_drift` above `tol.abs()`, `EvolutionSolver` widens the `StateVector` validation bound (`state_tol`) to match so the setting takes effect consistently — still **never** renormalizing amplitudes.
   - Wrap into `StateVector::from_vector`, evaluate energy expectation $\langle\hat{H}\rangle(t_k)$, and if `enforce_energy_conservation()` is enabled (default `true`) and `!tol.approx_eq_real(energy, initial_energy)`, return `SolverError::EnergyDriftExceeded`.
   - Record `solver_name`, `backend_name` (`"faer-cpu"`), `tolerance`, `units`, `num_time_points`, and initial/final/max norm and energy drift inside `EvolutionDiagnostics`.

### General Hermitian Matrix Exponential

[`hermitian_matrix_exponential(operator, alpha)`](../../crates/qsim-solvers/src/exponential.rs) computes:

$$\exp(\alpha \hat{A}) = V \operatorname{diag}\!\left(e^{\alpha \lambda_0}, \dots, e^{\alpha \lambda_{N-1}}\right) V^\dagger$$

for any Hermitian operator $\hat{A}$ and finite complex scalar $\alpha \in \mathbb{C}$, using `operator.tolerance()` for diagonalization. This supports both unitary evolution ($\alpha = -i\Delta t / \hbar$) and imaginary-time / thermal density operators ($\alpha = -\beta$), rejecting non-finite $\alpha$ or overflowing $e^{\alpha \lambda_j}$ explicitly with `MathError::NonFiniteScalar`.

[`SpectralPropagator::operator_at(dt)`](../../crates/qsim-solvers/src/exponential.rs) assembles the full validated `UnitaryOperator` matrix $\hat{U}(\Delta t)$ using `sin_cos` phases.

---

## 2. Numerical Stability Techniques Across the Codebase

| Technique | Location | Problem Solved |
|---|---|---|
| **Max-magnitude norm scaling** | `DenseVector::norm`, `l2_distance`, `DenseMatrix::frobenius_norm` | Divides components by $s = \max_i |v_i|_2$ before squaring, guaranteeing $|v_i / s| \le 1$ and at least one term equal to $1.0$. Prevents spurious overflow (e.g. $10^{200}$) and underflow (e.g. $10^{-200}$). |
| **Overflow/underflow fallback for `norm_sq`** | `DenseVector::norm_sq` | Sums `re^2 + im^2` directly on normal inputs to avoid an extra `sqrt` + square rounding step; if a non-zero vector produces `±Inf` or `0.0`, falls back to `self.norm().powi(2)`. |
| **`f64::hypot` complex distances** | `Tolerance::approx_eq_complex`, `is_zero_complex`, `StateVector::approx_eq_up_to_global_phase` | Evaluates $|z|_2$ without intermediate squaring overflow/underflow. |
| **Symmetrized `Side::Lower` EVD** | `DenseMatrix::hermitian_eigen` | Averages upper/lower triangles and zeroes diagonal imaginary parts before calling `faer::SelfAdjointEigen`. |
| **Single-application variance** | `Observable::variance` | Computes $\|(\hat{A} - \langle A\rangle I)|\psi\rangle\|_2^2 \ge 0$ instead of $\langle\hat{A}^2\rangle - \langle\hat{A}\rangle^2$, eliminating catastrophic cancellation and negative variances near eigenstates. |
| **Exact integer spin radicands** | `qsim_operators::spin::spin_plus` | Computes $k(2s + 1 - k)$ in exact `u64` (bounded to `u32` for exact `f64` representation) before `.sqrt()`, avoiding cancellation from $s(s+1) - m(m+1)$. |
| **Exact integer projector rank** | `ProjectionOperator::rank` | Matches $\operatorname{Tr}(\hat{P})$ against exact integers in `0..=dim` under `self.tolerance()`, avoiding lossy float-to-int casts and rejecting corrupted non-integer traces. |
| **Factorial-free coherent recurrence** | `HarmonicOscillator::coherent_state`, `coherent_truncation_tail_weight` | Uses $c_n = c_{n-1}\alpha / \sqrt{n}$ and $p_n = p_{n-1} |\alpha|^2 / n$ rather than evaluating $n!$, which overflows `f64` above $n = 170$. |
| **Drift-free uniform `TimeGrid`** | `TimeGrid::uniform` | Pins exact endpoints `t_start`/`t_end` and computes interior times as `t_start + span * (k / N)` instead of repeated `t += dt`, enforcing strict monotonicity (`t > prev`). |
| **Checked integer-to-`f64` casts** | `spin.rs`, `oscillator.rs`, `particle.rs`, `time_grid.rs` | Validates bounds via `u32::try_from` before `f64::from`, eliminating silent `usize as f64` precision loss. |
| **Second-order finite-difference kinetic operator** | `ParticleInBox::kinetic_operator` | Provides exact discrete spectrum $E_n^{\mathrm{FD}}$ alongside continuum $E_n$ so discretization error $O(\Delta x^2)$ can be quantified explicitly. |

---

## 3. Precision Caveats & Practical Guidance

- **Zero time-step discretization error:** spectral propagation accuracy does **not** depend on the spacing $\Delta t$ of `TimeGrid` (unlike Runge–Kutta or Crank–Nicolson integrators).
- **Large time arguments ($|E_j \Delta t / \hbar| \gg 1$):** tiny relative rounding error $\varepsilon_{\mathrm{mach}}$ in eigenvalues $E_j$ gets multiplied by $\Delta t / \hbar$, producing absolute phase error of order $\varepsilon_{\mathrm{mach}} |E_j \Delta t / \hbar|$.
- **SI-unit scaling ($\hbar \approx 1.055 \times 10^{-34}\ \mathrm{J\cdot s}$):** energies on the order of $10^{-24}\ \mathrm{J}$ lie far below `Tolerance::DEFAULT` (`abs = 1e-12`), which would silently hide energy drift. Configure a purely relative tolerance on the solver:
  ```rust
  let rel_tol = Tolerance::new(0.0, 1e-11)?;
  let solver = EvolutionSolver::new(SolverConfig::new(rel_tol));
  ```
- **Harmonic-oscillator truncation:** always inspect `coherent_truncation_tail_weight(alpha)` before trusting coherent-state dynamics; increase `dim` until the tail weight is well below your accuracy target.
- **Degenerate eigenspaces:** when eigenvalues are degenerate, individual eigenvector orientations returned by `faer` are arbitrary (though orthonormal and spanning the exact eigenspace). Physical observables summed over the degenerate manifold are basis-independent.

---

## 4. Computational Complexity & Baseline Benchmarks

Let $N = \dim(\mathcal{H})$ and $M$ be the number of output time points in `TimeGrid`:

| Operation | Time Complexity | Memory |
|---|---|---|
| Diagonalization (`SpectralPropagator::new`) | $O(N^3)$ | $O(N^2)$ |
| Initial eigenbasis projection ($V^\dagger |\psi_0\rangle$) | $O(N^2)$ | $O(N)$ |
| State reconstruction per sample time ($V c(\Delta t)$) | $O(N^2)$ | $O(N)$ |
| Stored trajectory (`EvolutionResult`) | — | $O(M N)$ |
| Full dense matrix exponential (`operator_at`, `hermitian_matrix_exponential`) | $O(N^3)$ | $O(N^2)$ |
| Single- or two-site embedding (`embed_operator`, `embed_two_site`) | $O(N^2)$ | $O(N^2)$ |

### Observed Baseline Criterion Timings

Measured with a release-profile Criterion smoke run (`--warm-up-time 0.5 --measurement-time 1.0 --sample-size 10`, Linux `x86_64`, sequential `Par::Seq`, single host reference only — rerun on your target hardware):

| Benchmark (`benchmarks/benches/quantum_evolution.rs`) | Size | Median Time |
|---|---|---:|
| `hermitian_eigen` (`ParticleInBox`) | $N = 8$ | `4.61 µs` |
| `hermitian_eigen` (`ParticleInBox`) | $N = 16$ | `23.10 µs` |
| `hermitian_eigen` (`ParticleInBox`) | $N = 32$ | `108.02 µs` |
| `hermitian_eigen` (`ParticleInBox`) | $N = 64$ | `580.44 µs` |
| `spectral_evolution` (`HarmonicOscillator`, 50 intervals) | $N = 8$ | `53.53 µs` |
| `spectral_evolution` (`HarmonicOscillator`, 50 intervals) | $N = 16$ | `84.45 µs` |
| `spectral_evolution` (`HarmonicOscillator`, 50 intervals) | $N = 32$ | `230.74 µs` |
| `spectral_evolution` (`HarmonicOscillator`, 50 intervals) | $N = 64$ | `851.14 µs` |
| `two_site_spin_chain` (nearest-neighbor $\sigma_z \sigma_z$) | 4 qubits ($N = 16$) | `7.85 µs` |
| `two_site_spin_chain` (nearest-neighbor $\sigma_z \sigma_z$) | 5 qubits ($N = 32$) | `32.12 µs` |

Reproduce locally with:

```bash
cargo bench -p qsim-benchmarks --bench quantum_evolution
```

---

## 5. Future Solver Extension Path

All future time-independent closed-system solvers — such as **Padé scaling-and-squaring** for matrix exponentials or **Krylov/Lanczos** action-of-`exp(-i H dt / ħ)` for large sparse systems — plug directly into the existing [`TimeEvolutionSolver`](../../crates/qsim-solvers/src/traits.rs) trait and return the same `EvolutionResult` and `EvolutionDiagnostics` structures. Time-dependent Hamiltonians $\hat{H}(t)$ and open-system Lindblad master equations will introduce dedicated traits alongside `EvolutionSolver` without breaking existing APIs.
