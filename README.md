# QSim-RS

A modular, pure-Rust quantum simulation framework for finite-dimensional closed quantum systems, built with strict type-level physical invariants, explicit numerical tolerances, and analytical verification.

- **Pure Rust** — zero C/Fortran BLAS/LAPACK build dependencies (`faer 0.24.4` encapsulated privately inside `qsim-math`).
- **Memory-safe & strict** — `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and `clippy::pedantic` workspace-wide.
- **Scientifically explicit** — no silent state normalization, no silent unit mismatches, and no hidden epsilon thresholds.
- **Modular workspace** — depend on `qsim` for the full framework, or pick individual lower-level crates (`qsim-math`, `qsim-core`, `qsim-operators`, `qsim-systems`, `qsim-solvers`).

---

## Mathematical Foundation

### 1. Quantum States, Inner Products & Explicit Normalization

A pure state in an $N$-dimensional complex Hilbert space $\mathcal{H} \cong \mathbb{C}^N$ is represented as a column vector (ket) of IEEE 754 double-precision complex amplitudes (`Complex64 = num_complex::Complex<f64>`):

$$|\psi\rangle = \begin{pmatrix} c_0 \\ c_1 \\ \vdots \\ c_{N-1} \end{pmatrix}, \qquad \langle \psi | \psi \rangle = \sum_{i=0}^{N-1} |c_i|^2 = 1$$

QSim-RS uses the **physics (Dirac bra-ket) inner product**, conjugate-linear in the first argument and linear in the second:

$$\langle \phi | \psi \rangle = \sum_{i=0}^{N-1} \phi_i^* \psi_i$$

- **Born probabilities:** in the computational basis $\{|i\rangle\}$, $P_i = |\langle i | \psi \rangle|^2 = |c_i|^2$ with $\sum_i P_i = 1$; transition/overlap probability is $|\langle \phi | \psi \rangle|^2$.
- **Global-phase equivalence:** two pure states $|\phi\rangle$ and $|\psi\rangle$ are physically indistinguishable up to $e^{i\theta}$ when $|\langle \phi | \psi \rangle| \approx 1$.
- **No silent normalization:** `StateVector` enforces unit norm within a configured `Tolerance`. Arbitrary linear combinations and general operator outputs return `UnnormalizedState`, requiring an explicit `.try_into_state(tol)` (asserts unit norm without altering amplitudes) or `.normalize(tol)` (rescales by $1 / \|\psi\|_2$).

### 2. Composite Hilbert Spaces & Tensor Ordering

`HilbertSpace` tracks the ordered subsystem factorization $\mathcal{H} = \mathcal{H}_{d_0} \otimes \mathcal{H}_{d_1} \otimes \cdots \otimes \mathcal{H}_{d_{m-1}}$, distinguishing e.g. $\mathcal{H}(2 \otimes 2)$ from $\mathcal{H}(4)$ to prevent accidental subsystem-ordering bugs.

Kronecker products follow **left-to-right (most-significant subsystem first)** ordering:

$$(|a\rangle \otimes |b\rangle)_{a \cdot d_B + b} = a_a b_b, \qquad (A \otimes B)_{(i \cdot d_{B,\mathrm{rows}} + k,\; j \cdot d_{B,\mathrm{cols}} + l)} = A_{ij} B_{kl}$$

Dense storage scales exponentially with qubit count $N$:
- Pure state vector ($2^N$ amplitudes): $16 \cdot 2^N$ bytes (e.g. `16 KiB` at $N=10$, `16 MiB` at $N=20$, `16 GiB` at $N=30$).
- Dense operator / matrix ($4^N$ entries): $16 \cdot 4^N$ bytes (e.g. `64 KiB` at $N=6$, `16 MiB` at $N=10$, `4 GiB` at $N=14$).

`MatrixShape::checked_bytes_c64()` and `HilbertSpace::state_vector_bytes()` / `dense_operator_bytes()` provide overflow-checked pre-allocation diagnostics.

### 3. Operators, Spin Algebra & Observables

Property-validated operator types encode mathematical guarantees at construction:

| Operator Type | Condition Verified | Key Capabilities |
|---|---|---|
| `DenseOperator` | Matching domain/codomain dimensions | Adjoint, composition, trace, tensor product, linear combinations, binary-exponentiation powers |
| `HermitianOperator` | $\hat{A}^\dagger = \hat{A}$ within `Tolerance` | Real eigenvalues, spectral decomposition, implements `Observable` |
| `UnitaryOperator` | $\hat{U}^\dagger \hat{U} = I$ within `Tolerance` | Verified norm-preserving `apply_state` without silent renormalization |
| `ProjectionOperator` | $\hat{P}^\dagger = \hat{P}$ and $\hat{P}^2 = \hat{P}$ | Rank $\operatorname{Tr}(\hat{P})$, orthogonal complement $I - \hat{P}$, explicit projective collapse |

- **Spin and Pauli conventions:** computational basis $|\uparrow\rangle = |0\rangle = (1, 0)^T$, $|\downarrow\rangle = |1\rangle = (0, 1)^T$, standard Pauli matrices $\sigma_x, \sigma_y, \sigma_z$, and spin-$s$ operators ordered $|m = +s\rangle, \dots, |m = -s\rangle$ satisfying $[\hat{S}_x, \hat{S}_y] = i\hbar\hat{S}_z$ and $\hat{S}^2 = \hbar^2 s(s+1)I$. Raising matrix elements are computed as $\hbar\sqrt{k(2s + 1 - k)}$ using exact integer radicands to avoid cancellation.
- **Expectation values and variance:** for any `Observable` $\hat{A}$ and normalized state $|\psi\rangle$, $\langle A \rangle = \langle \psi | \hat{A} | \psi \rangle$ (rejecting non-negligible imaginary drift). Variance is computed via the single-application residual norm rather than $\langle \hat{A}^2 \rangle - \langle \hat{A} \rangle^2$:

$$\operatorname{Var}(\hat{A}) = \big\|(\hat{A} - \langle A \rangle \hat{I})|\psi\rangle\big\|^2 \ge 0, \qquad \Delta A = \sqrt{\operatorname{Var}(\hat{A})}$$

This avoids catastrophic cancellation near eigenstates and guarantees non-negative variance.

### 4. Numerical Tolerances & Overflow-Safe Norms

Rather than hard-coding hidden epsilon checks, `Tolerance { abs, rel }` combines absolute and relative bounds:

- Real scalars: $|a - b| \le \varepsilon_{\mathrm{abs}} + \varepsilon_{\mathrm{rel}} \max(|a|, |b|)$
- Complex scalars: $|a - b|_2 \le \varepsilon_{\mathrm{abs}} + \varepsilon_{\mathrm{rel}} \max(|a|_2, |b|_2)$ using `f64::hypot`
- Near-zero checks: $|x| \le \varepsilon_{\mathrm{abs}}$ (or $|z|_2 \le \varepsilon_{\mathrm{abs}}$)
- Non-finite values (`NaN`, `±Inf`) always fail validation or compare `false`.

Euclidean vector norms, L2 distances, and matrix Frobenius norms use **max-magnitude scaling** so extreme entries (e.g. $10^{200}$ or $10^{-200}$) do not overflow or underflow during intermediate squaring.

### 5. Schrödinger Time Evolution & Units

Closed-system dynamics obey the time-dependent Schrödinger equation:

$$i\hbar \frac{\partial}{\partial t}|\psi(t)\rangle = \hat{H}|\psi(t)\rangle \implies |\psi(t)\rangle = e^{-i\hat{H}(t - t_0)/\hbar}|\psi(t_0)\rangle$$

`Units` makes $\hbar$ explicit on every `Hamiltonian` (preventing accidental mixing of unit systems):
- `Units::NATURAL` (default): $\hbar = 1$
- `Units::SI`: $\hbar = h / (2\pi)$ from the exact 2019 SI Planck constant $h = 6.626\,070\,15 \times 10^{-34}\ \mathrm{J\cdot s}$
- `Units::custom(hbar)`: validated strictly positive, finite $\hbar$

`EvolutionSolver` uses **exact spectral decomposition** for time-independent Hamiltonians:
1. Validate Hermiticity, explicitly symmetrize $\hat{H}_{\mathrm{sym}} = \frac{1}{2}(\hat{H} + \hat{H}^\dagger)$ with real diagonal entries, and diagonalize $\hat{H} = V \operatorname{diag}(E) V^\dagger$ once ($O(N^3)$ via the private `faer` backend, eigenvalues sorted deterministically via `f64::total_cmp`).
2. Project the initial state into the eigenbasis once: $c = V^\dagger |\psi(t_0)\rangle$ ($O(N^2)$).
3. Propagate each sample time $t_k$ with $\Delta t_k = t_k - t_0$ via $O(N^2)$ reconstruction:

$$|\psi(t_k)\rangle = V \left( e^{-i E_j \Delta t_k / \hbar}\, c_j \right)_{j=0}^{N-1}$$

Phase factors $e^{i\theta} = \cos\theta + i\sin\theta$ are computed using `f64::sin_cos` to preserve unit modulus accurately with **zero time-step discretization error**. Every run records norm drift $\big|\langle\psi(t_k)|\psi(t_k)\rangle - 1\big|$ and energy drift $\big|\langle\hat{H}\rangle(t_k) - \langle\hat{H}\rangle(t_0)\big|$ inside `EvolutionDiagnostics`.

---

## Included Physical Systems

| System | Hamiltonian | Analytical Reference / Notes |
|---|---|---|
| `SpinHalf` | $\hat{H}_z(\omega) = \omega \hat{S}_z = \frac{\hbar\omega}{2}\sigma_z$ (or $\vec{\omega}\cdot\vec{\hat{S}}$) | Exact Larmor precession & Bloch states $|\theta, \phi\rangle$ |
| `TwoLevelSystem` | $\hat{H} = \frac{\hbar\Delta}{2}\sigma_z + \frac{\hbar\Omega}{2}\sigma_x$ | Effective Rabi frequency $\Omega_{\mathrm{eff}} = \sqrt{\Delta^2 + \Omega^2}$, $P_1(t) = (\Omega/\Omega_{\mathrm{eff}})^2 \sin^2(\Omega_{\mathrm{eff}} t / 2)$ |
| `HarmonicOscillator` | $\hat{H} = \hbar\omega(\hat{N} + \frac{1}{2}\hat{I})$ (truncated Fock basis, dim $N$) | Recurrence-built coherent states, Poisson tail diagnostic; boundary commutator $[\hat{a}, \hat{a}^\dagger]_{N-1,N-1} = -(N - 1)$ |
| `ParticleInBox` | $\hat{T} = \frac{\hbar^2}{2m\Delta x^2}\operatorname{tridiag}(-1, 2, -1) + \operatorname{diag}(V(x_j))$ | Exact discrete spectrum $E_n^{\mathrm{FD}} = \frac{2\hbar^2}{m\Delta x^2}\sin^2\!\big(\frac{n\pi}{2(M+1)}\big)$, converging at $O(\Delta x^2)$ to $\frac{n^2\pi^2\hbar^2}{2mL^2}$ |

---

## Workspace Structure

Dependencies flow strictly downward with zero cycles (`faer` is imported solely inside `crates/qsim-math/src/backend.rs`):

```text
qsim (top-level facade & prelude)
  ├── qsim-solvers   (TimeGrid, SolverConfig, SpectralPropagator, EvolutionSolver, diagnostics)
  ├── qsim-systems   (SpinHalf, TwoLevelSystem, HarmonicOscillator, ParticleInBox)
  ├── qsim-operators (Pauli/spin-s, ProjectionOperator, subsystem embedding, algebra, Hamiltonian)
  ├── qsim-core      (HilbertSpace, Units, StateVector, UnnormalizedState, operators, Observable)
  └── qsim-math      (Complex64, Tolerance, MatrixShape, DenseVector, DenseMatrix, HermitianEigen)
```

Additional workspace directories:
- `integration-tests/` — analytical benchmark validation (including a two-spin Heisenberg exchange model), deterministic seeded `proptest` invariants, and regression tests.
- `examples/` — runnable scientific binaries (`spin_half`, `two_level_system`, `harmonic_oscillator`).
- `benchmarks/` — Criterion benchmark harness (`quantum_evolution`).

---

## Quick Start

```rust
use core::f64::consts::PI;
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let system = SpinHalf::new()?;
    let omega = 2.0;
    let hamiltonian = system.hamiltonian_z(omega)?;
    let initial_state = system.spin_plus_x();

    let solver = EvolutionSolver::default();
    let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega, 40)?;
    let result = solver.evolve(&hamiltonian, &initial_state, grid)?;

    let sx = result.expectation_values(&system.s_x()?)?;
    let sy = result.expectation_values(&system.s_y()?)?;
    println!("t=T/4: <Sx>={:.6}, <Sy>={:.6}", sx[10], sy[10]);
    println!("Max norm drift:   {:.3e}", result.diagnostics().max_norm_drift());
    println!("Max energy drift: {:.3e}", result.diagnostics().max_energy_drift());
    Ok(())
}
```

> **Tip (SI units):** When using `Units::SI`, energies are around $10^{-24}\ \mathrm{J}$ or smaller, well below `Tolerance::DEFAULT` (`abs = 1e-12`). Construct `EvolutionSolver::new(SolverConfig::new(Tolerance::new(0.0, 1e-11)?))` for strictly relative energy-conservation checks.

---

## Running Examples, Tests & Benchmarks

Requires Rust stable (`>= 1.85`, edition `2024`, pinned with `rustfmt` and `clippy` in `rust-toolchain.toml`).

```bash
# Scientific examples
cargo run -p spin_half
cargo run -p two_level_system
cargo run -p harmonic_oscillator

# Formatting, linting, tests, and documentation
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test --workspace --benches
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Criterion benchmarks
cargo bench -p qsim-benchmarks --bench quantum_evolution
```

Verified analytical accuracy in bundled examples (natural units, `f64`):
- **Larmor precession (`spin_half`):** max error `≤ 1.11e-16`, norm drift `2.22e-16`, energy drift `0.00`.
- **Resonant & detuned Rabi (`two_level_system`):** max error `≤ 4.44e-16`, norm drift `4.44e-16`.
- **Coherent state (`harmonic_oscillator`, $N=20, \alpha=1.5$):** Poisson tail `5.36e-13`, $\Delta x \cdot \Delta p = 0.500000$, max error `≤ 1.28e-11`.

Baseline Criterion timings (Linux `x86_64`, release profile, 10-sample smoke run): `hermitian_eigen` (`N=64`): `580 µs`; `spectral_evolution` (50 steps, `N=64`): `851 µs`; `two_site_spin_chain` (5 qubits, `dim=32`): `32 µs`.

---

## Documentation

- [Codebase Reference & Crate Guide](docs/architecture/codebase-reference.md)
- [Architecture & Technical Design](docs/architecture/technical-design.md)
- [Dependency Evaluation & Workspace Policy](docs/architecture/dependency-evaluation.md)
- [Mathematical Foundations & Conventions](docs/mathematical-foundations/conventions.md)
- [Numerical Methods & Spectral Evolution](docs/numerical-methods/spectral-evolution.md)
- [Getting Started Tutorial](docs/tutorials/getting-started.md)
- [Testing, Contributor Extensions & Release Guide](docs/development/testing-and-release.md)
- [Roadmap](ROADMAP.md) | [Changelog](CHANGELOG.md) | [Contributing](CONTRIBUTING.md)

---

## License

Dual-licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or <https://opensource.org/licenses/MIT>)

at your option.
