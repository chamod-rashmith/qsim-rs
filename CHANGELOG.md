# Changelog

All notable changes to QSim-RS will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

*(Future Phase 5+ work will be recorded here.)*

## [0.1.0] - 2026-12-30

### Changed (Phase 4 — API & Release Polish)

- Removed unused `tolerance` parameter from `qsim_solvers::hermitian_matrix_exponential` (now uses `operator.tolerance()` via `HermitianOperator::eigensystem()`).
- Filled in `Copyright 2026 QSim-RS Contributors` in `LICENSE-APACHE`.
- Expanded `.github/workflows/ci.yml` to compile/smoke-check Criterion benchmark harnesses and run all scientific examples on Linux, macOS, and Windows.

### Added (Phase 4 — Scientific Validation, Examples & Benchmarks)

- Created `integration-tests/` (`qsim-integration-tests`):
  - `analytical_benchmarks.rs`: end-to-end validation of all 5 Proposal §10.2 benchmark systems (Spin-1/2 Larmor precession in natural and SI units, resonant/detuned Rabi oscillations, truncated harmonic oscillator coherent motion and truncation convergence, 1D infinite-well `O(Δx^2)` convergence and beating, and composite two-spin Heisenberg exchange).
  - `property_invariants.rs`: deterministic seeded `proptest 1.7.0` checks covering state, Hermitian spectral, and unitary time-evolution invariants.
  - `regression_tests.rs`: regression locks for Proposal §8.2 workflow, no-silent-normalization, `HilbertSpace` factorization equality, unit mismatches, oscillator truncation boundary commutator, non-finite input rejection, and explicit `NormDriftExceeded`.
- Created runnable scientific examples under `examples/`: `spin_half`, `two_level_system`, and `harmonic_oscillator`.
- Created Criterion `0.7.0` benchmark suite under `benchmarks/benches/quantum_evolution.rs` (`hermitian_eigen`, `spectral_evolution`, `two_site_spin_chain`).
- Added `docs/tutorials/getting-started.md` and `docs/development/testing-and-release.md`.

### Added (Phase 3 — Quantum Dynamics)

- Created `crates/qsim-solvers` (depending on `qsim-core`, `qsim-math`, `qsim-operators`, and `thiserror`; `qsim-systems` as dev-dependency; zero direct `faer` dependency):
  - `SolverError` and `SolverResult`.
  - `TimeGrid` (`uniform`, `from_points`, `single`) with exact endpoints and strict monotonicity validation.
  - `SolverConfig`, `EvolutionDiagnostics`, and `EvolutionResult` with trajectory expectation-value, basis-probability, and overlap-probability helpers.
  - Extensible `TimeEvolutionSolver` trait.
  - `hermitian_matrix_exponential`, `spectral_unitary_propagator`, and cached `SpectralPropagator` using `f64::sin_cos` unit-modulus phase evaluation.
  - Spectral `EvolutionSolver` preserving `initial_state` directly at `t_0` and enforcing explicit norm/energy conservation without silent renormalization.
- Created `crates/qsim` top-level facade crate re-exporting all five workspace crates and `qsim::prelude::*`, with the verbatim Proposal §8.2 quick-start workflow verified as a doc-test and unit test.
- Added `docs/numerical-methods/spectral-evolution.md` documenting the algorithm, complexity, numerical precision limits, SI-scale tolerances, and future solver extension path.

### Added (Phase 2 — Hamiltonians and Quantum Systems)

- Created `crates/qsim-operators` (depending only on `qsim-core`, `qsim-math`, and `thiserror`; zero direct `faer` dependency):
  - `OperatorError` and `OperatorResult`.
  - Identity, Pauli (`σ_x`, `σ_y`, `σ_z`, `σ_+`, `σ_-`), and arbitrary spin-`s` (`Ŝ_x`, `Ŝ_y`, `Ŝ_z`, `Ŝ_+`, `Ŝ_-`, `Ŝ^2`) operators using integer-exact ladder radicands.
  - `ProjectionOperator` with Hermiticity and idempotency (`P^2 = P`) validation, `from_state`, `basis`, `subspace`, `complement`, exact-integer `rank`, and explicit `project_and_normalize`.
  - `tensor_product_many`, `tensor_product_hermitian_many`, `embed_operator`, `embed_hermitian`, and `embed_two_site` preserving exact composite `HilbertSpace` factorizations.
  - `commutator`, `anticommutator`, `linear_combination`, `hermitian_linear_combination`, and binary-exponentiation `operator_power`.
  - Unit-tagged `Hamiltonian` (`from_weighted_terms`, `from_sum`, `non_interacting`, `eigensystem`, `eigenvalues`, `eigenstates`, `ground_state`, `energy_expectation`, `energy_variance`) implementing `LinearOperator` and `Observable`.
- Created `crates/qsim-systems` (zero direct `faer` dependency):
  - `SystemError` and `SystemResult`.
  - `SpinHalf` (Proposal §8.2 target API, pre-validated canonical `x`/`y`/`z` eigenstates, `bloch_state`, `hamiltonian_z`, `hamiltonian_field`).
  - `TwoLevelSystem` (driven Rabi model with `effective_rabi_frequency` and `analytical_eigenvalues`).
  - `HarmonicOscillator` (truncated Fock basis, ladder/number/position/momentum operators, recurrence-based `coherent_state`, and `coherent_truncation_tail_weight`).
  - `ParticleInBox` (1D centered finite-difference well with exact discrete and continuum energy helpers, `analytical_eigenstate`, and `hamiltonian_with_potential`).

### Added (Phase 1 — Core Mathematics)

- Upgraded workspace lint `missing_docs = "deny"` with detailed mathematical docstrings, `# Errors`, runnable doc-tests, and inline numerical comments across all crates.
- Integrated `faer 0.24.4` (`default-features = false, features = ["std", "linalg"]`) strictly inside private module `crates/qsim-math/src/backend.rs` with deterministic `Par::Seq` execution.
- Extended `qsim-math` with:
  - `MathError::EmptyVector` and `MathError::NotHermitian`.
  - `DenseVector` (physics-convention inner product, overflow/underflow-safe max-scaled norm and L2 distance, explicit `try_normalize`, `axpy`, `kronecker`).
  - `DenseMatrix` (row-major storage, transpose/conjugate/adjoint, trace, max-scaled Frobenius norm, matvec, matmul, Kronecker product, Hermiticity and unitarity checks).
  - `HermitianEigen` and `DenseMatrix::hermitian_eigen` (Hermitian symmetrization and deterministic `total_cmp` ascending ordering).
  - `backend_name()` diagnostic helper.
- Created `crates/qsim-core` (depending only on `qsim-math` and `thiserror`, zero direct `faer` dependency):
  - `CoreError` and `CoreResult`.
  - `Units` (`NATURAL`, `SI` via 2019 `PLANCK_H_SI / 2π`, validated `Units::custom`).
  - `HilbertSpace` (single, composite, and qubit factorizations with overflow-checked memory diagnostics).
  - `StateVector` and `UnnormalizedState` (explicit normalization policy, Born probabilities, overlap probabilities, global-phase comparison).
  - `LinearOperator`, `DenseOperator`, `HermitianOperator`, and `UnitaryOperator`.
  - `Observable` trait with realness check and single-pass non-negative variance `||(Â - <A>I)|ψ>||^2`.

### Added (Phase 0 — Research and Architecture)

- Initial virtual Cargo workspace (`Cargo.toml`, `rust-toolchain.toml`, `.gitignore`) with Rust edition 2024, `unsafe_code = "forbid"`, and `clippy::pedantic` enabled.
- Dual licensing under `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`).
- Governance and community documentation (`README.md`, `ROADMAP.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`).
- GitHub Actions CI workflow (`.github/workflows/ci.yml`) for Linux, macOS, and Windows plus issue and pull request templates.
- Technical documentation under `docs/`:
  - Technical Design Document (`docs/architecture/technical-design.md`).
  - Dependency Evaluation (`docs/architecture/dependency-evaluation.md`).
  - Mathematical Conventions (`docs/mathematical-foundations/conventions.md`).
- Foundational `qsim-math` crate containing:
  - `Complex64` alias and scalar helpers (`c64`, `c64_real`, `c64_imag`, `is_finite_c64`, `norm_sq_c64`, `approx_eq_f64`, `approx_eq_c64`).
  - `Tolerance` with `DEFAULT`, `STRICT`, and `RELAXED` presets and overflow-safe complex comparisons.
  - `MatrixShape` with zero-dimension and `usize` overflow validation plus checked `Complex64` byte sizing.
  - `MathError` and `MathResult` error types.
  - Comprehensive unit tests and doc-tests.
