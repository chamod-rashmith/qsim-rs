# QSim-RS Roadmap

Development proceeds incrementally. Each phase must compile cleanly, pass all tests and lints, and satisfy its scientific validation criteria before the next begins.

## Phase 0 — Research and Architecture *(Complete)*

- Study existing ecosystems (QuTiP, TeNPy, Quimb, QuantRS2, qoqo/roqoqo, qcgpu, Ferriq).
- Evaluate Rust numerical dependencies (`faer`, `nalgebra`, `ndarray`, `num-complex`, `thiserror`, `approx`, `proptest`, `criterion`).
- Establish acyclic workspace DAG and crate responsibilities.
- Record mathematical conventions and architectural design.
- Initialize Cargo workspace, dual licensing, governance docs, CI workflow, and foundational `qsim-math` primitives (`Complex64`, `Tolerance`, `MatrixShape`, `MathError`).

## Phase 1 — Core Mathematics *(Complete)*

- Integrated `faer 0.24.4` privately inside `qsim-math::backend`.
- Implemented `DenseVector`, row-major `DenseMatrix`, inner products, overflow-safe norms, adjoints, Kronecker products, Hermiticity/unitarity checks, and sorted `HermitianEigen`.
- Created `qsim-core` with `CoreError`, `Units`, `HilbertSpace`, `StateVector`, `UnnormalizedState`, `LinearOperator`, `DenseOperator`, `HermitianOperator`, `UnitaryOperator`, and `Observable`.
- Enforced `missing_docs = "deny"` and comprehensive inline/rustdoc documentation workspace-wide.

## Phase 2 — Hamiltonians and Quantum Systems *(Complete)*

- Created `qsim-operators` with identity, Pauli matrices, general spin-`s` operators, orthogonal `ProjectionOperator`, composite single-/two-site tensor-product embeddings, commutators/anticommutators/linear combinations/powers, and unit-tagged `Hamiltonian`.
- Created `qsim-systems` with `SpinHalf`, `TwoLevelSystem`, truncated Fock-basis `HarmonicOscillator`, and finite-difference 1D `ParticleInBox`.
- Validated SU(2) commutation relations, spectra, coherent-state moments, truncation boundary commutators, and second-order spatial convergence against analytical formulas.

## Phase 3 — Quantum Dynamics *(Complete)*

- Created `qsim-solvers` with `SolverError`, `TimeGrid`, `SolverConfig`, `TimeEvolutionSolver`, `SpectralPropagator`, `hermitian_matrix_exponential`, `spectral_unitary_propagator`, spectral `EvolutionSolver`, `EvolutionResult`, and norm/energy conservation diagnostics.
- Created top-level `qsim` facade crate and `qsim::prelude::*` matching the Proposal §8.2 target API verbatim.
- Validated time evolution analytically against Larmor precession (natural and SI units), resonant/detuned Rabi oscillations, truncated harmonic oscillator coherent-state motion, and 1D infinite-well superposition beating.
- Documented spectral evolution algorithm, complexity, and numerical limitations in `docs/numerical-methods/spectral-evolution.md`.

## Phase 4 — Scientific Validation and v0.1.0 MVP Release *(Complete)*

- Added standalone `integration-tests/` suite covering all 5 Proposal §10.2 analytical benchmarks (including interacting two-spin Heisenberg exchange), deterministic seeded `proptest` invariants, and API/error-boundary regression tests.
- Added runnable scientific examples (`spin_half`, `two_level_system`, `harmonic_oscillator`).
- Added reproducible Criterion benchmark suite (`benchmarks/benches/quantum_evolution.rs`).
- Removed unused `tolerance` parameter from `hermitian_matrix_exponential` and filled in `LICENSE-APACHE` copyright line.
- Added user tutorial (`docs/tutorials/getting-started.md`), developer/release guide (`docs/development/testing-and-release.md`), and expanded cross-platform CI.
- Ready to tag and publish `v0.1.0` once the remote repository URL is finalized.

## Phase 5 — Advanced Quantum Mechanics *(Next — Future)*

- Density matrices, mixed states, and partial traces.
- Projective/POVM measurements and sampling.
- Open quantum systems and Lindblad master equation solvers.
- Time-dependent Hamiltonians.

## Phase 6 — Advanced Numerical Methods *(Future)*

- Sparse operator representations (likely via `faer::sparse`).
- Krylov subspace / Lanczos time evolution and Padé matrix exponentials.
- Adaptive ODE integration.
- Tensor network primitives and multithreaded CPU execution (`rayon`).

## Phase 7 — Ecosystem Expansion *(Future)*

- Optional serialization (`qsim-io` / `serde`).
- Optional Python bindings (`PyO3`).
- Optional GPU backends (`qsim-backend`).
- Quantum circuit / quantum information modules and external interoperability.
