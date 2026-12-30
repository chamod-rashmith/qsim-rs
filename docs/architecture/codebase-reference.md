# Codebase Reference & Crate Guide

This guide provides a file-by-file map of the **QSim-RS `v0.1.0`** codebase, tracing every workspace crate, module, public type, key invariant, and error variant directly to its source file.

---

## 1. Repository Layout

```text
qsim-rs/
├── Cargo.toml                         # 11-member virtual workspace, shared deps, strict lints
├── Cargo.lock                         # Tracked lockfile for reproducible builds
├── rust-toolchain.toml                # Pins stable toolchain with rustfmt and clippy
├── LICENSE-MIT / LICENSE-APACHE       # Dual MIT OR Apache-2.0 license texts
├── README.md                          # Overview, mathematics summary, quick start
├── CONTRIBUTING.md / CODE_OF_CONDUCT.md / SECURITY.md / ROADMAP.md / CHANGELOG.md
├── .github/
│   ├── workflows/ci.yml               # Linux/macOS/Windows CI matrix
│   ├── ISSUE_TEMPLATE/                # Bug report and feature request templates
│   └── PULL_REQUEST_TEMPLATE.md
├── crates/
│   ├── qsim-math/                     # Complex scalars, Tolerance, MatrixShape, dense LA, EVD
│   │   └── src/{lib,backend,complex,error,tolerance,shape,vector,matrix,eigensolver}.rs
│   ├── qsim-core/                     # Units, HilbertSpace, states, operators, Observable
│   │   └── src/{lib,error,units,space,state,operator,observable}.rs
│   ├── qsim-operators/                # Pauli/spin-s, projectors, embeddings, algebra, Hamiltonian
│   │   └── src/{lib,error,spin,projection,tensor_product,algebra,hamiltonian}.rs
│   ├── qsim-systems/                  # SpinHalf, TwoLevelSystem, HarmonicOscillator, ParticleInBox
│   │   └── src/{lib,error,spin_system,two_level,oscillator,particle}.rs
│   ├── qsim-solvers/                  # TimeGrid, SolverConfig, SpectralPropagator, EvolutionSolver
│   │   └── src/{lib,error,time_grid,diagnostics,traits,exponential,evolution}.rs
│   └── qsim/                          # Facade crate re-exporting all layers + prelude
│       └── src/lib.rs
├── integration-tests/                 # Analytical benchmarks, seeded proptests, regression locks
│   ├── src/lib.rs
│   └── tests/{analytical_benchmarks,property_invariants,regression_tests}.rs
├── benchmarks/                        # Criterion 0.7.0 benchmark suite
│   ├── src/lib.rs
│   └── benches/quantum_evolution.rs
├── examples/
│   ├── spin_half/src/main.rs
│   ├── two_level_system/src/main.rs
│   └── harmonic_oscillator/src/main.rs
└── docs/                              # Architecture, math, numerical methods, tutorials, dev guides
```

---

## 2. End-to-End Execution Flow

Tracing a typical closed-system simulation (`SpinHalf` → `EvolutionSolver::evolve`):

```text
SpinHalf::new()
  └─ constructs H(2) HilbertSpace, Units::NATURAL, Tolerance::DEFAULT,
     and pre-validates 6 canonical eigenstates (|↑>, |↓>, |±x>, |±y>)
        │
        ▼
SpinHalf::hamiltonian_z(omega)
  └─ spin_z(1, units) ─► HermitianOperator ─► Hamiltonian::from_weighted_terms
        │
        ▼
TimeGrid::uniform(t_start, t_end, num_steps)
  └─ validates finiteness, t_end > t_start, drift-free spacing, strict monotonicity
        │
        ▼
EvolutionSolver::evolve(&hamiltonian, &initial_state, grid)
  ├─ 1. Verifies hamiltonian.space() == initial_state.space()
  ├─ 2. SpectralPropagator::new(&hamiltonian, tol)
  │       └─ DenseMatrix::hermitian_eigen(tol)
  │             ├─ validates square + is_hermitian(tol)
  │             ├─ symmetrizes H_sym = 0.5 * (H + H†) with real diagonal
  │             ├─ calls private qsim_math::backend::hermitian_eigen_dense
  │             │     └─ faer::SelfAdjointEigen::new(mat, Side::Lower)
  │             └─ sorts eigenpairs deterministically via f64::total_cmp
  ├─ 3. Projects initial state once: c = V† |ψ(t_0)>  (O(N^2))
  ├─ 4. Stores initial_state.clone() verbatim at index 0 (no V V† round-trip)
  ├─ 5. For each t_k (k >= 1), with dt = t_k - t_0:
  │       ├─ phase_j = exp(-i E_j dt / ħ) via f64::sin_cos (rejects non-finite phase)
  │       ├─ |ψ(t_k)> = V (phase_j * c_j)  (O(N^2))
  │       ├─ checks norm drift |<ψ|ψ> - 1| against SolverConfig::max_norm_drift
  │       ├─ wraps into StateVector::from_vector (no silent renormalization)
  │       └─ checks energy drift |<Ĥ>(t_k) - <Ĥ>(t_0)| against tol
  └─ 6. Returns EvolutionResult { time_grid, states, diagnostics }
```

---

## 3. Crate-by-Crate Module Reference

### 3.1 `qsim-math` (`crates/qsim-math/src/`)

Foundational numerical layer with **zero physics types**. Sole workspace crate depending on `faer 0.24.4`.

| File | Key Public Items | Responsibilities & Invariants |
|---|---|---|
| `lib.rs` | Re-exports + `backend_name() -> &'static str` | Declares private `mod backend;`; returns `"faer-cpu"`. |
| `backend.rs` *(private)* | `BACKEND_NAME`, `matvec`, `matmul_dense`, `kronecker_dense`, `hermitian_eigen_dense` | Sole importer of `faer`. Converts row-major slices to/from column-major `faer::Mat`, uses `Par::Seq`, and validates finiteness on all outputs. |
| `complex.rs` | `Complex64`, `c64`, `c64_real`, `c64_imag`, `is_finite_c64`, `norm_sq_c64`, `approx_eq_f64`, `approx_eq_c64` | Aliases `num_complex::Complex<f64>` and provides `const` constructors, finiteness checks, `re*re + im*im`, and `Tolerance`-backed equality wrappers. |
| `tolerance.rs` | `Tolerance` (`DEFAULT` `1e-12`, `STRICT` `1e-14`, `RELAXED` `1e-9`) | Non-negative finite `(abs, rel)` pair. Methods: `new`, `abs_only`, `abs`, `rel`, `approx_eq_real`, `approx_eq_complex` (`hypot`), `is_zero_real`, `is_zero_complex`. Non-finite operands always return `false`. |
| `shape.rs` | `MatrixShape` | Non-zero `(rows, cols)` with overflow-checked `rows * cols`. Methods: `new`, `square`, `rows`, `cols`, `is_square`, `len`, `is_empty`, `transposed` (`const fn`, panic-free), `checked_bytes_c64`. |
| `vector.rs` | `DenseVector` | Non-empty finite vector of `Complex64`. Constructors: `new`, `from_slice`, `zeros`, `basis`, `from_fn`. Operations: `len`, `is_empty`, `as_slice`, `get`, `checked_bytes`, `inner_product` (physics convention `⟨a|b⟩`), max-scaled `norm`, `norm_sq` (with overflow/underflow fallback), `try_normalize`, `scale`, `add`, `sub`, `axpy`, `conjugate`, `kronecker`, max-scaled `l2_distance`, `approx_eq`. |
| `matrix.rs` | `DenseMatrix` | Row-major finite matrix (`data.len() == shape.len()`). Constructors: `from_row_major`, `zeros`, `identity`, `diagonal`, `from_fn`. Accessors: `shape`, `rows`, `cols`, `is_square`, `get`, `as_row_major_slice`, `column`, `row`, `checked_bytes`. Ops: `transpose`, `conjugate`, `adjoint`, `trace`, max-scaled `frobenius_norm`, `add`, `sub`, `scale`, `matvec`, `matmul`, `kronecker`, `hermiticity_deviation`, `is_hermitian`, `unitarity_deviation`, `is_unitary`, `approx_eq`. |
| `eigensolver.rs` | `HermitianEigen`, `DenseMatrix::hermitian_eigen` | Verifies square + Hermiticity, explicitly symmetrizes `0.5 * (H + H†)` with real diagonal, invokes `backend::hermitian_eigen_dense`, sorts ascending via `f64::total_cmp`. Methods: `dim`, `eigenvalues`, `eigenvectors`, `eigenvector(index)`, `reconstruct`. |
| `error.rs` | `MathError`, `MathResult<T>` | 12 typed numerical error variants (see Section 4). |

---

### 3.2 `qsim-core` (`crates/qsim-core/src/`)

Core quantum-mechanics abstractions. Depends only on `qsim-math` and `thiserror`.

| File | Key Public Items | Responsibilities & Invariants |
|---|---|---|
| `lib.rs` | Re-exports `Complex64`, `Tolerance`, and all module items | Public crate surface. |
| `units.rs` | `PLANCK_H_SI`, `HBAR_SI`, `Units` | Exact 2019 SI Planck constant (`6.626_070_15e-34`) and `HBAR_SI = PLANCK_H_SI / (2π)`. `Units` wraps private `UnitsKind`; exposes `NATURAL`, `SI`, `natural()`, `si()`, `custom(hbar)`, `is_natural()`, `is_si()`, `hbar()`. Implements `Default` (`NATURAL`) and `Display`. |
| `space.rs` | `HilbertSpace` | Tracks ordered subsystem dims `[d_0, ..., d_{m-1}]` (`>= 1` subsystem, each `d_k >= 1`, checked `total_dim`). Distinguishes `H(4)` from `H(2 ⊗ 2)`. Constructors: `new`, `composite`, `qubits`. Methods: `dim`, `subsystem_dims`, `num_subsystems`, `is_composite`, `tensor_product`, `state_vector_bytes`, `dense_operator_bytes`. Implements `Display` (e.g. `"H(2 ⊗ 2)"`), `Eq`, `Hash`. |
| `state.rs` | `UnnormalizedState`, `StateVector`, internal `ensure_same_space` | Enforces explicit normalization. `UnnormalizedState`: `new`, `from_vector`, `from_state`, `space`, `dim`, `amplitudes`, `as_vector`, `norm_sq`, `norm`, `inner_product`, `scale`, `add`, `sub`, `tensor_product`, `try_into_state(tol)`, `normalize(tol)`. `StateVector`: `new`, `from_vector`, `from_amplitudes_normalized`, `basis`, `space`, `dim`, `amplitudes`, `as_vector`, `norm_sq`, `norm`, `inner_product`, `overlap_probability`, `probabilities`, `basis_probability`, `tensor_product`, `to_unnormalized`, `approx_eq`, `approx_eq_up_to_global_phase`. |
| `operator.rs` | `LinearOperator`, `DenseOperator`, `HermitianOperator`, `UnitaryOperator` | `LinearOperator` trait (`domain`, `codomain`, `apply_unnormalized`, default `apply`). `DenseOperator`: `new`, `from_row_major`, `rectangular`, `identity`, `zeros`, `diagonal`, `matrix`, `is_endomorphism`, `adjoint`, `compose` (`lhs ∘ rhs`), `add`, `sub`, `scale`, `trace`, `tensor_product`, `is_hermitian`, `hermiticity_deviation`, `is_unitary`, `unitarity_deviation`, `approx_eq`. `HermitianOperator`: verifies `Â† = Â`, exposes `eigensystem`, `add`, `scale_real`, `tensor_product`, implements `Observable`. `UnitaryOperator`: verifies `Û†Û = I`, exposes `adjoint`, `compose`, `tensor_product`, and norm-preserving `apply_state`. |
| `observable.rs` | `Observable` trait | Requires `LinearOperator`. Default `expectation_value` checks scale-aware imaginary bound `tol.abs() + tol.rel() * |Re<A>|`; default `variance` evaluates `||(Â - <A>I)|ψ>||^2`; default `std_dev` returns `sqrt(variance)`. |
| `error.rs` | `CoreError`, `CoreResult<T>` | Wraps `MathError` plus 11 domain-specific error variants. |

---

### 3.3 `qsim-operators` (`crates/qsim-operators/src/`)

Physical operators, composite embeddings, operator algebra, and Hamiltonians. Depends on `qsim-core`, `qsim-math`, and `thiserror`.

| File | Key Public Items | Responsibilities & Invariants |
|---|---|---|
| `spin.rs` | `identity`, `pauli_{x,y,z,plus,minus}`, `spin_{plus,minus,x,y,z,squared}` | Single-qubit Pauli matrices (validated with `Tolerance::STRICT`) and general spin-`s` (`two_s = 2s`, `1 <= two_s <= u32::MAX / 2`, dimension `2s + 1`, ordered `|m=+s> ... |m=-s>`). Uses exact integer radicands `k * (2s + 1 - k)` for `Ŝ_+`. |
| `projection.rs` | `ProjectionOperator` | Verified Hermitian + idempotent (`P̂^2 = P̂`) wrapper implementing `LinearOperator` and `Observable`. Constructors: `new`, `from_state`, `basis`, `subspace`. Methods: `as_hermitian`, `as_operator`, `space`, `tolerance`, `complement` (`I - P̂`), exact-integer `rank`, `probability`, `project` (`UnnormalizedState`), `project_and_normalize`. |
| `tensor_product.rs` | `tensor_product_many`, `tensor_product_hermitian_many`, `embed_operator`, `embed_hermitian`, `embed_two_site` | Left-to-right (MSB-first) tensor products and single-/two-site subsystem embeddings preserving exact composite `HilbertSpace` factorizations. `embed_two_site` accepts sites in either order and rejects `site_a == site_b` with `DuplicateSubsystemIndex`. |
| `algebra.rs` | `commutator`, `anticommutator`, `linear_combination`, `hermitian_linear_combination`, `operator_power` | `[Â, B̂]`, `{Â, B̂}`, weighted sums (with finiteness checks and Hermiticity re-validation), and `O(log k)` binary exponentiation `Â^k` (`Â^0 = I`). Note: `linear_combination`, `hermitian_linear_combination`, and `operator_power` are accessed via `qsim::operators::*` (not re-exported in `qsim::prelude`). |
| `hamiltonian.rs` | `Hamiltonian` | Pairs a `HermitianOperator` with its `Units` (`ħ`). Implements `LinearOperator` and `Observable`. Constructors: `new`, `from_dense`, `from_row_major`, `from_weighted_terms`, `from_sum`, `non_interacting`. Arithmetic: `add`, `sub`, `scale` (real). Spectral & energy queries: `eigensystem`, `eigenvalues`, `eigenstates`, `ground_state`, `energy_expectation`, `energy_variance`. |
| `error.rs` | `OperatorError`, `OperatorResult<T>` | Wraps `CoreError` and `MathError` plus 8 operator/embedding error variants. |

---

### 3.4 `qsim-systems` (`crates/qsim-systems/src/`)

Canonical textbook physical systems built cleanly on top of `qsim-operators` and `qsim-core`.

| File | Key Public Items | Responsibilities & Invariants |
|---|---|---|
| `spin_system.rs` | `SpinHalf` | Single spin-1/2 on `H(2)`. Pre-validates 6 canonical eigenstates (`spin_up`, `spin_down`, `spin_plus_x`, `spin_minus_x`, `spin_plus_y`, `spin_minus_y`) inside `with_units` so accessors are infallible. Also provides `new`, `bloch_state(theta, phi)`, `sigma_{x,y,z}`, `s_{x,y,z}`, `hamiltonian_z(omega)`, and `hamiltonian_field(omega_x, omega_y, omega_z)`. |
| `two_level.rs` | `TwoLevelSystem` | Driven Rabi model `Ĥ = (ħ Δ / 2) σ_z + (ħ Ω / 2) σ_x`. Methods: `new`, `with_units`, `detuning`, `coupling`, `effective_rabi_frequency` (`f64::hypot`), `analytical_eigenvalues`, `ground_basis_state`, `excited_basis_state`, `hamiltonian`, `sigma_{x,y,z}`. |
| `oscillator.rs` | `HarmonicOscillator` | Truncated Fock basis (`N >= 2`, `dim <= u32::MAX`). Methods: `new`, `with_parameters(dim, mass, omega, units, tol)`, `annihilation`, `creation`, `number_operator`, `position_operator`, `momentum_operator`, `hamiltonian`, `fock_state`, recurrence-based `coherent_state(alpha)`, `coherent_truncation_tail_weight(alpha)`, `analytical_energy(n)`. |
| `particle.rs` | `ParticleInBox` | 1D infinite well `[0, L]` with `M >= 2` interior points (`M + 1 <= u32::MAX`), Dirichlet BCs, centered finite-difference `T̂`. Methods: `new`, `with_parameters(length, mass, num_interior_points, units, tol)`, `grid_spacing`, `grid_points`, `analytical_continuum_energy(level)` (1-indexed), `analytical_discrete_energy(level)`, `analytical_eigenstate(level)`, `position_operator`, `kinetic_operator`, `hamiltonian`, `hamiltonian_with_potential(fn(f64) -> f64)`. |
| `error.rs` | `SystemError`, `SystemResult<T>` | Wraps `CoreError`, `OperatorError`, and `MathError` plus `InvalidParameter`, `InvalidTruncation`, and `LevelOutOfBounds`. |

---

### 3.5 `qsim-solvers` (`crates/qsim-solvers/src/`)

Closed-system time-evolution engine and diagnostics.

| File | Key Public Items | Responsibilities & Invariants |
|---|---|---|
| `time_grid.rs` | `TimeGrid` | Non-empty, finite, strictly increasing sample-time sequence. Constructors: `uniform(t_start, t_end, num_steps)` (inclusive endpoints, `num_steps + 1` points, drift-free `t_start + span * (k / N)`), `from_points(vec)`, `single(t)`. Accessors: `points`, `len`, `is_empty`, `t_start`, `t_end`, `duration`, `num_steps`, `is_uniform(tol)`. |
| `diagnostics.rs` | `DEFAULT_MAX_NORM_DRIFT` (`1e-10`), `SolverConfig`, `EvolutionDiagnostics`, `EvolutionResult` | `SolverConfig` controls `tolerance`, `max_norm_drift`, `enforce_norm_conservation`, and `enforce_energy_conservation`. `EvolutionDiagnostics` records `solver_name`, `backend_name`, `tolerance`, `units`, `num_time_points`, initial/final/max norm drift, and initial/final/max energy drift. `EvolutionResult` stores `time_grid`, `states`, `diagnostics`, plus trajectory queries `expectation_values`, `basis_probabilities`, and `overlap_probabilities`. |
| `traits.rs` | `TimeEvolutionSolver` | Algorithm-independent solver contract (`name`, `config`, `evolve`). |
| `exponential.rs` | `hermitian_matrix_exponential`, `spectral_unitary_propagator`, `SpectralPropagator` | `hermitian_matrix_exponential(operator, alpha)` computes `exp(α Â)` for any finite complex `α` (including imaginary-time `α = -β`), using `operator.tolerance()`. `SpectralPropagator` caches `HermitianEigen` once and provides `operator_at(dt)`, `project_state(state)`, `reconstruct_evolved_vector(coeffs, dt)`, and `evolve_state(initial_state, dt)`. Phase factors use `f64::sin_cos`. |
| `evolution.rs` | `SPECTRAL_SOLVER_NAME` (`"spectral-decomposition"`), `EvolutionSolver` | Implements `TimeEvolutionSolver` (plus inherent `evolve`). Preserves `initial_state` directly at index `0`, checks norm and energy conservation at every step, and widens `StateVector` norm-check tolerance to match an explicitly raised `max_norm_drift` without ever renormalizing amplitudes. |
| `error.rs` | `SolverError`, `SolverResult<T>` | Wraps `CoreError`, `OperatorError`, and `MathError` plus 6 solver/grid/conservation error variants. |

---

### 3.6 `qsim` (`crates/qsim/src/lib.rs`)

Thin facade re-exporting:
- Modules: `qsim::math` (`qsim_math`), `qsim::core` (`qsim_core`), `qsim::operators` (`qsim_operators`), `qsim::systems` (`qsim_systems`), `qsim::solvers` (`qsim_solvers`).
- `qsim::prelude::*`: convenience re-export of all core types, spin/Pauli/embedding/commutator/anticommutator functions, physical systems, and spectral solver APIs. *(Note: `linear_combination`, `hermitian_linear_combination`, `operator_power`, and `qsim::math::backend_name` are intentionally accessed via their module paths rather than `prelude`.)*

---

### 3.7 Verification, Examples & Benchmarks

| Workspace Member | Files | Contents |
|---|---|---|
| `integration-tests` | `src/lib.rs` | Shared test assertion helpers: `assert_approx_real`, `assert_approx_complex`, `assert_valid_probabilities`. |
| `integration-tests` | `tests/analytical_benchmarks.rs` | 6 analytical tests: Larmor precession (natural & SI), resonant/detuned Rabi oscillations, harmonic oscillator coherent motion + truncation convergence + SI spectrum, 1D infinite well `O(Δx^2)` convergence + beating, and 2-spin Heisenberg exchange (spectrum, swap probability, unitarity, group law, time reversal). |
| `integration-tests` | `tests/property_invariants.rs` | 3 deterministic seeded `proptest` suites (32-byte `ChaCha` seeds, 32 cases each): state invariants, Hermitian spectral invariants, and unitary evolution invariants. |
| `integration-tests` | `tests/regression_tests.rs` | 6 contract locks: quick-start workflow, no silent normalization, `HilbertSpace` factorization & unit mismatch, oscillator boundary commutator, non-finite input rejection, and explicit `NormDriftExceeded`. |
| `examples` | `spin_half/src/main.rs` | Larmor precession & Bloch diagnostics compared to closed-form `cos(ωt)` / `sin(ωt)`. |
| `examples` | `two_level_system/src/main.rs` | Resonant and detuned Rabi oscillation curves compared to analytical `P_1(t)`. |
| `examples` | `harmonic_oscillator/src/main.rs` | Truncated coherent-state motion (`N=20`, `α=1.5`), Poisson tail weight, and uncertainty product `Δx·Δp`. |
| `benchmarks` | `benches/quantum_evolution.rs` | Criterion `0.7.0` groups: `hermitian_eigen` (`N=8,16,32,64`), `spectral_evolution` (50 intervals, `N=8,16,32,64`), and `two_site_spin_chain` (4 and 5 qubits). |

---

## 4. Error Variant Cross-Reference

| Error Enum | Variants |
|---|---|
| `MathError` (`qsim-math`) | `InvalidTolerance`, `NonFiniteScalar`, `EmptyVector`, `ZeroDimension`, `DimensionOverflow`, `ShapeMismatch`, `NotSquare`, `NotHermitian`, `LengthMismatch`, `IndexOutOfBounds`, `ZeroNorm`, `DecompositionFailed` |
| `CoreError` (`qsim-core`) | `Math` *(transparent)*, `InvalidHbar`, `EmptyHilbertSpace`, `ZeroSubsystemDimension`, `HilbertSpaceOverflow`, `HilbertSpaceMismatch`, `DimensionMismatch`, `NotNormalized`, `NotHermitian`, `NotUnitary`, `NonRealExpectation`, `BasisIndexOutOfBounds` |
| `OperatorError` (`qsim-operators`) | `Core` *(transparent)*, `Math` *(transparent)*, `UnitsMismatch`, `EmptyTermList`, `InvalidSpinQuantumNumber`, `SubsystemIndexOutOfBounds`, `DuplicateSubsystemIndex`, `SubsystemDimensionMismatch`, `InvalidParameter`, `NotProjector` |
| `SystemError` (`qsim-systems`) | `Core` *(transparent)*, `Operator` *(transparent)*, `Math` *(transparent)*, `InvalidParameter`, `InvalidTruncation`, `LevelOutOfBounds` |
| `SolverError` (`qsim-solvers`) | `Core` *(transparent)*, `Operator` *(transparent)*, `Math` *(transparent)*, `InvalidTimeGrid`, `InvalidConfig`, `NormDriftExceeded`, `EnergyDriftExceeded`, `NonFinitePhase`, `TimeIndexOutOfBounds` |

---

## Related Documentation

- [Architecture & Technical Design](technical-design.md)
- [Mathematical Conventions](../mathematical-foundations/conventions.md)
- [Numerical Methods & Spectral Evolution](../numerical-methods/spectral-evolution.md)
- [Getting Started Tutorial](../tutorials/getting-started.md)
- [Testing, Benchmarking & Release Guide](../development/testing-and-release.md)
