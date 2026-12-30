# QSim-RS Architecture & Technical Design

This document describes the architecture, crate boundaries, linear-algebra backend isolation, type-level mathematical invariants, error-handling hierarchy, memory-scaling limits, and extension hooks of the **QSim-RS `v0.1.0`** codebase.

> **License:** Dual-licensed under `MIT OR Apache-2.0` (`LICENSE-MIT` and `LICENSE-APACHE`).  
> **Scope (`v0.1.0`):** Finite-dimensional, closed quantum systems (pure states, dense operators, time-independent Hamiltonians, and spectral Schrödinger dynamics).

---

## 1. Purpose and Scope Boundaries

QSim-RS is designed as **reusable scientific computing infrastructure** rather than a standalone application. Downstream crates can depend on `qsim` for the complete framework or integrate only a specific lower-level layer (for example, `qsim-math` or `qsim-core`) without pulling in higher layers.

Capabilities implemented in `v0.1.0`:
- Overflow-safe complex scalar, tolerance, shape, dense vector/matrix, and Hermitian eigensolver primitives (`qsim-math`).
- Ordered composite Hilbert-space descriptors, validated unit conventions (`ħ`), explicit-normalization state vectors, property-validated operators, and observables (`qsim-core`).
- Pauli and arbitrary spin-`s` operators, orthogonal projectors, multi-site tensor-product embeddings, operator algebra helpers, and unit-tagged Hamiltonians (`qsim-operators`).
- Canonical physical models: `SpinHalf`, `TwoLevelSystem`, truncated Fock-basis `HarmonicOscillator`, and finite-difference `ParticleInBox` (`qsim-systems`).
- Validated time grids, spectral matrix exponentials, cached unitary propagators, conservation diagnostics, and the time-independent Schrödinger equation solver (`qsim-solvers`).

Capabilities intentionally **outside** `v0.1.0` (see [ROADMAP.md](../../ROADMAP.md)):
- Density matrices, mixed states, partial traces, and Lindblad open-system master equations.
- Time-dependent Hamiltonians and adaptive ODE integrators.
- Sparse matrix storage, matrix-free Krylov/Lanczos evolution, tensor networks, and multithreaded/GPU backends.
- Serialization (`serde`), Python bindings, visualization tooling, and quantum circuit simulators.

---

## 2. Ecosystem Positioning

| Project | Language | Primary Focus | Design Lessons / Differentiation |
|---|---|---|---|
| **`QuTiP`** (`qutip.org`) | Python | Open & closed quantum dynamics, quantum optics | Strong separation between `Qobj` (data + composite tensor `dims`), model builders, and solver results carrying metadata. QSim-RS adopts explicit Hilbert-space factorizations and structured solver diagnostics while enforcing normalization and Hermiticity in Rust's type system. |
| **`TeNPy`** (`tenpy/tenpy`) | Python | Tensor networks for many-body physics | Clean layering between model definitions, tensor storage/symmetry backends, and numerical algorithms. |
| **`Quimb`** (`jcmgray/quimb`) | Python | Quantum information & many-body tensor networks | Composable operator construction and backend-swappable array abstractions. |
| **`QuantRS2`** (`cool-japan/quantrs`) | Rust | Quantum circuit simulation & computing | Focuses on gates and circuits; QSim-RS targets computational quantum physics (Hamiltonians, observables, Schrödinger dynamics). |
| **`qoqo` / `roqoqo`** (`HQSquantumsim/qoqo`) | Rust/Python | Quantum circuit IR & hardware interfaces | Reinforces backend-independent abstractions and optional Python interoperability. |
| **`qcgpu`** (`docs.rs/qcgpu`) | Rust | GPU-accelerated state-vector circuit simulator | Confirms that device-specific backends belong in decoupled optional crates. |
| **`Ferriq`** (`crates.io/crates/ferriq`) | Rust | Rust quantum computing tooling | QSim-RS differentiates via computational physics focus, explicit tolerances, and analytical validation. |

Core design pillars:
1. **Computational quantum physics first** — states, operators, Hamiltonians, observables, and closed-system dynamics.
2. **Backend decoupling** — physics crates never depend on `faer` or any concrete linear-algebra storage format.
3. **Explicit numerical invariants** — no silent state normalization, no silent unit mixing, no hidden epsilon thresholds, and no hidden panics in library code.
4. **Reproducible builds & tests** — tracked `Cargo.lock`, deterministic sequential execution (`Par::Seq`), and fixed `ChaCha` seeds in property tests.

---

## 3. Cargo Workspace Architecture & Dependency Graph

The workspace contains **11 Cargo members** (`resolver = "2"`, Rust edition `2024`, MSRV `1.85`): **6 publishable library crates** and **5 non-published verification/example members**. All dependency edges flow strictly downward with zero cycles:

```text
qsim (top-level facade & prelude)
 ├── qsim-solvers   (time grids, matrix exponentials, diagnostics, EvolutionSolver)
 │    ├── qsim-operators
 │    ├── qsim-core
 │    └── qsim-math
 │    └── [dev] qsim-systems (acyclic dev-dep for analytical evolution tests)
 ├── qsim-systems   (SpinHalf, TwoLevelSystem, HarmonicOscillator, ParticleInBox)
 │    ├── qsim-operators
 │    ├── qsim-core
 │    └── qsim-math
 ├── qsim-operators (Pauli/spin-s, ProjectionOperator, embeddings, algebra, Hamiltonian)
 │    ├── qsim-core
 │    └── qsim-math
 ├── qsim-core      (Units, HilbertSpace, StateVector, operators, Observable)
 │    └── qsim-math
 └── qsim-math      (Complex64, Tolerance, MatrixShape, DenseVector, DenseMatrix, HermitianEigen)
      └── [private mod backend] faer 0.24.4

Non-published workspace members (all depend on `qsim`):
 ├── integration-tests (qsim-integration-tests; [dev] proptest =1.7.0)
 ├── benchmarks        (qsim-benchmarks; [dev] qsim, criterion 0.7.0)
 ├── examples/spin_half
 ├── examples/two_level_system
 └── examples/harmonic_oscillator
```

### Exact Crate Dependency Matrix

| Crate | Workspace Dependencies | External Dependencies | Direct `faer`? |
|---|---|---|---|
| `qsim-math` | *(none)* | `faer` (`0.24.4`, `std` + `linalg`), `num-complex` (`0.4.6`), `thiserror` (`2.0`) | **Yes (private `src/backend.rs` only)** |
| `qsim-core` | `qsim-math` | `thiserror` | No |
| `qsim-operators` | `qsim-core`, `qsim-math` | `thiserror` | No |
| `qsim-systems` | `qsim-core`, `qsim-math`, `qsim-operators` | `thiserror` | No |
| `qsim-solvers` | `qsim-core`, `qsim-math`, `qsim-operators` (`[dev]` `qsim-systems`) | `thiserror` | No |
| `qsim` | `qsim-math`, `qsim-core`, `qsim-operators`, `qsim-systems`, `qsim-solvers` | *(none)* | No |
| `qsim-integration-tests` | `qsim` | `[dev]` `proptest` (`=1.7.0`, `std`) | No |
| `qsim-benchmarks` | `[dev]` `qsim` | `[dev]` `criterion` (`0.7.0`, `cargo_bench_support`) | No |
| `spin_half`, `two_level_system`, `harmonic_oscillator` | `qsim` | *(none)* | No |

### Intentionally Omitted Crates

- **No `qsim-backend` crate yet:** All dense CPU linear-algebra calls sit behind the private `qsim-math::backend` module (`pub(crate)` functions). Extracting a separate `qsim-backend` crate is deferred until a concrete second backend (sparse, SIMD-specialized, or GPU) justifies a public backend trait.
- **No `qsim-io` crate yet:** Serialization (`serde`) is excluded so core numerical types stay dependency-light and decoupled from file/wire schemas.

---

## 4. Linear-Algebra Backend Encapsulation (`faer` Seam)

[`crates/qsim-math/src/backend.rs`](../../crates/qsim-math/src/backend.rs) is declared privately (`mod backend;`, never `pub`) and is the **sole file in the entire workspace** that imports `faer`. It exposes:

- `BACKEND_NAME: &str = "faer-cpu"` (surfaced read-only via `qsim_math::backend_name()`).
- `matvec(shape, mat_data, vec_data)` — dense matrix-vector product `y = A x` via `faer::linalg::matmul::matmul`.
- `matmul_dense(lhs_shape, lhs_data, rhs_shape, rhs_data)` — dense matrix-matrix product `C = A B`.
- `kronecker_dense(lhs_shape, lhs_data, rhs_shape, rhs_data, out_shape)` — Kronecker product `C = A ⊗ B` via `faer::linalg::kron::kron`.
- `hermitian_eigen_dense(dim, sym_row_major)` — self-adjoint eigendecomposition via `faer::linalg::solvers::SelfAdjointEigen::new(..., Side::Lower)`.

Key boundary properties:
1. **Zero-conversion complex scalar:** `faer::c64` is a type alias for `num_complex::Complex<f64>`, matching `qsim_math::Complex64` directly.
2. **Row-major vs. column-major translation:** QSim-RS stores dense matrices in row-major order (`data[r * cols + c]`) to match textbook matrix notation and Kronecker indexing. `faer::Mat` uses column-major storage by default, so `to_faer_mat` and `from_faer_mat_checked` copy explicitly at the boundary.
3. **Output finiteness guard:** `from_faer_mat_checked` and the output loop of `matvec` validate every scalar with `is_finite_c64`, turning any intermediate overflow into `Err(MathError::NonFiniteScalar)`. `hermitian_eigen_dense` likewise verifies every returned eigenvalue is finite.
4. **Deterministic sequential execution:** `faer` is compiled with `default-features = false, features = ["std", "linalg"]` (disabling `rayon`), and every `matmul` call passes `Par::Seq`. Results do not fluctuate with thread-pool scheduling.
5. **Pre-1.0 churn isolation:** Any breaking API change in future `faer` `0.x` releases stays confined to `src/backend.rs`.

---

## 5. Type-Level Mathematical Invariants

Physical and mathematical invariants are enforced by constructors and reflected in distinct Rust types rather than runtime warnings or silent repairs.

### State Types (`qsim-core`)

| Type | Guaranteed Invariant | Legal Transitions |
|---|---|---|
| `UnnormalizedState` | Non-empty (`dim >= 1`), all amplitudes finite, valid `HilbertSpace` | `try_into_state(tol)` asserts `\|\psi\|_2 ≈ 1` without modifying entries; `normalize(tol)` explicitly divides by `\|\psi\|_2` (fails on zero norm `<= tol.abs()`); `from_state(&psi)` / `StateVector::to_unnormalized()` |
| `StateVector` | All `UnnormalizedState` invariants **plus** `\|\psi\|_2 ≈ 1` within construction `Tolerance` | `tensor_product` preserves unit norm; `basis(space, i)` produces an exact unit ket; `from_amplitudes_normalized` explicitly normalizes raw amplitudes |

### Operator & Physical Types (`qsim-core`, `qsim-operators`)

```text
DenseMatrix (qsim-math)
  └── DenseOperator (HilbertSpace domain & codomain checked on every apply/compose)
        ├── HermitianOperator  (endomorphism verified Â† = Â within Tolerance; implements Observable)
        │     ├── Hamiltonian        (pairs HermitianOperator with explicit Units ħ)
        │     └── ProjectionOperator (also verified idempotent P̂^2 = P̂ within Tolerance)
        └── UnitaryOperator    (endomorphism verified Û†Û = I within Tolerance;
                                apply_state checks norm preservation without renormalizing)
```

### Unit Safety (`Units`)

`qsim_core::Units` wraps a **private** `UnitsKind` enum (`Natural`, `Si`, `Custom(f64)`), making invalid values (`ħ <= 0`, `NaN`, `±Inf`) unrepresentable outside `Units::custom(hbar)`. Public constants are `Units::NATURAL` (`ħ = 1.0`) and `Units::SI` (`ħ = PLANCK_H_SI / (2π)` from the exact 2019 SI definition `PLANCK_H_SI = 6.626_070_15e-34`). `Hamiltonian` carries its `Units` value and rejects cross-unit arithmetic with `OperatorError::UnitsMismatch`.

### Core Traits

- `LinearOperator` (`qsim-core`): backend-independent linear map between `domain()` and `codomain()` Hilbert spaces, exposing `apply_unnormalized` and default `apply` returning `UnnormalizedState`.
- `Observable: LinearOperator` (`qsim-core`): adds `space()`, `tolerance()`, scale-aware `expectation_value`, cancellation-free `variance`, and `std_dev`. Implemented by `HermitianOperator`, `Hamiltonian`, and `ProjectionOperator`.
- `TimeEvolutionSolver` (`qsim-solvers`): algorithm-agnostic interface taking `(&Hamiltonian, &StateVector, TimeGrid)` and returning `SolverResult<EvolutionResult>`. Implemented by `EvolutionSolver`.

---

## 6. Error-Handling Architecture

Every library crate defines its own `thiserror::Error` enum and `Result<T, E>` alias. Higher-layer errors wrap lower-layer errors with `#[error(transparent)]` and `#[from]`, preserving exact root causes without losing type safety or allocating strings for common failures:

```text
MathError       (qsim-math)
  ▲  #[from]
CoreError       (qsim-core)
  ▲  #[from] (plus MathError)
OperatorError   (qsim-operators)
  ▲  #[from] (plus CoreError, MathError)
  ├── SystemError (qsim-systems)
  └── SolverError (qsim-solvers)
```

Design rules across all library crates:
- `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, `clippy::all`, and `clippy::pedantic`.
- Zero `.unwrap()` or `.expect()` in production library code (`crates/*/src/` outside `#[cfg(test)]`).
- Every fallible validation (non-finite scalars, negative tolerances, space/factorization mismatches, unit mismatches, Hermiticity/unitarity/idempotency drift, norm/energy drift, and non-finite evolution phases) returns an explicit typed error.
- See [Codebase Reference](codebase-reference.md) for the complete error-variant table.

---

## 7. Memory Footprint & Scaling Limits

Dense complex representations scale exponentially with qubit count $N$ ($\dim \mathcal{H} = 2^N$, `size_of::<Complex64>() == 16` bytes):

| Qubits $N$ | $\dim \mathcal{H} = 2^N$ | State Vector ($16 \cdot 2^N$) | Dense Operator / Matrix ($16 \cdot 4^N$) |
|---:|---:|---:|---:|
| 4 | 16 | 256 B | 4 KiB |
| 6 | 64 | 1 KiB | 64 KiB |
| 10 | 1,024 | 16 KiB | 16 MiB |
| 12 | 4,096 | 64 KiB | 256 MiB |
| 14 | 16,384 | 256 KiB | 4 GiB |
| 20 | 1,048,576 | 16 MiB | 16 TiB |
| 26 | 67,108,864 | 1 GiB | — |
| 30 | 1,073,741,824 | 16 GiB | — |

Overflow-checked pre-allocation estimators are built directly into the foundational types:
- `MatrixShape::checked_bytes_c64() -> Option<usize>`
- `DenseVector::checked_bytes() -> Option<usize>`
- `DenseMatrix::checked_bytes() -> Option<usize>`
- `HilbertSpace::state_vector_bytes() -> Option<usize>`
- `HilbertSpace::dense_operator_bytes() -> Option<usize>`

In practice, dense $O(N^3)$ eigendecomposition (`SpectralPropagator`) targets small-to-medium Hilbert spaces (tens to a few hundred/low-thousand dimensions depending on latency budget). Larger many-body systems require sparse or matrix-free representations.

---

## 8. Extensibility Hooks

The current layering supports future capabilities without rewriting existing crates:

1. **Additional time-independent solvers:** Implement `TimeEvolutionSolver` (e.g., Padé scaling-and-squaring or Krylov/Lanczos) returning `EvolutionResult` and `EvolutionDiagnostics`. Callers and `qsim-systems` models remain unchanged.
2. **Sparse or matrix-free operators:** Implement `LinearOperator` (and `Observable` when Hermitian) on sparse/CSR/matrix-free types so expectation values and evolution routines work polymorphically.
3. **Second compute backend:** Extract the `pub(crate)` adapter surface of `crates/qsim-math/src/backend.rs` into a `qsim-backend` crate once multithreaded (`rayon`), SIMD, or GPU backends are benchmarked and justified.
4. **Density matrices & open quantum systems:** Add density-matrix types (`Tr(ρ) = 1`, positive semidefinite) and Lindblad master-equation solver traits alongside (not tangled into) `StateVector` and `EvolutionSolver`.
5. **Opt-in serialization:** Gate `serde` derives behind an optional Cargo feature or dedicated `qsim-io` crate so core crates stay lightweight.

---

## Related Documentation

- [Codebase Reference & Crate Guide](codebase-reference.md)
- [Dependency Evaluation & Workspace Policy](dependency-evaluation.md)
- [Mathematical Conventions](../mathematical-foundations/conventions.md)
- [Numerical Methods & Spectral Evolution](../numerical-methods/spectral-evolution.md)
- [Testing, Benchmarking & Release Guide](../development/testing-and-release.md)
