# QSim-RS Technical Design Document (v0.1.0 MVP)

> **Status:** Proposed (Phase 0 Deliverable — awaiting review before Phase 1)  
> **Target Release:** `v0.1.0`  
> **Scope:** Finite-dimensional, closed quantum systems (pure states, dense operators, time-independent Hamiltonians)

---

## 1. Purpose and Scope

This document defines the architecture, crate boundaries, public API blueprint, numerical invariants, scaling limits, and scientific validation plan for the QSim-RS `v0.1.0` MVP and explains how the design accommodates future phases (density matrices, open systems, sparse/Krylov solvers, tensor networks, Python bindings, and GPU backends) without major rewrites.

Out of scope for `v0.1.0`:
- Density matrices, mixed states, partial traces, Lindblad master equations (Phase 5).
- Time-dependent Hamiltonians and adaptive ODE solvers (Phase 5–6).
- Sparse matrix operators, Krylov/Lanczos evolution, tensor networks, parallel execution (Phase 6).
- Serialization (`qsim-io`), Python bindings, visualization, quantum circuit simulators, and GPU backends (Phase 7).

---

## 2. Ecosystem Study and Differentiation

| Project | Language | Primary Focus | Key Design Lessons / Differentiation |
|---|---|---|---|
| **QuTiP** (`qutip.org`) | Python | Open & closed quantum dynamics, quantum optics | Strong separation between `Qobj` (operator/state data + composite tensor `dims`), physics builders, and solver result objects carrying metadata/expectation traces. QSim-RS adopts explicit Hilbert-space structure and structured solver results while enforcing normalization and Hermiticity via Rust's type system rather than runtime warnings. |
| **TeNPy** (`tenpy/tenpy`) | Python | Tensor networks for many-body physics | Clear layering between lattice/model definitions, tensor storage/symmetry backends, and numerical algorithms. |
| **Quimb** (`jcmgray/quimb`) | Python | Quantum information and many-body tensor networks | Clean composable operator construction and backend-swappable array abstractions. |
| **QuantRS2** (`cool-japan/quantrs`) | Rust | Quantum circuit simulation & computing | Demonstrates active Rust quantum computing interest focused on circuits/gates rather than computational quantum physics. |
| **qoqo / roqoqo** (`HQSquantumsim/qoqo`) | Rust/Python | Quantum circuit IR and hardware interfaces | Highlights value of backend-independent representations and optional Python interoperability. |
| **qcgpu** (`docs.rs/qcgpu`) | Rust | GPU-accelerated state-vector circuit simulator | Specialized backend; reinforces keeping GPU/device abstractions optional and decoupled from physics definitions. |
| **Ferriq** (`crates.io/crates/ferriq`) | Rust | Rust quantum computing tooling | Confirms ecosystem breadth; QSim-RS differentiates by starting with computational quantum physics (Hamiltonians, observables, time-dependent Schrödinger equation, analytical benchmarks). |

**QSim-RS Differentiation:**
1. Computational quantum physics first (states, operators, Hamiltonians, observables, Schrödinger dynamics), not a duplicate gate-based circuit simulator.
2. Strict separation between physics abstractions and linear-algebra storage/backend internals.
3. Type-enforced mathematical invariants (no silent normalization, no unchecked non-finite states, explicit Hermiticity tolerances).
4. Documented conventions, analytical validation against closed-form physics, and reproducible workspace builds (`Cargo.lock` tracked).

---

## 3. Reviewed Cargo Workspace Dependency Graph

Proposal §6.3 sketched a conceptual vertical stack where arrow direction could be misread as "depends on" vs "feeds into." In Cargo, **all dependency edges must point downward toward lower-level crates** with zero cycles:

```text
qsim  (public facade & prelude — Phase 3)
 ├── qsim-systems   (reference physical models — Phase 2–4)
 │    ├── qsim-operators
 │    └── qsim-core
 ├── qsim-solvers   (time grids, evolution traits & solvers — Phase 3)
 │    ├── qsim-operators
 │    ├── qsim-core
 │    └── qsim-math
 ├── qsim-operators (Pauli, spin, projectors, tensor products, Hamiltonian — Phase 2)
 │    ├── qsim-core
 │    └── qsim-math
 ├── qsim-core      (HilbertSpace, Units, StateVector, operator/observable traits — Phase 1–2)
 │    └── qsim-math
 └── qsim-math      (Complex64, Tolerance, MatrixShape, errors, dense LA & eigensolver — Phase 0–1)
```

### Crate Responsibilities and Incremental Creation

| Crate | Phase | Responsibility | Depends On (workspace) |
|---|---|---|---|
| `qsim-math` | Phase 0 (foundations), Phase 1 (dense LA) | `Complex64`, `Tolerance`, `MatrixShape`, `MathError`, dense vectors/matrices, Hermitian eigensolver, internal `backend` module encapsulating `faer`. Zero physics types. | *(none)* |
| `qsim-core` | Phase 1–2 | `CoreError`, `HilbertSpace`, `Units`, `StateVector`, `UnnormalizedState`, `LinearOperator`, `DenseOperator`, `HermitianOperator`, `UnitaryOperator`, `Observable`. | `qsim-math` |
| `qsim-operators` | Phase 2 | Identity, Pauli matrices ($\sigma_x, \sigma_y, \sigma_z$), spin operators ($\hat{S}_x, \hat{S}_y, \hat{S}_z, \hat{S}_+, \hat{S}_-$), projectors, Kronecker/tensor products, operator algebra, validated `Hamiltonian`. | `qsim-core`, `qsim-math` |
| `qsim-solvers` | Phase 3 | `TimeGrid`, `SolverConfig`, `TimeEvolutionSolver` trait, `EvolutionSolver` (spectral), `EvolutionResult`, `EvolutionDiagnostics`. | `qsim-core`, `qsim-math`, `qsim-operators` |
| `qsim-systems` | Phase 2–4 | `SpinHalf`, `TwoLevelSystem`, truncated `HarmonicOscillator`, `ParticleInBox`. | `qsim-core`, `qsim-operators` |
| `qsim` | Phase 3 | Thin public facade crate re-exporting crate modules and `qsim::prelude::*`. | all above |

### Deferred Crates (Per Proposal §6.2 & §16.2)

- **`qsim-backend`**: Not created in MVP. Dense CPU linear-algebra calls are isolated behind `qsim-math::backend` (private module in Phase 1). Extracting a standalone `qsim-backend` crate waits until a concrete second backend (e.g., sparse, SIMD-specialized, or GPU) justifies a public backend trait.
- **`qsim-io`**: Not created in MVP. Serialization (`serde`) must not become mandatory for core numerical types. It will be introduced in Phase 7 (or via opt-in Cargo features) once result schemas stabilize.

No empty placeholder crates are added prior to their milestone.

---

## 4. Type-Level Mathematical Invariant Strategy

Rather than relying on convention or silently fixing invalid inputs, `qsim-core` will separate distinct mathematical states at the type level:

| Concept | Type | Invariant | Transitions |
|---|---|---|---|
| Valid normalized pure state | `StateVector` | Non-empty, finite entries, $\|\psi\|_2 \approx 1$ within configured `Tolerance` | Created via `StateVector::new(data, tol)` or `UnnormalizedState::normalize(tol)` / `try_into_state(tol)` |
| General / intermediate vector | `UnnormalizedState` | Non-empty, finite entries; arbitrary norm | Output of linear combinations (`|\psi_1\rangle + |\psi_2\rangle`), scalar multiplication, or general `LinearOperator::apply` |
| Invalid numerical input | `Err(CoreError)` / `Err(MathError)` | `NaN`, `±Inf`, zero dimension, overflow, dimension mismatch, zero norm on normalization | Always returned explicitly; public APIs must not silently normalize or panic |

Similarly, operator wrappers encode verified properties:
- `DenseOperator`: arbitrary finite $N \times M$ linear map (checks shape compatibility on application and composition).
- `HermitianOperator`: square operator verified to satisfy $\hat{A}^\dagger = \hat{A}$ within a recorded `Tolerance` (eigenvalues guaranteed real by construction).
- `UnitaryOperator`: square operator verified to satisfy $\hat{U}^\dagger \hat{U} = I$ within a recorded `Tolerance`.
- `Hamiltonian` (in `qsim-operators`): wraps a `HermitianOperator` together with its `HilbertSpace` and `Units` ($\hbar$ convention).
- `Observable` (in `qsim-core`): trait implemented by `HermitianOperator` and `Hamiltonian` exposing real-valued expectation values $\langle \psi | \hat{A} | \psi \rangle$ (with imaginary-part residual checked against tolerance).

---

## 5. Target Public API Blueprint (v0.1.0)

Aligned with Proposal §8.2:

```rust
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let system = SpinHalf::new()?;
    let initial_state = system.spin_up();
    let hamiltonian = system.hamiltonian_z(1.0)?;

    let solver = EvolutionSolver::default();
    let result = solver.evolve(
        &hamiltonian,
        &initial_state,
        TimeGrid::uniform(0.0, 10.0, 100)?,
    )?;

    let final_state: &StateVector = result.final_state();
    let diagnostics: &EvolutionDiagnostics = result.diagnostics();
    println!("Final state: {final_state:#?}");
    println!("Max norm drift: {:.3e}", diagnostics.max_norm_drift());
    Ok(())
}
```

Key API design choices:
- `SpinHalf::new()` defaults to `Units::Natural` ($\hbar = 1$); `SpinHalf::with_units(units)` allows `Units::SI` or `Units::Custom(hbar)`.
- `EvolutionResult` stores the `TimeGrid`, evolved `Vec<StateVector>` (or optional final-only mode in future), initial/final energy expectations, and `EvolutionDiagnostics` (`max_norm_drift`, `max_energy_drift`, solver name/tolerance metadata).
- All fallible constructors and solvers return typed `Result<T, E>` errors derived via `thiserror`.

---

## 6. Memory-Footprint Scaling and Resource Diagnostics

Dense state-vector and operator storage grows exponentially with subsystem count:

- Pure state vector for $N$ qubits ($\dim \mathcal{H} = 2^N$): $16 \cdot 2^N$ bytes using `Complex64`.
  - $N = 10$: 16 KiB
  - $N = 20$: 16 MiB
  - $N = 26$: 1 GiB
  - $N = 30$: 16 GiB
- Dense operator or density matrix for $N$ qubits ($2^N \times 2^N = 4^N$ entries): $16 \cdot 4^N$ bytes using `Complex64`.
  - $N = 6$: 64 KiB
  - $N = 10$: 16 MiB
  - $N = 12$: 256 MiB
  - $N = 14$: 4 GiB

`MatrixShape::checked_bytes_c64()` (already implemented in `qsim-math`) provides overflow-checked byte estimates so higher layers can expose pre-allocation memory diagnostics and reject impossible allocations cleanly before calling into linear algebra routines.

---

## 7. Analytical Validation Plan (Proposal §10.2)

Before releasing `v0.1.0`, `integration-tests/` will validate all five benchmark systems against closed-form analytical expressions:

1. **Spin-1/2 in a static magnetic field (Larmor precession):**
   - $\hat{H} = \omega \hat{S}_z$, initial state $|+\rangle_x = \frac{1}{\sqrt{2}}(|\uparrow\rangle + |\downarrow\rangle)$.
   - Verify $\langle \hat{S}_x(t) \rangle = \frac{\hbar}{2}\cos(\omega t)$, $\langle \hat{S}_y(t) \rangle = \frac{\hbar}{2}\sin(\omega t)$, $\langle \hat{S}_z(t) \rangle = 0$.
   - Verify $|\uparrow\rangle$ and $|\downarrow\rangle$ are stationary eigenstates up to global phase $e^{\mp i \omega t / 2}$.
2. **Two-level quantum system (Rabi oscillations):**
   - $\hat{H} = \frac{\hbar \omega_0}{2}\sigma_z + \frac{\hbar \Omega}{2}\sigma_x$, initial state $|0\rangle$.
   - Verify $P_1(t) = \frac{\Omega^2}{\Omega_{\text{eff}}^2} \sin^2(\Omega_{\text{eff}} t / 2)$ where $\Omega_{\text{eff}} = \sqrt{\omega_0^2 + \Omega^2}$.
3. **Quantum harmonic oscillator (truncated Fock basis):**
   - Truncation dimension $N$; verify eigenvalues $E_n = \hbar \omega (n + \frac{1}{2})$ for $n < N - 1$ (noting expected truncation boundary effect at $n = N - 1$).
   - Verify coherent state (truncated) expectation values $\langle \hat{x}(t) \rangle$, $\langle \hat{p}(t) \rangle$ oscillate harmonically within truncation error; verify convergence as $N$ increases.
4. **Particle in a 1D infinite potential well (finite-difference discretization):**
   - Verify low-lying eigenvalues converge to $E_n = \frac{\hbar^2 \pi^2 n^2}{2 m L^2}$ with expected $O(h^2)$ spatial grid convergence as grid spacing $h \to 0$.
5. **General time-independent Hamiltonian evolution invariants:**
   - Norm conservation: $|\langle \psi(t) | \psi(t) \rangle - 1| \le \epsilon$.
   - Energy conservation: $|\langle \hat{H} \rangle(t) - \langle \hat{H} \rangle(0)| \le \epsilon$.
   - Reversibility: evolving forward by $+t$ then backward by $-t$ recovers $|\psi(0)\rangle$ within tolerance.
   - Group property: $U(t_1 + t_2) |\psi\rangle = U(t_1) U(t_2) |\psi\rangle$.
