# Getting Started with QSim-RS (`v0.1.0`)

Welcome to **QSim-RS**! This tutorial walks you through simulating a closed, finite-dimensional quantum system using the `qsim` facade crate, inspecting observables and conservation diagnostics, and running the bundled scientific examples.

## 1. Prerequisites

- Rust stable toolchain (`>= 1.85`, edition `2024`).
- The workspace pins `stable` with `rustfmt` and `clippy` via `rust-toolchain.toml`.

## 2. Running the Bundled Examples

From the repository root:

```bash
cargo run -p spin_half
cargo run -p two_level_system
cargo run -p harmonic_oscillator
```

Each example prints numerical results alongside exact analytical solutions and `EvolutionDiagnostics` (norm drift, energy drift, solver name, and backend identifier).

## 3. Core Concepts at a Glance

Using `use qsim::prelude::*;` imports the entire public MVP API:

1. **Units (`Units`)**: `Units::NATURAL` (`ħ = 1.0`) is the default. Use `Units::SI` (`ħ = PLANCK_H_SI / 2π`) or `Units::custom(hbar)?` for explicit physical scales.
2. **Hilbert spaces (`HilbertSpace`)**: Track ordered subsystem factorizations (`H(2 ⊗ 2)` is distinct from `H(4)`).
3. **Explicit normalization (`StateVector` vs `UnnormalizedState`)**: QSim-RS never silently normalizes vectors. Linear combinations return `UnnormalizedState`; call `.normalize(tol)?` or `.try_into_state(tol)?` explicitly.
4. **Operators & Hamiltonians (`DenseOperator`, `HermitianOperator`, `UnitaryOperator`, `Hamiltonian`)**: Properties are verified at construction within an explicit `Tolerance`, and Hamiltonians carry their `Units` so incompatible unit systems cannot be added silently.
5. **Time evolution (`EvolutionSolver`, `TimeGrid`)**: Diagonalizes time-independent Hamiltonians once (`O(N^3)`) and evolves eigenstates with exact `sin_cos` phases (`O(N^2)` per sample time).

## 4. Minimal Walkthrough: Spin-1/2 Precession

```rust
use core::f64::consts::PI;
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Construct the physical system (natural units ħ = 1).
    let system = SpinHalf::new()?;
    let omega = 2.0;

    // 2. Choose an initial state |+x> and static z-field Hamiltonian H = ω S_z.
    let initial_state = system.spin_plus_x();
    let hamiltonian = system.hamiltonian_z(omega)?;

    // 3. Build a strictly increasing uniform time grid over one full period.
    let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega, 40)?;

    // 4. Solve i ħ d/dt |ψ(t)> = H |ψ(t)> and inspect diagnostics.
    let solver = EvolutionSolver::default();
    let result = solver.evolve(&hamiltonian, &initial_state, grid)?;

    // 5. Evaluate spin observables across the trajectory.
    let sx_vals = result.expectation_values(&system.s_x()?)?;
    let sy_vals = result.expectation_values(&system.s_y()?)?;
    println!("Final <Sx> = {:.6}, <Sy> = {:.6}", sx_vals[40], sy_vals[40]);
    println!("Max norm drift:   {:.3e}", result.diagnostics().max_norm_drift());
    println!("Max energy drift: {:.3e}", result.diagnostics().max_energy_drift());
    Ok(())
}
```

## 5. Working in SI Units

When using `Units::SI` (`ħ ≈ 1.055 × 10^{-34} J·s`), absolute energies can be far smaller than `Tolerance::DEFAULT` (`abs = 1e-12`). Configure a purely relative tolerance on the solver so energy conservation checks remain meaningful:

```rust
use qsim::prelude::*;

let si_system = SpinHalf::with_units(Units::SI, Tolerance::DEFAULT)?;
let rel_tol = Tolerance::new(0.0, 1e-11)?;
let solver = EvolutionSolver::new(SolverConfig::new(rel_tol));
# let _ = (si_system, solver);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 6. Building Composite Multi-Qubit Hamiltonians

Use `embed_operator` and `embed_two_site` with MSB-first subsystem ordering (site `0` is the leftmost tensor factor):

```rust
use qsim::prelude::*;

let space = HilbertSpace::qubits(2)?;
let sz = pauli_z()?;
let zz = embed_two_site(&space, 0, sz.as_operator(), 1, sz.as_operator())?;
let h = Hamiltonian::from_dense(zz, Units::NATURAL, Tolerance::DEFAULT)?;
assert_eq!(h.ground_state()?.0, -1.0);
# Ok::<(), Box<dyn std::error::Error>>(())
```

## 7. Depending on Individual Crates

If you only need a subset of QSim-RS, depend directly on the lower-level crates:

- `qsim-math` — complex scalars, tolerances, dense vectors/matrices, Hermitian eigensolver.
- `qsim-core` — Hilbert spaces, units, states, operators, observables.
- `qsim-operators` — Pauli/spin operators, projectors, embeddings, algebra, Hamiltonians.
- `qsim-systems` — textbook physical system builders.
- `qsim-solvers` — time grids, matrix exponentials, time-evolution solvers.

## Next Reading

- [Mathematical Conventions](../mathematical-foundations/conventions.md)
- [Spectral Time Evolution](../numerical-methods/spectral-evolution.md)
- [Technical Design Document](../architecture/technical-design.md)
