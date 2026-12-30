# Getting Started with QSim-RS (`v0.1.0`)

This tutorial walks through simulating finite-dimensional closed quantum systems with **QSim-RS**, covering every physical system builder, projective measurements, multi-qubit Hamiltonians, reusable propagators, SI units, and structured error handling.

---

## 1. Prerequisites & Running Bundled Examples

Requires Rust stable (`>= 1.85`, edition `2024`). The repository pins `stable` with `rustfmt` and `clippy` in `rust-toolchain.toml`.

Run the bundled scientific examples from the repository root:

```bash
cargo run -p spin_half
cargo run -p two_level_system
cargo run -p harmonic_oscillator
```

Each binary compares numerical trajectories against closed-form analytical expressions and prints `EvolutionDiagnostics` (norm drift, energy drift, solver name, and backend identifier).

---

## 2. Core Principles at a Glance

Importing `use qsim::prelude::*;` brings the primary workspace API into scope:

1. **Explicit units (`Units`):** `Units::NATURAL` ($\hbar = 1.0$) is the default. Use `Units::SI` or `Units::custom(hbar)?` for explicit physical scales. `Hamiltonian` rejects mixed-unit arithmetic.
2. **Factorized Hilbert spaces (`HilbertSpace`):** tracks subsystem ordering (`H(2 ⊗ 2)` is distinct from `H(4)`).
3. **No silent normalization (`StateVector` vs. `UnnormalizedState`):** linear combinations and general operator applications return `UnnormalizedState`; call `.try_into_state(tol)?` (check without rescaling) or `.normalize(tol)?` (explicitly divide by norm).
4. **Validated operator wrappers:** `HermitianOperator` ($\hat{A}^\dagger = \hat{A}$), `UnitaryOperator` ($\hat{U}^\dagger \hat{U} = I$), `ProjectionOperator` ($\hat{P}^\dagger = \hat{P} = \hat{P}^2$), and `Hamiltonian` enforce mathematical properties at construction time within a `Tolerance`.
5. **Exact spectral evolution (`EvolutionSolver`, `TimeGrid`):** diagonalizes time-independent Hamiltonians once ($O(N^3)$) and evaluates each time point via `sin_cos` phases ($O(N^2)$).

---

## 3. Walkthrough 1: Spin-1/2 Larmor Precession & Bloch States

```rust
use core::f64::consts::PI;
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let system = SpinHalf::new()?;
    let omega = 2.0;

    // Static z-axis field: H = ω S_z = (ħ ω / 2) σ_z
    let hamiltonian = system.hamiltonian_z(omega)?;
    let initial_state = system.spin_plus_x(); // (|↑> + |↓>) / sqrt(2)

    // Uniform drift-free time grid over one full Larmor period.
    let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega, 40)?;
    let result = EvolutionSolver::default().evolve(&hamiltonian, &initial_state, grid)?;

    // Measure spin expectation values along the trajectory.
    let sx = result.expectation_values(&system.s_x()?)?;
    let sy = result.expectation_values(&system.s_y()?)?;
    println!("t=T/4: <Sx> = {:.6}, <Sy> = {:.6}", sx[10], sy[10]);
    println!("Max norm drift:   {:.3e}", result.diagnostics().max_norm_drift());
    println!("Max energy drift: {:.3e}", result.diagnostics().max_energy_drift());

    // Arbitrary Bloch state |θ, φ> under a tilted static magnetic field.
    let tilted_h = system.hamiltonian_field(0.5, 0.0, 1.0)?;
    let bloch = system.bloch_state(PI / 3.0, PI / 4.0)?;
    let energy = tilted_h.energy_expectation(&bloch)?;
    println!("Tilted-field energy: {energy:.6}");
    Ok(())
}
```

---

## 4. Walkthrough 2: Driven Two-Level System (Rabi Oscillations)

```rust
use core::f64::consts::PI;
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // H = (ħ Δ / 2) σ_z + (ħ Ω / 2) σ_x
    let tls = TwoLevelSystem::new(3.0, 4.0)?;
    let omega_eff = tls.effective_rabi_frequency(); // sqrt(3^2 + 4^2) = 5.0
    let evals = tls.analytical_eigenvalues();       // [-2.5, +2.5]
    println!("Ω_eff = {omega_eff}, E_± = {evals:?}");

    let h = tls.hamiltonian()?;
    let ground = tls.ground_basis_state();
    let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega_eff, 40)?;
    let result = EvolutionSolver::default().evolve(&h, &ground, grid)?;

    // Excited-state population P_1(t) = (Ω / Ω_eff)^2 sin^2(Ω_eff t / 2).
    let p1 = result.basis_probabilities(1)?;
    let expected_peak = (tls.coupling() / omega_eff).powi(2); // 0.64
    println!("Peak P_1 = {:.6} (analytical {:.6})", p1[20], expected_peak);
    Ok(())
}
```

---

## 5. Walkthrough 3: Truncated Harmonic Oscillator & Coherent States

Always check the discarded Poisson tail probability when simulating coherent states in a finite Fock basis:

```rust
use core::f64::consts::PI;
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sho = HarmonicOscillator::new(20, 2.0)?;
    let alpha = c64(1.5, 0.0);

    let tail = sho.coherent_truncation_tail_weight(alpha)?;
    println!("Discarded Poisson tail weight: {tail:.3e}");

    let psi0 = sho.coherent_state(alpha)?;
    let x_op = sho.position_operator()?;
    let p_op = sho.momentum_operator()?;
    let dx = x_op.std_dev(&psi0)?;
    let dp = p_op.std_dev(&psi0)?;
    println!("Initial Δx·Δp = {:.6} (minimum = 0.5)", dx * dp);

    let h = sho.hamiltonian()?;
    let period = 2.0 * PI / sho.angular_frequency();
    let grid = TimeGrid::uniform(0.0, period, 40)?;
    let res = EvolutionSolver::default().evolve(&h, &psi0, grid)?;

    let x_t = res.expectation_values(&x_op)?;
    let p_t = res.expectation_values(&p_op)?;
    println!("Quarter-period <x> = {:.6}, <p> = {:.6}", x_t[10], p_t[10]);
    Ok(())
}
```

---

## 6. Walkthrough 4: 1D Particle in a Box & Custom Potentials

```rust
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let box_sys = ParticleInBox::new(1.0, 40)?;
    let h_free = box_sys.hamiltonian()?;
    let evals = h_free.eigenvalues()?;

    // Compare numerical ground-state energy against exact discrete & continuum values.
    let e1_fd = box_sys.analytical_discrete_energy(1)?;
    let e1_cont = box_sys.analytical_continuum_energy(1)?;
    println!("E_1 num={:.9}, discrete={:.9}, continuum={:.9}", evals[0], e1_fd, e1_cont);

    // Exact discrete sine eigenstates have near-zero energy variance.
    let psi1 = box_sys.analytical_eigenstate(1)?;
    println!("Var(H) on |ψ_1> = {:.3e}", h_free.energy_variance(&psi1)?);

    // Add an arbitrary finite potential V(x) on the interior grid (e.g. harmonic trap).
    let l = box_sys.length();
    let h_trap = box_sys.hamiltonian_with_potential(|x| 50.0 * (x - 0.5 * l).powi(2))?;
    let (e0_trap, _) = h_trap.ground_state()?;
    println!("Trap ground-state energy: {e0_trap:.6}");
    Ok(())
}
```

---

## 7. Walkthrough 5: Projective Measurements & Subspace Collapse

```rust
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let q2 = HilbertSpace::qubits(2)?;

    // Build a rank-2 projector onto span{|00>, |11>} and its orthogonal complement.
    let s00 = StateVector::basis(q2.clone(), 0)?;
    let s11 = StateVector::basis(q2.clone(), 3)?;
    let even_parity = ProjectionOperator::subspace(&[s00, s11], Tolerance::DEFAULT)?;
    let odd_parity = even_parity.complement()?;
    assert_eq!(even_parity.rank()?, 2);
    assert_eq!(odd_parity.rank()?, 2);

    // Prepare an equal superposition and collapse explicitly onto the even subspace.
    let plus = StateVector::from_amplitudes_normalized(
        q2,
        vec![c64_real(1.0), c64_real(1.0), c64_real(1.0), c64_real(1.0)],
        Tolerance::DEFAULT,
    )?;
    let unnorm = even_parity.project(&plus)?; // UnnormalizedState
    println!("Unnormalized norm^2 = {:.6}", unnorm.norm_sq());

    let (prob, collapsed) = even_parity.project_and_normalize(&plus, Tolerance::DEFAULT)?;
    println!("Born prob = {prob:.6}, collapsed |ψ> norm = {:.6}", collapsed.norm());
    Ok(())
}
```

---

## 8. Walkthrough 6: Composite Multi-Qubit Hamiltonians

Subsystems use **left-to-right (most-significant index first)** ordering (`site 0` is the leftmost tensor factor):

```rust
use core::f64::consts::PI;
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let q2 = HilbertSpace::qubits(2)?;
    let sx = spin_x(1, Units::NATURAL)?;
    let sy = spin_y(1, Units::NATURAL)?;
    let sz = spin_z(1, Units::NATURAL)?;

    // Two-spin isotropic Heisenberg exchange: H = J (S_x S_x + S_y S_y + S_z S_z).
    let j = 1.6;
    let xx = embed_two_site(&q2, 0, sx.as_operator(), 1, sx.as_operator())?;
    let yy = embed_two_site(&q2, 0, sy.as_operator(), 1, sy.as_operator())?;
    let zz = embed_two_site(&q2, 0, sz.as_operator(), 1, sz.as_operator())?;

    let h_xx = Hamiltonian::from_dense(xx, Units::NATURAL, Tolerance::DEFAULT)?.scale(j)?;
    let h_yy = Hamiltonian::from_dense(yy, Units::NATURAL, Tolerance::DEFAULT)?.scale(j)?;
    let h_zz = Hamiltonian::from_dense(zz, Units::NATURAL, Tolerance::DEFAULT)?.scale(j)?;
    let h = Hamiltonian::from_sum(&[&h_xx, &h_yy, &h_zz], Tolerance::DEFAULT)?;

    // Evolve |↑↓> (index 1) and observe complete spin swap to |↓↑> (index 2) at t = π / J.
    let up_down = StateVector::basis(q2.clone(), 1)?;
    let down_up = StateVector::basis(q2, 2)?;
    let prop = SpectralPropagator::new(&h, Tolerance::DEFAULT)?;
    let swapped = prop.evolve_state(&up_down, PI / j)?;
    println!("Swap probability P(|↓↑>) = {:.6}", swapped.overlap_probability(&down_up)?);
    Ok(())
}
```

---

## 9. Reusing `SpectralPropagator` & Matrix Exponentials

When evolving multiple initial states under the same Hamiltonian, construct `SpectralPropagator` once to amortize the $O(N^3)$ diagonalization:

```rust
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sys = SpinHalf::new()?;
    let h = sys.hamiltonian_z(2.0)?;
    let prop = SpectralPropagator::new(&h, Tolerance::DEFAULT)?;

    let psi_a = prop.evolve_state(&sys.spin_plus_x(), 0.5)?;
    let psi_b = prop.evolve_state(&sys.spin_plus_y(), 0.5)?;
    let u_dt = prop.operator_at(0.5)?;
    println!("Unitary deviation: {:.3e}", u_dt.as_operator().unitarity_deviation()?);

    // Imaginary-time / thermal operator exp(-β σ_z) (uses operator.tolerance()).
    let beta = 0.5;
    let thermal = hermitian_matrix_exponential(&pauli_z()?, c64_real(-beta))?;
    println!("exp(-β σ_z)_{{00}} = {:.6}", thermal.matrix().get(0, 0)?.re);
    let _ = (psi_a, psi_b);
    Ok(())
}
```

> **Note:** Algebraic helpers `linear_combination`, `hermitian_linear_combination`, and `operator_power` live under `qsim::operators::*` rather than `qsim::prelude::*`.

---

## 10. SI Units & Structured Error Handling

When using `Units::SI` ($\hbar \approx 1.055 \times 10^{-34}\ \mathrm{J\cdot s}$), energies are typically far smaller than `Tolerance::DEFAULT` (`abs = 1e-12`). Configure a purely relative tolerance so energy-conservation checks stay meaningful:

```rust
use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sys = SpinHalf::with_units(Units::SI, Tolerance::DEFAULT)?;
    let rel_tol = Tolerance::new(0.0, 1e-11)?;
    let config = SolverConfig::new(rel_tol).with_max_norm_drift(1e-10)?;
    let solver = EvolutionSolver::new(config);

    let h = sys.hamiltonian_z(1.0e9)?; // 1 GHz Larmor angular frequency
    let res = solver.evolve(&h, &sys.spin_plus_x(), TimeGrid::uniform(0.0, 1.0e-8, 20)?)?;
    println!("SI max energy drift: {:.3e} J", res.diagnostics().max_energy_drift());

    // Matching typed errors explicitly (e.g., unit mismatch).
    let nat_h = SpinHalf::new()?.hamiltonian_z(1.0)?;
    match h.add(&nat_h, Tolerance::DEFAULT) {
        Err(OperatorError::UnitsMismatch { expected, actual }) => {
            println!("Caught mismatch: {expected} vs {actual}");
        }
        other => println!("Unexpected result: {other:?}"),
    }
    Ok(())
}
```

---

## 11. Depending on Individual Crates

To minimize compile scope, depend directly on the lowest crate you need:

- `qsim-math` — complex scalars, tolerances, shapes, dense vectors/matrices, Hermitian eigensolver.
- `qsim-core` — Hilbert spaces, units, states, operators, observables.
- `qsim-operators` — Pauli/spin-`s`, projectors, embeddings, operator algebra, Hamiltonians.
- `qsim-systems` — `SpinHalf`, `TwoLevelSystem`, `HarmonicOscillator`, `ParticleInBox`.
- `qsim-solvers` — `TimeGrid`, matrix exponentials, `SpectralPropagator`, `EvolutionSolver`.

---

## Next Reading

- [Codebase Reference & Crate Guide](../architecture/codebase-reference.md)
- [Architecture & Technical Design](../architecture/technical-design.md)
- [Mathematical Conventions](../mathematical-foundations/conventions.md)
- [Numerical Methods & Spectral Evolution](../numerical-methods/spectral-evolution.md)
- [Testing, Benchmarking & Release Guide](../development/testing-and-release.md)
