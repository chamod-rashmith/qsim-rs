//! Truncated Fock-basis quantum harmonic oscillator coherent-state evolution.
//!
//! Initializes a harmonic oscillator (`N = 20`, `m = 1`, `ω = 2`, `ħ = 1`) in
//! the displaced coherent state `|α = 1.5>` and evolves it for one classical
//! period `T = 2π / ω`. Prints the discarded Poisson tail weight, lowest
//! energy eigenvalues, phase-space expectations `<x̂(t)>` and `<p̂(t)>`, and the
//! Heisenberg uncertainty product `Δx Δp` (which equals `ħ / 2 = 0.5` for an
//! ideal coherent state).
//!
//! Run with:
//!
//! ```bash
//! cargo run -p harmonic_oscillator
//! ```

use core::f64::consts::PI;

use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dim = 20;
    let omega = 2.0_f64;
    let alpha = c64_real(1.5);
    let sho = HarmonicOscillator::new(dim, omega)?;
    let hamiltonian = sho.hamiltonian()?;
    let tail_weight = sho.coherent_truncation_tail_weight(alpha)?;

    println!(
        "=== Truncated Harmonic Oscillator (N = {dim}, ω = {omega}, α = {}) ===",
        alpha.re
    );
    println!("Discarded Poisson tail weight: {tail_weight:.3e}");
    let evals = hamiltonian.eigenvalues()?;
    println!("Lowest 5 eigenvalues: {:?}\n", &evals[..5]);

    let initial_state = sho.coherent_state(alpha)?;
    let period = 2.0 * PI / omega;
    let grid = TimeGrid::uniform(0.0, period, 8)?;
    let result = EvolutionSolver::default().evolve(&hamiltonian, &initial_state, grid)?;

    let x_op = sho.position_operator()?;
    let p_op = sho.momentum_operator()?;
    let x_scale = (2.0 / (sho.mass() * omega)).sqrt();
    let p_scale = (2.0 * sho.mass() * omega).sqrt();

    println!(
        "{:>8} | {:>10} | {:>10} | {:>10} | {:>10}",
        "t", "<x>", "<p>", "Δx·Δp", "max_err"
    );
    println!("{:-<60}", "");
    for (idx, &t) in result.times().iter().enumerate() {
        let state = result.state_at(idx)?;
        let x = x_op.expectation_value(state)?;
        let p = p_op.expectation_value(state)?;
        let dx_dp = x_op.std_dev(state)? * p_op.std_dev(state)?;
        let phase = -omega * t;
        let err = (x - x_scale * alpha.re * phase.cos())
            .abs()
            .max((p - p_scale * alpha.re * phase.sin()).abs());
        println!("{t:8.4} | {x:10.6} | {p:10.6} | {dx_dp:10.6} | {err:10.3e}");
    }

    let diag = result.diagnostics();
    println!(
        "\nSolver: {} ({}) | Max norm drift: {:.3e} | Max energy drift: {:.3e}",
        diag.solver_name(),
        diag.backend_name(),
        diag.max_norm_drift(),
        diag.max_energy_drift()
    );
    Ok(())
}
