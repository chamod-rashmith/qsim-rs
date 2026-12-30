//! Driven two-level quantum system (Rabi oscillations).
//!
//! Solves the time-dependent Schrödinger equation for the static rotating-frame
//! Rabi Hamiltonian:
//!
//! ```text
//! Ĥ = (ħ Δ / 2) σ_z + (ħ Ω / 2) σ_x
//! ```
//!
//! starting from `|0>`, comparing numerical excited-state populations
//! `P_1(t) = |<1|ψ(t)>|^2` against the exact Rabi formula:
//!
//! ```text
//! P_1(t) = (Ω / Ω_eff)^2 * sin^2(Ω_eff t / 2),    Ω_eff = sqrt(Δ^2 + Ω^2)
//! ```
//!
//! Run with:
//!
//! ```bash
//! cargo run -p two_level_system
//! ```

use core::f64::consts::PI;

use qsim::prelude::*;

/// Runs and prints one Rabi oscillation regime.
fn run_regime(label: &str, detuning: f64, coupling: f64) -> Result<(), Box<dyn std::error::Error>> {
    let tls = TwoLevelSystem::new(detuning, coupling)?;
    let omega_eff = tls.effective_rabi_frequency();
    let peak = (coupling / omega_eff).powi(2);
    let hamiltonian = tls.hamiltonian()?;
    let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega_eff, 8)?;
    let result =
        EvolutionSolver::default().evolve(&hamiltonian, &tls.ground_basis_state(), grid)?;
    let p1 = result.basis_probabilities(1)?;

    println!(
        "=== {label} (Δ = {detuning}, Ω = {coupling}, Ω_eff = {omega_eff:.4}, peak = {peak:.4}) ==="
    );
    println!(
        "{:>8} | {:>10} | {:>10} | {:>10}",
        "t", "P_1(num)", "P_1(exact)", "abs_err"
    );
    println!("{:-<47}", "");
    for (idx, &t) in result.times().iter().enumerate() {
        let exact = peak * (0.5 * omega_eff * t).sin().powi(2);
        let err = (p1[idx] - exact).abs();
        println!("{t:8.4} | {:10.6} | {exact:10.6} | {err:10.3e}", p1[idx]);
    }
    println!(
        "Max norm drift: {:.3e} | Max energy drift: {:.3e}\n",
        result.diagnostics().max_norm_drift(),
        result.diagnostics().max_energy_drift()
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    run_regime("Resonant Rabi", 0.0, 2.0)?;
    run_regime("Detuned Rabi", 1.5, 2.0)?;
    Ok(())
}
