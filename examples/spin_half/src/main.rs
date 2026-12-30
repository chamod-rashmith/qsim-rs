//! Spin-1/2 in a static magnetic field (Larmor precession).
//!
//! Demonstrates both:
//! 1. The Proposal §8.2 eigenstate evolution (`|↑>` under `Ĥ_z(ω) = ω Ŝ_z`),
//!    which accumulates an exact global phase `exp(-i ω t / 2)`.
//! 2. Larmor precession of `|+x> = (|↑> + |↓>) / sqrt(2)`, comparing numerical
//!    expectation values `<Ŝ_x(t)>`, `<Ŝ_y(t)>`, `<Ŝ_z(t)>` against the exact
//!    analytical solution `(ħ/2)(cos ωt, sin ωt, 0)`.
//!
//! Run with:
//!
//! ```bash
//! cargo run -p spin_half
//! ```

use core::f64::consts::PI;

use qsim::prelude::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let system = SpinHalf::new()?;
    let omega = 2.0_f64;
    let hamiltonian = system.hamiltonian_z(omega)?;
    let solver = EvolutionSolver::default();

    // Part 1: Stationary eigenstate |↑> (Proposal §8.2 workflow).
    let up_result = solver.evolve(
        &hamiltonian,
        &system.spin_up(),
        TimeGrid::uniform(0.0, 10.0, 100)?,
    )?;
    println!("=== Spin-1/2 Eigenstate Evolution (|↑>, omega = {omega}) ===");
    println!(
        "Final state amplitudes: {:?}",
        up_result.final_state().amplitudes()
    );
    println!(
        "Max norm drift:   {:.3e} | Max energy drift: {:.3e}\n",
        up_result.diagnostics().max_norm_drift(),
        up_result.diagnostics().max_energy_drift()
    );

    // Part 2: Larmor precession of |+x> over one full period T = 2π / ω.
    let period = 2.0 * PI / omega;
    let grid = TimeGrid::uniform(0.0, period, 8)?;
    let result = solver.evolve(&hamiltonian, &system.spin_plus_x(), grid)?;

    let exp_x = result.expectation_values(&system.s_x()?)?;
    let exp_y = result.expectation_values(&system.s_y()?)?;
    let exp_z = result.expectation_values(&system.s_z()?)?;

    println!("=== Larmor Precession (|+x>, natural units ħ = 1) ===");
    println!(
        "{:>8} | {:>10} | {:>10} | {:>10} | {:>10}",
        "t", "<Sx>", "<Sy>", "<Sz>", "max_err"
    );
    println!("{:-<60}", "");
    for (idx, &t) in result.times().iter().enumerate() {
        let exact_x = 0.5 * (omega * t).cos();
        let exact_y = 0.5 * (omega * t).sin();
        let err = (exp_x[idx] - exact_x)
            .abs()
            .max((exp_y[idx] - exact_y).abs())
            .max(exp_z[idx].abs());
        println!(
            "{t:8.4} | {:10.6} | {:10.6} | {:10.6} | {err:10.3e}",
            exp_x[idx], exp_y[idx], exp_z[idx]
        );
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
