//! Time-independent Schrödinger equation solver via spectral decomposition.
//!
//! Solves:
//!
//! ```text
//! i ħ d/dt |ψ(t)> = Ĥ |ψ(t)>
//! ```
//!
//! using exact diagonalization `Ĥ = V diag(E) V†`:
//!
//! ```text
//! |ψ(t_k)> = V * diag(e^{-i E_j (t_k - t_0) / ħ}) * V† |ψ(t_0)>
//! ```
//!
//! # Key Properties
//!
//! - **Zero time-step discretization error:** Accuracy is limited solely by
//!   eigendecomposition conditioning and `sin_cos` phase evaluation.
//! - **Exact initial state:** Index `0` stores `initial_state.clone()` directly
//!   without a needless round-trip through `V V†`.
//! - **Explicit conservation enforcement:** Monitors norm drift
//!   `|<ψ(t)|ψ(t)> - 1|` and energy drift `|<Ĥ>(t) - <Ĥ>(t_0)|` at every
//!   sample point and fails explicitly rather than silently renormalizing.
//! - **Complexity:** `O(N^3)` once for diagonalization, plus `O(N^2)` per
//!   output time point.

use qsim_core::StateVector;
use qsim_math::{Tolerance, backend_name};
use qsim_operators::Hamiltonian;

use crate::diagnostics::{EvolutionDiagnostics, EvolutionResult, SolverConfig};
use crate::error::{SolverError, SolverResult};
use crate::exponential::SpectralPropagator;
use crate::time_grid::TimeGrid;
use crate::traits::TimeEvolutionSolver;

/// Canonical identifier recorded in [`EvolutionDiagnostics::solver_name`].
pub const SPECTRAL_SOLVER_NAME: &str = "spectral-decomposition";

/// Spectral time-evolution solver for finite-dimensional, time-independent
/// closed quantum systems.
///
/// Implements [`TimeEvolutionSolver`] and also provides an inherent
/// [`Self::evolve`] method so callers using `qsim::prelude::*` do not need to
/// import the trait separately.
///
/// # Examples
///
/// ```
/// use qsim_solvers::{EvolutionSolver, TimeGrid};
/// use qsim_systems::SpinHalf;
///
/// let system = SpinHalf::new()?;
/// let initial_state = system.spin_up();
/// let hamiltonian = system.hamiltonian_z(1.0)?;
/// let solver = EvolutionSolver::default();
/// let result = solver.evolve(
///     &hamiltonian,
///     &initial_state,
///     TimeGrid::uniform(0.0, 10.0, 50)?,
/// )?;
/// assert_eq!(result.states().len(), 51);
/// assert!(result.diagnostics().max_norm_drift() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EvolutionSolver {
    config: SolverConfig,
}

impl EvolutionSolver {
    /// Creates an `EvolutionSolver` with an explicit [`SolverConfig`].
    #[must_use]
    pub const fn new(config: SolverConfig) -> Self {
        Self { config }
    }

    /// Creates an `EvolutionSolver` configured with `tolerance` and default
    /// conservation checks.
    #[must_use]
    pub const fn with_tolerance(tolerance: Tolerance) -> Self {
        Self {
            config: SolverConfig::new(tolerance),
        }
    }

    /// Returns the solver's active [`SolverConfig`].
    #[must_use]
    pub const fn config(&self) -> &SolverConfig {
        &self.config
    }

    /// Evolves `initial_state` under `hamiltonian` across `grid`.
    ///
    /// Delegates directly to [`TimeEvolutionSolver::evolve`].
    ///
    /// # Errors
    ///
    /// Propagates errors from [`TimeEvolutionSolver::evolve`].
    pub fn evolve(
        &self,
        hamiltonian: &Hamiltonian,
        initial_state: &StateVector,
        grid: TimeGrid,
    ) -> SolverResult<EvolutionResult> {
        <Self as TimeEvolutionSolver>::evolve(self, hamiltonian, initial_state, grid)
    }
}

impl TimeEvolutionSolver for EvolutionSolver {
    fn name(&self) -> &'static str {
        SPECTRAL_SOLVER_NAME
    }

    fn config(&self) -> &SolverConfig {
        &self.config
    }

    fn evolve(
        &self,
        hamiltonian: &Hamiltonian,
        initial_state: &StateVector,
        grid: TimeGrid,
    ) -> SolverResult<EvolutionResult> {
        if hamiltonian.space() != initial_state.space() {
            return Err(SolverError::Core(
                qsim_core::CoreError::HilbertSpaceMismatch {
                    expected: hamiltonian.space().clone(),
                    actual: initial_state.space().clone(),
                },
            ));
        }

        let tol = self.config.tolerance();
        let propagator = SpectralPropagator::new(hamiltonian, tol)?;
        let eigen_coeffs = propagator.project_state(initial_state)?;

        let initial_norm_sq = initial_state.norm_sq();
        let initial_energy = hamiltonian.energy_expectation(initial_state)?;
        let mut max_norm_drift = (initial_norm_sq - 1.0).abs();
        let mut max_energy_drift = 0.0_f64;

        let t0 = grid.t_start();
        if self.config.enforce_norm_conservation() && max_norm_drift > self.config.max_norm_drift()
        {
            return Err(SolverError::NormDriftExceeded {
                time_index: 0,
                time: t0,
                drift: max_norm_drift,
                max_allowed: self.config.max_norm_drift(),
            });
        }

        // If the caller explicitly relaxed `max_norm_drift` above `tol.abs()`,
        // widen the StateVector validation bound to match so the setting takes
        // effect consistently (still never renormalizing amplitudes).
        let state_tol = if self.config.max_norm_drift() > tol.abs() {
            Tolerance::new(self.config.max_norm_drift(), tol.rel())?
        } else {
            tol
        };

        let points = grid.points();
        let mut states = Vec::with_capacity(points.len());
        // Preserve the caller's exact initial state at t_0 without round-tripping
        // through V * V†.
        states.push(initial_state.clone());

        let mut last_norm_sq = initial_norm_sq;
        let mut last_energy = initial_energy;

        for (idx, &t) in points.iter().enumerate().skip(1) {
            let dt = t - t0;
            let vec = propagator.reconstruct_evolved_vector(&eigen_coeffs, dt)?;
            let norm_sq = vec.norm_sq();
            let norm_drift = (norm_sq - 1.0).abs();
            if norm_drift > max_norm_drift {
                max_norm_drift = norm_drift;
            }
            if self.config.enforce_norm_conservation() && norm_drift > self.config.max_norm_drift()
            {
                return Err(SolverError::NormDriftExceeded {
                    time_index: idx,
                    time: t,
                    drift: norm_drift,
                    max_allowed: self.config.max_norm_drift(),
                });
            }

            let state = StateVector::from_vector(hamiltonian.space().clone(), vec, state_tol)?;
            let energy = hamiltonian.energy_expectation(&state)?;
            let energy_drift = (energy - initial_energy).abs();
            if energy_drift > max_energy_drift {
                max_energy_drift = energy_drift;
            }
            if self.config.enforce_energy_conservation()
                && !tol.approx_eq_real(energy, initial_energy)
            {
                return Err(SolverError::EnergyDriftExceeded {
                    time_index: idx,
                    time: t,
                    initial_energy,
                    actual_energy: energy,
                    tolerance: tol.abs(),
                });
            }

            last_norm_sq = norm_sq;
            last_energy = energy;
            states.push(state);
        }

        let diagnostics = EvolutionDiagnostics::new(
            self.name(),
            backend_name(),
            tol,
            hamiltonian.units(),
            points.len(),
            initial_norm_sq,
            last_norm_sq,
            max_norm_drift,
            initial_energy,
            last_energy,
            max_energy_drift,
        );

        Ok(EvolutionResult::new(grid, states, diagnostics))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::f64::consts::PI;
    use qsim_core::{HilbertSpace, Units};
    use qsim_math::c64_real;
    use qsim_systems::{HarmonicOscillator, ParticleInBox, SpinHalf, TwoLevelSystem};

    #[test]
    fn spin_half_larmor_precession_natural_and_si() {
        // Natural units: H = ω S_z, |ψ(0)> = |+x>
        // Analytical: <S_x(t)> = (ħ/2) cos(ωt), <S_y(t)> = (ħ/2) sin(ωt), <S_z(t)> = 0
        let sys = SpinHalf::new().expect("valid");
        let omega = 2.3;
        let h = sys.hamiltonian_z(omega).expect("valid");
        let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega, 80).expect("valid");
        let result = EvolutionSolver::default()
            .evolve(&h, &sys.spin_plus_x(), grid)
            .expect("ok");

        let exp_x = result
            .expectation_values(&sys.s_x().expect("ok"))
            .expect("ok");
        let exp_y = result
            .expectation_values(&sys.s_y().expect("ok"))
            .expect("ok");
        let exp_z = result
            .expectation_values(&sys.s_z().expect("ok"))
            .expect("ok");
        let tol = Tolerance::DEFAULT;
        for (idx, &t) in result.times().iter().enumerate() {
            assert!(tol.approx_eq_real(exp_x[idx], 0.5 * (omega * t).cos()));
            assert!(tol.approx_eq_real(exp_y[idx], 0.5 * (omega * t).sin()));
            assert!(tol.is_zero_real(exp_z[idx]));
        }
        assert!(result.diagnostics().max_norm_drift() < 1e-13);
        assert!(result.diagnostics().max_energy_drift() < 1e-13);
        assert_eq!(result.diagnostics().solver_name(), SPECTRAL_SOLVER_NAME);
        assert_eq!(result.diagnostics().backend_name(), "faer-cpu");

        // SI units with strictly relative tolerance so ħ ~ 1e-34 is tested accurately.
        let si_sys = SpinHalf::with_units(Units::SI, Tolerance::DEFAULT).expect("valid");
        let si_omega = 1.0e10;
        let si_h = si_sys.hamiltonian_z(si_omega).expect("valid");
        let period = 2.0 * PI / si_omega;
        let si_grid = TimeGrid::uniform(0.0, period, 20).expect("valid");
        let rel_tol = Tolerance::new(0.0, 1e-11).expect("valid");
        let si_solver = EvolutionSolver::new(SolverConfig::new(rel_tol));
        let si_res = si_solver
            .evolve(&si_h, &si_sys.spin_plus_x(), si_grid)
            .expect("ok");
        let half_hbar = 0.5 * Units::SI.hbar();
        let si_x = si_res
            .expectation_values(&si_sys.s_x().expect("ok"))
            .expect("ok");
        let si_y = si_res
            .expectation_values(&si_sys.s_y().expect("ok"))
            .expect("ok");
        // Verify quarter-period (idx 5): <S_x> ≈ 0, <S_y> ≈ +ħ/2
        assert!(si_x[5].abs() / half_hbar < 1e-11);
        assert!(rel_tol.approx_eq_real(si_y[5], half_hbar));
    }

    #[test]
    fn two_level_rabi_oscillations_resonant_and_detuned() {
        let tol = Tolerance::DEFAULT;
        for (detuning, coupling) in [(0.0, 2.0), (1.5, 2.0)] {
            let tls = TwoLevelSystem::new(detuning, coupling).expect("valid");
            let omega_eff = tls.effective_rabi_frequency();
            let h = tls.hamiltonian().expect("ok");
            let psi0 = tls.ground_basis_state();
            let grid = TimeGrid::uniform(0.0, 4.0 * PI / omega_eff, 60).expect("valid");
            let result = EvolutionSolver::default()
                .evolve(&h, &psi0, grid)
                .expect("ok");
            let p1 = result.basis_probabilities(1).expect("ok");

            let amp = (coupling / omega_eff).powi(2);
            for (idx, &t) in result.times().iter().enumerate() {
                let expected = amp * (0.5 * omega_eff * t).sin().powi(2);
                assert!(tol.approx_eq_real(p1[idx], expected));
            }
        }
    }

    #[test]
    fn harmonic_oscillator_coherent_state_motion() {
        let sho = HarmonicOscillator::new(25, 2.0).expect("valid");
        let alpha = c64_real(1.5);
        assert!(sho.coherent_truncation_tail_weight(alpha).expect("ok") < 1e-10);
        let psi0 = sho.coherent_state(alpha).expect("valid");
        let h = sho.hamiltonian().expect("ok");
        let period = 2.0 * PI / sho.angular_frequency();
        let grid = TimeGrid::uniform(0.0, period, 40).expect("valid");
        let result = EvolutionSolver::default()
            .evolve(&h, &psi0, grid)
            .expect("ok");

        let exp_x = result
            .expectation_values(&sho.position_operator().expect("ok"))
            .expect("ok");
        let exp_p = result
            .expectation_values(&sho.momentum_operator().expect("ok"))
            .expect("ok");

        // Analytical coherent-state evolution: α(t) = α_0 e^{-i ω t}
        let x_scale = (2.0 / (sho.mass() * sho.angular_frequency())).sqrt();
        let p_scale = (2.0 * sho.mass() * sho.angular_frequency()).sqrt();
        let tol = Tolerance::new(1e-7, 1e-7).expect("valid");
        for (idx, &t) in result.times().iter().enumerate() {
            let phase = -sho.angular_frequency() * t;
            assert!(tol.approx_eq_real(exp_x[idx], x_scale * alpha.re * phase.cos()));
            assert!(tol.approx_eq_real(exp_p[idx], p_scale * alpha.re * phase.sin()));
        }
    }

    #[test]
    fn particle_in_box_superposition_beating() {
        let box_sys = ParticleInBox::new(1.0, 20).expect("valid");
        let h = box_sys.hamiltonian().expect("ok");
        let psi1 = box_sys.analytical_eigenstate(1).expect("ok");
        let psi2 = box_sys.analytical_eigenstate(2).expect("ok");
        let e1 = box_sys.analytical_discrete_energy(1).expect("ok");
        let e2 = box_sys.analytical_discrete_energy(2).expect("ok");
        let omega = e2 - e1;

        let initial = psi1
            .to_unnormalized()
            .add(&psi2.to_unnormalized())
            .expect("ok")
            .normalize(Tolerance::DEFAULT)
            .expect("ok");
        let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega, 40).expect("valid");
        // Scale tolerance cleanly for box eigenvalues ~ O(100).
        let tol = Tolerance::new(1e-10, 1e-10).expect("valid");
        let solver = EvolutionSolver::with_tolerance(tol);
        let result = solver.evolve(&h, &initial, grid).expect("ok");

        let survival = result.overlap_probabilities(&initial).expect("ok");
        for (idx, &t) in result.times().iter().enumerate() {
            let expected = (0.5 * omega * t).cos().powi(2);
            assert!(tol.approx_eq_real(survival[idx], expected));
        }
    }

    #[test]
    fn rejects_space_mismatch_and_checks_indexing() {
        let sys = SpinHalf::new().expect("valid");
        let h = sys.hamiltonian_z(1.0).expect("valid");
        let other_ket = StateVector::basis(HilbertSpace::new(3).expect("valid"), 0).expect("ok");
        let grid = TimeGrid::uniform(0.0, 1.0, 5).expect("valid");

        assert!(matches!(
            EvolutionSolver::default().evolve(&h, &other_ket, grid.clone()),
            Err(SolverError::Core(
                qsim_core::CoreError::HilbertSpaceMismatch { .. }
            ))
        ));

        let res = EvolutionSolver::default()
            .evolve(&h, &sys.spin_up(), grid)
            .expect("ok");
        assert!(
            res.initial_state()
                .approx_eq(&sys.spin_up(), Tolerance::STRICT)
        );
        assert!(
            res.final_state()
                .approx_eq_up_to_global_phase(&sys.spin_up(), Tolerance::DEFAULT)
        );
        assert!(res.state_at(0).is_ok());
        assert!(matches!(
            res.state_at(10),
            Err(SolverError::TimeIndexOutOfBounds { index: 10, len: 6 })
        ));
    }
}
