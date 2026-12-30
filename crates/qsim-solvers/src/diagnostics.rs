//! Solver configuration, conservation diagnostics, and evolution trajectories.
//!
//! Reproducibility and numerical transparency are core QSim-RS principles
//! (Proposal §10 & §13). Every solver run returns an [`EvolutionResult`]
//! bundling:
//!
//! - The validated [`TimeGrid`] on which states were sampled.
//! - The trajectory of normalized [`StateVector`] snapshots (starting with the
//!   exact initial state at `t_0`).
//! - An [`EvolutionDiagnostics`] record capturing the solver name, linear
//!   algebra backend identifier, configured [`Tolerance`], [`Units`], and
//!   observed maximum norm and energy drift.

use qsim_core::{Observable, StateVector, Units};
use qsim_math::Tolerance;

use crate::error::{SolverError, SolverResult};
use crate::time_grid::TimeGrid;

/// Default maximum permitted norm deviation `|<ψ(t)|ψ(t)> - 1|`.
pub const DEFAULT_MAX_NORM_DRIFT: f64 = 1e-10;

/// Configuration settings controlling tolerance and conservation checks for
/// quantum time-evolution solvers.
///
/// # Defaults
///
/// - `tolerance`: [`Tolerance::DEFAULT`] (`abs = 1e-12`, `rel = 1e-12`)
/// - `max_norm_drift`: [`DEFAULT_MAX_NORM_DRIFT`] (`1e-10`)
/// - `enforce_norm_conservation`: `true`
/// - `enforce_energy_conservation`: `true`
///
/// # Examples
///
/// ```
/// use qsim_math::Tolerance;
/// use qsim_solvers::SolverConfig;
///
/// let config = SolverConfig::new(Tolerance::RELAXED)
///     .with_max_norm_drift(1e-8)?;
/// assert_eq!(config.tolerance(), Tolerance::RELAXED);
/// assert_eq!(config.max_norm_drift(), 1e-8);
/// # Ok::<(), qsim_solvers::SolverError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SolverConfig {
    tolerance: Tolerance,
    max_norm_drift: f64,
    enforce_norm_conservation: bool,
    enforce_energy_conservation: bool,
}

impl SolverConfig {
    /// Creates a `SolverConfig` with the specified `tolerance` and default
    /// conservation settings.
    #[must_use]
    pub const fn new(tolerance: Tolerance) -> Self {
        Self {
            tolerance,
            max_norm_drift: DEFAULT_MAX_NORM_DRIFT,
            enforce_norm_conservation: true,
            enforce_energy_conservation: true,
        }
    }

    /// Sets the maximum allowed norm deviation `|<ψ(t)|ψ(t)> - 1|`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidConfig`] if `max_norm_drift` is negative
    /// or non-finite.
    pub fn with_max_norm_drift(mut self, max_norm_drift: f64) -> SolverResult<Self> {
        if !max_norm_drift.is_finite() || max_norm_drift < 0.0 {
            return Err(SolverError::InvalidConfig {
                name: "max_norm_drift",
                value: max_norm_drift,
                reason: "maximum norm drift must be finite and non-negative",
            });
        }
        self.max_norm_drift = max_norm_drift;
        Ok(self)
    }

    /// Enables or disables raising [`SolverError::NormDriftExceeded`] when
    /// norm deviation exceeds `max_norm_drift`.
    ///
    /// Note that returned [`StateVector`] snapshots still enforce their own
    /// normalization invariant.
    #[must_use]
    pub const fn with_norm_conservation_check(mut self, enabled: bool) -> Self {
        self.enforce_norm_conservation = enabled;
        self
    }

    /// Enables or disables raising [`SolverError::EnergyDriftExceeded`] for
    /// time-independent Hamiltonians.
    #[must_use]
    pub const fn with_energy_conservation_check(mut self, enabled: bool) -> Self {
        self.enforce_energy_conservation = enabled;
        self
    }

    /// Returns the numerical comparison tolerance.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }

    /// Returns the maximum permitted norm deviation `|<ψ|ψ> - 1|`.
    #[must_use]
    pub const fn max_norm_drift(&self) -> f64 {
        self.max_norm_drift
    }

    /// Returns whether norm-conservation enforcement is enabled.
    #[must_use]
    pub const fn enforce_norm_conservation(&self) -> bool {
        self.enforce_norm_conservation
    }

    /// Returns whether energy-conservation enforcement is enabled.
    #[must_use]
    pub const fn enforce_energy_conservation(&self) -> bool {
        self.enforce_energy_conservation
    }
}

impl Default for SolverConfig {
    fn default() -> Self {
        Self::new(Tolerance::DEFAULT)
    }
}

/// Metadata and physical conservation diagnostics recorded during an evolution
/// run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EvolutionDiagnostics {
    solver_name: &'static str,
    backend_name: &'static str,
    tolerance: Tolerance,
    units: Units,
    num_time_points: usize,
    initial_norm_sq: f64,
    final_norm_sq: f64,
    max_norm_drift: f64,
    initial_energy: f64,
    final_energy: f64,
    max_energy_drift: f64,
}

impl EvolutionDiagnostics {
    /// Creates a diagnostics record from validated evolution statistics.
    #[allow(clippy::too_many_arguments)]
    pub(crate) const fn new(
        solver_name: &'static str,
        backend_name: &'static str,
        tolerance: Tolerance,
        units: Units,
        num_time_points: usize,
        initial_norm_sq: f64,
        final_norm_sq: f64,
        max_norm_drift: f64,
        initial_energy: f64,
        final_energy: f64,
        max_energy_drift: f64,
    ) -> Self {
        Self {
            solver_name,
            backend_name,
            tolerance,
            units,
            num_time_points,
            initial_norm_sq,
            final_norm_sq,
            max_norm_drift,
            initial_energy,
            final_energy,
            max_energy_drift,
        }
    }

    /// Returns the name of the solver algorithm (e.g., `"spectral-decomposition"`).
    #[must_use]
    pub const fn solver_name(&self) -> &'static str {
        self.solver_name
    }

    /// Returns the identifier of the numerical linear-algebra backend
    /// (e.g., `"faer-cpu"`).
    #[must_use]
    pub const fn backend_name(&self) -> &'static str {
        self.backend_name
    }

    /// Returns the [`Tolerance`] configured for the evolution run.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }

    /// Returns the [`Units`] (`ħ` convention) of the simulated Hamiltonian.
    #[must_use]
    pub const fn units(&self) -> Units {
        self.units
    }

    /// Returns the total number of recorded sample times.
    #[must_use]
    pub const fn num_time_points(&self) -> usize {
        self.num_time_points
    }

    /// Returns the initial squared norm `<ψ(t_0)|ψ(t_0)>`.
    #[must_use]
    pub const fn initial_norm_sq(&self) -> f64 {
        self.initial_norm_sq
    }

    /// Returns the final squared norm `<ψ(t_M)|ψ(t_M)>`.
    #[must_use]
    pub const fn final_norm_sq(&self) -> f64 {
        self.final_norm_sq
    }

    /// Returns the maximum observed deviation `max_k |<ψ(t_k)|ψ(t_k)> - 1|`.
    #[must_use]
    pub const fn max_norm_drift(&self) -> f64 {
        self.max_norm_drift
    }

    /// Returns the initial energy expectation `<Ĥ>(t_0)`.
    #[must_use]
    pub const fn initial_energy(&self) -> f64 {
        self.initial_energy
    }

    /// Returns the final energy expectation `<Ĥ>(t_M)`.
    #[must_use]
    pub const fn final_energy(&self) -> f64 {
        self.final_energy
    }

    /// Returns the maximum observed energy deviation
    /// `max_k |<Ĥ>(t_k) - <Ĥ>(t_0)|`.
    #[must_use]
    pub const fn max_energy_drift(&self) -> f64 {
        self.max_energy_drift
    }
}

/// Complete output of a closed-system time-evolution run.
///
/// Stores the [`TimeGrid`], the sequence of normalized [`StateVector`]
/// snapshots (1-to-1 with grid points), and [`EvolutionDiagnostics`].
#[derive(Debug, Clone, PartialEq)]
pub struct EvolutionResult {
    time_grid: TimeGrid,
    states: Vec<StateVector>,
    diagnostics: EvolutionDiagnostics,
}

impl EvolutionResult {
    /// Constructs a validated `EvolutionResult` (called internally by solvers).
    pub(crate) fn new(
        time_grid: TimeGrid,
        states: Vec<StateVector>,
        diagnostics: EvolutionDiagnostics,
    ) -> Self {
        debug_assert_ne!(states.len(), 0);
        debug_assert_eq!(time_grid.len(), states.len());
        Self {
            time_grid,
            states,
            diagnostics,
        }
    }

    /// Returns the [`TimeGrid`] on which the trajectory was sampled.
    #[must_use]
    pub const fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }

    /// Returns the sample times `[t_0, ..., t_M]`.
    #[must_use]
    pub fn times(&self) -> &[f64] {
        self.time_grid.points()
    }

    /// Returns all evolved state snapshots `[|ψ(t_0)>, ..., |ψ(t_M)>]`.
    #[must_use]
    pub fn states(&self) -> &[StateVector] {
        &self.states
    }

    /// Returns the initial state `|ψ(t_0)>`.
    #[must_use]
    pub fn initial_state(&self) -> &StateVector {
        &self.states[0]
    }

    /// Returns the final state `|ψ(t_M)>`.
    #[must_use]
    pub fn final_state(&self) -> &StateVector {
        &self.states[self.states.len() - 1]
    }

    /// Returns the evolved state snapshot at time index `index`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::TimeIndexOutOfBounds`] if `index >= self.states().len()`.
    pub fn state_at(&self, index: usize) -> SolverResult<&StateVector> {
        self.states
            .get(index)
            .ok_or(SolverError::TimeIndexOutOfBounds {
                index,
                len: self.states.len(),
            })
    }

    /// Returns the metadata and conservation diagnostics recorded during the run.
    #[must_use]
    pub const fn diagnostics(&self) -> &EvolutionDiagnostics {
        &self.diagnostics
    }

    /// Evaluates the expectation value `<ψ(t_k)|Â|ψ(t_k)>` at every sample time.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by [`Observable::expectation_value`].
    pub fn expectation_values<O: Observable>(&self, observable: &O) -> SolverResult<Vec<f64>> {
        let mut values = Vec::with_capacity(self.states.len());
        for state in &self.states {
            values.push(observable.expectation_value(state)?);
        }
        Ok(values)
    }

    /// Evaluates the computational-basis probability `|<basis_index|ψ(t_k)>|^2`
    /// at every sample time.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Core`] if `basis_index >= state.dim()`.
    pub fn basis_probabilities(&self, basis_index: usize) -> SolverResult<Vec<f64>> {
        let mut probs = Vec::with_capacity(self.states.len());
        for state in &self.states {
            probs.push(state.basis_probability(basis_index)?);
        }
        Ok(probs)
    }

    /// Evaluates the transition / survival probability
    /// `|<reference|ψ(t_k)>|^2` at every sample time.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Core`] if `reference` belongs to a different
    /// Hilbert space.
    pub fn overlap_probabilities(&self, reference: &StateVector) -> SolverResult<Vec<f64>> {
        let mut probs = Vec::with_capacity(self.states.len());
        for state in &self.states {
            probs.push(state.overlap_probability(reference)?);
        }
        Ok(probs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solver_config_defaults_and_validation() {
        let default = SolverConfig::default();
        assert_eq!(default.tolerance(), Tolerance::DEFAULT);
        assert_eq!(default.max_norm_drift(), DEFAULT_MAX_NORM_DRIFT);
        assert!(default.enforce_norm_conservation());
        assert!(default.enforce_energy_conservation());

        let custom = SolverConfig::new(Tolerance::STRICT)
            .with_max_norm_drift(1e-12)
            .expect("valid")
            .with_norm_conservation_check(false)
            .with_energy_conservation_check(false);
        assert_eq!(custom.tolerance(), Tolerance::STRICT);
        assert_eq!(custom.max_norm_drift(), 1e-12);
        assert!(!custom.enforce_norm_conservation());
        assert!(!custom.enforce_energy_conservation());

        for bad in [-1e-12, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                SolverConfig::default().with_max_norm_drift(bad),
                Err(SolverError::InvalidConfig {
                    name: "max_norm_drift",
                    ..
                })
            ));
        }
    }
}
