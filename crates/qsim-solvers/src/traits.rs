//! Extensible solver trait boundary for closed-system quantum dynamics.
//!
//! Defining [`TimeEvolutionSolver`] separately from concrete implementations
//! allows future Krylov/Lanczos, Padé scaling-and-squaring, or adaptive ODE
//! solvers (Phases 5–6) to plug into the same contract without modifying user
//! code or physical system definitions.

use qsim_core::StateVector;
use qsim_operators::Hamiltonian;

use crate::diagnostics::{EvolutionResult, SolverConfig};
use crate::error::SolverResult;
use crate::time_grid::TimeGrid;

/// Trait implemented by solvers propagating pure quantum states under a
/// time-independent Hamiltonian on a [`TimeGrid`].
pub trait TimeEvolutionSolver {
    /// Returns the human-readable algorithm identifier recorded in
    /// [`EvolutionDiagnostics`](crate::EvolutionDiagnostics).
    fn name(&self) -> &'static str;

    /// Returns the solver's active [`SolverConfig`].
    fn config(&self) -> &SolverConfig;

    /// Evolves `initial_state` under `hamiltonian` across every sample time in
    /// `grid`, returning the trajectory and conservation diagnostics.
    ///
    /// # Errors
    ///
    /// Implementations return [`SolverError`](crate::SolverError) on
    /// Hilbert-space mismatches, numerical failures, non-finite phases, or
    /// violated conservation checks.
    fn evolve(
        &self,
        hamiltonian: &Hamiltonian,
        initial_state: &StateVector,
        grid: TimeGrid,
    ) -> SolverResult<EvolutionResult>;
}
