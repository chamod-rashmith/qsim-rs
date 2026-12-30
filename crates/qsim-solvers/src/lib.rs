//! Time-evolution solvers, matrix exponentials, time grids, and conservation
//! diagnostics for QSim-RS.
//!
//! `qsim-solvers` implements the Phase 3 quantum dynamics engine for closed
//! finite-dimensional systems, sitting above `qsim-core`,
//! `qsim-math`, and `qsim-operators` with **zero** direct dependency on `faer`.
//!
//! # Modules
//!
//! - [`error`]: [`SolverError`] and [`SolverResult`].
//! - [`time_grid`]: validated, strictly increasing [`TimeGrid`].
//! - [`diagnostics`]: [`SolverConfig`], [`EvolutionDiagnostics`], and
//!   [`EvolutionResult`].
//! - [`traits`]: extensible [`TimeEvolutionSolver`] trait.
//! - [`exponential`][]: [`hermitian_matrix_exponential`],
//!   [`spectral_unitary_propagator`], and cached [`SpectralPropagator`].
//! - [`evolution`]: spectral [`EvolutionSolver`] for time-independent
//!   Hamiltonians.

pub mod diagnostics;
pub mod error;
pub mod evolution;
pub mod exponential;
pub mod time_grid;
pub mod traits;

pub use diagnostics::{
    DEFAULT_MAX_NORM_DRIFT, EvolutionDiagnostics, EvolutionResult, SolverConfig,
};
pub use error::{SolverError, SolverResult};
pub use evolution::{EvolutionSolver, SPECTRAL_SOLVER_NAME};
pub use exponential::{
    SpectralPropagator, hermitian_matrix_exponential, spectral_unitary_propagator,
};
pub use time_grid::TimeGrid;
pub use traits::TimeEvolutionSolver;
