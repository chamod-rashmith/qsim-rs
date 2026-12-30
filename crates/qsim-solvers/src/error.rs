//! Typed error definitions for quantum time-evolution solvers.
//!
//! [`SolverError`] reports time-grid errors, invalid solver configuration,
//! non-finite phase factors, out-of-bounds trajectory indexing, and explicit
//! physical conservation violations (norm drift or energy drift) alongside
//! wrapped errors from `qsim-core`, `qsim-operators`, and `qsim-math`.

use qsim_core::CoreError;
use qsim_math::MathError;
use qsim_operators::OperatorError;

/// Convenience result alias for operations returning [`SolverError`].
pub type SolverResult<T> = Result<T, SolverError>;

/// Errors produced when configuring, executing, or querying quantum dynamics
/// solvers in `qsim-solvers`.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SolverError {
    /// A lower-level error propagated from `qsim-core`.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// A lower-level error propagated from `qsim-operators`.
    #[error(transparent)]
    Operator(#[from] OperatorError),

    /// A lower-level numerical error propagated from `qsim-math`.
    #[error(transparent)]
    Math(#[from] MathError),

    /// A [`TimeGrid`](crate::TimeGrid) definition was empty, non-finite,
    /// non-increasing, or collapsed due to floating-point precision limits.
    #[error("invalid time grid: {reason}")]
    InvalidTimeGrid {
        /// Human-readable description of the violated grid constraint.
        reason: &'static str,
    },

    /// A [`SolverConfig`](crate::SolverConfig) parameter was negative or
    /// non-finite.
    #[error("invalid solver configuration `{name}` = {value}: {reason}")]
    InvalidConfig {
        /// Name of the invalid configuration field.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
        /// Explanation of the violated constraint.
        reason: &'static str,
    },

    /// Evolved state norm deviated from `1.0` beyond the configured drift limit.
    ///
    /// Reported instead of silently renormalizing the state vector.
    #[error(
        "norm drift exceeded at step {time_index} (t={time:.6e}): \
         |<ψ|ψ> - 1| = {drift:.3e} > {max_allowed:.3e}"
    )]
    NormDriftExceeded {
        /// Sample index within the [`TimeGrid`](crate::TimeGrid).
        time_index: usize,
        /// Sample time corresponding to `time_index`.
        time: f64,
        /// Observed deviation `|<ψ(t)|ψ(t)> - 1|`.
        drift: f64,
        /// Configured maximum allowed deviation.
        max_allowed: f64,
    },

    /// Energy expectation `<ψ(t)|Ĥ|ψ(t)>` drifted from `<ψ(t_0)|Ĥ|ψ(t_0)>`
    /// beyond tolerance for a time-independent Hamiltonian.
    #[error(
        "energy drift exceeded at step {time_index} (t={time:.6e}): \
         E(t)={actual_energy:.15e} vs E(t_0)={initial_energy:.15e} (tol={tolerance:.3e})"
    )]
    EnergyDriftExceeded {
        /// Sample index within the [`TimeGrid`](crate::TimeGrid).
        time_index: usize,
        /// Sample time corresponding to `time_index`.
        time: f64,
        /// Initial energy expectation `<Ĥ>(t_0)`.
        initial_energy: f64,
        /// Energy expectation `<Ĥ>(t)` at `time_index`.
        actual_energy: f64,
        /// Configured absolute tolerance threshold used in comparison.
        tolerance: f64,
    },

    /// Evaluating the dimensionless phase `-E_j * dt / ħ` produced `NaN` or
    /// `±Inf`, making `sin`/`cos` meaningless.
    #[error(
        "non-finite evolution phase computed for energy={energy:.6e}, dt={dt:.6e}, hbar={hbar:.6e}"
    )]
    NonFinitePhase {
        /// Energy eigenvalue `E_j`.
        energy: f64,
        /// Elapsed time offset `dt = t - t_0`.
        dt: f64,
        /// Reduced Planck constant `ħ`.
        hbar: f64,
    },

    /// Requested a trajectory state index outside `0..len`.
    #[error("time index {index} out of bounds for trajectory of length {len}")]
    TimeIndexOutOfBounds {
        /// Requested zero-based sample index.
        index: usize,
        /// Total number of stored time points.
        len: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_messages_and_conversions() {
        let from_core: SolverError = CoreError::EmptyHilbertSpace.into();
        assert_eq!(
            from_core.to_string(),
            "Hilbert space must contain at least one subsystem"
        );
        let from_op: SolverError = OperatorError::EmptyTermList.into();
        assert_eq!(
            from_op.to_string(),
            "expected at least one term, state, or operator"
        );
        let from_math: SolverError = MathError::EmptyVector.into();
        assert_eq!(from_math.to_string(), "vector length must be at least 1");

        assert_eq!(
            SolverError::InvalidTimeGrid {
                reason: "empty grid"
            }
            .to_string(),
            "invalid time grid: empty grid"
        );
        assert_eq!(
            SolverError::TimeIndexOutOfBounds { index: 5, len: 3 }.to_string(),
            "time index 5 out of bounds for trajectory of length 3"
        );
    }
}
