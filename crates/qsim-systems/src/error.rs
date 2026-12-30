//! Typed error definitions for physical quantum system builders.
//!
//! [`SystemError`] reports invalid physical parameters (such as non-positive
//! mass, frequency, or well length, or non-finite field strengths) and invalid
//! basis truncations or grid sizes alongside propagated errors from lower crates.

use qsim_core::CoreError;
use qsim_math::MathError;
use qsim_operators::OperatorError;

/// Convenience result alias for operations returning [`SystemError`].
pub type SystemResult<T> = Result<T, SystemError>;

/// Errors produced when constructing or querying physical models in
/// `qsim-systems`.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SystemError {
    /// A lower-level error propagated from `qsim-core`.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// A lower-level error propagated from `qsim-operators`.
    #[error(transparent)]
    Operator(#[from] OperatorError),

    /// A lower-level numerical error propagated from `qsim-math`.
    #[error(transparent)]
    Math(#[from] MathError),

    /// A physical parameter failed validation (non-finite, non-positive, or out
    /// of supported range).
    #[error("invalid parameter `{name}` = {value}: {reason}")]
    InvalidParameter {
        /// Parameter identifier.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
        /// Explanation of the violated physical constraint.
        reason: &'static str,
    },

    /// A basis truncation or finite-difference grid dimension was too small
    /// (or too large to represent cleanly).
    #[error("invalid truncation or grid dimension {dim}: must be at least {min_dim}")]
    InvalidTruncation {
        /// Requested basis or grid dimension.
        dim: usize,
        /// Minimum dimension required for the model.
        min_dim: usize,
    },

    /// A discrete quantum level or Fock index was outside the valid range for
    /// this system model.
    #[error("quantum level {index} out of bounds (expected {min_index}..={max_index})")]
    LevelOutOfBounds {
        /// Requested quantum number.
        index: usize,
        /// Minimum valid quantum number (inclusive; e.g. `0` for Fock, `1` for box).
        min_index: usize,
        /// Maximum valid quantum number (inclusive).
        max_index: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_messages_and_conversions() {
        let from_op: SystemError = OperatorError::EmptyTermList.into();
        assert_eq!(
            from_op.to_string(),
            "expected at least one term, state, or operator"
        );
        assert_eq!(
            SystemError::InvalidTruncation { dim: 1, min_dim: 2 }.to_string(),
            "invalid truncation or grid dimension 1: must be at least 2"
        );
        assert_eq!(
            SystemError::LevelOutOfBounds {
                index: 0,
                min_index: 1,
                max_index: 10
            }
            .to_string(),
            "quantum level 0 out of bounds (expected 1..=10)"
        );
    }
}
