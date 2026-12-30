//! Typed error definitions for quantum operator construction and algebra.
//!
//! [`OperatorError`] distinguishes domain-level operator errors (such as
//! incompatible unit systems when adding Hamiltonians, duplicate subsystem
//! indices in two-site embeddings, invalid spin quantum numbers, or failed
//! projector idempotency checks) from lower-level [`CoreError`] and
//! [`MathError`] failures.

use qsim_core::{CoreError, Units};
use qsim_math::MathError;

/// Convenience result alias for operations returning [`OperatorError`].
pub type OperatorResult<T> = Result<T, OperatorError>;

/// Errors produced by `qsim-operators` constructors, embeddings, algebra
/// helpers, and [`Hamiltonian`](crate::Hamiltonian) operations.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum OperatorError {
    /// A lower-level error propagated from `qsim-core`.
    #[error(transparent)]
    Core(#[from] CoreError),

    /// A lower-level numerical error propagated from `qsim-math`.
    #[error(transparent)]
    Math(#[from] MathError),

    /// Attempted to combine Hamiltonians defined with different `ħ` unit systems.
    ///
    /// Mixing e.g. `Units::NATURAL` (`ħ = 1`) and `Units::SI`
    /// (`ħ ≈ 1.055e-34 J·s`) would silently corrupt energies by 34 orders of
    /// magnitude.
    #[error("unit system mismatch: expected {expected}, got {actual}")]
    UnitsMismatch {
        /// Expected unit convention.
        expected: Units,
        /// Actual unit convention supplied.
        actual: Units,
    },

    /// A slice of operators, states, or weighted terms was unexpectedly empty.
    #[error("expected at least one term, state, or operator")]
    EmptyTermList,

    /// An invalid spin quantum number parameter `2s` was supplied.
    ///
    /// Valid values satisfy `1 <= two_s <= u32::MAX / 2` so that `s = two_s / 2`
    /// is at least `1/2` and the integer radicand `k * (2s + 1 - k)` used in
    /// ladder matrix elements never overflows.
    #[error("invalid spin quantum number 2s={two_s}: must be in 1..={max}", max = u32::MAX / 2)]
    InvalidSpinQuantumNumber {
        /// Rejected value of `2s`.
        two_s: usize,
    },

    /// A subsystem index was out of range for a composite `HilbertSpace`.
    #[error("subsystem index {index} out of bounds for space with {num_subsystems} subsystem(s)")]
    SubsystemIndexOutOfBounds {
        /// Requested zero-based subsystem index.
        index: usize,
        /// Number of tensor-product factors in the target `HilbertSpace`.
        num_subsystems: usize,
    },

    /// A two-site embedding received the same subsystem index twice.
    ///
    /// To compose two operators on the same site, use `op_a.compose(op_b)`
    /// before calling [`embed_operator`](crate::embed_operator).
    #[error("duplicate subsystem index {index} in two-site embedding")]
    DuplicateSubsystemIndex {
        /// Repeated subsystem index.
        index: usize,
    },

    /// A local operator's dimension did not match the target subsystem factor.
    #[error(
        "subsystem {index} has dimension {expected}, but local operator has dimension {actual}"
    )]
    SubsystemDimensionMismatch {
        /// Target zero-based subsystem index.
        index: usize,
        /// Dimension of subsystem `index` in the composite space.
        expected: usize,
        /// Dimension of the supplied local operator.
        actual: usize,
    },

    /// A scalar parameter (such as a Hamiltonian weight or frequency) was
    /// invalid (e.g. `NaN` or infinite).
    #[error("invalid parameter `{name}` = {value}: {reason}")]
    InvalidParameter {
        /// Parameter name.
        name: &'static str,
        /// Rejected numeric value.
        value: f64,
        /// Explanation of the constraint violated.
        reason: &'static str,
    },

    /// An operator required to be an orthogonal projector failed `P^2 = P`
    /// beyond tolerance (or had a trace inconsistent with an integer rank).
    #[error(
        "operator is not an orthogonal projector within tolerance {tolerance:.3e} \
         (||P^2 - P||_F = {idempotency_error:.3e})"
    )]
    NotProjector {
        /// Frobenius norm `||P^2 - P||_F`.
        idempotency_error: f64,
        /// Configured absolute tolerance threshold.
        tolerance: f64,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_messages_and_conversions() {
        let from_core: OperatorError = CoreError::EmptyHilbertSpace.into();
        assert_eq!(
            from_core.to_string(),
            "Hilbert space must contain at least one subsystem"
        );
        let from_math: OperatorError = MathError::EmptyVector.into();
        assert_eq!(from_math.to_string(), "vector length must be at least 1");

        assert_eq!(
            OperatorError::UnitsMismatch {
                expected: Units::NATURAL,
                actual: Units::SI,
            }
            .to_string(),
            format!(
                "unit system mismatch: expected {}, got {}",
                Units::NATURAL,
                Units::SI
            )
        );
        assert_eq!(
            OperatorError::EmptyTermList.to_string(),
            "expected at least one term, state, or operator"
        );
        assert_eq!(
            OperatorError::DuplicateSubsystemIndex { index: 1 }.to_string(),
            "duplicate subsystem index 1 in two-site embedding"
        );
    }
}
