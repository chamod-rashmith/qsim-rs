//! Typed error definitions for quantum-mechanics abstractions in `qsim-core`.
//!
//! Errors in `qsim-core` distinguish physical invariant violations (such as
//! unnormalized states, non-Hermitian observables, non-unitary evolutions, or
//! incompatible Hilbert spaces) from lower-level numerical errors reported by
//! `qsim-math` (wrapped in [`CoreError::Math`]).

use qsim_math::MathError;

use crate::space::HilbertSpace;

/// Convenience result alias for operations returning [`CoreError`].
pub type CoreResult<T> = Result<T, CoreError>;

/// Errors produced when validating or manipulating quantum spaces, states,
/// operators, observables, or physical unit systems.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CoreError {
    /// A lower-level mathematical or numerical error returned by `qsim-math`.
    #[error(transparent)]
    Math(#[from] MathError),

    /// A custom reduced Planck constant `ħ` was non-finite or not strictly positive.
    #[error("invalid reduced Planck constant hbar={value}: must be finite and strictly positive")]
    InvalidHbar {
        /// Rejected `ħ` value.
        value: f64,
    },

    /// Attempted to construct a composite [`HilbertSpace`] with zero subsystems.
    #[error("Hilbert space must contain at least one subsystem")]
    EmptyHilbertSpace,

    /// A subsystem in a [`HilbertSpace`] had dimension zero.
    #[error("subsystem {subsystem_index} has dimension 0; dimensions must be >= 1")]
    ZeroSubsystemDimension {
        /// Zero-based index of the invalid subsystem factor.
        subsystem_index: usize,
    },

    /// Computing the total dimension of a [`HilbertSpace`] overflowed `usize`.
    #[error("Hilbert space total dimension overflows usize")]
    HilbertSpaceOverflow,

    /// Two quantum objects belong to incompatible Hilbert spaces.
    ///
    /// Note that spaces with equal total dimension but different tensor
    /// factorizations (for example `H(4)` vs `H(2 ⊗ 2)`) are intentionally
    /// distinguished to prevent accidental subsystem-ordering bugs.
    #[error("Hilbert space mismatch: expected {expected}, got {actual}")]
    HilbertSpaceMismatch {
        /// Expected Hilbert space.
        expected: HilbertSpace,
        /// Actual Hilbert space supplied.
        actual: HilbertSpace,
    },

    /// Vector or matrix dimensions did not match a [`HilbertSpace`]'s total dimension.
    #[error("dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch {
        /// Expected Hilbert space dimension.
        expected: usize,
        /// Actual supplied buffer or vector length.
        actual: usize,
    },

    /// A state vector did not satisfy `<ψ|ψ> = 1` within the configured tolerance.
    ///
    /// QSim-RS never silently normalizes state vectors; callers must either
    /// supply normalized amplitudes or call an explicit normalizing method.
    #[error("state is not normalized within tolerance {tolerance:.3e} (<ψ|ψ> = {norm_sq:.15})")]
    NotNormalized {
        /// Computed squared norm `<ψ|ψ>`.
        norm_sq: f64,
        /// Configured absolute tolerance component.
        tolerance: f64,
    },

    /// An operator required to be Hermitian violated `A† = A` beyond tolerance.
    #[error(
        "operator is not Hermitian within tolerance {tolerance:.3e} \
         (max |A_ij - A_ji*| = {max_deviation:.3e})"
    )]
    NotHermitian {
        /// Maximum element-wise deviation `|A_{ij} - conj(A_{ji})|_2`.
        max_deviation: f64,
        /// Configured absolute tolerance component.
        tolerance: f64,
    },

    /// An operator required to be unitary violated `U† U = I` beyond tolerance.
    #[error(
        "operator is not unitary within tolerance {tolerance:.3e} \
         (||U†U - I||_F = {frobenius_error:.3e})"
    )]
    NotUnitary {
        /// Frobenius-norm deviation `||U† U - I||_F`.
        frobenius_error: f64,
        /// Configured absolute tolerance component.
        tolerance: f64,
    },

    /// An observable expectation value `<ψ|Â|ψ>` had a non-negligible imaginary part.
    ///
    /// Real eigenvalues guarantee `<ψ|Â|ψ> ∈ ℝ` for exact Hermitian operators;
    /// a non-zero imaginary residual indicates numerical drift or a broken
    /// `Observable` implementation.
    #[error(
        "observable expectation value has non-negligible imaginary part \
         {imag_part:.3e} (tolerance {tolerance:.3e})"
    )]
    NonRealExpectation {
        /// Observed imaginary component of `<ψ|Â|ψ>`.
        imag_part: f64,
        /// Configured absolute tolerance component.
        tolerance: f64,
    },

    /// A computational basis index exceeded `0..dim`.
    #[error("basis index {index} out of bounds for Hilbert space dimension {dim}")]
    BasisIndexOutOfBounds {
        /// Requested zero-based basis index.
        index: usize,
        /// Total Hilbert space dimension.
        dim: usize,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_math_error_and_display_formatting() {
        let wrapped: CoreError = MathError::EmptyVector.into();
        assert_eq!(wrapped.to_string(), "vector length must be at least 1");

        let h2 = HilbertSpace::new(2).expect("valid");
        let h4 = HilbertSpace::qubits(2).expect("valid");
        assert_eq!(
            CoreError::HilbertSpaceMismatch {
                expected: h2,
                actual: h4
            }
            .to_string(),
            "Hilbert space mismatch: expected H(2), got H(2 ⊗ 2)"
        );
        assert_eq!(
            CoreError::InvalidHbar { value: -1.0 }.to_string(),
            "invalid reduced Planck constant hbar=-1: must be finite and strictly positive"
        );
        assert_eq!(
            CoreError::NotNormalized {
                norm_sq: 2.0,
                tolerance: 1e-12
            }
            .to_string(),
            "state is not normalized within tolerance 1.000e-12 (<ψ|ψ> = 2.000000000000000)"
        );
    }
}
