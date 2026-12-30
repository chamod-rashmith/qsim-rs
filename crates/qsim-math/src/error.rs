//! Typed error definitions for mathematical operations in `qsim-math`.
//!
//! Every fallible function in this crate returns [`MathResult<T>`] rather than
//! panicking or silently producing `NaN`/`Inf` values. Errors carry the
//! offending dimensions, tolerance bounds, or numerical diagnostics so callers
//! can report actionable context to scientists and downstream libraries.
//!
//! # Design Notes
//!
//! - [`MathError`] intentionally derives `Clone` and `PartialEq` so callers and
//!   tests can assert exact failure conditions without string matching.
//! - Decomposition errors preserve the backend diagnostic message inside
//!   [`MathError::DecompositionFailed`] without leaking backend-specific types
//!   (such as `faer` error enums) into the public API.

use crate::shape::MatrixShape;

/// Convenience result alias for operations returning [`MathError`].
pub type MathResult<T> = Result<T, MathError>;

/// Errors produced by foundational math validation, dense linear algebra, and
/// eigendecomposition routines.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum MathError {
    /// A tolerance bound was negative or non-finite (`NaN` or `±Inf`).
    ///
    /// Both `abs` and `rel` must satisfy `x.is_finite() && x >= 0.0` so that
    /// approximate equality checks remain mathematically well-defined.
    #[error("invalid tolerance (abs={abs}, rel={rel}): bounds must be finite and non-negative")]
    InvalidTolerance {
        /// Requested absolute tolerance component.
        abs: f64,
        /// Requested relative tolerance component.
        rel: f64,
    },

    /// Encountered a `NaN` or infinite scalar value where a finite value is required.
    ///
    /// QSim-RS rejects non-finite scalars eagerly at API boundaries and after
    /// backend operations to prevent silent corruption of physical quantities.
    #[error("encountered non-finite scalar value")]
    NonFiniteScalar,

    /// Attempted to construct a [`DenseVector`](crate::DenseVector) with zero entries.
    ///
    /// Finite-dimensional quantum state spaces always have dimension `N >= 1`.
    #[error("vector length must be at least 1")]
    EmptyVector,

    /// One or both matrix dimensions were zero.
    ///
    /// Empty matrices are disallowed because operators act on Hilbert spaces of
    /// strictly positive finite dimension.
    #[error("matrix dimensions must be non-zero, got {rows}x{cols}")]
    ZeroDimension {
        /// Requested row count.
        rows: usize,
        /// Requested column count.
        cols: usize,
    },

    /// Computing `rows * cols` overflowed `usize`.
    ///
    /// Checked before any allocation occurs so huge shape requests fail cleanly.
    #[error("matrix dimensions {rows}x{cols} overflow usize")]
    DimensionOverflow {
        /// Requested row count.
        rows: usize,
        /// Requested column count.
        cols: usize,
    },

    /// Matrix shapes were incompatible for the requested operation.
    ///
    /// Raised by operations such as element-wise addition, subtraction,
    /// matrix-vector multiplication, or matrix-matrix multiplication when inner
    /// or full dimensions do not agree.
    #[error("matrix shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        /// Expected matrix shape required by the operation.
        expected: MatrixShape,
        /// Actual matrix shape supplied by the caller.
        actual: MatrixShape,
    },

    /// A square matrix was required for the requested operation.
    ///
    /// Raised by `trace`, Hermiticity checks, unitarity checks, and
    /// eigendecompositions when called on a rectangular matrix.
    #[error("expected a square matrix, got shape {shape}")]
    NotSquare {
        /// Actual non-square matrix shape.
        shape: MatrixShape,
    },

    /// A Hermitian (self-adjoint) matrix was required, but `A != A†` beyond tolerance.
    ///
    /// The reported `max_deviation` is `max_{i <= j} |A_{ij} - A_{ji}*|_2`.
    #[error(
        "matrix is not Hermitian within tolerance {tolerance:.3e} \
         (max |A_ij - A_ji*| = {max_deviation:.3e})"
    )]
    NotHermitian {
        /// Maximum element-wise deviation `|A_{ij} - A_{ji}*|_2` over the upper triangle.
        max_deviation: f64,
        /// Configured absolute tolerance threshold used in the check.
        tolerance: f64,
    },

    /// A slice or vector length did not match the required length.
    ///
    /// Raised when constructor data length differs from `shape.len()`, or when
    /// binary vector operations receive operands of different lengths.
    #[error("length mismatch: expected {expected}, got {actual}")]
    LengthMismatch {
        /// Expected element count.
        expected: usize,
        /// Actual element count.
        actual: usize,
    },

    /// An index exceeded the valid bounds of a vector, matrix axis, or eigenpair list.
    #[error("index {index} out of bounds for length {len}")]
    IndexOutOfBounds {
        /// Requested zero-based index.
        index: usize,
        /// Valid upper bound (exclusive).
        len: usize,
    },

    /// Normalization failed because a vector norm was zero, below tolerance, or non-finite.
    #[error("cannot normalize vector with near-zero or invalid norm {norm}")]
    ZeroNorm {
        /// Computed Euclidean norm of the vector.
        norm: f64,
    },

    /// A matrix decomposition or eigensolver failed to converge or returned invalid output.
    #[error("matrix decomposition failed: {reason}")]
    DecompositionFailed {
        /// Human-readable diagnostic message describing the backend failure.
        reason: String,
    },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_messages_are_clear() {
        let shape_a = MatrixShape::new(2, 3).expect("valid shape");
        let shape_b = MatrixShape::new(3, 2).expect("valid shape");

        assert_eq!(
            MathError::InvalidTolerance {
                abs: -1.0,
                rel: 0.0
            }
            .to_string(),
            "invalid tolerance (abs=-1, rel=0): bounds must be finite and non-negative"
        );
        assert_eq!(
            MathError::NonFiniteScalar.to_string(),
            "encountered non-finite scalar value"
        );
        assert_eq!(
            MathError::EmptyVector.to_string(),
            "vector length must be at least 1"
        );
        assert_eq!(
            MathError::ZeroDimension { rows: 0, cols: 4 }.to_string(),
            "matrix dimensions must be non-zero, got 0x4"
        );
        assert_eq!(
            MathError::DimensionOverflow {
                rows: usize::MAX,
                cols: 2
            }
            .to_string(),
            format!("matrix dimensions {}x2 overflow usize", usize::MAX)
        );
        assert_eq!(
            MathError::ShapeMismatch {
                expected: shape_a,
                actual: shape_b
            }
            .to_string(),
            "matrix shape mismatch: expected 2x3, got 3x2"
        );
        assert_eq!(
            MathError::NotSquare { shape: shape_a }.to_string(),
            "expected a square matrix, got shape 2x3"
        );
        assert_eq!(
            MathError::NotHermitian {
                max_deviation: 2.5e-3,
                tolerance: 1.0e-12
            }
            .to_string(),
            "matrix is not Hermitian within tolerance 1.000e-12 (max |A_ij - A_ji*| = 2.500e-3)"
        );
        assert_eq!(
            MathError::LengthMismatch {
                expected: 4,
                actual: 3
            }
            .to_string(),
            "length mismatch: expected 4, got 3"
        );
        assert_eq!(
            MathError::IndexOutOfBounds { index: 5, len: 4 }.to_string(),
            "index 5 out of bounds for length 4"
        );
        assert_eq!(
            MathError::ZeroNorm { norm: 0.0 }.to_string(),
            "cannot normalize vector with near-zero or invalid norm 0"
        );
        assert_eq!(
            MathError::DecompositionFailed {
                reason: "no convergence".to_string()
            }
            .to_string(),
            "matrix decomposition failed: no convergence"
        );
    }
}
