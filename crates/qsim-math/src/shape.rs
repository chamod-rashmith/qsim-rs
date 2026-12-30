//! Validated matrix dimensions and memory-footprint diagnostics.
//!
//! Quantum Hilbert spaces grow exponentially with subsystem count: an
//! `N`-qubit dense operator stores `4^N` [`Complex64`] entries (`16 * 4^N`
//! bytes). [`MatrixShape`] validates both non-emptiness and `usize` element
//! count bounds up front, and exposes [`MatrixShape::checked_bytes_c64`] so
//! callers can diagnose memory requirements before allocating.

use core::fmt;
use core::mem::size_of;

use crate::complex::Complex64;
use crate::error::{MathError, MathResult};

/// Validated non-empty matrix shape `(rows, cols)` whose element count fits in
/// `usize`.
///
/// # Invariants
///
/// - `rows >= 1` and `cols >= 1`
/// - `rows.checked_mul(cols).is_some()`
///
/// # Examples
///
/// ```
/// use qsim_math::MatrixShape;
///
/// let shape = MatrixShape::square(4)?;
/// assert!(shape.is_square());
/// assert_eq!(shape.len(), 16);
/// assert_eq!(shape.checked_bytes_c64(), Some(16 * 16));
/// # Ok::<(), qsim_math::MathError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatrixShape {
    rows: usize,
    cols: usize,
}

impl MatrixShape {
    /// Constructs a validated matrix shape.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroDimension`] if `rows == 0` or `cols == 0`, or
    /// [`MathError::DimensionOverflow`] if `rows * cols` overflows `usize`.
    pub fn new(rows: usize, cols: usize) -> MathResult<Self> {
        if rows == 0 || cols == 0 {
            return Err(MathError::ZeroDimension { rows, cols });
        }
        // Reject overflow before returning so `Self::len()` is infallible.
        if rows.checked_mul(cols).is_none() {
            return Err(MathError::DimensionOverflow { rows, cols });
        }
        Ok(Self { rows, cols })
    }

    /// Constructs a validated square matrix shape of size `dim x dim`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroDimension`] if `dim == 0`, or
    /// [`MathError::DimensionOverflow`] if `dim * dim` overflows `usize`.
    pub fn square(dim: usize) -> MathResult<Self> {
        Self::new(dim, dim)
    }

    /// Returns the number of rows (`>= 1`).
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns (`>= 1`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// Returns `true` if `rows == cols`.
    #[must_use]
    pub const fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Returns the total number of matrix elements (`rows * cols`).
    ///
    /// Guaranteed not to overflow because overflow is rejected by [`Self::new`].
    #[must_use]
    pub const fn len(&self) -> usize {
        self.rows * self.cols
    }

    /// Returns `false` because zero-sized shapes cannot be constructed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns the transposed shape `(cols, rows)`.
    ///
    /// Infallible because `cols * rows == rows * cols` was already validated
    /// when constructing `self`.
    #[must_use]
    pub const fn transposed(&self) -> Self {
        Self {
            rows: self.cols,
            cols: self.rows,
        }
    }

    /// Returns the dense storage footprint in bytes for [`Complex64`] entries,
    /// or `None` if multiplying by `size_of::<Complex64>()` overflows `usize`.
    ///
    /// Note that `len()` fitting in `usize` does not guarantee that
    /// `len() * 16` fits in `usize`.
    #[must_use]
    pub const fn checked_bytes_c64(&self) -> Option<usize> {
        self.len().checked_mul(size_of::<Complex64>())
    }
}

impl fmt::Display for MatrixShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}x{}", self.rows, self.cols)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn valid_shapes_and_display() {
        let rect = MatrixShape::new(2, 5).expect("valid shape");
        assert_eq!(rect.rows(), 2);
        assert_eq!(rect.cols(), 5);
        assert!(!rect.is_square());
        assert_eq!(rect.len(), 10);
        assert!(!rect.is_empty());
        assert_eq!(rect.checked_bytes_c64(), Some(10 * size_of::<Complex64>()));
        assert_eq!(rect.to_string(), "2x5");

        let sq = MatrixShape::square(8).expect("valid square");
        assert!(sq.is_square());
        assert_eq!(sq.len(), 64);
        assert_eq!(sq.to_string(), "8x8");
    }

    #[test]
    fn rejects_zero_dimensions() {
        assert_eq!(
            MatrixShape::new(0, 3),
            Err(MathError::ZeroDimension { rows: 0, cols: 3 })
        );
        assert_eq!(
            MatrixShape::new(3, 0),
            Err(MathError::ZeroDimension { rows: 3, cols: 0 })
        );
        assert_eq!(
            MatrixShape::square(0),
            Err(MathError::ZeroDimension { rows: 0, cols: 0 })
        );
    }

    #[test]
    fn rejects_element_count_overflow() {
        assert_eq!(
            MatrixShape::new(usize::MAX, 2),
            Err(MathError::DimensionOverflow {
                rows: usize::MAX,
                cols: 2
            })
        );
        assert!(MatrixShape::square(usize::MAX).is_err());
    }

    #[test]
    fn checked_bytes_detects_byte_size_overflow() {
        // Element count fits in usize, but multiplying by size_of::<Complex64>() (16) overflows.
        let huge = MatrixShape::new(1, usize::MAX / 2).expect("len fits in usize");
        assert_eq!(huge.checked_bytes_c64(), None);
    }
}
