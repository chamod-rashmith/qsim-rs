//! Dense complex matrices stored in row-major order.
//!
//! [`DenseMatrix`] is the primary dense linear map container in `qsim-math`.
//! Matrix multiplication, matrix-vector application, and Kronecker products
//! delegate to the private `backend` adapter (`faer-cpu`), keeping
//! backend-specific storage types out of the public API.
//!
//! # Storage Layout
//!
//! Entries are stored contiguously in **row-major** order: element `(r, c)`
//! resides at flat index `r * cols + c`. Row-major layout matches standard
//! mathematical writing and makes textbook Kronecker products and literal
//! definitions (such as Pauli matrices) straightforward to read and inspect.
//!
//! # Property Checks
//!
//! - Hermiticity: `A† = A`, measured by
//!   `max_{i <= j} |A_{ij} - conj(A_{ji})|_2`.
//! - Unitarity: `U† U = I`, measured by `||U† U - I||_F`.
//!
//! Both checks require square matrices and never silently modify entries.

use crate::backend;
use crate::complex::{Complex64, c64_real, is_finite_c64};
use crate::error::{MathError, MathResult};
use crate::shape::MatrixShape;
use crate::tolerance::Tolerance;
use crate::vector::DenseVector;

/// A non-empty dense matrix of finite [`Complex64`] entries in row-major order.
///
/// # Invariants
///
/// - `self.data.len() == self.shape.len()` (`>= 1`).
/// - Every entry satisfies [`is_finite_c64`].
///
/// # Examples
///
/// ```
/// use qsim_math::{c64, DenseMatrix, MatrixShape, Tolerance};
///
/// // Pauli-Y matrix: [[0, -i], [i, 0]]
/// let shape = MatrixShape::square(2)?;
/// let sigma_y = DenseMatrix::from_row_major(
///     shape,
///     vec![c64(0.0, 0.0), c64(0.0, -1.0), c64(0.0, 1.0), c64(0.0, 0.0)],
/// )?;
/// assert!(sigma_y.is_hermitian(Tolerance::STRICT)?);
/// assert!(sigma_y.is_unitary(Tolerance::STRICT)?);
/// # Ok::<(), qsim_math::MathError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DenseMatrix {
    shape: MatrixShape,
    data: Vec<Complex64>,
}

impl DenseMatrix {
    /// Creates a `DenseMatrix` from a validated [`MatrixShape`] and row-major
    /// element buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::LengthMismatch`] if `data.len() != shape.len()`, or
    /// [`MathError::NonFiniteScalar`] if any entry is `NaN` or `±Inf`.
    pub fn from_row_major(shape: MatrixShape, data: Vec<Complex64>) -> MathResult<Self> {
        if data.len() != shape.len() {
            return Err(MathError::LengthMismatch {
                expected: shape.len(),
                actual: data.len(),
            });
        }
        if !data.iter().copied().all(is_finite_c64) {
            return Err(MathError::NonFiniteScalar);
        }
        Ok(Self { shape, data })
    }

    /// Creates a zero-filled `DenseMatrix` with the given `shape`.
    #[must_use]
    pub fn zeros(shape: MatrixShape) -> Self {
        Self {
            shape,
            data: vec![c64_real(0.0); shape.len()],
        }
    }

    /// Creates the `dim x dim` identity matrix `I`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroDimension`] if `dim == 0`, or
    /// [`MathError::DimensionOverflow`] if `dim * dim` overflows `usize`.
    pub fn identity(dim: usize) -> MathResult<Self> {
        let shape = MatrixShape::square(dim)?;
        let mut data = vec![c64_real(0.0); shape.len()];
        for i in 0..dim {
            data[i * dim + i] = c64_real(1.0);
        }
        Ok(Self { shape, data })
    }

    /// Creates a square diagonal matrix from `diag`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroDimension`] if `diag` is empty,
    /// [`MathError::DimensionOverflow`] if `diag.len()^2` overflows `usize`, or
    /// [`MathError::NonFiniteScalar`] if any diagonal entry is non-finite.
    pub fn diagonal(diag: &[Complex64]) -> MathResult<Self> {
        let dim = diag.len();
        let shape = MatrixShape::square(dim)?;
        let mut data = vec![c64_real(0.0); shape.len()];
        for (i, &val) in diag.iter().enumerate() {
            if !is_finite_c64(val) {
                return Err(MathError::NonFiniteScalar);
            }
            data[i * dim + i] = val;
        }
        Ok(Self { shape, data })
    }

    /// Creates a `DenseMatrix` by evaluating `f(row, col)` for every entry in
    /// row-major order.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFiniteScalar`] if `f` yields any non-finite
    /// value.
    pub fn from_fn(
        shape: MatrixShape,
        mut f: impl FnMut(usize, usize) -> Complex64,
    ) -> MathResult<Self> {
        let mut data = Vec::with_capacity(shape.len());
        for r in 0..shape.rows() {
            for c in 0..shape.cols() {
                let value = f(r, c);
                if !is_finite_c64(value) {
                    return Err(MathError::NonFiniteScalar);
                }
                data.push(value);
            }
        }
        Ok(Self { shape, data })
    }

    /// Returns the validated [`MatrixShape`].
    #[must_use]
    pub const fn shape(&self) -> MatrixShape {
        self.shape
    }

    /// Returns the row count (`>= 1`).
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.shape.rows()
    }

    /// Returns the column count (`>= 1`).
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.shape.cols()
    }

    /// Returns `true` if `self.rows() == self.cols()`.
    #[must_use]
    pub const fn is_square(&self) -> bool {
        self.shape.is_square()
    }

    /// Returns the matrix element at `(row, col)`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::IndexOutOfBounds`] if `row >= self.rows()` or
    /// `col >= self.cols()`.
    pub fn get(&self, row: usize, col: usize) -> MathResult<Complex64> {
        if row >= self.rows() {
            return Err(MathError::IndexOutOfBounds {
                index: row,
                len: self.rows(),
            });
        }
        if col >= self.cols() {
            return Err(MathError::IndexOutOfBounds {
                index: col,
                len: self.cols(),
            });
        }
        Ok(self.data[row * self.cols() + col])
    }

    /// Returns an immutable row-major slice of all matrix elements.
    #[must_use]
    pub fn as_row_major_slice(&self) -> &[Complex64] {
        &self.data
    }

    /// Extracts column `col` as a [`DenseVector`].
    ///
    /// # Errors
    ///
    /// Returns [`MathError::IndexOutOfBounds`] if `col >= self.cols()`.
    pub fn column(&self, col: usize) -> MathResult<DenseVector> {
        if col >= self.cols() {
            return Err(MathError::IndexOutOfBounds {
                index: col,
                len: self.cols(),
            });
        }
        let cols = self.cols();
        let data = (0..self.rows())
            .map(|r| self.data[r * cols + col])
            .collect();
        DenseVector::new(data)
    }

    /// Extracts row `row` as a [`DenseVector`].
    ///
    /// # Errors
    ///
    /// Returns [`MathError::IndexOutOfBounds`] if `row >= self.rows()`.
    pub fn row(&self, row: usize) -> MathResult<DenseVector> {
        if row >= self.rows() {
            return Err(MathError::IndexOutOfBounds {
                index: row,
                len: self.rows(),
            });
        }
        let cols = self.cols();
        let start = row * cols;
        DenseVector::from_slice(&self.data[start..start + cols])
    }

    /// Returns the dense storage footprint in bytes, or `None` on `usize`
    /// overflow.
    #[must_use]
    pub const fn checked_bytes(&self) -> Option<usize> {
        self.shape.checked_bytes_c64()
    }

    /// Returns the transpose `A^T` with `(A^T)_{rc} = A_{cr}`.
    #[must_use]
    pub fn transpose(&self) -> Self {
        let rows = self.rows();
        let cols = self.cols();
        // Transposing an m x n matrix yields an n x m matrix; dimensions cannot
        // overflow because n * m == m * n already passed MatrixShape validation.
        let shape = self.shape.transposed();
        let mut data = Vec::with_capacity(self.data.len());
        for c in 0..cols {
            for r in 0..rows {
                data.push(self.data[r * cols + c]);
            }
        }
        Self { shape, data }
    }

    /// Returns the element-wise complex conjugate `A*` with `(A*)_{rc} = conj(A_{rc})`.
    #[must_use]
    pub fn conjugate(&self) -> Self {
        Self {
            shape: self.shape,
            data: self.data.iter().map(Complex64::conj).collect(),
        }
    }

    /// Returns the Hermitian conjugate (adjoint) `A† = (A^T)*` with
    /// `(A†)_{rc} = conj(A_{cr})`.
    #[must_use]
    pub fn adjoint(&self) -> Self {
        let rows = self.rows();
        let cols = self.cols();
        let shape = self.shape.transposed();
        let mut data = Vec::with_capacity(self.data.len());
        for c in 0..cols {
            for r in 0..rows {
                data.push(self.data[r * cols + c].conj());
            }
        }
        Self { shape, data }
    }

    /// Computes the trace `Tr(A) = sum_i A_{ii}`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NotSquare`] if the matrix is not square, or
    /// [`MathError::NonFiniteScalar`] if the diagonal sum overflows.
    pub fn trace(&self) -> MathResult<Complex64> {
        self.ensure_square()?;
        let dim = self.rows();
        let mut acc = c64_real(0.0);
        for i in 0..dim {
            acc += self.data[i * dim + i];
        }
        if !is_finite_c64(acc) {
            return Err(MathError::NonFiniteScalar);
        }
        Ok(acc)
    }

    /// Computes the Frobenius norm `||A||_F = sqrt(sum_{r,c} |A_{rc}|^2)`.
    ///
    /// Uses max-magnitude scaling identically to [`DenseVector::norm`] so
    /// extreme entries never cause spurious overflow or underflow.
    #[must_use]
    pub fn frobenius_norm(&self) -> f64 {
        let mut scale = 0.0_f64;
        for &z in &self.data {
            let mag = z.re.hypot(z.im);
            if mag > scale {
                scale = mag;
            }
        }
        if scale == 0.0 {
            return 0.0;
        }
        let mut scaled_sum_sq = 0.0_f64;
        for &z in &self.data {
            let sr = z.re / scale;
            let si = z.im / scale;
            scaled_sum_sq += sr * sr + si * si;
        }
        scale * scaled_sum_sq.sqrt()
    }

    /// Computes element-wise matrix addition `self + other`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ShapeMismatch`] if shapes differ, or
    /// [`MathError::NonFiniteScalar`] if any sum overflows.
    pub fn add(&self, other: &Self) -> MathResult<Self> {
        self.combine_with(other, |a, b| a + b)
    }

    /// Computes element-wise matrix subtraction `self - other`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ShapeMismatch`] if shapes differ, or
    /// [`MathError::NonFiniteScalar`] if any difference overflows.
    pub fn sub(&self, other: &Self) -> MathResult<Self> {
        self.combine_with(other, |a, b| a - b)
    }

    /// Scales every entry of the matrix by `factor`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFiniteScalar`] if `factor` or any resulting
    /// entry is non-finite.
    pub fn scale(&self, factor: Complex64) -> MathResult<Self> {
        if !is_finite_c64(factor) {
            return Err(MathError::NonFiniteScalar);
        }
        let mut data = Vec::with_capacity(self.data.len());
        for &z in &self.data {
            let value = factor * z;
            if !is_finite_c64(value) {
                return Err(MathError::NonFiniteScalar);
            }
            data.push(value);
        }
        Ok(Self {
            shape: self.shape,
            data,
        })
    }

    /// Computes the matrix-vector product `y = A * vector`.
    ///
    /// Delegates the numerical kernel to the private `backend::matvec` adapter.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::LengthMismatch`] if `self.cols() != vector.len()`,
    /// or [`MathError::NonFiniteScalar`] if any output entry is non-finite.
    pub fn matvec(&self, vector: &DenseVector) -> MathResult<DenseVector> {
        if self.cols() != vector.len() {
            return Err(MathError::LengthMismatch {
                expected: self.cols(),
                actual: vector.len(),
            });
        }
        let out = backend::matvec(self.shape, &self.data, vector.as_slice())?;
        DenseVector::new(out)
    }

    /// Computes the matrix-matrix product `C = self * other`.
    ///
    /// Delegates the numerical kernel to the private `backend::matmul_dense`
    /// adapter.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ShapeMismatch`] if `self.cols() != other.rows()`,
    /// [`MathError::DimensionOverflow`] if output dimensions overflow `usize`,
    /// or [`MathError::NonFiniteScalar`] if any output entry is non-finite.
    pub fn matmul(&self, other: &Self) -> MathResult<Self> {
        if self.cols() != other.rows() {
            return Err(MathError::ShapeMismatch {
                expected: MatrixShape::new(self.cols(), other.cols())?,
                actual: other.shape,
            });
        }
        let out_shape = MatrixShape::new(self.rows(), other.cols())?;
        let data = backend::matmul_dense(self.shape, &self.data, other.shape, &other.data)?;
        Self::from_row_major(out_shape, data)
    }

    /// Computes the Kronecker (tensor) product `self ⊗ other`.
    ///
    /// Uses textbook block ordering and delegates to the private
    /// `backend::kronecker_dense` adapter.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::DimensionOverflow`] if the output row count, column
    /// count, or total element count overflows `usize`, or
    /// [`MathError::NonFiniteScalar`] if any output product is non-finite.
    pub fn kronecker(&self, other: &Self) -> MathResult<Self> {
        let out_rows =
            self.rows()
                .checked_mul(other.rows())
                .ok_or(MathError::DimensionOverflow {
                    rows: self.rows(),
                    cols: other.rows(),
                })?;
        let out_cols =
            self.cols()
                .checked_mul(other.cols())
                .ok_or(MathError::DimensionOverflow {
                    rows: self.cols(),
                    cols: other.cols(),
                })?;
        let out_shape = MatrixShape::new(out_rows, out_cols)?;
        let data =
            backend::kronecker_dense(self.shape, &self.data, other.shape, &other.data, out_shape)?;
        Self::from_row_major(out_shape, data)
    }

    /// Computes the maximum element-wise Hermiticity deviation
    /// `max_{i <= j} |A_{ij} - conj(A_{ji})|_2`.
    ///
    /// For diagonal entries (`i == j`) this equals `2 * |Im(A_{ii})|`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NotSquare`] if the matrix is not square.
    pub fn hermiticity_deviation(&self) -> MathResult<f64> {
        self.ensure_square()?;
        let dim = self.rows();
        let mut max_dev = 0.0_f64;
        for r in 0..dim {
            for c in r..dim {
                let diff = self.data[r * dim + c] - self.data[c * dim + r].conj();
                let dev = diff.re.hypot(diff.im);
                if dev > max_dev {
                    max_dev = dev;
                }
            }
        }
        Ok(max_dev)
    }

    /// Checks whether the matrix is Hermitian (`A† = A`) within `tol`.
    ///
    /// Compares `A_{ij}` against `conj(A_{ji})` for every upper-triangular
    /// index `i <= j` using [`Tolerance::approx_eq_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NotSquare`] if the matrix is not square.
    pub fn is_hermitian(&self, tol: Tolerance) -> MathResult<bool> {
        self.ensure_square()?;
        let dim = self.rows();
        for r in 0..dim {
            for c in r..dim {
                let upper = self.data[r * dim + c];
                let lower_conj = self.data[c * dim + r].conj();
                if !tol.approx_eq_complex(upper, lower_conj) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Computes the Frobenius-norm unitarity deviation `||U† U - I||_F`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NotSquare`] if the matrix is not square, or
    /// [`MathError::NonFiniteScalar`] if computing `U† U` overflows.
    pub fn unitarity_deviation(&self) -> MathResult<f64> {
        self.ensure_square()?;
        let prod = self.adjoint().matmul(self)?;
        let identity = Self::identity(self.rows())?;
        Ok(prod.sub(&identity)?.frobenius_norm())
    }

    /// Checks whether the matrix is unitary (`U† U = I`) within `tol`.
    ///
    /// Evaluates `P = U† U` and verifies every entry matches the Kronecker
    /// delta `δ_{ij}` under [`Tolerance::approx_eq_complex`].
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NotSquare`] if the matrix is not square, or
    /// [`MathError::NonFiniteScalar`] if computing `U† U` overflows.
    pub fn is_unitary(&self, tol: Tolerance) -> MathResult<bool> {
        self.ensure_square()?;
        let dim = self.rows();
        let prod = self.adjoint().matmul(self)?;
        for r in 0..dim {
            for c in 0..dim {
                let expected = if r == c { c64_real(1.0) } else { c64_real(0.0) };
                if !tol.approx_eq_complex(prod.data[r * dim + c], expected) {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Returns `true` if `self` and `other` have identical shapes and every
    /// pair of entries agrees under `tol`.
    #[must_use]
    pub fn approx_eq(&self, other: &Self, tol: Tolerance) -> bool {
        if self.shape != other.shape {
            return false;
        }
        self.data
            .iter()
            .zip(&other.data)
            .all(|(&a, &b)| tol.approx_eq_complex(a, b))
    }

    /// Validates that this matrix is square.
    pub(crate) fn ensure_square(&self) -> MathResult<()> {
        if !self.is_square() {
            return Err(MathError::NotSquare { shape: self.shape });
        }
        Ok(())
    }

    /// Shared helper for checked element-wise binary matrix operations.
    fn combine_with(
        &self,
        other: &Self,
        op: impl Fn(Complex64, Complex64) -> Complex64,
    ) -> MathResult<Self> {
        if self.shape != other.shape {
            return Err(MathError::ShapeMismatch {
                expected: self.shape,
                actual: other.shape,
            });
        }
        let mut data = Vec::with_capacity(self.data.len());
        for (&a, &b) in self.data.iter().zip(&other.data) {
            let value = op(a, b);
            if !is_finite_c64(value) {
                return Err(MathError::NonFiniteScalar);
            }
            data.push(value);
        }
        Ok(Self {
            shape: self.shape,
            data,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::c64;

    fn pauli_x() -> DenseMatrix {
        DenseMatrix::from_row_major(
            MatrixShape::square(2).expect("valid"),
            vec![c64_real(0.0), c64_real(1.0), c64_real(1.0), c64_real(0.0)],
        )
        .expect("valid")
    }

    fn pauli_y() -> DenseMatrix {
        DenseMatrix::from_row_major(
            MatrixShape::square(2).expect("valid"),
            vec![c64_real(0.0), c64(0.0, -1.0), c64(0.0, 1.0), c64_real(0.0)],
        )
        .expect("valid")
    }

    fn pauli_z() -> DenseMatrix {
        DenseMatrix::from_row_major(
            MatrixShape::square(2).expect("valid"),
            vec![c64_real(1.0), c64_real(0.0), c64_real(0.0), c64_real(-1.0)],
        )
        .expect("valid")
    }

    #[test]
    fn pauli_algebra_hermiticity_and_unitarity() {
        let sx = pauli_x();
        let sy = pauli_y();
        let sz = pauli_z();
        let id = DenseMatrix::identity(2).expect("valid");
        let tol = Tolerance::STRICT;

        for p in [&sx, &sy, &sz, &id] {
            assert!(p.is_hermitian(tol).expect("square"));
            assert!(p.is_unitary(tol).expect("square"));
            assert_eq!(p.hermiticity_deviation().expect("square"), 0.0);
            assert!(tol.is_zero_real(p.unitarity_deviation().expect("square")));
            assert!(p.matmul(p).expect("valid").approx_eq(&id, tol));
            assert_eq!(
                p.trace().expect("square"),
                if p == &id {
                    c64_real(2.0)
                } else {
                    c64_real(0.0)
                }
            );
        }

        // σ_x * σ_y = i * σ_z
        let xy = sx.matmul(&sy).expect("valid");
        let i_z = sz.scale(c64(0.0, 1.0)).expect("valid");
        assert!(xy.approx_eq(&i_z, tol));
    }

    #[test]
    fn adjoint_reversal_and_trace_cyclicity() {
        let shape = MatrixShape::new(2, 3).expect("valid");
        let as_f64 = |v: usize| f64::from(u32::try_from(v).expect("small test index"));
        let a =
            DenseMatrix::from_fn(shape, |r, c| c64(as_f64(r) + 1.0, -as_f64(c))).expect("valid");
        let b = DenseMatrix::from_fn(MatrixShape::new(3, 2).expect("valid"), |r, c| {
            c64(as_f64(c + 2), as_f64(r + 1))
        })
        .expect("valid");

        // (A B)† = B† A†
        let lhs = a.matmul(&b).expect("valid").adjoint();
        let rhs = b.adjoint().matmul(&a.adjoint()).expect("valid");
        assert!(lhs.approx_eq(&rhs, Tolerance::STRICT));

        // Tr(A B) = Tr(B A)
        let tr_ab = a.matmul(&b).expect("valid").trace().expect("square");
        let tr_ba = b.matmul(&a).expect("valid").trace().expect("square");
        assert!(Tolerance::STRICT.approx_eq_complex(tr_ab, tr_ba));
    }

    #[test]
    fn kronecker_satisfies_mixed_product_property() {
        let a = pauli_x();
        let b = pauli_y();
        let c = pauli_z();
        let d = DenseMatrix::diagonal(&[c64(1.0, 0.0), c64(0.0, 1.0)]).expect("valid");

        // (A ⊗ B)(C ⊗ D) = (AC) ⊗ (BD)
        let lhs = a
            .kronecker(&b)
            .expect("valid")
            .matmul(&c.kronecker(&d).expect("valid"))
            .expect("valid");
        let rhs = a
            .matmul(&c)
            .expect("valid")
            .kronecker(&b.matmul(&d).expect("valid"))
            .expect("valid");
        assert!(lhs.approx_eq(&rhs, Tolerance::STRICT));
    }

    #[test]
    fn matvec_and_extractors() {
        let sy = pauli_y();
        let up = DenseVector::basis(2, 0).expect("valid");
        // σ_y |0> = i |1>
        let out = sy.matvec(&up).expect("valid");
        assert!(out.approx_eq(
            &DenseVector::new(vec![c64_real(0.0), c64(0.0, 1.0)]).expect("valid"),
            Tolerance::STRICT
        ));

        assert_eq!(
            sy.column(1).expect("valid").as_slice(),
            &[c64(0.0, -1.0), c64_real(0.0)]
        );
        assert_eq!(
            sy.row(1).expect("valid").as_slice(),
            &[c64(0.0, 1.0), c64_real(0.0)]
        );
    }

    #[test]
    fn frobenius_norm_is_overflow_safe() {
        let shape = MatrixShape::square(2).expect("valid");
        let big = DenseMatrix::from_row_major(
            shape,
            vec![
                c64_real(3e200),
                c64_real(0.0),
                c64_real(0.0),
                c64_real(4e200),
            ],
        )
        .expect("valid");
        assert!(Tolerance::STRICT.approx_eq_real(big.frobenius_norm(), 5e200));
    }

    #[test]
    fn rejects_invalid_shapes_non_hermitian_and_non_unitary() {
        let rect = DenseMatrix::zeros(MatrixShape::new(2, 3).expect("valid"));
        assert!(matches!(rect.trace(), Err(MathError::NotSquare { .. })));
        assert!(matches!(
            rect.is_hermitian(Tolerance::DEFAULT),
            Err(MathError::NotSquare { .. })
        ));
        assert!(matches!(
            rect.is_unitary(Tolerance::DEFAULT),
            Err(MathError::NotSquare { .. })
        ));
        assert!(matches!(
            rect.matvec(&DenseVector::zeros(2).expect("valid")),
            Err(MathError::LengthMismatch { .. })
        ));
        assert!(matches!(
            rect.matmul(&rect),
            Err(MathError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            DenseMatrix::from_row_major(
                MatrixShape::square(2).expect("valid"),
                vec![c64_real(0.0)]
            ),
            Err(MathError::LengthMismatch { .. })
        ));
        assert!(matches!(
            DenseMatrix::diagonal(&[c64(f64::NAN, 0.0)]),
            Err(MathError::NonFiniteScalar)
        ));

        let non_herm = DenseMatrix::from_row_major(
            MatrixShape::square(2).expect("valid"),
            vec![c64_real(1.0), c64_real(2.0), c64_real(0.0), c64_real(1.0)],
        )
        .expect("valid");
        assert!(!non_herm.is_hermitian(Tolerance::DEFAULT).expect("square"));
        assert!(
            Tolerance::STRICT
                .approx_eq_real(non_herm.hermiticity_deviation().expect("square"), 2.0)
        );
        assert!(!non_herm.is_unitary(Tolerance::DEFAULT).expect("square"));
    }
}
