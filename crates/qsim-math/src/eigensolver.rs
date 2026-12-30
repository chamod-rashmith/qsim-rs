//! Hermitian (self-adjoint) eigendecomposition.
//!
//! For any complex Hermitian matrix `H = H†`, the spectral theorem guarantees
//! real eigenvalues `E_0 <= E_1 <= ... <= E_{N-1}` and a unitary matrix `V` of
//! orthonormal eigenvectors such that:
//!
//! ```text
//! H = V * diag(E_0, ..., E_{N-1}) * V†
//! ```
//!
//! # Symmetrization & Canonical Ordering
//!
//! Before invoking the private `backend::hermitian_eigen_dense` adapter,
//! [`DenseMatrix::hermitian_eigen`] verifies Hermiticity against the caller's
//! [`Tolerance`], averages `H_sym = 0.5 * (H + H†)`, and forces diagonal
//! imaginary parts to zero. This guarantees the lower triangle read by `faer`
//! represents the exact Hermitian part of the input matrix rather than silently
//! ignoring upper-triangular rounding noise.
//!
//! Eigenpairs are explicitly sorted in nondecreasing order via
//! [`f64::total_cmp`] so downstream physics code (such as ground-state lookup
//! at index `0`) observes deterministic ordering independent of backend.

use crate::backend;
use crate::complex::{c64_real, is_finite_c64};
use crate::error::{MathError, MathResult};
use crate::matrix::DenseMatrix;
use crate::shape::MatrixShape;
use crate::tolerance::Tolerance;
use crate::vector::DenseVector;

/// Result of the spectral decomposition `H = V diag(E) V†` of a complex
/// Hermitian matrix.
///
/// # Invariants
///
/// - `eigenvalues` are finite and sorted in nondecreasing order.
/// - `eigenvectors` is a square `N x N` matrix whose columns are orthonormal
///   eigenvectors corresponding element-by-element to `eigenvalues`.
///
/// # Examples
///
/// ```
/// use qsim_math::{c64_real, DenseMatrix, MatrixShape, Tolerance};
///
/// let sigma_x = DenseMatrix::from_row_major(
///     MatrixShape::square(2)?,
///     vec![c64_real(0.0), c64_real(1.0), c64_real(1.0), c64_real(0.0)],
/// )?;
/// let eigen = sigma_x.hermitian_eigen(Tolerance::DEFAULT)?;
/// assert!(Tolerance::STRICT.approx_eq_real(eigen.eigenvalues()[0], -1.0));
/// assert!(Tolerance::STRICT.approx_eq_real(eigen.eigenvalues()[1], 1.0));
/// assert!(eigen.reconstruct()?.approx_eq(&sigma_x, Tolerance::DEFAULT));
/// # Ok::<(), qsim_math::MathError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct HermitianEigen {
    eigenvalues: Vec<f64>,
    eigenvectors: DenseMatrix,
}

impl HermitianEigen {
    /// Returns the Hilbert-space / matrix dimension `N`.
    #[must_use]
    pub fn dim(&self) -> usize {
        self.eigenvalues.len()
    }

    /// Returns the real eigenvalues sorted in nondecreasing order.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Returns the unitary matrix `V` whose columns are the normalized
    /// eigenvectors.
    #[must_use]
    pub const fn eigenvectors(&self) -> &DenseMatrix {
        &self.eigenvectors
    }

    /// Extracts the `index`-th normalized eigenvector (column `index` of `V`).
    ///
    /// # Errors
    ///
    /// Returns [`MathError::IndexOutOfBounds`] if `index >= self.dim()`.
    pub fn eigenvector(&self, index: usize) -> MathResult<DenseVector> {
        self.eigenvectors.column(index)
    }

    /// Reconstructs the original Hermitian matrix `V * diag(E) * V†`.
    ///
    /// Useful for verifying spectral decomposition accuracy in tests and
    /// diagnostics.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFiniteScalar`] if reconstruction overflows.
    pub fn reconstruct(&self) -> MathResult<DenseMatrix> {
        let diag_entries: Vec<_> = self.eigenvalues.iter().copied().map(c64_real).collect();
        let diag = DenseMatrix::diagonal(&diag_entries)?;
        self.eigenvectors
            .matmul(&diag)?
            .matmul(&self.eigenvectors.adjoint())
    }
}

impl DenseMatrix {
    /// Computes the Hermitian eigendecomposition `H = V diag(E) V†`.
    ///
    /// Validates that the matrix is square and satisfies `H† = H` within `tol`,
    /// symmetrizes `H_sym = 0.5 * (H + H†)`, delegates diagonalization to the
    /// private backend, and returns eigenpairs sorted in nondecreasing order.
    ///
    /// # Errors
    ///
    /// - [`MathError::NotSquare`] if the matrix is rectangular.
    /// - [`MathError::NotHermitian`] if `H` violates Hermiticity beyond `tol`.
    /// - [`MathError::NonFiniteScalar`] if symmetrization or reconstruction
    ///   produces non-finite values.
    /// - [`MathError::DecompositionFailed`] if the backend eigensolver fails to
    ///   converge.
    pub fn hermitian_eigen(&self, tol: Tolerance) -> MathResult<HermitianEigen> {
        self.ensure_square()?;
        if !self.is_hermitian(tol)? {
            return Err(MathError::NotHermitian {
                max_deviation: self.hermiticity_deviation()?,
                tolerance: tol.abs(),
            });
        }

        let dim = self.rows();
        let raw = self.as_row_major_slice();
        let mut sym = Vec::with_capacity(raw.len());
        // Symmetrize explicitly so any tiny rounding discrepancy between upper
        // and lower triangles (already bounded by `tol`) is averaged instead of
        // discarded asymmetrically by `Side::Lower`.
        for r in 0..dim {
            for c in 0..dim {
                let value = if r == c {
                    c64_real(raw[r * dim + r].re)
                } else {
                    (raw[r * dim + c] + raw[c * dim + r].conj()) * 0.5
                };
                if !is_finite_c64(value) {
                    return Err(MathError::NonFiniteScalar);
                }
                sym.push(value);
            }
        }

        let (raw_vals, raw_vecs) = backend::hermitian_eigen_dense(dim, &sym)?;

        // Sort indices by eigenvalue using `total_cmp` so ordering is strictly
        // deterministic across platforms and future solver backends.
        let mut order: Vec<usize> = (0..dim).collect();
        order.sort_by(|&i, &j| raw_vals[i].total_cmp(&raw_vals[j]));

        let eigenvalues: Vec<f64> = order.iter().map(|&idx| raw_vals[idx]).collect();
        let mut sorted_vecs = Vec::with_capacity(raw_vecs.len());
        for r in 0..dim {
            for &src_col in &order {
                sorted_vecs.push(raw_vecs[r * dim + src_col]);
            }
        }

        let eigenvectors = DenseMatrix::from_row_major(MatrixShape::square(dim)?, sorted_vecs)?;
        Ok(HermitianEigen {
            eigenvalues,
            eigenvectors,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::c64;

    fn assert_valid_eigen_decomposition(h: &DenseMatrix, eigen: &HermitianEigen, tol: Tolerance) {
        let dim = h.rows();
        assert_eq!(eigen.dim(), dim);
        for w in eigen.eigenvalues().windows(2) {
            assert!(w[0] <= w[1], "eigenvalues must be nondecreasing");
        }
        assert!(eigen.eigenvectors().is_unitary(tol).expect("square"));
        assert!(eigen.reconstruct().expect("valid").approx_eq(h, tol));
        for (idx, &lambda) in eigen.eigenvalues().iter().enumerate() {
            let v = eigen.eigenvector(idx).expect("valid index");
            let hv = h.matvec(&v).expect("valid");
            let lv = v.scale(c64_real(lambda)).expect("valid");
            assert!(hv.approx_eq(&lv, tol));
        }
    }

    #[test]
    fn one_by_one_and_pauli_matrices() {
        let tol = Tolerance::DEFAULT;
        let one = DenseMatrix::from_row_major(
            MatrixShape::square(1).expect("valid"),
            vec![c64_real(-3.25)],
        )
        .expect("valid");
        let e1 = one.hermitian_eigen(tol).expect("valid");
        assert_eq!(e1.eigenvalues(), &[-3.25]);
        assert_valid_eigen_decomposition(&one, &e1, tol);

        let paulis = [
            vec![c64_real(0.0), c64_real(1.0), c64_real(1.0), c64_real(0.0)],
            vec![c64_real(0.0), c64(0.0, -1.0), c64(0.0, 1.0), c64_real(0.0)],
            vec![c64_real(1.0), c64_real(0.0), c64_real(0.0), c64_real(-1.0)],
        ];
        for entries in paulis {
            let mat = DenseMatrix::from_row_major(MatrixShape::square(2).expect("valid"), entries)
                .expect("valid");
            let eigen = mat.hermitian_eigen(tol).expect("valid");
            assert!(tol.approx_eq_real(eigen.eigenvalues()[0], -1.0));
            assert!(tol.approx_eq_real(eigen.eigenvalues()[1], 1.0));
            assert_valid_eigen_decomposition(&mat, &eigen, tol);
        }
    }

    #[test]
    fn general_four_by_four_complex_hermitian() {
        let dim = 4;
        let as_f64 = |v: usize| f64::from(u32::try_from(v).expect("small test index"));
        let h = DenseMatrix::from_fn(MatrixShape::square(dim).expect("valid"), |r, c| {
            match r.cmp(&c) {
                core::cmp::Ordering::Equal => c64_real(as_f64(r) * 1.5 - 2.0),
                core::cmp::Ordering::Less => c64(0.3 * as_f64(r + c + 1), -0.25 * as_f64(c - r)),
                core::cmp::Ordering::Greater => c64(0.3 * as_f64(r + c + 1), 0.25 * as_f64(r - c)),
            }
        })
        .expect("valid");
        let eigen = h.hermitian_eigen(Tolerance::DEFAULT).expect("valid");
        assert_valid_eigen_decomposition(&h, &eigen, Tolerance::DEFAULT);
        assert!(eigen.eigenvector(4).is_err());
    }

    #[test]
    fn degenerate_and_nearly_hermitian_matrices() {
        let id3 = DenseMatrix::identity(3).expect("valid");
        let e_id = id3.hermitian_eigen(Tolerance::DEFAULT).expect("valid");
        for &val in e_id.eigenvalues() {
            assert!(Tolerance::STRICT.approx_eq_real(val, 1.0));
        }
        assert_valid_eigen_decomposition(&id3, &e_id, Tolerance::DEFAULT);

        // Slightly asymmetric within tolerance (1e-13 < 1e-12) should succeed after symmetrization.
        let slightly_asym = DenseMatrix::from_row_major(
            MatrixShape::square(2).expect("valid"),
            vec![
                c64(2.0, 1e-13),
                c64(0.0, -1.0),
                c64(0.0, 1.0 + 1e-13),
                c64_real(-1.0),
            ],
        )
        .expect("valid");
        let eigen = slightly_asym
            .hermitian_eigen(Tolerance::DEFAULT)
            .expect("within tolerance");
        assert_valid_eigen_decomposition(&slightly_asym, &eigen, Tolerance::DEFAULT);
    }

    #[test]
    fn rejects_non_square_and_non_hermitian() {
        let rect = DenseMatrix::zeros(MatrixShape::new(2, 3).expect("valid"));
        assert!(matches!(
            rect.hermitian_eigen(Tolerance::DEFAULT),
            Err(MathError::NotSquare { .. })
        ));

        let non_herm = DenseMatrix::from_row_major(
            MatrixShape::square(2).expect("valid"),
            vec![c64_real(0.0), c64_real(1.0), c64_real(0.0), c64_real(0.0)],
        )
        .expect("valid");
        assert!(matches!(
            non_herm.hermitian_eigen(Tolerance::DEFAULT),
            Err(MathError::NotHermitian { .. })
        ));
    }
}
