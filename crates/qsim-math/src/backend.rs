//! Private dense linear algebra backend powered by `faer`.
//!
//! # Architectural Isolation
//!
//! This module is deliberately **private** (`mod backend;`, never `pub`) and is
//! the **only** file in the entire QSim-RS workspace that imports `faer`.
//! Keeping `faer` behind this narrow adapter provides two concrete benefits:
//!
//! 1. **Upstream churn protection:** `faer` is pre-1.0 (`0.24.x`). Breaking API
//!    changes in future `faer` releases are contained to this single file.
//! 2. **Future backend extraction seam:** Once a second concrete backend (for
//!    example sparse, SIMD-specialized, or GPU execution) is needed in Phase 6–7,
//!    these `pub(crate)` functions define the exact minimal contract for
//!    extracting a standalone `qsim-backend` crate.
//!
//! # Layout & Determinism
//!
//! - QSim-RS stores dense matrices in canonical row-major order (`data[r * cols + c]`)
//!   because row-major indexing matches textbook matrix notation and Kronecker
//!   layouts. `faer::Mat` uses column-major layout internally by default, so
//!   [`to_faer_mat`] and [`from_faer_mat`] perform explicit element-wise copies
//!   at the boundary.
//! - Matrix multiplications explicitly pass [`Par::Seq`] (and `faer`'s `rayon`
//!   feature is disabled in `Cargo.toml`) so MVP results are deterministic
//!   across runs and platforms without hidden thread-pool side effects.

use faer::linalg::kron::kron;
use faer::linalg::matmul::matmul;
use faer::linalg::solvers::SelfAdjointEigen;
use faer::{Accum, Mat, Par, Side};

use crate::complex::{Complex64, c64_real, is_finite_c64};
use crate::error::{MathError, MathResult};
use crate::shape::MatrixShape;

/// Human-readable identifier of the compiled dense CPU backend.
pub(crate) const BACKEND_NAME: &str = "faer-cpu";

/// Converts a row-major slice of length `shape.len()` into an owned
/// `faer::Mat<Complex64>`.
///
/// `faer::c64` is a type alias for `num_complex::Complex<f64>`, so elements are
/// copied directly without scalar conversion.
///
/// # Precondition
///
/// Callers must ensure `row_major.len() == shape.len()`.
fn to_faer_mat(shape: MatrixShape, row_major: &[Complex64]) -> Mat<Complex64> {
    let cols = shape.cols();
    debug_assert_eq!(row_major.len(), shape.len());
    Mat::from_fn(shape.rows(), cols, |r, c| row_major[r * cols + c])
}

/// Copies a `faer::Mat<Complex64>` into a row-major `Vec<Complex64>` while
/// validating that every output scalar is finite.
///
/// Checking finiteness here ensures numerical overflow inside matrix
/// multiplication, Kronecker products, or decompositions never silently enters
/// QSim-RS types.
fn from_faer_mat_checked(mat: &Mat<Complex64>) -> MathResult<Vec<Complex64>> {
    let rows = mat.nrows();
    let cols = mat.ncols();
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let val = mat[(r, c)];
            if !is_finite_c64(val) {
                return Err(MathError::NonFiniteScalar);
            }
            out.push(val);
        }
    }
    Ok(out)
}

/// Computes the dense matrix-vector product `y = A * x`.
///
/// # Preconditions
///
/// Callers must have validated `mat_data.len() == shape.len()` and
/// `shape.cols() == vec_data.len()`.
///
/// # Errors
///
/// Returns [`MathError::NonFiniteScalar`] if any output entry is `NaN` or `±Inf`.
pub(crate) fn matvec(
    shape: MatrixShape,
    mat_data: &[Complex64],
    vec_data: &[Complex64],
) -> MathResult<Vec<Complex64>> {
    let a = to_faer_mat(shape, mat_data);
    // Represent the column vector as an n x 1 matrix so we reuse faer's single
    // checked GEMM path without introducing extra Col conversions.
    let x = Mat::from_fn(vec_data.len(), 1, |r, _| vec_data[r]);
    let mut dst = Mat::<Complex64>::zeros(shape.rows(), 1);

    // dst = 0 + 1.0 * A * x using sequential deterministic execution.
    matmul(
        dst.as_mut(),
        Accum::Replace,
        a.as_ref(),
        x.as_ref(),
        c64_real(1.0),
        Par::Seq,
    );

    let mut out = Vec::with_capacity(shape.rows());
    for r in 0..shape.rows() {
        let val = dst[(r, 0)];
        if !is_finite_c64(val) {
            return Err(MathError::NonFiniteScalar);
        }
        out.push(val);
    }
    Ok(out)
}

/// Computes the dense matrix-matrix product `C = A * B`.
///
/// # Preconditions
///
/// Callers must have validated `lhs_shape.cols() == rhs_shape.rows()`,
/// `lhs_data.len() == lhs_shape.len()`, and `rhs_data.len() == rhs_shape.len()`.
///
/// # Errors
///
/// Returns [`MathError::NonFiniteScalar`] if any output entry is `NaN` or `±Inf`.
pub(crate) fn matmul_dense(
    lhs_shape: MatrixShape,
    lhs_data: &[Complex64],
    rhs_shape: MatrixShape,
    rhs_data: &[Complex64],
) -> MathResult<Vec<Complex64>> {
    let a = to_faer_mat(lhs_shape, lhs_data);
    let b = to_faer_mat(rhs_shape, rhs_data);
    let mut dst = Mat::<Complex64>::zeros(lhs_shape.rows(), rhs_shape.cols());

    matmul(
        dst.as_mut(),
        Accum::Replace,
        a.as_ref(),
        b.as_ref(),
        c64_real(1.0),
        Par::Seq,
    );

    from_faer_mat_checked(&dst)
}

/// Computes the Kronecker (tensor) product `C = A ⊗ B`.
///
/// Uses textbook block ordering: entry `(i * b_rows + k, j * b_cols + l)` equals
/// `A[i, j] * B[k, l]`.
///
/// # Preconditions
///
/// Callers must have validated `out_shape.rows() == lhs_shape.rows() * rhs_shape.rows()`
/// and `out_shape.cols() == lhs_shape.cols() * rhs_shape.cols()`.
///
/// # Errors
///
/// Returns [`MathError::NonFiniteScalar`] if any output entry is `NaN` or `±Inf`.
pub(crate) fn kronecker_dense(
    lhs_shape: MatrixShape,
    lhs_data: &[Complex64],
    rhs_shape: MatrixShape,
    rhs_data: &[Complex64],
    out_shape: MatrixShape,
) -> MathResult<Vec<Complex64>> {
    let a = to_faer_mat(lhs_shape, lhs_data);
    let b = to_faer_mat(rhs_shape, rhs_data);
    let mut dst = Mat::<Complex64>::zeros(out_shape.rows(), out_shape.cols());

    kron(dst.as_mut(), a.as_ref(), b.as_ref());

    from_faer_mat_checked(&dst)
}

/// Computes the eigendecomposition of an already-symmetrized complex Hermitian
/// matrix `H = V diag(E) V†`.
///
/// Returns `(eigenvalues, eigenvectors_row_major)`. Callers are responsible for
/// checking Hermiticity, symmetrizing `0.5 * (A + A†)` prior to calling this
/// helper, and sorting eigenpairs if a canonical ordering is required across
/// future backends.
///
/// # Preconditions
///
/// Callers must have validated `dim >= 1`, `sym_row_major.len() == dim * dim`,
/// and that all entries of `sym_row_major` are finite.
///
/// # Errors
///
/// Returns [`MathError::DecompositionFailed`] if `faer`'s self-adjoint
/// eigensolver fails to converge, or [`MathError::NonFiniteScalar`] if any
/// returned eigenvalue or eigenvector entry is non-finite.
pub(crate) fn hermitian_eigen_dense(
    dim: usize,
    sym_row_major: &[Complex64],
) -> MathResult<(Vec<f64>, Vec<Complex64>)> {
    let shape = MatrixShape::square(dim)?;
    let mat = to_faer_mat(shape, sym_row_major);

    // `Side::Lower` reads the lower triangle and assumes the upper triangle is
    // its Hermitian conjugate. Because the caller already symmetrized H and set
    // diagonal imaginary parts to zero, the lower triangle faithfully captures
    // the Hermitian average of both triangles.
    let evd = SelfAdjointEigen::new(mat.as_ref(), Side::Lower).map_err(|err| {
        MathError::DecompositionFailed {
            reason: format!("faer self-adjoint eigendecomposition failed: {err:?}"),
        }
    })?;

    let diag_col = evd.S().column_vector();
    let mut eigenvalues = Vec::with_capacity(dim);
    for i in 0..dim {
        // For self-adjoint matrices, faer stores real eigenvalues in the real
        // part of the complex diagonal entries (with zero imaginary part).
        let val = diag_col[i].re;
        if !val.is_finite() {
            return Err(MathError::NonFiniteScalar);
        }
        eigenvalues.push(val);
    }

    let eigenvectors = from_faer_mat_checked(&evd.U().to_owned())?;
    Ok((eigenvalues, eigenvectors))
}
