//! Foundational mathematical primitives and dense linear algebra for QSim-RS.
//!
//! `qsim-math` sits at the bottom of the QSim-RS dependency graph
//! and has **zero dependencies on physics types**. External tools or future
//! crates can depend on `qsim-math` directly for complex dense linear algebra
//! without pulling in Hilbert-space or quantum-system abstractions.
//!
//! # Modules
//!
//! - [`complex`]: canonical [`Complex64`] alias and scalar helpers.
//! - [`tolerance`]: [`Tolerance`] bounds with overflow-safe `hypot` comparisons.
//! - [`shape`]: validated, overflow-checked [`MatrixShape`] and byte estimates.
//! - [`error`]: typed [`MathError`] and [`MathResult`] definitions.
//! - [`vector`]: [`DenseVector`] with physics-convention inner products and
//!   overflow/underflow-safe norms.
//! - [`matrix`]: row-major [`DenseMatrix`] supporting adjoints, products,
//!   Kronecker products, Hermiticity, and unitarity checks.
//! - [`eigensolver`]: [`HermitianEigen`] spectral decomposition
//!   `H = V diag(E) V†`.
//!
//! # Backend Encapsulation
//!
//! Dense matrix multiplication, Kronecker products, and Hermitian
//! eigendecomposition are executed by a **private** internal module backed by
//! `faer`. No `faer` types appear anywhere in the public API of `qsim-math` or
//! downstream crates.

// Private linear algebra backend adapter — never re-export or make `pub`.
mod backend;

pub mod complex;
pub mod eigensolver;
pub mod error;
pub mod matrix;
pub mod shape;
pub mod tolerance;
pub mod vector;

pub use complex::{
    Complex64, approx_eq_c64, approx_eq_f64, c64, c64_imag, c64_real, is_finite_c64, norm_sq_c64,
};
pub use eigensolver::HermitianEigen;
pub use error::{MathError, MathResult};
pub use matrix::DenseMatrix;
pub use shape::MatrixShape;
pub use tolerance::Tolerance;
pub use vector::DenseVector;

/// Returns the identifier of the active dense linear algebra backend
/// (currently `"faer-cpu"`).
///
/// This allows diagnostics and simulation metadata records to document which
/// numerical implementation produced a result without exposing backend crate
/// types.
#[must_use]
pub const fn backend_name() -> &'static str {
    backend::BACKEND_NAME
}
