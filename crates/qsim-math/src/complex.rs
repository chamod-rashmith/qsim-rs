//! Double-precision complex scalar type and helper utilities.
//!
//! QSim-RS standardizes on IEEE 754 double-precision complex numbers
//! ([`num_complex::Complex<f64>`], aliased as [`Complex64`]) across all public
//! APIs. Using a single canonical scalar type ensures zero-copy compatibility
//! with the Rust numerical ecosystem (including `faer`, which re-exports the
//! same `num_complex::Complex<f64>` representation).
//!
//! # Numerical Safety Notes
//!
//! - [`is_finite_c64`] checks both real and imaginary parts because `NaN` or
//!   `±Inf` in either component invalidates physical quantities.
//! - [`norm_sq_c64`] performs direct squaring for speed on ordinary quantum
//!   amplitudes (typically around `O(1)`); for extreme scales (above `~1e154`
//!   or below `~1e-154`), callers should prefer `z.re.hypot(z.im)` or the
//!   max-scaled norms provided by [`DenseVector::norm`](crate::DenseVector::norm)
//!   and [`DenseMatrix::frobenius_norm`](crate::DenseMatrix::frobenius_norm).

use crate::tolerance::Tolerance;

/// Canonical complex scalar type used across QSim-RS (`num_complex::Complex<f64>`).
///
/// Each value occupies 16 bytes (`re: f64`, `im: f64`). Memory estimates in
/// [`MatrixShape::checked_bytes_c64`](crate::MatrixShape::checked_bytes_c64)
/// use `core::mem::size_of::<Complex64>()`.
pub type Complex64 = num_complex::Complex<f64>;

/// Constructs a [`Complex64`] from real and imaginary components.
///
/// This is a `const fn`, so it can be used to define compile-time constants
/// such as Pauli matrix entries.
///
/// # Examples
///
/// ```
/// use qsim_math::c64;
///
/// let z = c64(1.0, -2.0);
/// assert_eq!(z.re, 1.0);
/// assert_eq!(z.im, -2.0);
/// ```
#[must_use]
pub const fn c64(re: f64, im: f64) -> Complex64 {
    Complex64::new(re, im)
}

/// Constructs a purely real [`Complex64`] (`re + 0i`).
///
/// # Examples
///
/// ```
/// use qsim_math::c64_real;
///
/// let z = c64_real(3.5);
/// assert_eq!(z.re, 3.5);
/// assert_eq!(z.im, 0.0);
/// ```
#[must_use]
pub const fn c64_real(re: f64) -> Complex64 {
    Complex64::new(re, 0.0)
}

/// Constructs a purely imaginary [`Complex64`] (`0 + im·i`).
///
/// # Examples
///
/// ```
/// use qsim_math::c64_imag;
///
/// let z = c64_imag(-1.0);
/// assert_eq!(z.re, 0.0);
/// assert_eq!(z.im, -1.0);
/// ```
#[must_use]
pub const fn c64_imag(im: f64) -> Complex64 {
    Complex64::new(0.0, im)
}

/// Returns `true` if both the real and imaginary parts of `z` are finite
/// (neither `NaN`, `+inf`, nor `-inf`).
///
/// # Examples
///
/// ```
/// use qsim_math::{c64, is_finite_c64};
///
/// assert!(is_finite_c64(c64(1.0, -2.0)));
/// assert!(!is_finite_c64(c64(f64::NAN, 0.0)));
/// assert!(!is_finite_c64(c64(0.0, f64::INFINITY)));
/// ```
#[must_use]
pub fn is_finite_c64(z: Complex64) -> bool {
    z.re.is_finite() && z.im.is_finite()
}

/// Returns the squared modulus `|z|^2 = z.re^2 + z.im^2`.
///
/// In quantum mechanics this represents the Born probability density associated
/// with a single basis amplitude `c_i`.
///
/// # Numerical Note
///
/// For extreme magnitudes (above roughly `1e154` or below `1e-154`), squaring
/// directly in `f64` may overflow to `inf` or underflow to `0.0`. Use
/// `z.re.hypot(z.im)` when overflow/underflow-safe moduli are required.
///
/// # Examples
///
/// ```
/// use qsim_math::{c64, norm_sq_c64};
///
/// assert_eq!(norm_sq_c64(c64(3.0, -4.0)), 25.0);
/// ```
#[must_use]
pub fn norm_sq_c64(z: Complex64) -> f64 {
    z.re * z.re + z.im * z.im
}

/// Compares two real scalars for approximate equality under `tol`.
///
/// Delegates directly to [`Tolerance::approx_eq_real`]. Non-finite operands
/// always return `false`.
#[must_use]
pub fn approx_eq_f64(a: f64, b: f64, tol: Tolerance) -> bool {
    tol.approx_eq_real(a, b)
}

/// Compares two complex scalars for approximate equality under `tol`.
///
/// Delegates directly to [`Tolerance::approx_eq_complex`], which uses
/// [`f64::hypot`] for overflow/underflow-safe Euclidean distance. Non-finite
/// operands always return `false`.
#[must_use]
pub fn approx_eq_c64(a: Complex64, b: Complex64, tol: Tolerance) -> bool {
    tol.approx_eq_complex(a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructors_set_components_exact() {
        assert_eq!(c64(3.0, -4.0), Complex64::new(3.0, -4.0));
        assert_eq!(c64_real(2.5), Complex64::new(2.5, 0.0));
        assert_eq!(c64_imag(-1.5), Complex64::new(0.0, -1.5));
    }

    #[test]
    fn finiteness_checks_both_components() {
        assert!(is_finite_c64(c64(1.0, -2.0)));
        assert!(!is_finite_c64(c64(f64::NAN, 0.0)));
        assert!(!is_finite_c64(c64(0.0, f64::NAN)));
        assert!(!is_finite_c64(c64(f64::INFINITY, 0.0)));
        assert!(!is_finite_c64(c64(0.0, f64::NEG_INFINITY)));
    }

    #[test]
    fn norm_sq_computes_pythagorean_magnitude_squared() {
        let z = c64(3.0, -4.0);
        assert_eq!(norm_sq_c64(z), 25.0);
        assert_eq!(norm_sq_c64(c64(0.0, 0.0)), 0.0);
    }

    #[test]
    fn approx_eq_helpers_delegate_to_tolerance() {
        let tol = Tolerance::DEFAULT;
        assert!(approx_eq_f64(1.0, 1.0 + 1e-13, tol));
        assert!(!approx_eq_f64(1.0, 1.0 + 1e-10, tol));
        assert!(approx_eq_c64(c64(0.0, 1.0), c64(1e-13, 1.0), tol));
        assert!(!approx_eq_c64(c64(0.0, 1.0), c64(1e-10, 1.0), tol));
    }
}
