//! Configurable absolute and relative numerical tolerances.
//!
//! Floating-point arithmetic in quantum simulations introduces rounding error
//! on the order of `f64::EPSILON` (`≈ 2.22e-16`) scaled by matrix condition
//! numbers and problem size. Rather than hard-coding hidden epsilon thresholds,
//! QSim-RS exposes [`Tolerance`] explicitly on validation and comparison APIs.
//!
//! # Comparison Formula
//!
//! Equality checks combine an absolute bound (`abs`) for quantities near zero
//! with a relative bound (`rel`) for quantities of large magnitude:
//!
//! - Real scalars: `|a - b| <= abs + rel * max(|a|, |b|)`
//! - Complex scalars: `|a - b|_2 <= abs + rel * max(|a|_2, |b|_2)`
//!
//! Complex moduli are evaluated with [`f64::hypot`] so that comparing values
//! like `1e200 + 1e200i` or `1e-200 + 1e-200i` does not suffer spurious
//! intermediate squaring overflow or underflow. Zero checks compare strictly
//! against `abs`. Non-finite operands (`NaN`, `±Inf`) always compare `false`.

use crate::complex::{Complex64, is_finite_c64};
use crate::error::{MathError, MathResult};

/// Absolute and relative tolerance parameters for floating-point comparisons.
///
/// # Invariants
///
/// Both `abs` and `rel` are guaranteed to be finite and non-negative
/// (`>= 0.0`), enforced by [`Self::new`] and [`Self::abs_only`].
///
/// # Presets
///
/// - [`Self::DEFAULT`]: `abs = 1e-12`, `rel = 1e-12` — appropriate for typical
///   dense `f64` quantum simulations and eigendecompositions of moderate size.
/// - [`Self::STRICT`]: `abs = 1e-14`, `rel = 1e-14` — close to machine precision
///   for small analytical checks.
/// - [`Self::RELAXED`]: `abs = 1e-9`, `rel = 1e-9` — useful for ill-conditioned
///   systems or larger finite-difference discretizations.
///
/// # Examples
///
/// ```
/// use qsim_math::{c64, Tolerance};
///
/// let tol = Tolerance::DEFAULT;
/// assert!(tol.approx_eq_real(1.0, 1.0 + 1e-13));
/// assert!(!tol.approx_eq_real(f64::NAN, f64::NAN));
/// assert!(tol.approx_eq_complex(c64(1.0, -2.0), c64(1.0 + 1e-13, -2.0)));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tolerance {
    abs: f64,
    rel: f64,
}

impl Tolerance {
    /// Default tolerance (`abs = 1e-12`, `rel = 1e-12`).
    pub const DEFAULT: Self = Self {
        abs: 1e-12,
        rel: 1e-12,
    };

    /// Strict tolerance (`abs = 1e-14`, `rel = 1e-14`).
    pub const STRICT: Self = Self {
        abs: 1e-14,
        rel: 1e-14,
    };

    /// Relaxed tolerance (`abs = 1e-9`, `rel = 1e-9`).
    pub const RELAXED: Self = Self {
        abs: 1e-9,
        rel: 1e-9,
    };

    /// Creates a new `Tolerance` after validating that both bounds are finite
    /// and non-negative.
    ///
    /// Zero bounds (`abs = 0.0, rel = 0.0`) are permitted when exact equality
    /// of finite floating-point numbers is requested.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::InvalidTolerance`] if `abs` or `rel` is negative,
    /// `NaN`, or infinite.
    pub fn new(abs: f64, rel: f64) -> MathResult<Self> {
        if !abs.is_finite() || abs < 0.0 || !rel.is_finite() || rel < 0.0 {
            return Err(MathError::InvalidTolerance { abs, rel });
        }
        Ok(Self { abs, rel })
    }

    /// Creates a purely absolute `Tolerance` with `rel = 0.0`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::InvalidTolerance`] if `abs` is negative, `NaN`, or
    /// infinite.
    pub fn abs_only(abs: f64) -> MathResult<Self> {
        Self::new(abs, 0.0)
    }

    /// Returns the absolute tolerance component (`>= 0.0`).
    #[must_use]
    pub const fn abs(&self) -> f64 {
        self.abs
    }

    /// Returns the relative tolerance component (`>= 0.0`).
    #[must_use]
    pub const fn rel(&self) -> f64 {
        self.rel
    }

    /// Returns `true` if `a` and `b` are finite and satisfy
    /// `|a - b| <= abs + rel * max(|a|, |b|)`.
    #[must_use]
    pub fn approx_eq_real(&self, a: f64, b: f64) -> bool {
        if !a.is_finite() || !b.is_finite() {
            return false;
        }
        let diff = (a - b).abs();
        let scale = a.abs().max(b.abs());
        // Comparing against `abs + rel * scale` seamlessly covers both tiny
        // numbers near zero and large numbers where ULPs scale with magnitude.
        diff <= self.abs + self.rel * scale
    }

    /// Returns `true` if `a` and `b` are finite and satisfy
    /// `|a - b|_2 <= abs + rel * max(|a|_2, |b|_2)`.
    ///
    /// Uses [`f64::hypot`] so neither the difference nor the magnitude scale
    /// overflows or underflows on extreme finite inputs.
    #[must_use]
    pub fn approx_eq_complex(&self, a: Complex64, b: Complex64) -> bool {
        if !is_finite_c64(a) || !is_finite_c64(b) {
            return false;
        }
        let diff = (a.re - b.re).hypot(a.im - b.im);
        let scale = a.re.hypot(a.im).max(b.re.hypot(b.im));
        diff <= self.abs + self.rel * scale
    }

    /// Returns `true` if `x` is finite and `|x| <= self.abs()`.
    ///
    /// Relative tolerance is intentionally ignored for zero checks because the
    /// reference magnitude is zero.
    #[must_use]
    pub fn is_zero_real(&self, x: f64) -> bool {
        x.is_finite() && x.abs() <= self.abs
    }

    /// Returns `true` if `z` is finite and `|z|_2 <= self.abs()`.
    ///
    /// Uses [`f64::hypot`] to avoid spurious underflow on subnormal or tiny
    /// complex numbers.
    #[must_use]
    pub fn is_zero_complex(&self, z: Complex64) -> bool {
        is_finite_c64(z) && z.re.hypot(z.im) <= self.abs
    }
}

impl Default for Tolerance {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::c64;

    #[test]
    fn presets_and_default_match_spec() {
        assert_eq!(Tolerance::default(), Tolerance::DEFAULT);
        assert_eq!(Tolerance::DEFAULT.abs(), 1e-12);
        assert_eq!(Tolerance::DEFAULT.rel(), 1e-12);
        assert_eq!(Tolerance::STRICT.abs(), 1e-14);
        assert_eq!(Tolerance::STRICT.rel(), 1e-14);
        assert_eq!(Tolerance::RELAXED.abs(), 1e-9);
        assert_eq!(Tolerance::RELAXED.rel(), 1e-9);
    }

    #[test]
    fn constructor_accepts_zero_and_positive_bounds() {
        let exact = Tolerance::new(0.0, 0.0).expect("zero bounds valid");
        assert_eq!(exact.abs(), 0.0);
        assert_eq!(exact.rel(), 0.0);
        assert!(exact.approx_eq_real(2.5, 2.5));
        assert!(!exact.approx_eq_real(2.5, 2.5 + 1e-15));

        let abs_only = Tolerance::abs_only(1e-6).expect("valid abs tolerance");
        assert_eq!(abs_only.abs(), 1e-6);
        assert_eq!(abs_only.rel(), 0.0);
        assert!(abs_only.approx_eq_real(1e8, 1e8 + 5e-7));
        assert!(!abs_only.approx_eq_real(1e8, 1e8 + 2e-6));
    }

    #[test]
    fn constructor_rejects_negative_and_non_finite_bounds() {
        for (abs, rel) in [
            (-1e-12, 0.0),
            (0.0, -1e-12),
            (f64::NAN, 1e-12),
            (1e-12, f64::NAN),
            (f64::INFINITY, 1e-12),
            (1e-12, f64::NEG_INFINITY),
        ] {
            let err = Tolerance::new(abs, rel).expect_err("must reject invalid tolerance");
            assert!(matches!(err, MathError::InvalidTolerance { .. }));
        }
        assert!(Tolerance::abs_only(-0.1).is_err());
        assert!(Tolerance::abs_only(f64::NAN).is_err());
    }

    #[test]
    fn real_comparisons_and_non_finite_inputs() {
        let tol = Tolerance::DEFAULT;
        assert!(tol.approx_eq_real(1.0, 1.0 + 5e-13));
        assert!(!tol.approx_eq_real(1.0, 1.0 + 5e-12));
        // Relative scaling for large magnitudes
        assert!(tol.approx_eq_real(1e10, 1e10 + 5e-3));
        assert!(!tol.approx_eq_real(1e10, 1e10 + 5e-2));

        for (a, b) in [
            (f64::NAN, 0.0),
            (0.0, f64::NAN),
            (f64::NAN, f64::NAN),
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
            (f64::INFINITY, 1.0),
        ] {
            assert!(!tol.approx_eq_real(a, b));
        }
    }

    #[test]
    fn complex_comparisons_use_hypot_without_spurious_overflow_or_underflow() {
        let tol = Tolerance::DEFAULT;
        assert!(tol.approx_eq_complex(c64(1.0, 2.0), c64(1.0 + 3e-13, 2.0 - 4e-13)));
        assert!(!tol.approx_eq_complex(c64(1.0, 2.0), c64(1.0 + 1e-11, 2.0)));

        // Large values whose square would overflow f64 (1e200^2 = inf), handled safely by hypot.
        let big_a = c64(1e200, 1e200);
        let big_b = c64(1e200 * (1.0 + 1e-13), 1e200);
        assert!(tol.approx_eq_complex(big_a, big_b));

        // Tiny values whose square would underflow f64 (1e-200^2 = 0), handled safely by hypot.
        let tiny_tol = Tolerance::abs_only(1.5e-200).expect("valid tol");
        assert!(tiny_tol.is_zero_complex(c64(1e-200, 1e-200)));
        assert!(!tiny_tol.is_zero_complex(c64(1.2e-200, 1.2e-200)));

        assert!(!tol.approx_eq_complex(c64(f64::NAN, 0.0), c64(0.0, 0.0)));
        assert!(!tol.approx_eq_complex(c64(0.0, f64::INFINITY), c64(0.0, f64::INFINITY)));
    }

    #[test]
    fn zero_checks_use_abs_only() {
        let tol = Tolerance::new(1e-10, 1e-1).expect("valid tol");
        assert!(tol.is_zero_real(5e-11));
        assert!(!tol.is_zero_real(2e-10));
        assert!(!tol.is_zero_real(f64::NAN));
        assert!(!tol.is_zero_real(f64::INFINITY));

        assert!(tol.is_zero_complex(c64(6e-11, 8e-11)));
        assert!(!tol.is_zero_complex(c64(8e-11, 8e-11)));
        assert!(!tol.is_zero_complex(c64(0.0, f64::NAN)));
        assert!(!tol.is_zero_complex(c64(f64::NEG_INFINITY, 0.0)));
    }
}
