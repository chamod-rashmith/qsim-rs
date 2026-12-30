//! Shared assertion helpers for the QSim-RS scientific validation suite.
//!
//! All integration tests under `integration-tests/tests/` exercise the public
//! `qsim` facade end-to-end and explicitly document the numerical tolerances
//! and physical assumptions behind each check (Proposal §10.3):
//!
//! - **Exact finite-dimensional spin/two-level benchmarks:** verified to
//!   [`Tolerance::DEFAULT`](qsim::prelude::Tolerance::DEFAULT) (`abs = 1e-12`,
//!   `rel = 1e-12`) in natural units, or purely relative tolerances
//!   (`abs = 0.0`, `rel = 1e-11`) in SI units where `ħ ≈ 1.055e-34 J·s`.
//! - **Truncated harmonic oscillator benchmarks:** tolerances reflect the
//!   documented Poisson tail probability discarded above Fock level `N - 1`.
//! - **Finite-difference box benchmarks:** discrete eigenvalues match exact
//!   tridiagonal Toeplitz formulas to `Tolerance::new(1e-10, 1e-10)` (scaled
//!   for `O(1 / Δx^2)` energies), and continuum errors are checked for `O(Δx^2)`
//!   convergence ratios near `4.0`.
//! - **Property-based invariant tests:** use deterministic 32-byte `ChaCha` seeds
//!   so failures are 100% reproducible across machines and CI runs.

use qsim::prelude::{Complex64, Tolerance};

/// Asserts that `actual` and `expected` are finite and equal within `tol`,
/// printing a descriptive context and exact error magnitude on failure.
///
/// # Panics
///
/// Panics if `!tol.approx_eq_real(actual, expected)`.
pub fn assert_approx_real(actual: f64, expected: f64, tol: Tolerance, context: &str) {
    assert!(
        tol.approx_eq_real(actual, expected),
        "{context}: actual={actual:.15e}, expected={expected:.15e}, \
         abs_err={:.3e}, tol=(abs={:.3e}, rel={:.3e})",
        (actual - expected).abs(),
        tol.abs(),
        tol.rel()
    );
}

/// Asserts that complex scalars `actual` and `expected` are finite and equal
/// within `tol` under Euclidean (`hypot`) distance.
///
/// # Panics
///
/// Panics if `!tol.approx_eq_complex(actual, expected)`.
pub fn assert_approx_complex(
    actual: Complex64,
    expected: Complex64,
    tol: Tolerance,
    context: &str,
) {
    let err = (actual.re - expected.re).hypot(actual.im - expected.im);
    assert!(
        tol.approx_eq_complex(actual, expected),
        "{context}: actual={actual:?}, expected={expected:?}, \
         euclid_err={err:.3e}, tol=(abs={:.3e}, rel={:.3e})",
        tol.abs(),
        tol.rel()
    );
}

/// Asserts that a Born measurement probability distribution satisfies
/// `0 <= p_i <= 1` (within `tol.abs()`) and `sum_i p_i ≈ 1` (within `tol`).
///
/// # Panics
///
/// Panics if any entry is negative, exceeds `1.0`, or if the sum deviates from
/// `1.0` beyond `tol`.
pub fn assert_valid_probabilities(probs: &[f64], tol: Tolerance, context: &str) {
    for (idx, &p) in probs.iter().enumerate() {
        assert!(
            p.is_finite() && p >= -tol.abs() && p <= 1.0 + tol.abs(),
            "{context}: probability[{idx}]={p:.15e} outside [0, 1] (abs tol={:.3e})",
            tol.abs()
        );
    }
    let sum: f64 = probs.iter().sum();
    assert_approx_real(sum, 1.0, tol, &format!("{context} (probability sum)"));
}
