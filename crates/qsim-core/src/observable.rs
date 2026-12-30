//! Quantum observable trait for expectation values, variance, and uncertainty.
//!
//! In quantum mechanics, an observable is a Hermitian operator `Â = Â†` acting
//! on a Hilbert space `H`. For any normalized pure state `|ψ> ∈ H`:
//!
//! - **Expectation value:** `<A> = <ψ|Â|ψ> ∈ ℝ`
//! - **Variance:** `Var(Â) = <(Â - <A>I)^2> = ||(Â - <A>I)|ψ>||^2 >= 0`
//! - **Standard deviation (uncertainty):** `ΔA = sqrt(Var(Â))`
//!
//! # Numerical Stability
//!
//! Computing variance as `<Â^2> - <Â>^2` suffers catastrophic cancellation
//! whenever `|ψ>` is close to an eigenstate of `Â`, frequently yielding tiny
//! negative values such as `-2.2e-16`. The default [`Observable::variance`]
//! implementation instead evaluates `||(Â - <A>I)|ψ>||^2` directly, which:
//!
//! 1. Is mathematically guaranteed to be non-negative (`>= 0.0`).
//! 2. Preserves full accuracy near eigenstates (yielding `O(ε^2)` rather than
//!    `O(ε)`).
//! 3. Requires only a single operator application (`Â|ψ>`).

use qsim_math::{Tolerance, c64_real};

use crate::error::{CoreError, CoreResult};
use crate::operator::LinearOperator;
use crate::state::{StateVector, ensure_same_space};

/// A Hermitian quantum observable supporting expectation-value and uncertainty
/// calculations.
///
/// Implementors must represent an endomorphism (`domain == codomain == space`)
/// whose expectation values on normalized states are real within
/// [`Observable::tolerance`].
pub trait Observable: LinearOperator {
    /// Returns the Hilbert space on which this observable acts.
    fn space(&self) -> &crate::space::HilbertSpace;

    /// Returns the tolerance used to verify Hermiticity and realness of
    /// expectation values.
    fn tolerance(&self) -> Tolerance;

    /// Computes the real expectation value `<A> = <ψ|Â|ψ>`.
    ///
    /// # Errors
    ///
    /// - [`CoreError::HilbertSpaceMismatch`] if `state.space() != self.space()`.
    /// - [`CoreError::NonRealExpectation`] if `|Im(<ψ|Â|ψ>)|` exceeds
    ///   `tol.abs() + tol.rel() * |Re(<ψ|Â|ψ>)|`.
    /// - [`CoreError::Math`] if applying the operator or evaluating the inner
    ///   product overflows.
    fn expectation_value(&self, state: &StateVector) -> CoreResult<f64> {
        ensure_same_space(self.space(), state.space())?;
        let a_psi = self.apply(state)?;
        let value = state.as_vector().inner_product(a_psi.as_vector())?;
        let tol = self.tolerance();
        // Scale-aware bound allows large observables (e.g. SI energies or high
        // oscillator modes) while rejecting genuinely non-Hermitian drift.
        let allowed_imag = tol.abs() + tol.rel() * value.re.abs();
        if !value.im.is_finite() || value.im.abs() > allowed_imag {
            return Err(CoreError::NonRealExpectation {
                imag_part: value.im,
                tolerance: tol.abs(),
            });
        }
        Ok(value.re)
    }

    /// Computes the variance `Var(Â) = ||(Â - <A>I)|ψ>||^2 >= 0`.
    ///
    /// Uses the residual-vector formulation rather than `<Â^2> - <Â>^2` to
    /// prevent catastrophic cancellation and spurious negative variances.
    ///
    /// # Errors
    ///
    /// - [`CoreError::HilbertSpaceMismatch`] if `state.space() != self.space()`.
    /// - [`CoreError::NonRealExpectation`] if `<ψ|Â|ψ>` has a non-negligible
    ///   imaginary residual.
    /// - [`CoreError::Math`] on numeric overflow.
    fn variance(&self, state: &StateVector) -> CoreResult<f64> {
        ensure_same_space(self.space(), state.space())?;
        let a_psi = self.apply(state)?;
        let mean_complex = state.as_vector().inner_product(a_psi.as_vector())?;
        let tol = self.tolerance();
        let allowed_imag = tol.abs() + tol.rel() * mean_complex.re.abs();
        if !mean_complex.im.is_finite() || mean_complex.im.abs() > allowed_imag {
            return Err(CoreError::NonRealExpectation {
                imag_part: mean_complex.im,
                tolerance: tol.abs(),
            });
        }
        let residual = a_psi
            .as_vector()
            .axpy(c64_real(-mean_complex.re), state.as_vector())?;
        Ok(residual.norm_sq())
    }

    /// Computes the standard deviation (quantum uncertainty) `ΔA = sqrt(Var(Â))`.
    ///
    /// # Errors
    ///
    /// Propagates any error returned by [`Self::variance`].
    fn std_dev(&self, state: &StateVector) -> CoreResult<f64> {
        Ok(self.variance(state)?.sqrt())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operator::{DenseOperator, HermitianOperator};
    use crate::space::HilbertSpace;
    use crate::state::UnnormalizedState;
    use qsim_math::{DenseMatrix, MatrixShape, c64_real};

    /// Test double intentionally breaking Hermiticity to verify
    /// `NonRealExpectation` error reporting.
    struct NonHermitianDummy {
        op: DenseOperator,
    }

    impl LinearOperator for NonHermitianDummy {
        fn domain(&self) -> &HilbertSpace {
            self.op.domain()
        }

        fn codomain(&self) -> &HilbertSpace {
            self.op.codomain()
        }

        fn apply_unnormalized(&self, state: &UnnormalizedState) -> CoreResult<UnnormalizedState> {
            self.op.apply_unnormalized(state)
        }
    }

    impl Observable for NonHermitianDummy {
        fn space(&self) -> &HilbertSpace {
            self.op.domain()
        }

        fn tolerance(&self) -> Tolerance {
            Tolerance::DEFAULT
        }
    }

    #[test]
    fn expectation_variance_and_std_dev_on_pauli_z() {
        let space = HilbertSpace::qubits(1).expect("valid");
        let sz_mat = DenseMatrix::from_row_major(
            MatrixShape::square(2).expect("valid"),
            vec![c64_real(1.0), c64_real(0.0), c64_real(0.0), c64_real(-1.0)],
        )
        .expect("valid");
        let sz = HermitianOperator::new(
            DenseOperator::new(space.clone(), sz_mat).expect("valid"),
            Tolerance::DEFAULT,
        )
        .expect("hermitian");

        let ket0 = StateVector::basis(space.clone(), 0).expect("valid");
        assert_eq!(sz.expectation_value(&ket0).expect("ok"), 1.0);
        assert_eq!(sz.variance(&ket0).expect("ok"), 0.0);
        assert_eq!(sz.std_dev(&ket0).expect("ok"), 0.0);

        let plus = StateVector::from_amplitudes_normalized(
            space.clone(),
            vec![c64_real(1.0), c64_real(1.0)],
            Tolerance::DEFAULT,
        )
        .expect("valid");
        assert!(Tolerance::STRICT.approx_eq_real(sz.expectation_value(&plus).expect("ok"), 0.0));
        assert!(Tolerance::STRICT.approx_eq_real(sz.variance(&plus).expect("ok"), 1.0));
        assert!(Tolerance::STRICT.approx_eq_real(sz.std_dev(&plus).expect("ok"), 1.0));

        // Wrong Hilbert space (H(3) vs H(2)) fails explicitly.
        let other_ket = StateVector::basis(HilbertSpace::new(3).expect("valid"), 0).expect("ok");
        assert!(matches!(
            sz.expectation_value(&other_ket),
            Err(CoreError::HilbertSpaceMismatch { .. })
        ));
    }

    #[test]
    fn rejects_non_real_expectation_values() {
        let space = HilbertSpace::qubits(1).expect("valid");
        let i_mat = DenseMatrix::diagonal(&[qsim_math::c64_imag(1.0), qsim_math::c64_imag(1.0)])
            .expect("valid");
        let dummy = NonHermitianDummy {
            op: DenseOperator::new(space.clone(), i_mat).expect("valid"),
        };
        let ket0 = StateVector::basis(space, 0).expect("valid");
        assert!(matches!(
            dummy.expectation_value(&ket0),
            Err(CoreError::NonRealExpectation { .. })
        ));
        assert!(matches!(
            dummy.variance(&ket0),
            Err(CoreError::NonRealExpectation { .. })
        ));
    }
}
