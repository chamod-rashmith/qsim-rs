//! Algebraic operator utilities: commutators, anticommutators, linear
//! combinations, and integer powers.
//!
//! These helpers operate purely on `qsim-core` operator types and keep all
//! arithmetic explicitly checked against Hilbert-space mismatches, non-finite
//! weights, and Hermiticity drift.

use qsim_core::{DenseOperator, HermitianOperator, LinearOperator};
use qsim_math::{Complex64, Tolerance, c64_real, is_finite_c64};

use crate::error::{OperatorError, OperatorResult};

/// Computes the commutator `[Â, B̂] = Â B̂ - B̂ Â`.
///
/// Requires both operators to be endomorphisms on the same [`HilbertSpace`](qsim_core::HilbertSpace).
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if domains/codomains do not match or are
/// rectangular, or [`OperatorError::Math`] on numeric overflow.
pub fn commutator(a: &DenseOperator, b: &DenseOperator) -> OperatorResult<DenseOperator> {
    let ab = a.compose(b)?;
    let ba = b.compose(a)?;
    Ok(ab.sub(&ba)?)
}

/// Computes the anticommutator `{Â, B̂} = Â B̂ + B̂ Â`.
///
/// Requires both operators to be endomorphisms on the same [`HilbertSpace`](qsim_core::HilbertSpace).
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if domains/codomains do not match or are
/// rectangular, or [`OperatorError::Math`] on numeric overflow.
pub fn anticommutator(a: &DenseOperator, b: &DenseOperator) -> OperatorResult<DenseOperator> {
    let ab = a.compose(b)?;
    let ba = b.compose(a)?;
    Ok(ab.add(&ba)?)
}

/// Computes a weighted sum `sum_k c_k Â_k` of dense operators.
///
/// # Errors
///
/// - [`OperatorError::EmptyTermList`] if `terms` is empty.
/// - [`OperatorError::InvalidParameter`] if any complex coefficient is
///   non-finite.
/// - [`OperatorError::Core`] or [`OperatorError::Math`] on space mismatch or
///   numeric overflow.
pub fn linear_combination(terms: &[(Complex64, &DenseOperator)]) -> OperatorResult<DenseOperator> {
    let (&(first_coeff, first_op), rest) =
        terms.split_first().ok_or(OperatorError::EmptyTermList)?;
    if !is_finite_c64(first_coeff) {
        return Err(OperatorError::InvalidParameter {
            name: "coefficient",
            value: f64::NAN,
            reason: "complex coefficient must have finite real and imaginary parts",
        });
    }
    let mut acc = first_op.scale(first_coeff)?;
    for &(coeff, op) in rest {
        if !is_finite_c64(coeff) {
            return Err(OperatorError::InvalidParameter {
                name: "coefficient",
                value: f64::NAN,
                reason: "complex coefficient must have finite real and imaginary parts",
            });
        }
        let scaled = op.scale(coeff)?;
        acc = acc.add(&scaled)?;
    }
    Ok(acc)
}

/// Computes a real-weighted sum `sum_k w_k Â_k` of Hermitian operators and
/// re-validates Hermiticity under `tolerance`.
///
/// Re-validation protects against cumulative rounding drift when summing many
/// Hamiltonian terms.
///
/// # Errors
///
/// - [`OperatorError::EmptyTermList`] if `terms` is empty.
/// - [`OperatorError::InvalidParameter`] if any weight `w_k` is non-finite.
/// - [`OperatorError::Core`] if Hilbert spaces differ or the sum violates
///   Hermiticity beyond `tolerance`.
pub fn hermitian_linear_combination(
    terms: &[(f64, &HermitianOperator)],
    tolerance: Tolerance,
) -> OperatorResult<HermitianOperator> {
    let (&(first_weight, first_op), rest) =
        terms.split_first().ok_or(OperatorError::EmptyTermList)?;
    if !first_weight.is_finite() {
        return Err(OperatorError::InvalidParameter {
            name: "weight",
            value: first_weight,
            reason: "Hermitian linear-combination weight must be finite and real",
        });
    }
    let mut acc = first_op.as_operator().scale(c64_real(first_weight))?;
    for &(weight, op) in rest {
        if !weight.is_finite() {
            return Err(OperatorError::InvalidParameter {
                name: "weight",
                value: weight,
                reason: "Hermitian linear-combination weight must be finite and real",
            });
        }
        let scaled = op.as_operator().scale(c64_real(weight))?;
        acc = acc.add(&scaled)?;
    }
    Ok(HermitianOperator::new(acc, tolerance)?)
}

/// Raises a square operator endomorphism to a non-negative integer power
/// `Â^exponent` using binary exponentiation (`O(log exponent)` compositions).
///
/// By convention `Â^0 = I` on `op.domain()`.
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if `op.domain() != op.codomain()`, or
/// [`OperatorError::Math`] on numeric overflow.
pub fn operator_power(op: &DenseOperator, mut exponent: u32) -> OperatorResult<DenseOperator> {
    if !op.is_endomorphism() {
        return Err(OperatorError::Core(
            qsim_core::CoreError::HilbertSpaceMismatch {
                expected: op.domain().clone(),
                actual: op.codomain().clone(),
            },
        ));
    }
    let mut result = DenseOperator::identity(op.domain().clone())?;
    if exponent == 0 {
        return Ok(result);
    }
    let mut base = op.clone();
    loop {
        if exponent & 1 == 1 {
            result = result.compose(&base)?;
        }
        exponent >>= 1;
        if exponent == 0 {
            break;
        }
        base = base.compose(&base)?;
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spin::{pauli_x, pauli_y, pauli_z};
    use qsim_core::HilbertSpace;
    use qsim_math::c64;

    #[test]
    fn jacobi_identity_and_operator_powers() {
        let tol = Tolerance::STRICT;
        let sx = pauli_x().expect("valid");
        let sy = pauli_y().expect("valid");
        let sz = pauli_z().expect("valid");
        let a = sx.as_operator();
        let b = sy.as_operator();
        let c = sz.as_operator();

        // [A, [B, C]] + [B, [C, A]] + [C, [A, B]] = 0
        let t1 = commutator(a, &commutator(b, c).expect("ok")).expect("ok");
        let t2 = commutator(b, &commutator(c, a).expect("ok")).expect("ok");
        let t3 = commutator(c, &commutator(a, b).expect("ok")).expect("ok");
        let sum = t1.add(&t2).expect("ok").add(&t3).expect("ok");
        assert!(sum.approx_eq(
            &DenseOperator::zeros(HilbertSpace::qubits(1).expect("ok")).expect("ok"),
            tol
        ));

        let id = DenseOperator::identity(HilbertSpace::qubits(1).expect("ok")).expect("ok");
        assert!(operator_power(a, 0).expect("ok").approx_eq(&id, tol));
        assert!(operator_power(a, 1).expect("ok").approx_eq(a, tol));
        assert!(operator_power(a, 2).expect("ok").approx_eq(&id, tol));
        assert!(operator_power(a, 5).expect("ok").approx_eq(a, tol));
    }

    #[test]
    fn linear_combinations_and_validation() {
        let tol = Tolerance::DEFAULT;
        let sx = pauli_x().expect("valid");
        let sz = pauli_z().expect("valid");

        let combo = linear_combination(&[
            (c64(1.0, 0.0), sx.as_operator()),
            (c64(0.0, 2.0), sz.as_operator()),
        ])
        .expect("ok");
        let expected = sx
            .as_operator()
            .add(&sz.as_operator().scale(c64(0.0, 2.0)).expect("ok"))
            .expect("ok");
        assert!(combo.approx_eq(&expected, tol));

        let h_combo = hermitian_linear_combination(&[(1.5, &sx), (-0.5, &sz)], tol).expect("ok");
        assert!(h_combo.as_operator().is_hermitian(tol).expect("ok"));

        assert!(matches!(
            linear_combination(&[]),
            Err(OperatorError::EmptyTermList)
        ));
        assert!(matches!(
            linear_combination(&[(c64(f64::NAN, 0.0), sx.as_operator())]),
            Err(OperatorError::InvalidParameter { .. })
        ));
        assert!(matches!(
            hermitian_linear_combination(&[(f64::INFINITY, &sx)], tol),
            Err(OperatorError::InvalidParameter { .. })
        ));
    }
}
