//! Identity, Pauli, and arbitrary spin-`s` angular-momentum operators.
//!
//! # Conventions
//!
//! For spin-1/2 (single qubit `H(2)`):
//!
//! - Basis ordering: `|↑> = |0> = (1, 0)^T`, `|↓> = |1> = (0, 1)^T`.
//! - Pauli matrices:
//!   - `σ_x = [[0, 1], [1, 0]]`
//!   - `σ_y = [[0, -i], [i, 0]]`
//!   - `σ_z = [[1, 0], [0, -1]]`
//! - Pauli ladder operators: `σ_+ = (σ_x + i σ_y)/2 = [[0, 1], [0, 0]]`,
//!   `σ_- = (σ_x - i σ_y)/2 = [[0, 0], [1, 0]]`.
//!
//! For general spin `s = two_s / 2` (dimension `d = two_s + 1`):
//!
//! - Eigenbasis of `Ŝ_z` ordered descending: `|m = +s>, |m = s - 1>, ..., |m = -s>`.
//! - Raising operator matrix elements for `k = 1..=two_s`:
//!   `<k - 1 | Ŝ_+ | k> = ħ * sqrt(k * (2s + 1 - k))`
//!   (where basis index `k` has magnetic quantum number `m = s - k`, so
//!   `s(s + 1) - m(m + 1) = k * (2s + 1 - k)` identically in exact integer
//!   arithmetic).
//! - Lowering operator: `Ŝ_- = Ŝ_+†`.
//! - Cartesian spin components: `Ŝ_x = (Ŝ_+ + Ŝ_-)/2`,
//!   `Ŝ_y = (Ŝ_+ - Ŝ_-)/(2i)`, and `Ŝ_z = diag(ħ(s - k))`.
//! - Casimir operator: `Ŝ^2 = ħ^2 s(s + 1) I = (ħ^2 / 4) * (2s) * (2s + 2) I`.
//!
//! All spin operators satisfy the `SU(2)` commutation relations
//! `[Ŝ_x, Ŝ_y] = i ħ Ŝ_z` (and cyclic permutations).

use qsim_core::{DenseOperator, HermitianOperator, HilbertSpace, Units};
use qsim_math::{MatrixShape, Tolerance, c64, c64_imag, c64_real};

use crate::error::{OperatorError, OperatorResult};

/// Upper bound on `2s` ensuring `(2s + 1)` fits in `u32` and `k * (2s + 1 - k)`
/// cannot overflow `usize` / `u64` on 32- or 64-bit targets.
const MAX_TWO_S: usize = (u32::MAX / 2) as usize;

/// Converts a bounded `usize` into `f64` without lossy `as` casts.
fn checked_usize_to_f64(value: usize, two_s: usize) -> OperatorResult<f64> {
    let as_u32 =
        u32::try_from(value).map_err(|_| OperatorError::InvalidSpinQuantumNumber { two_s })?;
    Ok(f64::from(as_u32))
}

/// Validates `two_s` and returns the spin Hilbert space dimension `d = 2s + 1`.
fn validate_spin_dim(two_s: usize) -> OperatorResult<usize> {
    if two_s == 0 || two_s > MAX_TWO_S {
        return Err(OperatorError::InvalidSpinQuantumNumber { two_s });
    }
    Ok(two_s + 1)
}

/// Returns the Hermitian identity operator `I` on `space`.
///
/// # Errors
///
/// Returns [`OperatorError::Core`] or [`OperatorError::Math`] if `dim^2`
/// overflows `usize`.
pub fn identity(space: HilbertSpace) -> OperatorResult<HermitianOperator> {
    let op = DenseOperator::identity(space)?;
    Ok(HermitianOperator::new(op, Tolerance::STRICT)?)
}

/// Returns the Pauli-X operator `σ_x = [[0, 1], [1, 0]]` on a single qubit.
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if Hilbert-space or operator validation fails.
///
/// # Examples
///
/// ```
/// use qsim_core::{LinearOperator, StateVector, Tolerance};
/// use qsim_operators::pauli_x;
///
/// let sx = pauli_x()?;
/// let up = StateVector::basis(sx.space().clone(), 0)?;
/// let down = sx.apply(&up)?.try_into_state(Tolerance::DEFAULT)?;
/// assert_eq!(down.basis_probability(1)?, 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn pauli_x() -> OperatorResult<HermitianOperator> {
    let space = HilbertSpace::qubits(1)?;
    let op = DenseOperator::from_row_major(
        space,
        vec![c64_real(0.0), c64_real(1.0), c64_real(1.0), c64_real(0.0)],
    )?;
    Ok(HermitianOperator::new(op, Tolerance::STRICT)?)
}

/// Returns the Pauli-Y operator `σ_y = [[0, -i], [i, 0]]` on a single qubit.
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if Hilbert-space or operator validation fails.
pub fn pauli_y() -> OperatorResult<HermitianOperator> {
    let space = HilbertSpace::qubits(1)?;
    let op = DenseOperator::from_row_major(
        space,
        vec![c64_real(0.0), c64_imag(-1.0), c64_imag(1.0), c64_real(0.0)],
    )?;
    Ok(HermitianOperator::new(op, Tolerance::STRICT)?)
}

/// Returns the Pauli-Z operator `σ_z = [[1, 0], [0, -1]]` on a single qubit.
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if Hilbert-space or operator validation fails.
pub fn pauli_z() -> OperatorResult<HermitianOperator> {
    let space = HilbertSpace::qubits(1)?;
    let op = DenseOperator::from_row_major(
        space,
        vec![c64_real(1.0), c64_real(0.0), c64_real(0.0), c64_real(-1.0)],
    )?;
    Ok(HermitianOperator::new(op, Tolerance::STRICT)?)
}

/// Returns the non-Hermitian Pauli raising operator
/// `σ_+ = (σ_x + i σ_y)/2 = [[0, 1], [0, 0]]`.
///
/// Maps `|↓> -> |↑>` and annihilates `|↑>`.
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if Hilbert-space or operator validation fails.
pub fn pauli_plus() -> OperatorResult<DenseOperator> {
    let space = HilbertSpace::qubits(1)?;
    Ok(DenseOperator::from_row_major(
        space,
        vec![c64_real(0.0), c64_real(1.0), c64_real(0.0), c64_real(0.0)],
    )?)
}

/// Returns the non-Hermitian Pauli lowering operator
/// `σ_- = (σ_x - i σ_y)/2 = [[0, 0], [1, 0]]`.
///
/// Maps `|↑> -> |↓>` and annihilates `|↓>`.
///
/// # Errors
///
/// Returns [`OperatorError::Core`] if Hilbert-space or operator validation fails.
pub fn pauli_minus() -> OperatorResult<DenseOperator> {
    Ok(pauli_plus()?.adjoint())
}

/// Returns the spin-`s` raising operator `Ŝ_+` for `s = two_s / 2`.
///
/// Basis states are ordered descending from `|m = +s>` (index `0`) to
/// `|m = -s>` (index `2s`). Entry `(k - 1, k)` equals
/// `ħ * sqrt(k * (2s + 1 - k))`.
///
/// # Errors
///
/// - [`OperatorError::InvalidSpinQuantumNumber`] if `two_s == 0` or exceeds
///   `u32::MAX / 2`.
/// - [`OperatorError::Core`] or [`OperatorError::Math`] if dimension/scalar
///   bounds overflow.
pub fn spin_plus(two_s: usize, units: Units) -> OperatorResult<DenseOperator> {
    let dim = validate_spin_dim(two_s)?;
    let space = HilbertSpace::new(dim)?;
    let shape = MatrixShape::square(dim)?;
    let mut data = vec![c64_real(0.0); shape.len()];
    let hbar = units.hbar();

    for k in 1..=two_s {
        // Compute k * (2s + 1 - k) in exact integer arithmetic (u64) before
        // converting to f64, eliminating cancellation from s(s+1) - m(m+1).
        let k_u64 =
            u64::try_from(k).map_err(|_| OperatorError::InvalidSpinQuantumNumber { two_s })?;
        let factor_u64 = u64::try_from(dim - k)
            .map_err(|_| OperatorError::InvalidSpinQuantumNumber { two_s })?;
        let radicand_u64 = k_u64 * factor_u64;
        // Guard against exceeding f64's 53-bit exact integer mantissa only for
        // absurd spin quantum numbers (which would OOM dense storage anyway).
        let radicand_u32 = u32::try_from(radicand_u64)
            .map_err(|_| OperatorError::InvalidSpinQuantumNumber { two_s })?;
        data[(k - 1) * dim + k] = c64_real(hbar * f64::from(radicand_u32).sqrt());
    }

    Ok(DenseOperator::from_row_major(space, data)?)
}

/// Returns the spin-`s` lowering operator `Ŝ_- = Ŝ_+†` for `s = two_s / 2`.
///
/// # Errors
///
/// Propagates any error returned by [`spin_plus`].
pub fn spin_minus(two_s: usize, units: Units) -> OperatorResult<DenseOperator> {
    Ok(spin_plus(two_s, units)?.adjoint())
}

/// Returns the Hermitian spin-`s` operator `Ŝ_x = (Ŝ_+ + Ŝ_-)/2`.
///
/// # Errors
///
/// Propagates errors from [`spin_plus`] or Hermiticity validation.
pub fn spin_x(two_s: usize, units: Units) -> OperatorResult<HermitianOperator> {
    let sp = spin_plus(two_s, units)?;
    let sm = sp.adjoint();
    let op = sp.add(&sm)?.scale(c64_real(0.5))?;
    Ok(HermitianOperator::new(op, Tolerance::DEFAULT)?)
}

/// Returns the Hermitian spin-`s` operator `Ŝ_y = (Ŝ_+ - Ŝ_-)/(2i) = -i/2 (Ŝ_+ - Ŝ_-)`.
///
/// # Errors
///
/// Propagates errors from [`spin_plus`] or Hermiticity validation.
pub fn spin_y(two_s: usize, units: Units) -> OperatorResult<HermitianOperator> {
    let sp = spin_plus(two_s, units)?;
    let sm = sp.adjoint();
    let op = sp.sub(&sm)?.scale(c64(0.0, -0.5))?;
    Ok(HermitianOperator::new(op, Tolerance::DEFAULT)?)
}

/// Returns the Hermitian spin-`s` operator `Ŝ_z = diag(ħ(s - k))` for
/// `k = 0..=2s`.
///
/// # Errors
///
/// - [`OperatorError::InvalidSpinQuantumNumber`] if `two_s` is invalid.
/// - [`OperatorError::Core`] or [`OperatorError::Math`] on dimension or scalar
///   overflow.
pub fn spin_z(two_s: usize, units: Units) -> OperatorResult<HermitianOperator> {
    let dim = validate_spin_dim(two_s)?;
    let space = HilbertSpace::new(dim)?;
    let hbar = units.hbar();
    let two_s_f = checked_usize_to_f64(two_s, two_s)?;
    let mut diag = Vec::with_capacity(dim);

    for k in 0..dim {
        let k_f = checked_usize_to_f64(k, two_s)?;
        // m = s - k = (2s - 2k) / 2
        let m = 0.5 * (two_s_f - 2.0 * k_f);
        diag.push(c64_real(hbar * m));
    }

    let op = DenseOperator::diagonal(space, &diag)?;
    Ok(HermitianOperator::new(op, Tolerance::DEFAULT)?)
}

/// Returns the Casimir total-spin-squared operator
/// `Ŝ^2 = ħ^2 s(s + 1) I = (ħ^2 / 4) * (2s) * (2s + 2) I`.
///
/// # Errors
///
/// - [`OperatorError::InvalidSpinQuantumNumber`] if `two_s` is invalid.
/// - [`OperatorError::Core`] or [`OperatorError::Math`] on dimension or scalar
///   overflow.
pub fn spin_squared(two_s: usize, units: Units) -> OperatorResult<HermitianOperator> {
    let dim = validate_spin_dim(two_s)?;
    let space = HilbertSpace::new(dim)?;
    let hbar = units.hbar();
    let two_s_f = checked_usize_to_f64(two_s, two_s)?;
    let eigenvalue = 0.25 * hbar * hbar * two_s_f * (two_s_f + 2.0);
    let diag = vec![c64_real(eigenvalue); dim];
    let op = DenseOperator::diagonal(space, &diag)?;
    Ok(HermitianOperator::new(op, Tolerance::DEFAULT)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::{anticommutator, commutator};
    use qsim_core::{LinearOperator, StateVector};

    #[test]
    fn pauli_algebra_and_ladders() {
        let tol = Tolerance::STRICT;
        let sx = pauli_x().expect("valid");
        let sy = pauli_y().expect("valid");
        let sz = pauli_z().expect("valid");
        let id = identity(HilbertSpace::qubits(1).expect("valid")).expect("valid");

        // Involution σ_α^2 = I and anticommutators {σ_α, σ_β} = 2 δ_{αβ} I
        let paulis = [sx.as_operator(), sy.as_operator(), sz.as_operator()];
        for (i, a) in paulis.iter().enumerate() {
            for (j, b) in paulis.iter().enumerate() {
                let anti = anticommutator(a, b).expect("valid");
                let expected_scale = if i == j { 2.0 } else { 0.0 };
                let expected = id
                    .as_operator()
                    .scale(c64_real(expected_scale))
                    .expect("valid");
                assert!(anti.approx_eq(&expected, tol));
            }
        }

        // Cyclic commutators [σ_x, σ_y] = 2i σ_z
        let c_xy = commutator(sx.as_operator(), sy.as_operator()).expect("valid");
        let two_i_z = sz.as_operator().scale(c64_imag(2.0)).expect("valid");
        assert!(c_xy.approx_eq(&two_i_z, tol));

        // Ladder action: σ_+ |↓> = |↑>, σ_+ |↑> = 0, σ_- |↑> = |↓>
        let q = HilbertSpace::qubits(1).expect("valid");
        let up = StateVector::basis(q.clone(), 0).expect("valid");
        let down = StateVector::basis(q, 1).expect("valid");
        let sp = pauli_plus().expect("valid");
        let sm = pauli_minus().expect("valid");
        assert!(
            sp.apply(&down)
                .expect("ok")
                .try_into_state(tol)
                .expect("ok")
                .approx_eq(&up, tol)
        );
        assert!(tol.is_zero_real(sp.apply(&up).expect("ok").norm()));
        assert!(
            sm.apply(&up)
                .expect("ok")
                .try_into_state(tol)
                .expect("ok")
                .approx_eq(&down, tol)
        );
    }

    #[test]
    fn su2_algebra_for_spin_half_one_and_three_halves() {
        let tol = Tolerance::DEFAULT;
        let custom_units = Units::custom(2.0).expect("valid");

        for units in [Units::NATURAL, custom_units] {
            let hbar = units.hbar();
            for two_s in [1_usize, 2, 3] {
                let sx = spin_x(two_s, units).expect("valid");
                let sy = spin_y(two_s, units).expect("valid");
                let sz = spin_z(two_s, units).expect("valid");
                let s2 = spin_squared(two_s, units).expect("valid");

                // [Ŝ_x, Ŝ_y] = i ħ Ŝ_z (and cyclic permutations)
                let c_xy = commutator(sx.as_operator(), sy.as_operator()).expect("valid");
                assert!(
                    c_xy.approx_eq(&sz.as_operator().scale(c64_imag(hbar)).expect("valid"), tol)
                );
                let c_yz = commutator(sy.as_operator(), sz.as_operator()).expect("valid");
                assert!(
                    c_yz.approx_eq(&sx.as_operator().scale(c64_imag(hbar)).expect("valid"), tol)
                );
                let c_zx = commutator(sz.as_operator(), sx.as_operator()).expect("valid");
                assert!(
                    c_zx.approx_eq(&sy.as_operator().scale(c64_imag(hbar)).expect("valid"), tol)
                );

                // Ŝ_x^2 + Ŝ_y^2 + Ŝ_z^2 = Ŝ^2
                let sx2 = sx.as_operator().compose(sx.as_operator()).expect("valid");
                let sy2 = sy.as_operator().compose(sy.as_operator()).expect("valid");
                let sz2 = sz.as_operator().compose(sz.as_operator()).expect("valid");
                let total = sx2.add(&sy2).expect("valid").add(&sz2).expect("valid");
                assert!(total.approx_eq(s2.as_operator(), tol));

                // Eigenvalues of Ŝ_z span ħ * {-s, -s+1, ..., +s}
                let eigen = sz.eigensystem().expect("valid");
                let s = 0.5 * f64::from(u32::try_from(two_s).expect("small"));
                for (i, &val) in eigen.eigenvalues().iter().enumerate() {
                    let expected = hbar * (-s + f64::from(u32::try_from(i).expect("small")));
                    assert!(tol.approx_eq_real(val, expected));
                }
            }
        }
    }

    #[test]
    fn rejects_invalid_spin_quantum_numbers() {
        assert!(matches!(
            spin_plus(0, Units::NATURAL),
            Err(OperatorError::InvalidSpinQuantumNumber { two_s: 0 })
        ));
        assert!(matches!(
            spin_z(usize::MAX, Units::NATURAL),
            Err(OperatorError::InvalidSpinQuantumNumber { .. })
        ));
    }
}
