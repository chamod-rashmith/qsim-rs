//! Time-independent quantum Hamiltonian operator with explicit unit metadata.
//!
//! A [`Hamiltonian`] pairs a validated [`HermitianOperator`] (total energy
//! operator `Ĥ = Ĥ†`) with the [`Units`] convention (`ħ`) required to evaluate
//! time evolution `exp(-i Ĥ t / ħ)` unambiguously.
//!
//! Pairing `Ĥ` with `Units` prevents silent unit mismatches when combining
//! terms (for example adding a natural-units Hamiltonian to an SI-units
//! Hamiltonian fails with [`OperatorError::UnitsMismatch`]).

use qsim_core::{
    DenseOperator, HermitianOperator, HilbertSpace, LinearOperator, Observable, StateVector, Units,
    UnnormalizedState,
};
use qsim_math::{Complex64, HermitianEigen, Tolerance};

use crate::algebra::hermitian_linear_combination;
use crate::error::{OperatorError, OperatorResult};
use crate::spin::identity;

/// Validates that two Hamiltonians share the same [`Units`] convention.
fn ensure_same_units(expected: Units, actual: Units) -> OperatorResult<()> {
    if expected != actual {
        return Err(OperatorError::UnitsMismatch { expected, actual });
    }
    Ok(())
}

/// A validated finite-dimensional, time-independent Hamiltonian `Ĥ = Ĥ†`
/// tagged with its physical [`Units`] (`ħ`).
///
/// Implements both [`LinearOperator`] and [`Observable`].
///
/// # Examples
///
/// ```
/// use qsim_core::Units;
/// use qsim_operators::{pauli_z, Hamiltonian};
/// use qsim_math::Tolerance;
///
/// let h = Hamiltonian::from_weighted_terms(
///     &[(0.5, &pauli_z()?)],
///     Units::NATURAL,
///     Tolerance::DEFAULT,
/// )?;
/// let (e0, _gs) = h.ground_state()?;
/// assert!((e0 + 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Hamiltonian {
    operator: HermitianOperator,
    units: Units,
}

impl Hamiltonian {
    /// Wraps an already-validated [`HermitianOperator`] with its unit system.
    #[must_use]
    pub const fn new(operator: HermitianOperator, units: Units) -> Self {
        Self { operator, units }
    }

    /// Constructs a `Hamiltonian` from a [`DenseOperator`], validating both
    /// endomorphism and Hermiticity under `tolerance`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`HermitianOperator::new`].
    pub fn from_dense(
        operator: DenseOperator,
        units: Units,
        tolerance: Tolerance,
    ) -> OperatorResult<Self> {
        Ok(Self {
            operator: HermitianOperator::new(operator, tolerance)?,
            units,
        })
    }

    /// Constructs a `Hamiltonian` from row-major matrix entries acting on
    /// `space`.
    ///
    /// # Errors
    ///
    /// Propagates dimension, finiteness, and Hermiticity validation errors.
    pub fn from_row_major(
        space: HilbertSpace,
        data: Vec<Complex64>,
        units: Units,
        tolerance: Tolerance,
    ) -> OperatorResult<Self> {
        let op = DenseOperator::from_row_major(space, data)?;
        Self::from_dense(op, units, tolerance)
    }

    /// Constructs a `Hamiltonian` as a real-weighted sum `sum_k w_k Â_k` of
    /// Hermitian operators.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`hermitian_linear_combination`].
    pub fn from_weighted_terms(
        terms: &[(f64, &HermitianOperator)],
        units: Units,
        tolerance: Tolerance,
    ) -> OperatorResult<Self> {
        let operator = hermitian_linear_combination(terms, tolerance)?;
        Ok(Self { operator, units })
    }

    /// Sums one or more Hamiltonians defined on the same [`HilbertSpace`] and
    /// [`Units`].
    ///
    /// # Errors
    ///
    /// - [`OperatorError::EmptyTermList`] if `terms` is empty.
    /// - [`OperatorError::UnitsMismatch`] if any term uses different [`Units`].
    /// - [`OperatorError::Core`] if Hilbert spaces differ or the sum violates
    ///   Hermiticity beyond `tolerance`.
    pub fn from_sum(terms: &[&Self], tolerance: Tolerance) -> OperatorResult<Self> {
        let (&first, rest) = terms.split_first().ok_or(OperatorError::EmptyTermList)?;
        let units = first.units;
        let mut acc = first.as_operator().clone();
        for &term in rest {
            ensure_same_units(units, term.units)?;
            acc = acc.add(term.as_operator())?;
        }
        Self::from_dense(acc, units, tolerance)
    }

    /// Constructs the non-interacting composite Hamiltonian
    /// `Ĥ_{AB} = Ĥ_A ⊗ I_B + I_A ⊗ Ĥ_B`.
    ///
    /// Its energy eigenvalues are all pairwise sums `E_A^(i) + E_B^(j)`.
    ///
    /// # Errors
    ///
    /// - [`OperatorError::UnitsMismatch`] if `h_a.units() != h_b.units()`.
    /// - [`OperatorError::Core`] or [`OperatorError::Math`] on dimension
    ///   overflow, numeric overflow, or Hermiticity drift beyond `tolerance`.
    pub fn non_interacting(h_a: &Self, h_b: &Self, tolerance: Tolerance) -> OperatorResult<Self> {
        ensure_same_units(h_a.units, h_b.units)?;
        let id_a = identity(h_a.space().clone())?;
        let id_b = identity(h_b.space().clone())?;
        let term_a = h_a.as_operator().tensor_product(id_b.as_operator())?;
        let term_b = id_a.as_operator().tensor_product(h_b.as_operator())?;
        let total = term_a.add(&term_b)?;
        Self::from_dense(total, h_a.units, tolerance)
    }

    /// Borrows the underlying [`HermitianOperator`].
    #[must_use]
    pub const fn as_hermitian(&self) -> &HermitianOperator {
        &self.operator
    }

    /// Borrows the underlying [`DenseOperator`].
    #[must_use]
    pub const fn as_operator(&self) -> &DenseOperator {
        self.operator.as_operator()
    }

    /// Returns the Hilbert space on which this Hamiltonian acts.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        self.operator.space()
    }

    /// Returns the [`Units`] (`ħ` convention) attached to this Hamiltonian.
    #[must_use]
    pub const fn units(&self) -> Units {
        self.units
    }

    /// Returns the Hermiticity validation tolerance of this Hamiltonian.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.operator.tolerance()
    }

    /// Adds two Hamiltonians sharing the same [`HilbertSpace`] and [`Units`].
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::UnitsMismatch`], or propagates space-mismatch
    /// and Hermiticity errors.
    pub fn add(&self, other: &Self, tolerance: Tolerance) -> OperatorResult<Self> {
        ensure_same_units(self.units, other.units)?;
        let operator = self.operator.add(&other.operator, tolerance)?;
        Ok(Self {
            operator,
            units: self.units,
        })
    }

    /// Subtracts `other` from `self` (requiring identical space and units).
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::UnitsMismatch`], or propagates space-mismatch
    /// and Hermiticity errors.
    pub fn sub(&self, other: &Self, tolerance: Tolerance) -> OperatorResult<Self> {
        ensure_same_units(self.units, other.units)?;
        let diff = self.as_operator().sub(other.as_operator())?;
        Self::from_dense(diff, self.units, tolerance)
    }

    /// Scales the Hamiltonian by a finite real factor `factor`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`HermitianOperator::scale_real`].
    pub fn scale(&self, factor: f64) -> OperatorResult<Self> {
        Ok(Self {
            operator: self.operator.scale_real(factor)?,
            units: self.units,
        })
    }

    /// Computes the full spectral decomposition `Ĥ = V diag(E) V†` with
    /// eigenvalues sorted in nondecreasing order.
    ///
    /// # Errors
    ///
    /// Propagates eigensolver errors from [`HermitianOperator::eigensystem`].
    pub fn eigensystem(&self) -> OperatorResult<HermitianEigen> {
        Ok(self.operator.eigensystem()?)
    }

    /// Returns the energy eigenvalues sorted in nondecreasing order.
    ///
    /// # Errors
    ///
    /// Propagates eigensolver errors from [`Self::eigensystem`].
    pub fn eigenvalues(&self) -> OperatorResult<Vec<f64>> {
        Ok(self.eigensystem()?.eigenvalues().to_vec())
    }

    /// Returns all `(energy, eigenstate)` pairs sorted in nondecreasing order
    /// of energy.
    ///
    /// Each eigenvector column is validated as a normalized [`StateVector`]
    /// without silent renormalization.
    ///
    /// # Errors
    ///
    /// Propagates eigensolver or state normalization-validation errors.
    pub fn eigenstates(&self) -> OperatorResult<Vec<(f64, StateVector)>> {
        let eigen = self.eigensystem()?;
        let tol = self.tolerance();
        let space = self.space();
        let mut pairs = Vec::with_capacity(eigen.dim());
        for (idx, &energy) in eigen.eigenvalues().iter().enumerate() {
            let vec = eigen.eigenvector(idx)?;
            let state = StateVector::from_vector(space.clone(), vec, tol)?;
            pairs.push((energy, state));
        }
        Ok(pairs)
    }

    /// Returns the lowest-energy `(E_0, |ψ_0>)` eigenpair.
    ///
    /// Note that when the ground-state manifold is degenerate, the specific
    /// orthonormal basis vector returned depends on the eigensolver.
    ///
    /// # Errors
    ///
    /// Propagates eigensolver or state validation errors.
    pub fn ground_state(&self) -> OperatorResult<(f64, StateVector)> {
        let eigen = self.eigensystem()?;
        let energy = eigen.eigenvalues()[0];
        let vec = eigen.eigenvector(0)?;
        let state = StateVector::from_vector(self.space().clone(), vec, self.tolerance())?;
        Ok((energy, state))
    }

    /// Computes the energy expectation value `<E> = <ψ|Ĥ|ψ>`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Observable::expectation_value`].
    pub fn energy_expectation(&self, state: &StateVector) -> OperatorResult<f64> {
        Ok(self.expectation_value(state)?)
    }

    /// Computes the energy variance `Var(Ĥ) = ||(Ĥ - <E>I)|ψ>||^2 >= 0`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Observable::variance`].
    pub fn energy_variance(&self, state: &StateVector) -> OperatorResult<f64> {
        Ok(self.variance(state)?)
    }
}

impl LinearOperator for Hamiltonian {
    fn domain(&self) -> &HilbertSpace {
        self.operator.domain()
    }

    fn codomain(&self) -> &HilbertSpace {
        self.operator.codomain()
    }

    fn apply_unnormalized(
        &self,
        state: &UnnormalizedState,
    ) -> qsim_core::CoreResult<UnnormalizedState> {
        self.operator.apply_unnormalized(state)
    }
}

impl Observable for Hamiltonian {
    fn space(&self) -> &HilbertSpace {
        self.operator.space()
    }

    fn tolerance(&self) -> Tolerance {
        self.operator.tolerance()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spin::{pauli_x, pauli_z};

    #[test]
    fn weighted_terms_ground_state_and_eigenstates() {
        let tol = Tolerance::DEFAULT;
        let sx = pauli_x().expect("valid");
        let sz = pauli_z().expect("valid");
        // H = 0.3 σ_z + 0.4 σ_x -> eigenvalues ±0.5
        let h = Hamiltonian::from_weighted_terms(&[(0.3, &sz), (0.4, &sx)], Units::NATURAL, tol)
            .expect("valid");

        let (e0, gs) = h.ground_state().expect("ok");
        assert!(tol.approx_eq_real(e0, -0.5));
        assert!(tol.approx_eq_real(h.energy_expectation(&gs).expect("ok"), -0.5));
        assert!(tol.is_zero_real(h.energy_variance(&gs).expect("ok")));

        let pairs = h.eigenstates().expect("ok");
        assert_eq!(pairs.len(), 2);
        assert!(tol.approx_eq_real(pairs[0].0, -0.5));
        assert!(tol.approx_eq_real(pairs[1].0, 0.5));
        for (e, state) in &pairs {
            assert!(tol.approx_eq_real(h.energy_expectation(state).expect("ok"), *e));
            assert!(tol.is_zero_real(h.energy_variance(state).expect("ok")));
        }
    }

    #[test]
    fn non_interacting_composite_spectrum_is_additive() {
        let tol = Tolerance::DEFAULT;
        let sz = pauli_z().expect("valid");
        let h_a = Hamiltonian::new(sz.scale_real(1.0).expect("ok"), Units::NATURAL);
        let h_b = Hamiltonian::new(sz.scale_real(2.5).expect("ok"), Units::NATURAL);

        let composite = Hamiltonian::non_interacting(&h_a, &h_b, tol).expect("valid");
        assert_eq!(composite.space(), &HilbertSpace::qubits(2).expect("valid"));

        // Pairwise sums of {-1, +1} and {-2.5, +2.5} sorted ascending: -3.5, -1.5, +1.5, +3.5
        let evals = composite.eigenvalues().expect("ok");
        for (actual, expected) in evals.iter().zip([-3.5, -1.5, 1.5, 3.5]) {
            assert!(tol.approx_eq_real(*actual, expected));
        }

        let doubled = composite.scale(2.0).expect("ok");
        let sum = Hamiltonian::from_sum(&[&composite, &composite], tol).expect("ok");
        assert!(doubled.as_operator().approx_eq(sum.as_operator(), tol));
        assert!(
            composite
                .sub(&composite, tol)
                .expect("ok")
                .as_operator()
                .approx_eq(
                    &DenseOperator::zeros(composite.space().clone()).expect("ok"),
                    tol
                )
        );
    }

    #[test]
    fn rejects_unit_mismatch_and_empty_sum() {
        let tol = Tolerance::DEFAULT;
        let sz = pauli_z().expect("valid");
        let h_nat = Hamiltonian::new(sz.clone(), Units::NATURAL);
        let h_si = Hamiltonian::new(sz, Units::SI);

        assert!(matches!(
            h_nat.add(&h_si, tol),
            Err(OperatorError::UnitsMismatch { .. })
        ));
        assert!(matches!(
            Hamiltonian::non_interacting(&h_nat, &h_si, tol),
            Err(OperatorError::UnitsMismatch { .. })
        ));
        assert!(matches!(
            Hamiltonian::from_sum(&[&h_nat, &h_si], tol),
            Err(OperatorError::UnitsMismatch { .. })
        ));
        assert!(matches!(
            Hamiltonian::from_sum(&[], tol),
            Err(OperatorError::EmptyTermList)
        ));
    }
}
