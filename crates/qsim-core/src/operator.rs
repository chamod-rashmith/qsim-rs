//! Linear operators and property-validated Hermitian and unitary wrappers.
//!
//! This module separates general linear maps from operators carrying verified
//! physical invariants:
//!
//! - [`LinearOperator`]: backend-independent trait describing any linear map
//!   `Â: H_domain -> H_codomain`.
//! - [`DenseOperator`]: dense matrix-backed linear map validating matching
//!   domain/codomain [`HilbertSpace`] descriptors on every composition and
//!   state application.
//! - [`HermitianOperator`]: square endomorphism verified to satisfy `Â† = Â`
//!   within a recorded [`Tolerance`]. Implements [`Observable`] and supports
//!   spectral decomposition via [`HermitianOperator::eigensystem`].
//! - [`UnitaryOperator`]: square endomorphism verified to satisfy `Û†Û = I`
//!   within a recorded [`Tolerance`]. Exposes
//!   [`UnitaryOperator::apply_state`] which validates norm preservation without
//!   silently renormalizing.
//!
//! # Composition Order
//!
//! `lhs.compose(&rhs)` represents mathematical operator application
//! `(lhs ∘ rhs)|ψ> = lhs(rhs|ψ>)`, requiring `rhs.codomain() == lhs.domain()`.

use qsim_math::{Complex64, DenseMatrix, HermitianEigen, Tolerance};

use crate::error::{CoreError, CoreResult};
use crate::observable::Observable;
use crate::space::HilbertSpace;
use crate::state::{StateVector, UnnormalizedState, ensure_same_space};

/// Backend-independent trait for linear operators acting between finite
/// Hilbert spaces (`Â: H_domain -> H_codomain`).
pub trait LinearOperator {
    /// Returns the input (domain) Hilbert space.
    fn domain(&self) -> &HilbertSpace;

    /// Returns the output (codomain) Hilbert space.
    fn codomain(&self) -> &HilbertSpace;

    /// Applies the operator to an [`UnnormalizedState`], producing a vector in
    /// `self.codomain()`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if
    /// `state.space() != self.domain()`, or [`CoreError::Math`] on numeric
    /// overflow.
    fn apply_unnormalized(&self, state: &UnnormalizedState) -> CoreResult<UnnormalizedState>;

    /// Applies the operator to a normalized [`StateVector`], returning an
    /// [`UnnormalizedState`] because general linear operators do not preserve
    /// norm.
    ///
    /// # Errors
    ///
    /// Propagates any error from [`Self::apply_unnormalized`].
    fn apply(&self, state: &StateVector) -> CoreResult<UnnormalizedState> {
        self.apply_unnormalized(&state.to_unnormalized())
    }
}

/// Validates that `op` is a square endomorphism (`domain == codomain`).
fn ensure_endomorphism(op: &DenseOperator) -> CoreResult<()> {
    ensure_same_space(op.domain(), op.codomain())
}

/// A dense matrix representation of a linear operator `Â: H_domain -> H_codomain`.
///
/// # Invariants
///
/// - `matrix.cols() == domain.dim()`
/// - `matrix.rows() == codomain.dim()`
///
/// # Examples
///
/// ```
/// use qsim_core::{DenseOperator, HilbertSpace, LinearOperator, StateVector, Tolerance};
/// use qsim_math::{c64_real, DenseMatrix, MatrixShape};
///
/// let q = HilbertSpace::qubits(1)?;
/// let x_mat = DenseMatrix::from_row_major(
///     MatrixShape::square(2)?,
///     vec![c64_real(0.0), c64_real(1.0), c64_real(1.0), c64_real(0.0)],
/// )?;
/// let x = DenseOperator::new(q.clone(), x_mat)?;
/// let ket0 = StateVector::basis(q.clone(), 0)?;
/// let ket1 = x.apply(&ket0)?.try_into_state(Tolerance::DEFAULT)?;
/// assert!(ket1.approx_eq(&StateVector::basis(q, 1)?, Tolerance::STRICT));
/// # Ok::<(), qsim_core::CoreError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DenseOperator {
    domain: HilbertSpace,
    codomain: HilbertSpace,
    matrix: DenseMatrix,
}

impl DenseOperator {
    /// Creates a square operator (endomorphism) acting on `space`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::DimensionMismatch`] if `matrix.rows() != space.dim()`
    /// or `matrix.cols() != space.dim()`.
    pub fn new(space: HilbertSpace, matrix: DenseMatrix) -> CoreResult<Self> {
        Self::rectangular(space.clone(), space, matrix)
    }

    /// Creates a square operator from row-major complex entries acting on `space`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Math`] on invalid shape, length mismatch, or
    /// non-finite values.
    pub fn from_row_major(space: HilbertSpace, data: Vec<Complex64>) -> CoreResult<Self> {
        let shape = qsim_math::MatrixShape::square(space.dim())?;
        let matrix = DenseMatrix::from_row_major(shape, data)?;
        Self::new(space, matrix)
    }

    /// Creates a general rectangular operator mapping `domain -> codomain`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::DimensionMismatch`] if matrix dimensions do not
    /// match `(codomain.dim(), domain.dim())`.
    pub fn rectangular(
        domain: HilbertSpace,
        codomain: HilbertSpace,
        matrix: DenseMatrix,
    ) -> CoreResult<Self> {
        if matrix.cols() != domain.dim() {
            return Err(CoreError::DimensionMismatch {
                expected: domain.dim(),
                actual: matrix.cols(),
            });
        }
        if matrix.rows() != codomain.dim() {
            return Err(CoreError::DimensionMismatch {
                expected: codomain.dim(),
                actual: matrix.rows(),
            });
        }
        Ok(Self {
            domain,
            codomain,
            matrix,
        })
    }

    /// Creates the identity operator `I` on `space`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Math`] if `dim^2` overflows `usize`.
    pub fn identity(space: HilbertSpace) -> CoreResult<Self> {
        let matrix = DenseMatrix::identity(space.dim())?;
        Ok(Self {
            domain: space.clone(),
            codomain: space,
            matrix,
        })
    }

    /// Creates the zero operator `0` on `space`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Math`] if `dim^2` overflows `usize`.
    pub fn zeros(space: HilbertSpace) -> CoreResult<Self> {
        let shape = qsim_math::MatrixShape::square(space.dim())?;
        Ok(Self {
            domain: space.clone(),
            codomain: space,
            matrix: DenseMatrix::zeros(shape),
        })
    }

    /// Creates a diagonal operator on `space` with the provided diagonal entries.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::DimensionMismatch`] if `diag.len() != space.dim()`,
    /// or [`CoreError::Math`] on overflow or non-finite values.
    pub fn diagonal(space: HilbertSpace, diag: &[Complex64]) -> CoreResult<Self> {
        if diag.len() != space.dim() {
            return Err(CoreError::DimensionMismatch {
                expected: space.dim(),
                actual: diag.len(),
            });
        }
        let matrix = DenseMatrix::diagonal(diag)?;
        Ok(Self {
            domain: space.clone(),
            codomain: space,
            matrix,
        })
    }

    /// Returns the underlying row-major [`DenseMatrix`].
    #[must_use]
    pub const fn matrix(&self) -> &DenseMatrix {
        &self.matrix
    }

    /// Returns `true` if `domain == codomain` (an operator mapping a space into
    /// itself).
    #[must_use]
    pub fn is_endomorphism(&self) -> bool {
        self.domain == self.codomain
    }

    /// Returns the Hermitian conjugate (adjoint) `Â†: codomain -> domain`.
    #[must_use]
    pub fn adjoint(&self) -> Self {
        Self {
            domain: self.codomain.clone(),
            codomain: self.domain.clone(),
            matrix: self.matrix.adjoint(),
        }
    }

    /// Composes two operators as `self ∘ rhs` (`(self * rhs)|ψ> = self(rhs|ψ>)`).
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if
    /// `self.domain() != rhs.codomain()`, or [`CoreError::Math`] on overflow.
    pub fn compose(&self, rhs: &Self) -> CoreResult<Self> {
        ensure_same_space(&self.domain, &rhs.codomain)?;
        let matrix = self.matrix.matmul(&rhs.matrix)?;
        Ok(Self {
            domain: rhs.domain.clone(),
            codomain: self.codomain.clone(),
            matrix,
        })
    }

    /// Computes element-wise operator addition `self + other`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if domains or codomains
    /// differ, or [`CoreError::Math`] on overflow.
    pub fn add(&self, other: &Self) -> CoreResult<Self> {
        ensure_same_space(&self.domain, &other.domain)?;
        ensure_same_space(&self.codomain, &other.codomain)?;
        Ok(Self {
            domain: self.domain.clone(),
            codomain: self.codomain.clone(),
            matrix: self.matrix.add(&other.matrix)?,
        })
    }

    /// Computes element-wise operator subtraction `self - other`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if domains or codomains
    /// differ, or [`CoreError::Math`] on overflow.
    pub fn sub(&self, other: &Self) -> CoreResult<Self> {
        ensure_same_space(&self.domain, &other.domain)?;
        ensure_same_space(&self.codomain, &other.codomain)?;
        Ok(Self {
            domain: self.domain.clone(),
            codomain: self.codomain.clone(),
            matrix: self.matrix.sub(&other.matrix)?,
        })
    }

    /// Scales the operator by a complex constant `factor`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Math`] (`NonFiniteScalar`) if `factor` or any
    /// scaled entry is non-finite.
    pub fn scale(&self, factor: Complex64) -> CoreResult<Self> {
        Ok(Self {
            domain: self.domain.clone(),
            codomain: self.codomain.clone(),
            matrix: self.matrix.scale(factor)?,
        })
    }

    /// Computes the operator trace `Tr(Â)` (requires an endomorphism).
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if `domain != codomain`, or
    /// [`CoreError::Math`] on overflow.
    pub fn trace(&self) -> CoreResult<Complex64> {
        ensure_endomorphism(self)?;
        Ok(self.matrix.trace()?)
    }

    /// Forms the tensor product `self ⊗ other` mapping
    /// `(self.domain ⊗ other.domain) -> (self.codomain ⊗ other.codomain)`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceOverflow`] if combined dimensions
    /// overflow `usize`, or [`CoreError::Math`] on numeric overflow.
    pub fn tensor_product(&self, other: &Self) -> CoreResult<Self> {
        let domain = self.domain.tensor_product(&other.domain)?;
        let codomain = self.codomain.tensor_product(&other.codomain)?;
        let matrix = self.matrix.kronecker(&other.matrix)?;
        Ok(Self {
            domain,
            codomain,
            matrix,
        })
    }

    /// Returns `true` if `domain == codomain` and `Â† = Â` within `tol`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if `domain != codomain`.
    pub fn is_hermitian(&self, tol: Tolerance) -> CoreResult<bool> {
        ensure_endomorphism(self)?;
        Ok(self.matrix.is_hermitian(tol)?)
    }

    /// Returns `max_{i <= j} |A_{ij} - conj(A_{ji})|_2` (requires an
    /// endomorphism).
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if `domain != codomain`.
    pub fn hermiticity_deviation(&self) -> CoreResult<f64> {
        ensure_endomorphism(self)?;
        Ok(self.matrix.hermiticity_deviation()?)
    }

    /// Returns `true` if `domain == codomain` and `Û†Û = I` within `tol`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if `domain != codomain`, or
    /// [`CoreError::Math`] on overflow.
    pub fn is_unitary(&self, tol: Tolerance) -> CoreResult<bool> {
        ensure_endomorphism(self)?;
        Ok(self.matrix.is_unitary(tol)?)
    }

    /// Returns `||Û†Û - I||_F` (requires an endomorphism).
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if `domain != codomain`, or
    /// [`CoreError::Math`] on overflow.
    pub fn unitarity_deviation(&self) -> CoreResult<f64> {
        ensure_endomorphism(self)?;
        Ok(self.matrix.unitarity_deviation()?)
    }

    /// Returns `true` if domains, codomains, and all matrix entries match
    /// within `tol`.
    #[must_use]
    pub fn approx_eq(&self, other: &Self, tol: Tolerance) -> bool {
        self.domain == other.domain
            && self.codomain == other.codomain
            && self.matrix.approx_eq(&other.matrix, tol)
    }
}

impl LinearOperator for DenseOperator {
    fn domain(&self) -> &HilbertSpace {
        &self.domain
    }

    fn codomain(&self) -> &HilbertSpace {
        &self.codomain
    }

    fn apply_unnormalized(&self, state: &UnnormalizedState) -> CoreResult<UnnormalizedState> {
        ensure_same_space(&self.domain, state.space())?;
        let out_vec = self.matrix.matvec(state.as_vector())?;
        UnnormalizedState::from_vector(self.codomain.clone(), out_vec)
    }
}

/// A validated Hermitian (self-adjoint) operator `Â = Â†` acting on a single
/// Hilbert space.
///
/// Constructing a `HermitianOperator` verifies both `domain == codomain` and
/// Hermiticity within the supplied [`Tolerance`]. Downstream crates (such as
/// `Hamiltonian` in `qsim-operators`) build directly on this invariant.
#[derive(Debug, Clone, PartialEq)]
pub struct HermitianOperator {
    operator: DenseOperator,
    tolerance: Tolerance,
}

impl HermitianOperator {
    /// Wraps `operator` as a `HermitianOperator` after validating that it is an
    /// endomorphism satisfying `Â† = Â` within `tolerance`.
    ///
    /// # Errors
    ///
    /// - [`CoreError::HilbertSpaceMismatch`] if `domain != codomain`.
    /// - [`CoreError::NotHermitian`] if `Â† != Â` beyond `tolerance`.
    pub fn new(operator: DenseOperator, tolerance: Tolerance) -> CoreResult<Self> {
        ensure_endomorphism(&operator)?;
        if !operator.matrix().is_hermitian(tolerance)? {
            let max_deviation = operator.matrix().hermiticity_deviation()?;
            return Err(CoreError::NotHermitian {
                max_deviation,
                tolerance: tolerance.abs(),
            });
        }
        Ok(Self {
            operator,
            tolerance,
        })
    }

    /// Borrows the underlying [`DenseOperator`].
    #[must_use]
    pub const fn as_operator(&self) -> &DenseOperator {
        &self.operator
    }

    /// Consumes `self`, returning the underlying [`DenseOperator`].
    #[must_use]
    pub fn into_operator(self) -> DenseOperator {
        self.operator
    }

    /// Returns the Hilbert space on which this operator acts.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.operator.domain
    }

    /// Returns the Hermiticity validation tolerance associated with this operator.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }

    /// Computes the Hermitian eigendecomposition `Â = V diag(E) V†`.
    ///
    /// # Errors
    ///
    /// Propagates any [`MathError`](qsim_math::MathError) reported by
    /// [`DenseMatrix::hermitian_eigen`].
    pub fn eigensystem(&self) -> CoreResult<HermitianEigen> {
        Ok(self.operator.matrix().hermitian_eigen(self.tolerance)?)
    }

    /// Adds two Hermitian operators and re-validates Hermiticity under `tolerance`.
    ///
    /// Re-validating catches floating-point drift when summing many operators.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`], [`CoreError::NotHermitian`],
    /// or [`CoreError::Math`] on overflow.
    pub fn add(&self, other: &Self, tolerance: Tolerance) -> CoreResult<Self> {
        let sum = self.operator.add(&other.operator)?;
        Self::new(sum, tolerance)
    }

    /// Scales the Hermitian operator by a finite real factor `factor` and
    /// re-validates Hermiticity under `self.tolerance()`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Math`] (`NonFiniteScalar`) if `factor` or any
    /// scaled entry is non-finite, or [`CoreError::NotHermitian`] if rounding
    /// pushes the scaled operator outside `self.tolerance()`.
    pub fn scale_real(&self, factor: f64) -> CoreResult<Self> {
        let scaled = self.operator.scale(qsim_math::c64_real(factor))?;
        Self::new(scaled, self.tolerance)
    }

    /// Forms the tensor product `self ⊗ other` and re-validates Hermiticity
    /// under `tolerance`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceOverflow`], [`CoreError::NotHermitian`],
    /// or [`CoreError::Math`] on overflow.
    pub fn tensor_product(&self, other: &Self, tolerance: Tolerance) -> CoreResult<Self> {
        let prod = self.operator.tensor_product(&other.operator)?;
        Self::new(prod, tolerance)
    }
}

impl LinearOperator for HermitianOperator {
    fn domain(&self) -> &HilbertSpace {
        self.operator.domain()
    }

    fn codomain(&self) -> &HilbertSpace {
        self.operator.codomain()
    }

    fn apply_unnormalized(&self, state: &UnnormalizedState) -> CoreResult<UnnormalizedState> {
        self.operator.apply_unnormalized(state)
    }
}

impl Observable for HermitianOperator {
    fn space(&self) -> &HilbertSpace {
        self.operator.domain()
    }

    fn tolerance(&self) -> Tolerance {
        self.tolerance
    }
}

/// A validated unitary operator `Û†Û = I` acting on a single Hilbert space.
///
/// Unitary operators preserve inner products and quantum state norms.
/// [`Self::apply_state`] checks that norm preservation actually holds within
/// `self.tolerance()` rather than silently renormalizing.
#[derive(Debug, Clone, PartialEq)]
pub struct UnitaryOperator {
    operator: DenseOperator,
    tolerance: Tolerance,
}

impl UnitaryOperator {
    /// Wraps `operator` as a `UnitaryOperator` after validating that it is an
    /// endomorphism satisfying `Û†Û = I` within `tolerance`.
    ///
    /// # Errors
    ///
    /// - [`CoreError::HilbertSpaceMismatch`] if `domain != codomain`.
    /// - [`CoreError::NotUnitary`] if `Û†Û != I` beyond `tolerance`.
    /// - [`CoreError::Math`] on numeric overflow.
    pub fn new(operator: DenseOperator, tolerance: Tolerance) -> CoreResult<Self> {
        ensure_endomorphism(&operator)?;
        if !operator.matrix().is_unitary(tolerance)? {
            let frobenius_error = operator.matrix().unitarity_deviation()?;
            return Err(CoreError::NotUnitary {
                frobenius_error,
                tolerance: tolerance.abs(),
            });
        }
        Ok(Self {
            operator,
            tolerance,
        })
    }

    /// Borrows the underlying [`DenseOperator`].
    #[must_use]
    pub const fn as_operator(&self) -> &DenseOperator {
        &self.operator
    }

    /// Consumes `self`, returning the underlying [`DenseOperator`].
    #[must_use]
    pub fn into_operator(self) -> DenseOperator {
        self.operator
    }

    /// Returns the Hilbert space on which this unitary acts.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.operator.domain
    }

    /// Returns the unitarity validation tolerance associated with this operator.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }

    /// Returns the inverse (adjoint) unitary operator `Û† = Û^{-1}`.
    #[must_use]
    pub fn adjoint(&self) -> Self {
        Self {
            operator: self.operator.adjoint(),
            tolerance: self.tolerance,
        }
    }

    /// Composes two unitary operators as `self ∘ rhs` and re-validates
    /// unitarity under `tolerance`.
    ///
    /// Re-validation guards against cumulative drift across long operator
    /// products.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`], [`CoreError::NotUnitary`],
    /// or [`CoreError::Math`] on overflow.
    pub fn compose(&self, rhs: &Self, tolerance: Tolerance) -> CoreResult<Self> {
        let composed = self.operator.compose(&rhs.operator)?;
        Self::new(composed, tolerance)
    }

    /// Forms the tensor product `self ⊗ other` and re-validates unitarity under
    /// `tolerance`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceOverflow`], [`CoreError::NotUnitary`],
    /// or [`CoreError::Math`] on overflow.
    pub fn tensor_product(&self, other: &Self, tolerance: Tolerance) -> CoreResult<Self> {
        let prod = self.operator.tensor_product(&other.operator)?;
        Self::new(prod, tolerance)
    }

    /// Applies `Û` to a normalized [`StateVector`] and **verifies** (without
    /// silently renormalizing) that the resulting state remains normalized
    /// within `self.tolerance()`.
    ///
    /// # Errors
    ///
    /// - [`CoreError::HilbertSpaceMismatch`] if `state.space() != self.space()`.
    /// - [`CoreError::NotNormalized`] if floating-point drift causes
    ///   `|<Ûψ|Ûψ> - 1|` to exceed `self.tolerance()`.
    /// - [`CoreError::Math`] on numeric overflow.
    pub fn apply_state(&self, state: &StateVector) -> CoreResult<StateVector> {
        self.apply(state)?.try_into_state(self.tolerance)
    }
}

impl LinearOperator for UnitaryOperator {
    fn domain(&self) -> &HilbertSpace {
        self.operator.domain()
    }

    fn codomain(&self) -> &HilbertSpace {
        self.operator.codomain()
    }

    fn apply_unnormalized(&self, state: &UnnormalizedState) -> CoreResult<UnnormalizedState> {
        self.operator.apply_unnormalized(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qsim_math::{MatrixShape, c64, c64_real};

    fn hadamard(space: HilbertSpace) -> DenseOperator {
        let s = core::f64::consts::FRAC_1_SQRT_2;
        DenseOperator::from_row_major(
            space,
            vec![c64_real(s), c64_real(s), c64_real(s), c64_real(-s)],
        )
        .expect("valid")
    }

    #[test]
    fn dense_operator_rectangular_and_composition() {
        let h2 = HilbertSpace::new(2).expect("valid");
        let h3 = HilbertSpace::new(3).expect("valid");
        let as_f64 = |v: usize| f64::from(u32::try_from(v).expect("small test index"));
        let m = DenseMatrix::from_fn(MatrixShape::new(3, 2).expect("valid"), |r, c| {
            c64(as_f64(r + 1), as_f64(c))
        })
        .expect("valid");
        let op = DenseOperator::rectangular(h2.clone(), h3.clone(), m).expect("valid");
        assert!(!op.is_endomorphism());
        assert!(matches!(
            op.trace(),
            Err(CoreError::HilbertSpaceMismatch { .. })
        ));

        let adj = op.adjoint();
        assert_eq!(adj.domain(), &h3);
        assert_eq!(adj.codomain(), &h2);
        let gram = adj.compose(&op).expect("composable");
        assert!(gram.is_endomorphism());
        assert!(gram.is_hermitian(Tolerance::STRICT).expect("endomorphism"));

        assert!(matches!(
            op.compose(&op),
            Err(CoreError::HilbertSpaceMismatch { .. })
        ));
    }

    #[test]
    fn hermitian_operator_validation_and_algebra() {
        let q = HilbertSpace::qubits(1).expect("valid");
        let tol = Tolerance::DEFAULT;
        let h = HermitianOperator::new(hadamard(q.clone()), tol).expect("hermitian");
        assert_eq!(h.space(), &q);
        assert_eq!(h.tolerance(), tol);

        let eigen = h.eigensystem().expect("ok");
        assert!(tol.approx_eq_real(eigen.eigenvalues()[0], -1.0));
        assert!(tol.approx_eq_real(eigen.eigenvalues()[1], 1.0));

        let doubled = h.scale_real(2.0).expect("still hermitian");
        let sum = h.add(&h, tol).expect("still hermitian");
        assert!(doubled.as_operator().approx_eq(sum.as_operator(), tol));

        let hh = h.tensor_product(&h, tol).expect("still hermitian");
        assert_eq!(hh.space(), &HilbertSpace::qubits(2).expect("valid"));

        // Non-Hermitian operator must be rejected.
        let non_herm = DenseOperator::from_row_major(
            q,
            vec![c64_real(0.0), c64_real(1.0), c64_real(0.0), c64_real(0.0)],
        )
        .expect("valid");
        assert!(matches!(
            HermitianOperator::new(non_herm, tol),
            Err(CoreError::NotHermitian { .. })
        ));
    }

    #[test]
    fn unitary_operator_preserves_norm_and_inverts_via_adjoint() {
        let q = HilbertSpace::qubits(1).expect("valid");
        let tol = Tolerance::DEFAULT;
        let h = UnitaryOperator::new(hadamard(q.clone()), tol).expect("unitary");
        let ket0 = StateVector::basis(q.clone(), 0).expect("valid");

        let plus = h.apply_state(&ket0).expect("preserves norm");
        assert!(tol.approx_eq_real(plus.basis_probability(0).expect("ok"), 0.5));
        assert!(tol.approx_eq_real(plus.basis_probability(1).expect("ok"), 0.5));

        let roundtrip = h.adjoint().apply_state(&plus).expect("preserves norm");
        assert!(roundtrip.approx_eq(&ket0, tol));

        let hh = h.compose(&h, tol).expect("unitary");
        let id = DenseOperator::identity(q.clone()).expect("valid");
        assert!(hh.as_operator().approx_eq(&id, tol));

        let h2 = h.tensor_product(&h, tol).expect("unitary");
        assert_eq!(h2.space(), &HilbertSpace::qubits(2).expect("valid"));

        // Non-unitary operator must be rejected.
        let two_id = DenseOperator::identity(q)
            .expect("valid")
            .scale(c64_real(2.0))
            .expect("valid");
        assert!(matches!(
            UnitaryOperator::new(two_id, tol),
            Err(CoreError::NotUnitary { .. })
        ));
    }
}
