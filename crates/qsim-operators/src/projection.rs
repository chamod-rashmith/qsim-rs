//! Orthogonal projection operators for quantum measurements and subspaces.
//!
//! An orthogonal projector `P̂` on a Hilbert space `H` is a linear operator
//! satisfying both:
//!
//! - **Hermiticity:** `P̂† = P̂`
//! - **Idempotency:** `P̂^2 = P̂`
//!
//! For any normalized state `|ψ>`, the Born probability of projecting onto the
//! image subspace of `P̂` is `p = <ψ|P̂|ψ> = ||P̂|ψ>||^2 ∈ [0, 1]`, and the
//! post-measurement collapsed state (when `p > 0`) is `P̂|ψ> / sqrt(p)`.
//!
//! Consistent with QSim-RS's explicit normalization policy, [`ProjectionOperator::project`]
//! returns an [`UnnormalizedState`]; use [`ProjectionOperator::project_and_normalize`]
//! when normalized collapse is explicitly requested.

use qsim_core::{
    DenseOperator, HermitianOperator, HilbertSpace, LinearOperator, Observable, StateVector,
    UnnormalizedState,
};
use qsim_math::{MatrixShape, Tolerance};

use crate::error::{OperatorError, OperatorResult};
use crate::spin::identity;

/// A validated orthogonal projection operator satisfying `P̂† = P̂` and `P̂^2 = P̂`.
///
/// # Examples
///
/// ```
/// use qsim_core::{HilbertSpace, StateVector, Tolerance};
/// use qsim_operators::ProjectionOperator;
///
/// let q = HilbertSpace::qubits(1)?;
/// let p0 = ProjectionOperator::basis(q.clone(), 0)?;
/// let plus = StateVector::from_amplitudes_normalized(
///     q.clone(),
///     vec![qsim_math::c64_real(1.0), qsim_math::c64_real(1.0)],
///     Tolerance::DEFAULT,
/// )?;
/// let (prob, collapsed) = p0.project_and_normalize(&plus, Tolerance::DEFAULT)?;
/// assert!((prob - 0.5).abs() < 1e-14);
/// assert!(collapsed.approx_eq(&StateVector::basis(q, 0)?, Tolerance::DEFAULT));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectionOperator {
    operator: HermitianOperator,
}

impl ProjectionOperator {
    /// Wraps `operator` as an orthogonal projector after verifying both
    /// Hermiticity (`P̂† = P̂`) and idempotency (`P̂^2 = P̂`) within `tolerance`.
    ///
    /// # Errors
    ///
    /// - [`OperatorError::Core`] if `operator` is non-square or non-Hermitian.
    /// - [`OperatorError::NotProjector`] if `P̂^2 != P̂` beyond `tolerance`.
    pub fn new(operator: DenseOperator, tolerance: Tolerance) -> OperatorResult<Self> {
        let hermitian = HermitianOperator::new(operator, tolerance)?;
        let op = hermitian.as_operator();
        let p_sq = op.compose(op)?;
        if !p_sq.approx_eq(op, tolerance) {
            let idempotency_error = p_sq.matrix().sub(op.matrix())?.frobenius_norm();
            return Err(OperatorError::NotProjector {
                idempotency_error,
                tolerance: tolerance.abs(),
            });
        }
        Ok(Self {
            operator: hermitian,
        })
    }

    /// Constructs the rank-1 projector `P̂ = |ψ><ψ|` from a normalized state
    /// vector.
    ///
    /// Matrix elements are `P_{ij} = ψ_i * conj(ψ_j)`.
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::new`] or outer-product
    /// overflow.
    pub fn from_state(state: &StateVector, tolerance: Tolerance) -> OperatorResult<Self> {
        let dim = state.dim();
        let shape = MatrixShape::square(dim)?;
        let amps = state.amplitudes();
        let mut data = Vec::with_capacity(shape.len());
        for &row_amp in amps {
            for &col_amp in amps {
                data.push(row_amp * col_amp.conj());
            }
        }
        let op = DenseOperator::from_row_major(state.space().clone(), data)?;
        Self::new(op, tolerance)
    }

    /// Constructs the rank-1 computational basis projector `|index><index|`.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::Core`] if `index >= space.dim()`.
    pub fn basis(space: HilbertSpace, index: usize) -> OperatorResult<Self> {
        let state = StateVector::basis(space, index)?;
        Self::from_state(&state, Tolerance::STRICT)
    }

    /// Constructs the orthogonal projector `P̂ = sum_k |ψ_k><ψ_k|` onto the
    /// subspace spanned by an orthonormal set of states.
    ///
    /// Non-orthonormal inputs fail idempotency validation automatically with
    /// [`OperatorError::NotProjector`].
    ///
    /// # Errors
    ///
    /// - [`OperatorError::EmptyTermList`] if `basis_states` is empty.
    /// - [`OperatorError::Core`] if states belong to different Hilbert spaces.
    /// - [`OperatorError::NotProjector`] if the states are not mutually
    ///   orthonormal within `tolerance`.
    pub fn subspace(basis_states: &[StateVector], tolerance: Tolerance) -> OperatorResult<Self> {
        let (first, rest) = basis_states
            .split_first()
            .ok_or(OperatorError::EmptyTermList)?;
        let mut acc = Self::from_state(first, tolerance)?.operator.into_operator();
        for state in rest {
            let term = Self::from_state(state, tolerance)?.operator.into_operator();
            acc = acc.add(&term)?;
        }
        Self::new(acc, tolerance)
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

    /// Returns the Hilbert space on which this projector acts.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        self.operator.space()
    }

    /// Returns the tolerance used to validate Hermiticity and idempotency.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.operator.tolerance()
    }

    /// Returns the orthogonal complement projector `Q̂ = I - P̂`.
    ///
    /// Satisfies `P̂ + Q̂ = I` and `P̂ Q̂ = Q̂ P̂ = 0`.
    ///
    /// # Errors
    ///
    /// Propagates errors from identity construction or projector validation.
    pub fn complement(&self) -> OperatorResult<Self> {
        let id = identity(self.space().clone())?;
        let comp = id.as_operator().sub(self.as_operator())?;
        Self::new(comp, self.tolerance())
    }

    /// Returns the rank (projected subspace dimension) `Tr(P̂)`.
    ///
    /// # Errors
    ///
    /// Returns [`OperatorError::NotProjector`] if the trace deviates from an
    /// integer in `0..=dim` beyond `self.tolerance()`, or propagates trace
    /// errors.
    pub fn rank(&self) -> OperatorResult<usize> {
        let trace = self.as_operator().trace()?;
        let tol = self.tolerance();
        if !tol.is_zero_real(trace.im) {
            return Err(OperatorError::NotProjector {
                idempotency_error: trace.im.abs(),
                tolerance: tol.abs(),
            });
        }
        // Match against exact integers in 0..=dim to avoid lossy float-to-int
        // casts and reject corrupted non-integer traces cleanly.
        for candidate in 0..=self.space().dim() {
            let as_u32 = u32::try_from(candidate).map_err(|_| OperatorError::NotProjector {
                idempotency_error: f64::INFINITY,
                tolerance: tol.abs(),
            })?;
            if tol.approx_eq_real(trace.re, f64::from(as_u32)) {
                return Ok(candidate);
            }
        }
        Err(OperatorError::NotProjector {
            idempotency_error: (trace.re - trace.re.round()).abs(),
            tolerance: tol.abs(),
        })
    }

    /// Returns the Born measurement probability `p = <ψ|P̂|ψ>`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Observable::expectation_value`].
    pub fn probability(&self, state: &StateVector) -> OperatorResult<f64> {
        Ok(self.expectation_value(state)?)
    }

    /// Applies `P̂` to `state`, returning the unnormalized projected vector
    /// `P̂|ψ>`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`LinearOperator::apply`].
    pub fn project(&self, state: &StateVector) -> OperatorResult<UnnormalizedState> {
        Ok(self.apply(state)?)
    }

    /// Projects `state` onto the subspace, returning `(probability, collapsed)`
    /// where `collapsed = P̂|ψ> / ||P̂|ψ>||_2`.
    ///
    /// # Errors
    ///
    /// - [`OperatorError::Core`] if `state` belongs to a different space or if
    ///   the projected probability is near zero (`||P̂|ψ>||_2 <= tol.abs()`).
    pub fn project_and_normalize(
        &self,
        state: &StateVector,
        tol: Tolerance,
    ) -> OperatorResult<(f64, StateVector)> {
        let projected = self.project(state)?;
        let prob = projected.norm_sq();
        let collapsed = projected.normalize(tol)?;
        Ok((prob, collapsed))
    }
}

impl LinearOperator for ProjectionOperator {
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

impl Observable for ProjectionOperator {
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
    use crate::spin::pauli_z;
    use qsim_math::c64_real;

    #[test]
    fn basis_complement_and_collapse() {
        let q = HilbertSpace::qubits(1).expect("valid");
        let tol = Tolerance::DEFAULT;
        let p0 = ProjectionOperator::basis(q.clone(), 0).expect("valid");
        let p1 = p0.complement().expect("valid");

        assert_eq!(p0.rank().expect("ok"), 1);
        assert_eq!(p1.rank().expect("ok"), 1);
        // P0 * P1 = 0
        let prod = p0.as_operator().compose(p1.as_operator()).expect("valid");
        assert!(prod.approx_eq(&DenseOperator::zeros(q.clone()).expect("valid"), tol));

        let plus = StateVector::from_amplitudes_normalized(
            q.clone(),
            vec![c64_real(1.0), c64_real(1.0)],
            tol,
        )
        .expect("valid");
        assert!(tol.approx_eq_real(p0.probability(&plus).expect("ok"), 0.5));
        let (probability, collapsed) = p0.project_and_normalize(&plus, tol).expect("ok");
        assert!(tol.approx_eq_real(probability, 0.5));
        assert!(collapsed.approx_eq(&StateVector::basis(q.clone(), 0).expect("ok"), tol));

        // Orthogonal state cannot be normalized after projection.
        let ket1 = StateVector::basis(q, 1).expect("ok");
        assert!(p0.project_and_normalize(&ket1, tol).is_err());
    }

    #[test]
    fn subspace_projector_and_rejections() {
        let h3 = HilbertSpace::new(3).expect("valid");
        let tol = Tolerance::DEFAULT;
        let e0 = StateVector::basis(h3.clone(), 0).expect("valid");
        let e2 = StateVector::basis(h3.clone(), 2).expect("valid");
        let p_sub = ProjectionOperator::subspace(&[e0.clone(), e2], tol).expect("valid");
        assert_eq!(p_sub.rank().expect("ok"), 2);

        // Non-orthogonal states fail idempotency.
        let plus = StateVector::from_amplitudes_normalized(
            h3.clone(),
            vec![c64_real(1.0), c64_real(0.0), c64_real(1.0)],
            tol,
        )
        .expect("valid");
        assert!(matches!(
            ProjectionOperator::subspace(&[e0, plus], tol),
            Err(OperatorError::NotProjector { .. })
        ));

        // Empty slice fails explicitly.
        assert!(matches!(
            ProjectionOperator::subspace(&[], tol),
            Err(OperatorError::EmptyTermList)
        ));

        // σ_z is Hermitian and unitary, NOT a projector (σ_z^2 = I != σ_z).
        let sz = pauli_z().expect("valid").into_operator();
        assert!(matches!(
            ProjectionOperator::new(sz, tol),
            Err(OperatorError::NotProjector { .. })
        ));
    }
}
