//! Pure quantum state vectors and unnormalized intermediate vectors.
//!
//! QSim-RS enforces a strict type-level
//! distinction between:
//!
//! - [`StateVector`]: a valid, normalized pure quantum state satisfying
//!   `<ψ|ψ> = 1` within a configured [`Tolerance`].
//! - [`UnnormalizedState`]: a finite vector in a [`HilbertSpace`] with
//!   arbitrary norm (produced by vector addition, scalar multiplication, or
//!   applying a general [`LinearOperator`](crate::LinearOperator)).
//!
//! **Silent normalization is prohibited.** Converting an [`UnnormalizedState`]
//! into a [`StateVector`] requires an explicit choice:
//!
//! - [`UnnormalizedState::try_into_state`]: asserts unit norm without modifying
//!   amplitudes.
//! - [`UnnormalizedState::normalize`]: explicitly rescales by `1 / ||ψ||_2`.

use qsim_math::{Complex64, DenseVector, Tolerance, norm_sq_c64};

use crate::error::{CoreError, CoreResult};
use crate::space::HilbertSpace;

/// Validates that `vec_len == space.dim()`.
fn ensure_space_dim(space: &HilbertSpace, vec_len: usize) -> CoreResult<()> {
    if vec_len != space.dim() {
        return Err(CoreError::DimensionMismatch {
            expected: space.dim(),
            actual: vec_len,
        });
    }
    Ok(())
}

/// Validates that `lhs == rhs` as [`HilbertSpace`] values (including subsystem
/// factorization).
pub(crate) fn ensure_same_space(expected: &HilbertSpace, actual: &HilbertSpace) -> CoreResult<()> {
    if expected != actual {
        return Err(CoreError::HilbertSpaceMismatch {
            expected: expected.clone(),
            actual: actual.clone(),
        });
    }
    Ok(())
}

/// A finite ket vector in a [`HilbertSpace`] with **no** unit-norm guarantee.
///
/// Returned by linear combinations (`add`, `sub`, `scale`) and general operator
/// application (`A |ψ>`). Call [`Self::normalize`] or [`Self::try_into_state`]
/// explicitly to obtain a validated [`StateVector`].
#[derive(Debug, Clone, PartialEq)]
pub struct UnnormalizedState {
    space: HilbertSpace,
    vector: DenseVector,
}

impl UnnormalizedState {
    /// Creates an `UnnormalizedState` from raw complex amplitudes.
    ///
    /// # Errors
    ///
    /// - [`CoreError::Math`] (`EmptyVector` or `NonFiniteScalar`) if the slice
    ///   is empty or contains `NaN`/`±Inf`.
    /// - [`CoreError::DimensionMismatch`] if `amplitudes.len() != space.dim()`.
    pub fn new(space: HilbertSpace, amplitudes: Vec<Complex64>) -> CoreResult<Self> {
        let vector = DenseVector::new(amplitudes)?;
        Self::from_vector(space, vector)
    }

    /// Creates an `UnnormalizedState` wrapping an existing [`DenseVector`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::DimensionMismatch`] if `vector.len() != space.dim()`.
    pub fn from_vector(space: HilbertSpace, vector: DenseVector) -> CoreResult<Self> {
        ensure_space_dim(&space, vector.len())?;
        Ok(Self { space, vector })
    }

    /// Copies a normalized [`StateVector`] into an `UnnormalizedState` for
    /// linear-combination arithmetic.
    #[must_use]
    pub fn from_state(state: &StateVector) -> Self {
        Self {
            space: state.space.clone(),
            vector: state.vector.clone(),
        }
    }

    /// Returns the [`HilbertSpace`] this vector belongs to.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.space
    }

    /// Returns the total dimension of the Hilbert space.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.space.dim()
    }

    /// Returns an immutable slice of complex amplitudes.
    #[must_use]
    pub fn amplitudes(&self) -> &[Complex64] {
        self.vector.as_slice()
    }

    /// Returns a reference to the underlying [`DenseVector`].
    #[must_use]
    pub const fn as_vector(&self) -> &DenseVector {
        &self.vector
    }

    /// Returns the squared norm `<self|self>`.
    #[must_use]
    pub fn norm_sq(&self) -> f64 {
        self.vector.norm_sq()
    }

    /// Returns the Euclidean norm `sqrt(<self|self>)` (overflow/underflow-safe).
    #[must_use]
    pub fn norm(&self) -> f64 {
        self.vector.norm()
    }

    /// Computes the physics-convention inner product `<self|other>`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if the states belong to
    /// different spaces, or [`CoreError::Math`] on numeric overflow.
    pub fn inner_product(&self, other: &Self) -> CoreResult<Complex64> {
        ensure_same_space(&self.space, &other.space)?;
        Ok(self.vector.inner_product(&other.vector)?)
    }

    /// Returns `factor * self`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Math`] (`NonFiniteScalar`) if `factor` or any
    /// scaled amplitude is non-finite.
    pub fn scale(&self, factor: Complex64) -> CoreResult<Self> {
        Ok(Self {
            space: self.space.clone(),
            vector: self.vector.scale(factor)?,
        })
    }

    /// Computes the vector sum `self + other`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if spaces differ, or
    /// [`CoreError::Math`] on overflow.
    pub fn add(&self, other: &Self) -> CoreResult<Self> {
        ensure_same_space(&self.space, &other.space)?;
        Ok(Self {
            space: self.space.clone(),
            vector: self.vector.add(&other.vector)?,
        })
    }

    /// Computes the vector difference `self - other`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if spaces differ, or
    /// [`CoreError::Math`] on overflow.
    pub fn sub(&self, other: &Self) -> CoreResult<Self> {
        ensure_same_space(&self.space, &other.space)?;
        Ok(Self {
            space: self.space.clone(),
            vector: self.vector.sub(&other.vector)?,
        })
    }

    /// Forms the tensor product `self ⊗ other` using MSB-first ordering.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceOverflow`] if the combined space
    /// overflows `usize`, or [`CoreError::Math`] if products overflow `f64`.
    pub fn tensor_product(&self, other: &Self) -> CoreResult<Self> {
        let space = self.space.tensor_product(&other.space)?;
        let vector = self.vector.kronecker(&other.vector)?;
        Ok(Self { space, vector })
    }

    /// Converts `self` into a [`StateVector`] **without** modifying any
    /// amplitudes, verifying that `<self|self> ≈ 1` within `tol`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::NotNormalized`] if `norm_sq` is not approximately
    /// `1.0` under `tol`.
    pub fn try_into_state(self, tol: Tolerance) -> CoreResult<StateVector> {
        let norm_sq = self.vector.norm_sq();
        if !tol.approx_eq_real(norm_sq, 1.0) {
            return Err(CoreError::NotNormalized {
                norm_sq,
                tolerance: tol.abs(),
            });
        }
        Ok(StateVector {
            space: self.space,
            vector: self.vector,
        })
    }

    /// Explicitly normalizes `self` to unit norm (`self / ||self||_2`) and
    /// returns the resulting [`StateVector`].
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Math`] (`ZeroNorm`) if `||self||_2 <= tol.abs()` or
    /// is non-finite.
    pub fn normalize(self, tol: Tolerance) -> CoreResult<StateVector> {
        let vector = self.vector.try_normalize(tol)?;
        Ok(StateVector {
            space: self.space,
            vector,
        })
    }
}

/// A validated, normalized pure quantum state `|ψ>` in a [`HilbertSpace`].
///
/// # Invariants
///
/// - All amplitudes are finite [`Complex64`] values.
/// - `amplitudes.len() == space.dim()`.
/// - `<ψ|ψ> ≈ 1.0` within the [`Tolerance`] supplied at construction or
///   explicit normalization.
///
/// # Examples
///
/// ```
/// use qsim_core::{HilbertSpace, StateVector, Tolerance};
/// use qsim_math::c64_real;
///
/// let space = HilbertSpace::qubits(1)?;
/// let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
/// let plus = StateVector::new(
///     space,
///     vec![c64_real(inv_sqrt2), c64_real(inv_sqrt2)],
///     Tolerance::DEFAULT,
/// )?;
/// assert!((plus.basis_probability(0)? - 0.5).abs() < 1e-14);
/// # Ok::<(), qsim_core::CoreError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct StateVector {
    space: HilbertSpace,
    vector: DenseVector,
}

impl StateVector {
    /// Creates a `StateVector` after validating finiteness, dimension, and
    /// normalization (`<ψ|ψ> ≈ 1` within `tol`).
    ///
    /// **Does not** silently normalize the input amplitudes.
    ///
    /// # Errors
    ///
    /// - [`CoreError::Math`] if `amplitudes` is empty or contains non-finite
    ///   values.
    /// - [`CoreError::DimensionMismatch`] if `amplitudes.len() != space.dim()`.
    /// - [`CoreError::NotNormalized`] if `<ψ|ψ>` deviates from `1.0` beyond
    ///   `tol`.
    pub fn new(
        space: HilbertSpace,
        amplitudes: Vec<Complex64>,
        tol: Tolerance,
    ) -> CoreResult<Self> {
        let vector = DenseVector::new(amplitudes)?;
        Self::from_vector(space, vector, tol)
    }

    /// Creates a `StateVector` from a [`DenseVector`], verifying matching
    /// dimension and unit norm without normalizing.
    ///
    /// # Errors
    ///
    /// - [`CoreError::DimensionMismatch`] if `vector.len() != space.dim()`.
    /// - [`CoreError::NotNormalized`] if `<ψ|ψ>` deviates from `1.0` beyond
    ///   `tol`.
    pub fn from_vector(
        space: HilbertSpace,
        vector: DenseVector,
        tol: Tolerance,
    ) -> CoreResult<Self> {
        UnnormalizedState::from_vector(space, vector)?.try_into_state(tol)
    }

    /// Convenience constructor that **explicitly** normalizes `amplitudes`
    /// before constructing a `StateVector`.
    ///
    /// Prefer [`Self::new`] when inputs are expected to be normalized already
    /// (for example when checking invariants or loading validated data).
    ///
    /// # Errors
    ///
    /// - [`CoreError::Math`] (`EmptyVector`, `NonFiniteScalar`, or `ZeroNorm`).
    /// - [`CoreError::DimensionMismatch`] if `amplitudes.len() != space.dim()`.
    pub fn from_amplitudes_normalized(
        space: HilbertSpace,
        amplitudes: Vec<Complex64>,
        tol: Tolerance,
    ) -> CoreResult<Self> {
        UnnormalizedState::new(space, amplitudes)?.normalize(tol)
    }

    /// Constructs the normalized computational basis state `|index>` in `space`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::BasisIndexOutOfBounds`] if `index >= space.dim()`.
    pub fn basis(space: HilbertSpace, index: usize) -> CoreResult<Self> {
        if index >= space.dim() {
            return Err(CoreError::BasisIndexOutOfBounds {
                index,
                dim: space.dim(),
            });
        }
        let vector = DenseVector::basis(space.dim(), index)?;
        Ok(Self { space, vector })
    }

    /// Returns the [`HilbertSpace`] this state belongs to.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.space
    }

    /// Returns the Hilbert space dimension `N`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.space.dim()
    }

    /// Returns an immutable slice of state amplitudes `[c_0, ..., c_{N-1}]`.
    #[must_use]
    pub fn amplitudes(&self) -> &[Complex64] {
        self.vector.as_slice()
    }

    /// Returns a reference to the underlying [`DenseVector`].
    #[must_use]
    pub const fn as_vector(&self) -> &DenseVector {
        &self.vector
    }

    /// Returns the squared norm `<ψ|ψ>` (nominally `1.0` within construction
    /// tolerance).
    #[must_use]
    pub fn norm_sq(&self) -> f64 {
        self.vector.norm_sq()
    }

    /// Returns the Euclidean norm `||ψ||_2` (nominally `1.0` within
    /// construction tolerance).
    #[must_use]
    pub fn norm(&self) -> f64 {
        self.vector.norm()
    }

    /// Computes the physics-convention inner product `<self|other>`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if spaces differ, or
    /// [`CoreError::Math`] on numeric overflow.
    pub fn inner_product(&self, other: &Self) -> CoreResult<Complex64> {
        ensure_same_space(&self.space, &other.space)?;
        Ok(self.vector.inner_product(&other.vector)?)
    }

    /// Computes the Born transition / overlap probability `|<self|other>|^2`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceMismatch`] if spaces differ, or
    /// [`CoreError::Math`] on numeric overflow.
    pub fn overlap_probability(&self, other: &Self) -> CoreResult<f64> {
        let overlap = self.inner_product(other)?;
        Ok(norm_sq_c64(overlap))
    }

    /// Returns the computational-basis Born measurement probabilities
    /// `P_i = |c_i|^2` for all `i in 0..dim`.
    #[must_use]
    pub fn probabilities(&self) -> Vec<f64> {
        self.vector
            .as_slice()
            .iter()
            .copied()
            .map(norm_sq_c64)
            .collect()
    }

    /// Returns the computational-basis Born probability `P_index = |c_index|^2`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::BasisIndexOutOfBounds`] if `index >= self.dim()`.
    pub fn basis_probability(&self, index: usize) -> CoreResult<f64> {
        let amp =
            self.vector
                .as_slice()
                .get(index)
                .copied()
                .ok_or(CoreError::BasisIndexOutOfBounds {
                    index,
                    dim: self.dim(),
                })?;
        Ok(norm_sq_c64(amp))
    }

    /// Forms the product state `self ⊗ other` (which preserves unit norm up to
    /// floating-point rounding).
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceOverflow`] if the composite dimension
    /// overflows `usize`, or [`CoreError::Math`] if products overflow `f64`.
    pub fn tensor_product(&self, other: &Self) -> CoreResult<Self> {
        let space = self.space.tensor_product(&other.space)?;
        let vector = self.vector.kronecker(&other.vector)?;
        Ok(Self { space, vector })
    }

    /// Converts a borrow of `self` into an [`UnnormalizedState`] for arithmetic
    /// operations that may break normalization.
    #[must_use]
    pub fn to_unnormalized(&self) -> UnnormalizedState {
        UnnormalizedState::from_state(self)
    }

    /// Compares two states strictly (including global phase) within `tol`.
    ///
    /// Returns `false` if their [`HilbertSpace`] values differ.
    #[must_use]
    pub fn approx_eq(&self, other: &Self, tol: Tolerance) -> bool {
        self.space == other.space && self.vector.approx_eq(&other.vector, tol)
    }

    /// Compares two normalized quantum states up to an unobservable global
    /// phase `e^{iθ}`, i.e. checks `|<self|other>| ≈ 1.0` within `tol`.
    ///
    /// Returns `false` if their [`HilbertSpace`] values differ or if the inner
    /// product overflows.
    #[must_use]
    pub fn approx_eq_up_to_global_phase(&self, other: &Self, tol: Tolerance) -> bool {
        if self.space != other.space {
            return false;
        }
        let Ok(overlap) = self.vector.inner_product(&other.vector) else {
            return false;
        };
        // Use `hypot` on the complex overlap magnitude rather than `norm_sq` so
        // phase comparisons match Tolerance's Euclidean distance convention.
        tol.approx_eq_real(overlap.re.hypot(overlap.im), 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qsim_math::{c64, c64_imag, c64_real};

    #[test]
    fn enforces_explicit_normalization_without_silent_scaling() {
        let h2 = HilbertSpace::qubits(1).expect("valid");
        let tol = Tolerance::DEFAULT;

        // Non-unit vector must be rejected by StateVector::new.
        let err = StateVector::new(h2.clone(), vec![c64_real(1.0), c64_real(1.0)], tol)
            .expect_err("must reject unnormalized state");
        assert!(matches!(err, CoreError::NotNormalized { .. }));

        // Explicit normalizing constructor succeeds.
        let plus = StateVector::from_amplitudes_normalized(
            h2.clone(),
            vec![c64_real(1.0), c64_real(1.0)],
            tol,
        )
        .expect("explicit normalize");
        assert!(tol.approx_eq_real(plus.norm_sq(), 1.0));
        assert!(tol.approx_eq_real(plus.basis_probability(0).expect("ok"), 0.5));
        assert!(tol.approx_eq_real(plus.basis_probability(1).expect("ok"), 0.5));
        assert!(plus.basis_probability(2).is_err());

        // Probabilities sum to 1.
        let prob_sum: f64 = plus.probabilities().into_iter().sum();
        assert!(Tolerance::STRICT.approx_eq_real(prob_sum, 1.0));
    }

    #[test]
    fn unnormalized_state_arithmetic_and_explicit_transitions() {
        let h2 = HilbertSpace::qubits(1).expect("valid");
        let ket0 = StateVector::basis(h2.clone(), 0).expect("valid");
        let ket1 = StateVector::basis(h2.clone(), 1).expect("valid");

        // |0> + i|1> has norm sqrt(2), so try_into_state rejects while normalize succeeds.
        let raw = ket0
            .to_unnormalized()
            .add(&ket1.to_unnormalized().scale(c64_imag(1.0)).expect("ok"))
            .expect("ok");
        assert!(Tolerance::STRICT.approx_eq_real(raw.norm_sq(), 2.0));
        assert!(matches!(
            raw.clone().try_into_state(Tolerance::DEFAULT),
            Err(CoreError::NotNormalized { .. })
        ));

        let plus_i = raw.normalize(Tolerance::DEFAULT).expect("ok");
        assert!(Tolerance::STRICT.approx_eq_real(plus_i.norm(), 1.0));
        assert!(
            Tolerance::STRICT.approx_eq_real(plus_i.overlap_probability(&ket0).expect("ok"), 0.5)
        );
    }

    #[test]
    fn global_phase_and_space_mismatch_checks() {
        let q1 = HilbertSpace::qubits(1).expect("valid");
        let h3 = HilbertSpace::new(3).expect("valid");
        let ket0 = StateVector::basis(q1.clone(), 0).expect("valid");
        let i_ket0 = StateVector::new(q1, vec![c64(0.0, 1.0), c64_real(0.0)], Tolerance::DEFAULT)
            .expect("valid");
        let other_space_ket0 = StateVector::basis(h3, 0).expect("valid");

        assert!(!ket0.approx_eq(&i_ket0, Tolerance::DEFAULT));
        assert!(ket0.approx_eq_up_to_global_phase(&i_ket0, Tolerance::DEFAULT));
        assert!(!ket0.approx_eq_up_to_global_phase(&other_space_ket0, Tolerance::DEFAULT));
        assert!(matches!(
            ket0.inner_product(&other_space_ket0),
            Err(CoreError::HilbertSpaceMismatch { .. })
        ));
    }

    #[test]
    fn tensor_product_and_basis_bounds() {
        let q1 = HilbertSpace::qubits(1).expect("valid");
        let ket1 = StateVector::basis(q1.clone(), 1).expect("valid");
        let ket0 = StateVector::basis(q1.clone(), 0).expect("valid");
        // |1> ⊗ |0> = |10> = index 2 in H(2 ⊗ 2)
        let product = ket1.tensor_product(&ket0).expect("valid");
        assert_eq!(product.space(), &HilbertSpace::qubits(2).expect("valid"));
        assert_eq!(product.basis_probability(2).expect("ok"), 1.0);
        assert!(matches!(
            StateVector::basis(q1, 2),
            Err(CoreError::BasisIndexOutOfBounds { index: 2, dim: 2 })
        ));
    }
}
