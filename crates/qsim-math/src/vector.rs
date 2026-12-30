//! Dense complex column vectors with finite-entry guarantees.
//!
//! [`DenseVector`] is the backend-independent linear-algebra vector used by
//! `qsim-core` to back quantum state vectors. It carries **no** physics
//! semantics (such as Hilbert-space labels or unit-norm constraints); those
//! live in `qsim-core`.
//!
//! # Inner Product Convention
//!
//! [`DenseVector::inner_product`] follows the physics (Dirac bra-ket)
//! convention, **conjugate-linear in the first argument** and linear in the
//! second:
//!
//! ```text
//! <self | other> = sum_{i=0}^{n-1} conj(self[i]) * other[i]
//! ```
//!
//! # Numerical Stability
//!
//! Euclidean norms ([`DenseVector::norm`]) and distances
//! ([`DenseVector::l2_distance`]) use max-magnitude scaling so that vectors
//! with entries around `1e200` or `1e-200` do not overflow to `inf` or
//! underflow to `0.0` during intermediate squaring.

use core::mem::size_of;

use crate::complex::{Complex64, c64_real, is_finite_c64, norm_sq_c64};
use crate::error::{MathError, MathResult};
use crate::tolerance::Tolerance;

/// A non-empty dense vector of finite [`Complex64`] entries.
///
/// # Invariants
///
/// - `self.len() >= 1` (enforced by all constructors).
/// - Every entry satisfies [`is_finite_c64`].
///
/// # Examples
///
/// ```
/// use qsim_math::{c64, DenseVector, Tolerance};
///
/// let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
/// let v = DenseVector::new(vec![c64(inv_sqrt2, 0.0), c64(0.0, inv_sqrt2)])?;
/// assert!(Tolerance::STRICT.approx_eq_real(v.norm(), 1.0));
/// # Ok::<(), qsim_math::MathError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct DenseVector {
    data: Vec<Complex64>,
}

impl DenseVector {
    /// Creates a `DenseVector` from an owned `Vec<Complex64>`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::EmptyVector`] if `data` is empty, or
    /// [`MathError::NonFiniteScalar`] if any element contains `NaN` or `±Inf`.
    pub fn new(data: Vec<Complex64>) -> MathResult<Self> {
        if data.is_empty() {
            return Err(MathError::EmptyVector);
        }
        if !data.iter().copied().all(is_finite_c64) {
            return Err(MathError::NonFiniteScalar);
        }
        Ok(Self { data })
    }

    /// Creates a `DenseVector` by cloning entries from a slice.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::EmptyVector`] if `slice` is empty, or
    /// [`MathError::NonFiniteScalar`] if any element is non-finite.
    pub fn from_slice(slice: &[Complex64]) -> MathResult<Self> {
        Self::new(slice.to_vec())
    }

    /// Creates a zero-initialized `DenseVector` of length `len`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::EmptyVector`] if `len == 0`.
    pub fn zeros(len: usize) -> MathResult<Self> {
        if len == 0 {
            return Err(MathError::EmptyVector);
        }
        Ok(Self {
            data: vec![c64_real(0.0); len],
        })
    }

    /// Creates the standard basis vector `e_index` with `1.0 + 0.0i` at `index`
    /// and `0.0` everywhere else.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::EmptyVector`] if `len == 0`, or
    /// [`MathError::IndexOutOfBounds`] if `index >= len`.
    pub fn basis(len: usize, index: usize) -> MathResult<Self> {
        if len == 0 {
            return Err(MathError::EmptyVector);
        }
        if index >= len {
            return Err(MathError::IndexOutOfBounds { index, len });
        }
        let mut data = vec![c64_real(0.0); len];
        data[index] = c64_real(1.0);
        Ok(Self { data })
    }

    /// Creates a `DenseVector` of length `len` by evaluating `f(i)` for each
    /// index `0..len`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::EmptyVector`] if `len == 0`, or
    /// [`MathError::NonFiniteScalar`] if `f` produces any non-finite value.
    pub fn from_fn(len: usize, mut f: impl FnMut(usize) -> Complex64) -> MathResult<Self> {
        if len == 0 {
            return Err(MathError::EmptyVector);
        }
        let mut data = Vec::with_capacity(len);
        for i in 0..len {
            let value = f(i);
            if !is_finite_c64(value) {
                return Err(MathError::NonFiniteScalar);
            }
            data.push(value);
        }
        Ok(Self { data })
    }

    /// Returns the number of entries in this vector (`>= 1`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Always returns `false` because empty vectors cannot be constructed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Returns an immutable view over the underlying complex entries.
    #[must_use]
    pub fn as_slice(&self) -> &[Complex64] {
        &self.data
    }

    /// Returns the element at `index`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::IndexOutOfBounds`] if `index >= self.len()`.
    pub fn get(&self, index: usize) -> MathResult<Complex64> {
        self.data
            .get(index)
            .copied()
            .ok_or(MathError::IndexOutOfBounds {
                index,
                len: self.data.len(),
            })
    }

    /// Returns the dense buffer footprint in bytes, or `None` on `usize`
    /// overflow.
    #[must_use]
    pub fn checked_bytes(&self) -> Option<usize> {
        self.data.len().checked_mul(size_of::<Complex64>())
    }

    /// Computes the Hermitian inner product `<self | other> = sum_i self[i]* * other[i]`.
    ///
    /// Follows the physics convention: conjugate-linear in the first argument
    /// (`self`) and linear in the second (`other`).
    ///
    /// # Errors
    ///
    /// Returns [`MathError::LengthMismatch`] if `self.len() != other.len()`, or
    /// [`MathError::NonFiniteScalar`] if the accumulated sum overflows.
    ///
    /// # Examples
    ///
    /// ```
    /// use qsim_math::{c64, DenseVector};
    ///
    /// let a = DenseVector::new(vec![c64(0.0, 1.0), c64(0.0, 0.0)])?;
    /// let b = DenseVector::new(vec![c64(1.0, 0.0), c64(0.0, 0.0)])?;
    /// // <i|1> = conj(i) * 1 = -i
    /// assert_eq!(a.inner_product(&b)?, c64(0.0, -1.0));
    /// # Ok::<(), qsim_math::MathError>(())
    /// ```
    pub fn inner_product(&self, other: &Self) -> MathResult<Complex64> {
        if self.data.len() != other.data.len() {
            return Err(MathError::LengthMismatch {
                expected: self.data.len(),
                actual: other.data.len(),
            });
        }
        let mut acc = c64_real(0.0);
        for (&a, &b) in self.data.iter().zip(&other.data) {
            acc += a.conj() * b;
        }
        if !is_finite_c64(acc) {
            return Err(MathError::NonFiniteScalar);
        }
        Ok(acc)
    }

    /// Computes the Euclidean (L2) norm `sqrt(sum_i |v_i|^2)`.
    ///
    /// Uses max-magnitude scaling (`scale = max_i |v_i|_2`) so intermediate
    /// squares never overflow for huge entries or underflow for tiny entries.
    #[must_use]
    pub fn norm(&self) -> f64 {
        let mut scale = 0.0_f64;
        for &z in &self.data {
            let mag = z.re.hypot(z.im);
            if mag > scale {
                scale = mag;
            }
        }
        if scale == 0.0 {
            return 0.0;
        }
        // Dividing by `scale` guarantees every scaled component satisfies
        // |v_i / scale| <= 1, preventing overflow while preserving at least one
        // term equal to 1.0 so the sum cannot underflow to zero.
        let mut scaled_sum_sq = 0.0_f64;
        for &z in &self.data {
            let sr = z.re / scale;
            let si = z.im / scale;
            scaled_sum_sq += sr * sr + si * si;
        }
        scale * scaled_sum_sq.sqrt()
    }

    /// Computes the squared Euclidean norm `sum_i |v_i|^2`.
    ///
    /// For ordinary finite vectors this sums `norm_sq_c64` directly to avoid an
    /// unnecessary `sqrt` followed by squaring rounding step. If the direct sum
    /// overflows to `inf` or underflows to `0.0` despite non-zero entries, it
    /// falls back to `self.norm().powi(2)`.
    #[must_use]
    pub fn norm_sq(&self) -> f64 {
        let mut sum = 0.0_f64;
        let mut has_nonzero = false;
        for &z in &self.data {
            if z.re != 0.0 || z.im != 0.0 {
                has_nonzero = true;
            }
            sum += norm_sq_c64(z);
        }
        if has_nonzero && (!sum.is_finite() || sum == 0.0) {
            let n = self.norm();
            return n * n;
        }
        sum
    }

    /// Returns a unit-norm copy `self / ||self||_2`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::ZeroNorm`] if `||self||_2` is non-finite or
    /// `<= tol.abs()`, or [`MathError::NonFiniteScalar`] if dividing any entry
    /// produces a non-finite result.
    pub fn try_normalize(&self, tol: Tolerance) -> MathResult<Self> {
        let norm = self.norm();
        if !norm.is_finite() || norm <= tol.abs() {
            return Err(MathError::ZeroNorm { norm });
        }
        let mut data = Vec::with_capacity(self.data.len());
        for &z in &self.data {
            let scaled = Complex64::new(z.re / norm, z.im / norm);
            if !is_finite_c64(scaled) {
                return Err(MathError::NonFiniteScalar);
            }
            data.push(scaled);
        }
        Ok(Self { data })
    }

    /// Returns the scalar multiple `factor * self`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFiniteScalar`] if `factor` or any resulting
    /// entry is non-finite.
    pub fn scale(&self, factor: Complex64) -> MathResult<Self> {
        if !is_finite_c64(factor) {
            return Err(MathError::NonFiniteScalar);
        }
        let mut data = Vec::with_capacity(self.data.len());
        for &z in &self.data {
            let value = factor * z;
            if !is_finite_c64(value) {
                return Err(MathError::NonFiniteScalar);
            }
            data.push(value);
        }
        Ok(Self { data })
    }

    /// Computes element-wise vector addition `self + other`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::LengthMismatch`] if lengths differ, or
    /// [`MathError::NonFiniteScalar`] if any sum overflows.
    pub fn add(&self, other: &Self) -> MathResult<Self> {
        self.combine_with(other, |a, b| a + b)
    }

    /// Computes element-wise vector subtraction `self - other`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::LengthMismatch`] if lengths differ, or
    /// [`MathError::NonFiniteScalar`] if any difference overflows.
    pub fn sub(&self, other: &Self) -> MathResult<Self> {
        self.combine_with(other, |a, b| a - b)
    }

    /// Computes the fused linear combination `self + alpha * other` without
    /// allocating an intermediate vector for `alpha * other`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::NonFiniteScalar`] if `alpha` or any output entry is
    /// non-finite, or [`MathError::LengthMismatch`] if lengths differ.
    pub fn axpy(&self, alpha: Complex64, other: &Self) -> MathResult<Self> {
        if !is_finite_c64(alpha) {
            return Err(MathError::NonFiniteScalar);
        }
        self.combine_with(other, |a, b| a + alpha * b)
    }

    /// Returns the element-wise complex conjugate `conj(self)`.
    #[must_use]
    pub fn conjugate(&self) -> Self {
        Self {
            data: self.data.iter().map(Complex64::conj).collect(),
        }
    }

    /// Computes the Kronecker (tensor) product `self ⊗ other`.
    ///
    /// Uses textbook MSB-first ordering: entry
    /// `i * other.len() + j` equals `self[i] * other[j]`.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::DimensionOverflow`] if `self.len() * other.len()`
    /// overflows `usize`, or [`MathError::NonFiniteScalar`] if any product is
    /// non-finite.
    pub fn kronecker(&self, other: &Self) -> MathResult<Self> {
        let out_len =
            self.data
                .len()
                .checked_mul(other.data.len())
                .ok_or(MathError::DimensionOverflow {
                    rows: self.data.len(),
                    cols: other.data.len(),
                })?;
        let mut data = Vec::with_capacity(out_len);
        for &a in &self.data {
            for &b in &other.data {
                let prod = a * b;
                if !is_finite_c64(prod) {
                    return Err(MathError::NonFiniteScalar);
                }
                data.push(prod);
            }
        }
        Ok(Self { data })
    }

    /// Computes the Euclidean distance `||self - other||_2`.
    ///
    /// Uses max-magnitude scaling identically to [`Self::norm`] to avoid
    /// spurious overflow/underflow.
    ///
    /// # Errors
    ///
    /// Returns [`MathError::LengthMismatch`] if lengths differ, or
    /// [`MathError::NonFiniteScalar`] if any element difference or final result
    /// is non-finite.
    pub fn l2_distance(&self, other: &Self) -> MathResult<f64> {
        if self.data.len() != other.data.len() {
            return Err(MathError::LengthMismatch {
                expected: self.data.len(),
                actual: other.data.len(),
            });
        }
        let mut scale = 0.0_f64;
        for (&a, &b) in self.data.iter().zip(&other.data) {
            let diff = a - b;
            if !is_finite_c64(diff) {
                return Err(MathError::NonFiniteScalar);
            }
            let mag = diff.re.hypot(diff.im);
            if mag > scale {
                scale = mag;
            }
        }
        if scale == 0.0 {
            return Ok(0.0);
        }
        let mut scaled_sum_sq = 0.0_f64;
        for (&a, &b) in self.data.iter().zip(&other.data) {
            let diff = a - b;
            let sr = diff.re / scale;
            let si = diff.im / scale;
            scaled_sum_sq += sr * sr + si * si;
        }
        let dist = scale * scaled_sum_sq.sqrt();
        if !dist.is_finite() {
            return Err(MathError::NonFiniteScalar);
        }
        Ok(dist)
    }

    /// Returns `true` if `self` and `other` have identical length and every
    /// pair of entries agrees under `tol`.
    #[must_use]
    pub fn approx_eq(&self, other: &Self, tol: Tolerance) -> bool {
        if self.data.len() != other.data.len() {
            return false;
        }
        self.data
            .iter()
            .zip(&other.data)
            .all(|(&a, &b)| tol.approx_eq_complex(a, b))
    }

    /// Shared helper for checked element-wise binary vector operations.
    fn combine_with(
        &self,
        other: &Self,
        op: impl Fn(Complex64, Complex64) -> Complex64,
    ) -> MathResult<Self> {
        if self.data.len() != other.data.len() {
            return Err(MathError::LengthMismatch {
                expected: self.data.len(),
                actual: other.data.len(),
            });
        }
        let mut data = Vec::with_capacity(self.data.len());
        for (&a, &b) in self.data.iter().zip(&other.data) {
            let value = op(a, b);
            if !is_finite_c64(value) {
                return Err(MathError::NonFiniteScalar);
            }
            data.push(value);
        }
        Ok(Self { data })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::complex::c64;

    #[test]
    fn constructors_and_validation() {
        assert_eq!(DenseVector::new(vec![]), Err(MathError::EmptyVector));
        assert_eq!(DenseVector::from_slice(&[]), Err(MathError::EmptyVector));
        assert_eq!(DenseVector::zeros(0), Err(MathError::EmptyVector));
        assert_eq!(DenseVector::basis(0, 0), Err(MathError::EmptyVector));
        assert_eq!(
            DenseVector::basis(3, 3),
            Err(MathError::IndexOutOfBounds { index: 3, len: 3 })
        );
        assert_eq!(
            DenseVector::new(vec![c64(f64::NAN, 0.0)]),
            Err(MathError::NonFiniteScalar)
        );
        assert_eq!(
            DenseVector::from_fn(2, |i| if i == 1 {
                c64(0.0, f64::INFINITY)
            } else {
                c64_real(0.0)
            }),
            Err(MathError::NonFiniteScalar)
        );

        let e1 = DenseVector::basis(3, 1).expect("valid basis vector");
        assert_eq!(e1.len(), 3);
        assert!(!e1.is_empty());
        assert_eq!(e1.get(1), Ok(c64_real(1.0)));
        assert_eq!(e1.get(2), Ok(c64_real(0.0)));
        assert!(e1.get(3).is_err());
        assert_eq!(e1.checked_bytes(), Some(3 * size_of::<Complex64>()));
    }

    #[test]
    fn inner_product_follows_physics_convention() {
        let a = DenseVector::new(vec![c64(0.0, 1.0), c64(2.0, -3.0)]).expect("valid");
        let b = DenseVector::new(vec![c64(1.0, 0.0), c64(4.0, 5.0)]).expect("valid");

        // <a|b> = conj(i)*1 + conj(2-3i)*(4+5i) = -i + (2+3i)*(4+5i) = -i + (8-15 + 22i) = -7 + 21i
        let ab = a.inner_product(&b).expect("same length");
        assert_eq!(ab, c64(-7.0, 21.0));

        // Conjugate symmetry: <b|a> = <a|b>*
        let ba = b.inner_product(&a).expect("same length");
        assert_eq!(ba, ab.conj());

        // Conjugate linearity in first argument, linearity in second.
        let alpha = c64(1.5, -0.5);
        let scaled_a = a.scale(alpha).expect("valid");
        let scaled_b = b.scale(alpha).expect("valid");
        assert!(Tolerance::STRICT.approx_eq_complex(
            scaled_a.inner_product(&b).expect("valid"),
            alpha.conj() * ab
        ));
        assert!(
            Tolerance::STRICT
                .approx_eq_complex(a.inner_product(&scaled_b).expect("valid"), alpha * ab)
        );

        let short = DenseVector::zeros(1).expect("valid");
        assert_eq!(
            a.inner_product(&short),
            Err(MathError::LengthMismatch {
                expected: 2,
                actual: 1
            })
        );
    }

    #[test]
    fn norm_and_distance_avoid_overflow_and_underflow() {
        let big = DenseVector::new(vec![c64(3e200, 0.0), c64(0.0, 4e200)]).expect("valid");
        assert!(Tolerance::STRICT.approx_eq_real(big.norm(), 5e200));
        assert!(big.norm_sq().is_infinite());

        let tiny = DenseVector::new(vec![c64(3e-200, 0.0), c64(0.0, 4e-200)]).expect("valid");
        assert!(Tolerance::STRICT.approx_eq_real(tiny.norm(), 5e-200));
        assert_eq!(tiny.norm_sq(), 0.0);

        let zero = DenseVector::zeros(3).expect("valid");
        assert_eq!(zero.norm(), 0.0);
        assert_eq!(zero.norm_sq(), 0.0);

        let v1 = DenseVector::new(vec![c64(1.0, 2.0), c64(3.0, 4.0)]).expect("valid");
        let v2 = DenseVector::new(vec![c64(4.0, 6.0), c64(3.0, 4.0)]).expect("valid");
        assert!(Tolerance::STRICT.approx_eq_real(v1.l2_distance(&v2).expect("valid"), 5.0));
        assert_eq!(
            v1.l2_distance(&zero),
            Err(MathError::LengthMismatch {
                expected: 2,
                actual: 3
            })
        );
    }

    #[test]
    fn normalize_and_arithmetic_operations() {
        let zero = DenseVector::zeros(2).expect("valid");
        assert!(matches!(
            zero.try_normalize(Tolerance::DEFAULT),
            Err(MathError::ZeroNorm { .. })
        ));

        let v = DenseVector::new(vec![c64(3.0, 0.0), c64(0.0, 4.0)]).expect("valid");
        let unit = v.try_normalize(Tolerance::DEFAULT).expect("normalizable");
        assert!(Tolerance::STRICT.approx_eq_real(unit.norm(), 1.0));
        assert!(unit.approx_eq(
            &DenseVector::new(vec![c64(0.6, 0.0), c64(0.0, 0.8)]).expect("valid"),
            Tolerance::STRICT
        ));

        let w = DenseVector::new(vec![c64(1.0, -1.0), c64(2.0, 0.0)]).expect("valid");
        assert_eq!(
            v.add(&w).expect("valid").as_slice(),
            &[c64(4.0, -1.0), c64(2.0, 4.0)]
        );
        assert_eq!(
            v.sub(&w).expect("valid").as_slice(),
            &[c64(2.0, 1.0), c64(-2.0, 4.0)]
        );
        assert_eq!(
            v.axpy(c64(0.0, 1.0), &w).expect("valid").as_slice(),
            &[c64(4.0, 1.0), c64(0.0, 6.0)]
        );
        assert_eq!(v.conjugate().as_slice(), &[c64(3.0, 0.0), c64(0.0, -4.0)]);
    }

    #[test]
    fn kronecker_uses_msb_first_ordering() {
        let up = DenseVector::basis(2, 0).expect("valid");
        let down = DenseVector::basis(2, 1).expect("valid");
        // |down> ⊗ |up> = |10> = index 2
        let kron = down.kronecker(&up).expect("valid");
        let expected = DenseVector::basis(4, 2).expect("valid");
        assert_eq!(kron, expected);
    }
}
