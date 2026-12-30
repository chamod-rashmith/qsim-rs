//! Finite-dimensional single and composite Hilbert space descriptors.
//!
//! Inspired by `QuTiP`'s `Qobj.dims`, [`HilbertSpace`] tracks not only the total
//! vector-space dimension `N = prod_k d_k`, but also the ordered tensor-product
//! factorization `[d_0, d_1, ..., d_{m-1}]`. Distinguishing `H(4)` from
//! `H(2 ⊗ 2)` prevents silent errors when combining operators or states across
//! single-particle and composite multi-qubit systems.
//!
//! # Basis Ordering
//!
//! Subsystems are ordered left-to-right (most-significant index first). For a
//! composite space `H(d_0 ⊗ d_1)`, the product basis state `|a> ⊗ |b>` occupies
//! flat index `a * d_1 + b`.
//!
//! # Memory Scaling Diagnostics
//!
//! Pure-state storage scales as `O(dim)` (`16 * 2^N` bytes for `N` qubits) and
//! dense-operator storage scales as `O(dim^2)` (`16 * 4^N` bytes for `N`
//! qubits). [`HilbertSpace::state_vector_bytes`] and
//! [`HilbertSpace::dense_operator_bytes`] expose overflow-checked byte counts
//! so applications can warn or bail out before allocating.

use core::fmt;
use core::mem::size_of;

use qsim_math::{Complex64, MatrixShape};

use crate::error::{CoreError, CoreResult};

/// Descriptor of a finite-dimensional Hilbert space `H(d_0 ⊗ d_1 ⊗ ... ⊗ d_{m-1})`.
///
/// # Invariants
///
/// - Contains at least one subsystem (`num_subsystems() >= 1`).
/// - Every subsystem dimension is strictly positive (`d_k >= 1`).
/// - `total_dim == product(subsystem_dims)` fits in `usize`.
///
/// # Examples
///
/// ```
/// use qsim_core::HilbertSpace;
///
/// let two_qubits = HilbertSpace::qubits(2)?;
/// assert_eq!(two_qubits.dim(), 4);
/// assert_eq!(two_qubits.subsystem_dims(), &[2, 2]);
/// assert!(two_qubits.is_composite());
/// assert_eq!(two_qubits.to_string(), "H(2 ⊗ 2)");
/// # Ok::<(), qsim_core::CoreError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HilbertSpace {
    subsystem_dims: Vec<usize>,
    total_dim: usize,
}

impl HilbertSpace {
    /// Creates a single (non-composite) Hilbert space of dimension `dim`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::ZeroSubsystemDimension`] if `dim == 0`.
    pub fn new(dim: usize) -> CoreResult<Self> {
        Self::composite(vec![dim])
    }

    /// Creates a composite Hilbert space from the ordered list of subsystem
    /// dimensions `[d_0, d_1, ..., d_{m-1}]`.
    ///
    /// # Errors
    ///
    /// - [`CoreError::EmptyHilbertSpace`] if `dims` is empty.
    /// - [`CoreError::ZeroSubsystemDimension`] if any subsystem dimension is `0`.
    /// - [`CoreError::HilbertSpaceOverflow`] if the product of dimensions
    ///   overflows `usize`.
    pub fn composite(dims: Vec<usize>) -> CoreResult<Self> {
        if dims.is_empty() {
            return Err(CoreError::EmptyHilbertSpace);
        }
        let mut total_dim = 1_usize;
        for (idx, &d) in dims.iter().enumerate() {
            if d == 0 {
                return Err(CoreError::ZeroSubsystemDimension {
                    subsystem_index: idx,
                });
            }
            total_dim = total_dim
                .checked_mul(d)
                .ok_or(CoreError::HilbertSpaceOverflow)?;
        }
        Ok(Self {
            subsystem_dims: dims,
            total_dim,
        })
    }

    /// Creates an `num_qubits`-qubit composite Hilbert space `H(2 ⊗ ... ⊗ 2)`.
    ///
    /// # Errors
    ///
    /// - [`CoreError::EmptyHilbertSpace`] if `num_qubits == 0`.
    /// - [`CoreError::HilbertSpaceOverflow`] if `2^num_qubits` overflows `usize`.
    pub fn qubits(num_qubits: usize) -> CoreResult<Self> {
        if num_qubits == 0 {
            return Err(CoreError::EmptyHilbertSpace);
        }
        // Check `2^num_qubits` explicitly before allocating the `dims` vector so
        // absurd inputs like `usize::MAX` fail immediately without OOM.
        let mut total_dim = 1_usize;
        for _ in 0..num_qubits {
            total_dim = total_dim
                .checked_mul(2)
                .ok_or(CoreError::HilbertSpaceOverflow)?;
        }
        Ok(Self {
            subsystem_dims: vec![2; num_qubits],
            total_dim,
        })
    }

    /// Returns the total Hilbert space dimension `N = prod_k d_k`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.total_dim
    }

    /// Returns the ordered slice of subsystem dimensions.
    #[must_use]
    pub fn subsystem_dims(&self) -> &[usize] {
        &self.subsystem_dims
    }

    /// Returns the number of tensor-product subsystem factors (`>= 1`).
    #[must_use]
    pub fn num_subsystems(&self) -> usize {
        self.subsystem_dims.len()
    }

    /// Returns `true` if the space contains more than one subsystem factor.
    #[must_use]
    pub fn is_composite(&self) -> bool {
        self.subsystem_dims.len() > 1
    }

    /// Forms the tensor-product space `self ⊗ other`, preserving left-to-right
    /// subsystem ordering.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::HilbertSpaceOverflow`] if `self.dim() * other.dim()`
    /// overflows `usize`.
    pub fn tensor_product(&self, other: &Self) -> CoreResult<Self> {
        let total_dim = self
            .total_dim
            .checked_mul(other.total_dim)
            .ok_or(CoreError::HilbertSpaceOverflow)?;
        let mut subsystem_dims =
            Vec::with_capacity(self.subsystem_dims.len() + other.subsystem_dims.len());
        subsystem_dims.extend_from_slice(&self.subsystem_dims);
        subsystem_dims.extend_from_slice(&other.subsystem_dims);
        Ok(Self {
            subsystem_dims,
            total_dim,
        })
    }

    /// Returns the dense [`Complex64`] storage footprint in bytes for a single
    /// state vector in this space (`16 * dim`), or `None` on overflow.
    #[must_use]
    pub const fn state_vector_bytes(&self) -> Option<usize> {
        self.total_dim.checked_mul(size_of::<Complex64>())
    }

    /// Returns the dense [`Complex64`] storage footprint in bytes for a square
    /// operator or density matrix on this space (`16 * dim^2`), or `None` on
    /// overflow.
    #[must_use]
    pub fn dense_operator_bytes(&self) -> Option<usize> {
        MatrixShape::square(self.total_dim)
            .ok()
            .and_then(|shape| shape.checked_bytes_c64())
    }
}

impl fmt::Display for HilbertSpace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "H(")?;
        for (idx, dim) in self.subsystem_dims.iter().enumerate() {
            if idx > 0 {
                write!(f, " ⊗ ")?;
            }
            write!(f, "{dim}")?;
        }
        write!(f, ")")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_composite_and_qubit_spaces() {
        let h2 = HilbertSpace::new(2).expect("valid");
        assert_eq!(h2.dim(), 2);
        assert_eq!(h2.subsystem_dims(), &[2]);
        assert_eq!(h2.num_subsystems(), 1);
        assert!(!h2.is_composite());
        assert_eq!(h2.to_string(), "H(2)");
        assert_eq!(h2.state_vector_bytes(), Some(32));
        assert_eq!(h2.dense_operator_bytes(), Some(64));

        let q3 = HilbertSpace::qubits(3).expect("valid");
        assert_eq!(q3.dim(), 8);
        assert_eq!(q3.subsystem_dims(), &[2, 2, 2]);
        assert!(q3.is_composite());
        assert_eq!(q3.to_string(), "H(2 ⊗ 2 ⊗ 2)");

        // Same total dim (4) but distinct factorizations must NOT be equal.
        let h4 = HilbertSpace::new(4).expect("valid");
        let q2 = HilbertSpace::qubits(2).expect("valid");
        assert_eq!(h4.dim(), q2.dim());
        assert_ne!(h4, q2);
    }

    #[test]
    fn tensor_product_preserves_order() {
        let a = HilbertSpace::new(2).expect("valid");
        let b = HilbertSpace::new(3).expect("valid");
        let ab = a.tensor_product(&b).expect("valid");
        let ba = b.tensor_product(&a).expect("valid");
        assert_eq!(ab.subsystem_dims(), &[2, 3]);
        assert_eq!(ba.subsystem_dims(), &[3, 2]);
        assert_eq!(ab.dim(), 6);
        assert_ne!(ab, ba);
    }

    #[test]
    fn rejects_invalid_and_overflowing_spaces() {
        assert_eq!(
            HilbertSpace::composite(vec![]),
            Err(CoreError::EmptyHilbertSpace)
        );
        assert_eq!(HilbertSpace::qubits(0), Err(CoreError::EmptyHilbertSpace));
        assert_eq!(
            HilbertSpace::composite(vec![2, 0, 3]),
            Err(CoreError::ZeroSubsystemDimension { subsystem_index: 1 })
        );
        assert_eq!(
            HilbertSpace::new(0),
            Err(CoreError::ZeroSubsystemDimension { subsystem_index: 0 })
        );
        assert_eq!(
            HilbertSpace::composite(vec![usize::MAX, 2]),
            Err(CoreError::HilbertSpaceOverflow)
        );
        assert_eq!(
            HilbertSpace::qubits(usize::BITS as usize),
            Err(CoreError::HilbertSpaceOverflow)
        );
    }
}
