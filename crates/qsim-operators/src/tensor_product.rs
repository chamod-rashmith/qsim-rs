//! Multi-operator tensor products and composite subsystem embeddings.
//!
//! Because [`HilbertSpace`] distinguishes composite factorizations (for example
//! `H(2 ⊗ 2)` vs `H(4)`), operators embedded onto a subset of subsystems must
//! preserve the target composite space exactly.
//!
//! # Ordering Convention
//!
//! Subsystems are indexed left-to-right starting at `0` (most-significant
//! factor first). Embedding a local operator `Ô` onto site `k` of
//! `H(d_0 ⊗ ... ⊗ d_{m-1})` yields:
//!
//! ```text
//! I_{left} ⊗ Ô ⊗ I_{right}
//! ```
//!
//! where `left = prod_{i < k} d_i` and `right = prod_{i > k} d_i`.
//!
//! For two distinct sites `a` and `b` (ordered `first = min(a, b)`,
//! `second = max(a, b)`), [`embed_two_site`] builds:
//!
//! ```text
//! I_{left} ⊗ Ô_{first} ⊗ I_{mid} ⊗ Ô_{second} ⊗ I_{right}
//! ```
//!
//! using at most four Kronecker products on raw [`DenseMatrix`] buffers before
//! wrapping the result with the exact target [`HilbertSpace`].

use qsim_core::{CoreError, DenseOperator, HermitianOperator, HilbertSpace, LinearOperator};
use qsim_math::{DenseMatrix, Tolerance};

use crate::error::{OperatorError, OperatorResult};

/// Multiplies a slice of subsystem dimensions with checked `usize` arithmetic.
///
/// An empty slice returns `1` (the trivial scalar factor of the tensor product).
fn checked_dim_product(dims: &[usize]) -> OperatorResult<usize> {
    let mut prod = 1_usize;
    for &d in dims {
        prod = prod
            .checked_mul(d)
            .ok_or(OperatorError::Core(CoreError::HilbertSpaceOverflow))?;
    }
    Ok(prod)
}

/// Validates that `site` is in bounds for `space` and that `local_op` is an
/// endomorphism matching `space.subsystem_dims()[site]`.
fn validate_site_operator(
    space: &HilbertSpace,
    site: usize,
    local_op: &DenseOperator,
) -> OperatorResult<()> {
    let num_subsystems = space.num_subsystems();
    if site >= num_subsystems {
        return Err(OperatorError::SubsystemIndexOutOfBounds {
            index: site,
            num_subsystems,
        });
    }
    if !local_op.is_endomorphism() {
        return Err(OperatorError::Core(CoreError::HilbertSpaceMismatch {
            expected: local_op.domain().clone(),
            actual: local_op.codomain().clone(),
        }));
    }
    let expected = space.subsystem_dims()[site];
    let actual = local_op.domain().dim();
    if actual != expected {
        return Err(OperatorError::SubsystemDimensionMismatch {
            index: site,
            expected,
            actual,
        });
    }
    Ok(())
}

/// Forms the left-to-right tensor product `A_0 ⊗ A_1 ⊗ ... ⊗ A_{k-1}` of one
/// or more dense operators.
///
/// # Errors
///
/// - [`OperatorError::EmptyTermList`] if `operators` is empty.
/// - [`OperatorError::Core`] or [`OperatorError::Math`] if combined
///   dimensions or products overflow.
pub fn tensor_product_many(operators: &[&DenseOperator]) -> OperatorResult<DenseOperator> {
    let (&first, rest) = operators
        .split_first()
        .ok_or(OperatorError::EmptyTermList)?;
    let mut acc = first.clone();
    for &op in rest {
        acc = acc.tensor_product(op)?;
    }
    Ok(acc)
}

/// Forms the left-to-right tensor product of one or more Hermitian operators,
/// re-validating Hermiticity under `tolerance`.
///
/// # Errors
///
/// - [`OperatorError::EmptyTermList`] if `operators` is empty.
/// - [`OperatorError::Core`] or [`OperatorError::Math`] on dimension overflow,
///   numeric overflow, or Hermiticity drift beyond `tolerance`.
pub fn tensor_product_hermitian_many(
    operators: &[&HermitianOperator],
    tolerance: Tolerance,
) -> OperatorResult<HermitianOperator> {
    let (&first, rest) = operators
        .split_first()
        .ok_or(OperatorError::EmptyTermList)?;
    let mut acc = first.clone();
    for &op in rest {
        acc = acc.tensor_product(op, tolerance)?;
    }
    Ok(acc)
}

/// Embeds a local single-subsystem operator onto site `subsystem_index` of a
/// composite `space`, acting as identity on all other subsystems.
///
/// Preserves the exact factorization of `space` (e.g., `H(2 ⊗ 2 ⊗ 2)`).
///
/// # Errors
///
/// - [`OperatorError::SubsystemIndexOutOfBounds`] if
///   `subsystem_index >= space.num_subsystems()`.
/// - [`OperatorError::Core`] if `local_op` is not an endomorphism or dimensions
///   overflow.
/// - [`OperatorError::SubsystemDimensionMismatch`] if `local_op` does not match
///   `space.subsystem_dims()[subsystem_index]`.
///
/// # Examples
///
/// ```
/// use qsim_core::{HilbertSpace, LinearOperator, StateVector, Tolerance};
/// use qsim_operators::{embed_operator, pauli_x};
///
/// let two_qubits = HilbertSpace::qubits(2)?;
/// let x_on_0 = embed_operator(&two_qubits, 0, pauli_x()?.as_operator())?;
/// let ket00 = StateVector::basis(two_qubits.clone(), 0)?;
/// let ket10 = x_on_0.apply(&ket00)?.try_into_state(Tolerance::DEFAULT)?;
/// // MSB-first: |10> = index 2
/// assert_eq!(ket10.basis_probability(2)?, 1.0);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn embed_operator(
    space: &HilbertSpace,
    subsystem_index: usize,
    local_op: &DenseOperator,
) -> OperatorResult<DenseOperator> {
    validate_site_operator(space, subsystem_index, local_op)?;
    let dims = space.subsystem_dims();
    let left_dim = checked_dim_product(&dims[..subsystem_index])?;
    let right_dim = checked_dim_product(&dims[subsystem_index + 1..])?;

    // Build on raw DenseMatrix to avoid allocating intermediate composite
    // HilbertSpace descriptors for identity factors; attach `space` at the end.
    let mut mat = local_op.matrix().clone();
    if left_dim > 1 {
        let id_left = DenseMatrix::identity(left_dim)?;
        mat = id_left.kronecker(&mat)?;
    }
    if right_dim > 1 {
        let id_right = DenseMatrix::identity(right_dim)?;
        mat = mat.kronecker(&id_right)?;
    }
    Ok(DenseOperator::new(space.clone(), mat)?)
}

/// Embeds a local Hermitian operator onto site `subsystem_index` of `space`,
/// re-validating Hermiticity under `tolerance`.
///
/// # Errors
///
/// Propagates validation errors from [`embed_operator`] and
/// [`HermitianOperator::new`].
pub fn embed_hermitian(
    space: &HilbertSpace,
    subsystem_index: usize,
    local_op: &HermitianOperator,
    tolerance: Tolerance,
) -> OperatorResult<HermitianOperator> {
    let embedded = embed_operator(space, subsystem_index, local_op.as_operator())?;
    Ok(HermitianOperator::new(embedded, tolerance)?)
}

/// Embeds two local operators onto distinct sites `site_a` and `site_b` of
/// `space`, acting as identity on all remaining subsystems.
///
/// Accepts sites in either order (`site_a < site_b` or `site_a > site_b`).
/// Because operators act on distinct tensor factors, `op_a` and `op_b` commute.
///
/// # Errors
///
/// - [`OperatorError::DuplicateSubsystemIndex`] if `site_a == site_b`.
/// - [`OperatorError::SubsystemIndexOutOfBounds`] if either index is out of
///   bounds.
/// - [`OperatorError::SubsystemDimensionMismatch`] if either operator dimension
///   does not match its target subsystem.
/// - [`OperatorError::Core`] or [`OperatorError::Math`] on dimension or numeric
///   overflow.
pub fn embed_two_site(
    space: &HilbertSpace,
    site_a: usize,
    op_a: &DenseOperator,
    site_b: usize,
    op_b: &DenseOperator,
) -> OperatorResult<DenseOperator> {
    validate_site_operator(space, site_a, op_a)?;
    validate_site_operator(space, site_b, op_b)?;
    if site_a == site_b {
        return Err(OperatorError::DuplicateSubsystemIndex { index: site_a });
    }

    let (first_site, first_op, second_site, second_op) = if site_a < site_b {
        (site_a, op_a, site_b, op_b)
    } else {
        (site_b, op_b, site_a, op_a)
    };

    let dims = space.subsystem_dims();
    let left_dim = checked_dim_product(&dims[..first_site])?;
    let mid_dim = checked_dim_product(&dims[first_site + 1..second_site])?;
    let right_dim = checked_dim_product(&dims[second_site + 1..])?;

    let mut mat = first_op.matrix().clone();
    if left_dim > 1 {
        mat = DenseMatrix::identity(left_dim)?.kronecker(&mat)?;
    }
    if mid_dim > 1 {
        mat = mat.kronecker(&DenseMatrix::identity(mid_dim)?)?;
    }
    mat = mat.kronecker(second_op.matrix())?;
    if right_dim > 1 {
        mat = mat.kronecker(&DenseMatrix::identity(right_dim)?)?;
    }

    Ok(DenseOperator::new(space.clone(), mat)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::algebra::commutator;
    use crate::spin::{pauli_x, pauli_y, pauli_z};
    use qsim_core::{LinearOperator, StateVector};

    #[test]
    fn single_site_embedding_and_distinct_site_commutativity() {
        let q3 = HilbertSpace::qubits(3).expect("valid");
        let tol = Tolerance::STRICT;
        let sx = pauli_x().expect("valid");
        let sy = pauli_y().expect("valid");

        // σ_x^(0) |000> = |100> = index 4
        let x0 = embed_operator(&q3, 0, sx.as_operator()).expect("valid");
        assert_eq!(x0.domain(), &q3);
        let ket000 = StateVector::basis(q3.clone(), 0).expect("valid");
        let ket100 = x0
            .apply(&ket000)
            .expect("ok")
            .try_into_state(tol)
            .expect("ok");
        assert_eq!(ket100.basis_probability(4).expect("ok"), 1.0);

        // σ_x^(2) |000> = |001> = index 1
        let x2 = embed_hermitian(&q3, 2, &sx, tol).expect("valid");
        let ket001 = x2
            .apply(&ket000)
            .expect("ok")
            .try_into_state(tol)
            .expect("ok");
        assert_eq!(ket001.basis_probability(1).expect("ok"), 1.0);

        // [σ_x^(0), σ_y^(2)] = 0
        let y2 = embed_operator(&q3, 2, sy.as_operator()).expect("valid");
        let comm = commutator(&x0, &y2).expect("valid");
        assert!(comm.approx_eq(&DenseOperator::zeros(q3).expect("valid"), tol));
    }

    #[test]
    fn two_site_embedding_matches_composition_regardless_of_order() {
        let q3 = HilbertSpace::qubits(3).expect("valid");
        let tol = Tolerance::STRICT;
        let sx = pauli_x().expect("valid");
        let sz = pauli_z().expect("valid");

        let x0_z2 = embed_two_site(&q3, 0, sx.as_operator(), 2, sz.as_operator()).expect("valid");
        let z2_x0 = embed_two_site(&q3, 2, sz.as_operator(), 0, sx.as_operator()).expect("valid");
        let x0 = embed_operator(&q3, 0, sx.as_operator()).expect("valid");
        let z2 = embed_operator(&q3, 2, sz.as_operator()).expect("valid");
        let composed = x0.compose(&z2).expect("valid");

        assert!(x0_z2.approx_eq(&composed, tol));
        assert!(z2_x0.approx_eq(&composed, tol));
        assert_eq!(x0_z2.domain(), &q3);

        // Many-operator tensor product helper
        let id1 = DenseOperator::identity(HilbertSpace::qubits(1).expect("valid")).expect("valid");
        let manual = tensor_product_many(&[sx.as_operator(), &id1, sz.as_operator()]).expect("ok");
        assert!(x0_z2.approx_eq(&manual, tol));

        let manual_h = tensor_product_hermitian_many(&[&sx, &sz], tol).expect("ok");
        assert_eq!(manual_h.space(), &HilbertSpace::qubits(2).expect("valid"));
    }

    #[test]
    fn rejects_invalid_embeddings_and_empty_slices() {
        let space = HilbertSpace::composite(vec![2, 3]).expect("valid");
        let sx = pauli_x().expect("valid");
        assert!(matches!(
            embed_operator(&space, 2, sx.as_operator()),
            Err(OperatorError::SubsystemIndexOutOfBounds {
                index: 2,
                num_subsystems: 2
            })
        ));
        assert!(matches!(
            embed_operator(&space, 1, sx.as_operator()),
            Err(OperatorError::SubsystemDimensionMismatch {
                index: 1,
                expected: 3,
                actual: 2
            })
        ));
        assert!(matches!(
            embed_two_site(&space, 0, sx.as_operator(), 0, sx.as_operator()),
            Err(OperatorError::DuplicateSubsystemIndex { index: 0 })
        ));
        assert!(matches!(
            tensor_product_many(&[]),
            Err(OperatorError::EmptyTermList)
        ));
        assert!(matches!(
            tensor_product_hermitian_many(&[], Tolerance::DEFAULT),
            Err(OperatorError::EmptyTermList)
        ));
    }
}
