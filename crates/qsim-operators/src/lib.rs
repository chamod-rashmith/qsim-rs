//! Quantum operator builders, composite embeddings, operator algebra, and
//! unit-tagged Hamiltonians for QSim-RS.
//!
//! `qsim-operators` sits directly above `qsim-core` and `qsim-math` in the
//! workspace dependency graph and introduces **zero** direct
//! dependency on `faer`.
//!
//! # Modules
//!
//! - [`error`]: [`OperatorError`] and [`OperatorResult`].
//! - [`spin`]: identity, Pauli (`σ_x`, `σ_y`, `σ_z`, `σ_+`, `σ_-`), and general
//!   spin-`s` (`Ŝ_x`, `Ŝ_y`, `Ŝ_z`, `Ŝ_+`, `Ŝ_-`, `Ŝ^2`) operators.
//! - [`projection`]: validated orthogonal [`ProjectionOperator`] (`P̂† = P̂`,
//!   `P̂^2 = P̂`) supporting rank, complement, and explicit projective collapse.
//! - [`tensor_product`]: multi-operator tensor products and single-/two-site
//!   composite embeddings preserving exact [`HilbertSpace`](qsim_core::HilbertSpace)
//!   factorizations.
//! - [`algebra`]: commutators, anticommutators, weighted linear combinations,
//!   and binary-exponentiation operator powers.
//! - [`hamiltonian`]: [`Hamiltonian`] pairing a validated Hermitian operator
//!   with its [`Units`](qsim_core::Units) (`ħ` convention).

pub mod algebra;
pub mod error;
pub mod hamiltonian;
pub mod projection;
pub mod spin;
pub mod tensor_product;

pub use algebra::{
    anticommutator, commutator, hermitian_linear_combination, linear_combination, operator_power,
};
pub use error::{OperatorError, OperatorResult};
pub use hamiltonian::Hamiltonian;
pub use projection::ProjectionOperator;
pub use spin::{
    identity, pauli_minus, pauli_plus, pauli_x, pauli_y, pauli_z, spin_minus, spin_plus,
    spin_squared, spin_x, spin_y, spin_z,
};
pub use tensor_product::{
    embed_hermitian, embed_operator, embed_two_site, tensor_product_hermitian_many,
    tensor_product_many,
};
