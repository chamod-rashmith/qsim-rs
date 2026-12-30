//! # QSim-RS
//!
//! An extensible, mathematically rigorous quantum simulation framework written
//! entirely in Rust.
//!
//! `qsim` is the top-level facade crate uniting the modular workspace crates:
//!
//! - [`math`] (`qsim-math`): complex scalars, tolerances, shapes, dense linear
//!   algebra, and Hermitian eigendecomposition (encapsulating `faer` privately).
//! - [`core`] (`qsim-core`): Hilbert spaces, units (`ħ`), normalized and
//!   unnormalized state vectors, operators, and observables.
//! - [`operators`] (`qsim-operators`): Pauli and spin-`s` operators, orthogonal
//!   projectors, composite tensor-product embeddings, operator algebra, and
//!   unit-tagged Hamiltonians.
//! - [`systems`] (`qsim-systems`): canonical physical models (`SpinHalf`,
//!   `TwoLevelSystem`, truncated `HarmonicOscillator`, and finite-difference
//!   `ParticleInBox`).
//! - [`solvers`] (`qsim-solvers`): validated time grids, spectral matrix
//!   exponentials, conservation diagnostics, and the time-independent
//!   Schrödinger equation solver.
//!
//! Downstream libraries that only need a single layer (for example `qsim-math`
//! or `qsim-core`) can depend on that sub-crate directly without pulling in the
//! entire framework.
//!
//! # Quick Start (Proposal §8.2)
//!
//! ```
//! use qsim::prelude::*;
//!
//! fn main() -> Result<(), Box<dyn std::error::Error>> {
//!     let system = SpinHalf::new()?;
//!     let initial_state = system.spin_up();
//!     let hamiltonian = system.hamiltonian_z(1.0)?;
//!
//!     let solver = EvolutionSolver::default();
//!     let result = solver.evolve(
//!         &hamiltonian,
//!         &initial_state,
//!         TimeGrid::uniform(0.0, 10.0, 100)?,
//!     )?;
//!
//!     assert!(result.final_state().approx_eq_up_to_global_phase(&initial_state, Tolerance::DEFAULT));
//!     assert!(result.diagnostics().max_norm_drift() < 1e-12);
//!     Ok(())
//! }
//! ```

pub use qsim_core as core;
pub use qsim_math as math;
pub use qsim_operators as operators;
pub use qsim_solvers as solvers;
pub use qsim_systems as systems;

/// Convenience prelude re-exporting the most frequently used QSim-RS types and
/// functions for ergonomic quantum simulations.
pub mod prelude {
    pub use crate::core::{
        CoreError, CoreResult, DenseOperator, HBAR_SI, HermitianOperator, HilbertSpace,
        LinearOperator, Observable, PLANCK_H_SI, StateVector, UnitaryOperator, Units,
        UnnormalizedState,
    };
    pub use crate::math::{
        Complex64, DenseMatrix, DenseVector, HermitianEigen, MathError, MathResult, MatrixShape,
        Tolerance, c64, c64_imag, c64_real,
    };
    pub use crate::operators::{
        Hamiltonian, OperatorError, OperatorResult, ProjectionOperator, anticommutator, commutator,
        embed_hermitian, embed_operator, embed_two_site, identity, pauli_minus, pauli_plus,
        pauli_x, pauli_y, pauli_z, spin_minus, spin_plus, spin_squared, spin_x, spin_y, spin_z,
        tensor_product_hermitian_many, tensor_product_many,
    };
    pub use crate::solvers::{
        EvolutionDiagnostics, EvolutionResult, EvolutionSolver, SolverConfig, SolverError,
        SolverResult, SpectralPropagator, TimeEvolutionSolver, TimeGrid,
        hermitian_matrix_exponential, spectral_unitary_propagator,
    };
    pub use crate::systems::{
        HarmonicOscillator, ParticleInBox, SpinHalf, SystemError, SystemResult, TwoLevelSystem,
    };
}

#[cfg(test)]
mod tests {
    use super::prelude::*;

    #[test]
    fn proposal_mvp_demonstration_workflow() {
        let system = SpinHalf::new().expect("valid spin-1/2");
        let initial_state = system.spin_up();
        let hamiltonian = system.hamiltonian_z(1.0).expect("valid Hamiltonian");
        let solver = EvolutionSolver::default();

        let result = solver
            .evolve(
                &hamiltonian,
                &initial_state,
                TimeGrid::uniform(0.0, 10.0, 100).expect("valid grid"),
            )
            .expect("evolution succeeds");

        // Exact analytical state: exp(-i * 0.5 * 10.0) |↑> = exp(-5i) |↑>
        let expected_phase = c64((-5.0_f64).cos(), (-5.0_f64).sin());
        let expected_state = StateVector::new(
            system.space().clone(),
            vec![expected_phase, c64_real(0.0)],
            Tolerance::DEFAULT,
        )
        .expect("valid");
        assert!(
            result
                .final_state()
                .approx_eq(&expected_state, Tolerance::DEFAULT)
        );
        assert!(result.diagnostics().max_norm_drift() < 1e-13);
        assert!(result.diagnostics().max_energy_drift() < 1e-13);
    }
}
