//! Driven two-level quantum system (Rabi Hamiltonian).
//!
//! Models a qubit driven by a resonant or detuned coherent field on `H(2)`:
//!
//! ```text
//! Ĥ = (ħ Δ / 2) σ_z + (ħ Ω / 2) σ_x
//! ```
//!
//! where:
//! - `Δ` (`detuning`) is the energy splitting / detuning angular frequency.
//! - `Ω` (`coupling`) is the Rabi coupling angular frequency.
//!
//! The exact effective Rabi frequency is `Ω_eff = sqrt(Δ^2 + Ω^2)`, and the
//! exact energy eigenvalues are `E_± = ±(ħ / 2) Ω_eff`. Starting in `|0>`, the
//! analytical excitation probability under time evolution (validated in Phase 3)
//! is `P_1(t) = (Ω / Ω_eff)^2 * sin^2(Ω_eff t / 2)`.

use qsim_core::{HermitianOperator, HilbertSpace, StateVector, Units};
use qsim_math::Tolerance;
use qsim_operators::{Hamiltonian, pauli_x, pauli_y, pauli_z};

use crate::error::{SystemError, SystemResult};

/// A finite-dimensional two-level quantum system (Rabi model) on `H(2)`.
///
/// # Examples
///
/// ```
/// use qsim_systems::TwoLevelSystem;
///
/// let tls = TwoLevelSystem::new(3.0, 4.0)?;
/// assert!((tls.effective_rabi_frequency() - 5.0).abs() < 1e-14);
/// let evals = tls.hamiltonian()?.eigenvalues()?;
/// assert!((evals[0] + 2.5).abs() < 1e-12);
/// assert!((evals[1] - 2.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TwoLevelSystem {
    space: HilbertSpace,
    units: Units,
    tolerance: Tolerance,
    detuning: f64,
    coupling: f64,
    ground_basis: StateVector,
    excited_basis: StateVector,
}

impl TwoLevelSystem {
    /// Creates a two-level system with natural units (`ħ = 1.0`) and
    /// [`Tolerance::DEFAULT`].
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::InvalidParameter`] if `detuning` or `coupling` is
    /// non-finite.
    pub fn new(detuning: f64, coupling: f64) -> SystemResult<Self> {
        Self::with_units(detuning, coupling, Units::NATURAL, Tolerance::DEFAULT)
    }

    /// Creates a two-level system with explicit [`Units`] (`ħ`) and
    /// validation [`Tolerance`].
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::InvalidParameter`] if `detuning` or `coupling` is
    /// non-finite.
    pub fn with_units(
        detuning: f64,
        coupling: f64,
        units: Units,
        tolerance: Tolerance,
    ) -> SystemResult<Self> {
        if !detuning.is_finite() {
            return Err(SystemError::InvalidParameter {
                name: "detuning",
                value: detuning,
                reason: "detuning frequency Δ must be finite",
            });
        }
        if !coupling.is_finite() {
            return Err(SystemError::InvalidParameter {
                name: "coupling",
                value: coupling,
                reason: "Rabi coupling frequency Ω must be finite",
            });
        }
        let space = HilbertSpace::qubits(1)?;
        let ground_basis = StateVector::basis(space.clone(), 0)?;
        let excited_basis = StateVector::basis(space.clone(), 1)?;
        Ok(Self {
            space,
            units,
            tolerance,
            detuning,
            coupling,
            ground_basis,
            excited_basis,
        })
    }

    /// Returns the single-qubit Hilbert space `H(2)`.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.space
    }

    /// Returns the unit convention (`ħ`).
    #[must_use]
    pub const fn units(&self) -> Units {
        self.units
    }

    /// Returns the validation tolerance.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }

    /// Returns the detuning frequency `Δ`.
    #[must_use]
    pub const fn detuning(&self) -> f64 {
        self.detuning
    }

    /// Returns the Rabi coupling frequency `Ω`.
    #[must_use]
    pub const fn coupling(&self) -> f64 {
        self.coupling
    }

    /// Returns the effective generalized Rabi frequency
    /// `Ω_eff = sqrt(Δ^2 + Ω^2)` (computed via [`f64::hypot`]).
    #[must_use]
    pub fn effective_rabi_frequency(&self) -> f64 {
        self.detuning.hypot(self.coupling)
    }

    /// Returns the exact analytical energy eigenvalues `[E_-, E_+]` sorted
    /// ascending: `±(ħ / 2) * sqrt(Δ^2 + Ω^2)`.
    #[must_use]
    pub fn analytical_eigenvalues(&self) -> [f64; 2] {
        let half_split = 0.5 * self.units.hbar() * self.effective_rabi_frequency();
        [-half_split, half_split]
    }

    /// Returns the uncoupled ground basis state `|0>`.
    #[must_use]
    pub fn ground_basis_state(&self) -> StateVector {
        self.ground_basis.clone()
    }

    /// Returns the uncoupled excited basis state `|1>`.
    #[must_use]
    pub fn excited_basis_state(&self) -> StateVector {
        self.excited_basis.clone()
    }

    /// Builds the driven two-level Hamiltonian
    /// `Ĥ = (ħ Δ / 2) σ_z + (ħ Ω / 2) σ_x`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction or Hermiticity validation errors.
    pub fn hamiltonian(&self) -> SystemResult<Hamiltonian> {
        let hbar = self.units.hbar();
        let sz = self.sigma_z()?;
        let sx = self.sigma_x()?;
        Ok(Hamiltonian::from_weighted_terms(
            &[
                (0.5 * hbar * self.detuning, &sz),
                (0.5 * hbar * self.coupling, &sx),
            ],
            self.units,
            self.tolerance,
        )?)
    }

    /// Returns the Pauli-X operator `σ_x`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction errors.
    pub fn sigma_x(&self) -> SystemResult<HermitianOperator> {
        Ok(pauli_x()?)
    }

    /// Returns the Pauli-Y operator `σ_y`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction errors.
    pub fn sigma_y(&self) -> SystemResult<HermitianOperator> {
        Ok(pauli_y()?)
    }

    /// Returns the Pauli-Z operator `σ_z`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction errors.
    pub fn sigma_z(&self) -> SystemResult<HermitianOperator> {
        Ok(pauli_z()?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eigenvalues_match_analytical_across_regimes() {
        let tol = Tolerance::DEFAULT;
        for (delta, omega) in [(0.0, 2.0), (3.0, 0.0), (3.0, 4.0), (-1.5, 2.5)] {
            let tls = TwoLevelSystem::new(delta, omega).expect("valid");
            let evals = tls.hamiltonian().expect("ok").eigenvalues().expect("ok");
            let expected = tls.analytical_eigenvalues();
            assert!(tol.approx_eq_real(evals[0], expected[0]));
            assert!(tol.approx_eq_real(evals[1], expected[1]));
        }

        let tls_bad = TwoLevelSystem::new(f64::NAN, 1.0);
        assert!(matches!(tls_bad, Err(SystemError::InvalidParameter { .. })));
        assert!(matches!(
            TwoLevelSystem::new(1.0, f64::INFINITY),
            Err(SystemError::InvalidParameter { .. })
        ));
    }
}
