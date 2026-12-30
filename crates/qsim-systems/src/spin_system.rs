//! Spin-1/2 quantum system model (Proposal §8.2 target API).
//!
//! Models a single spin-1/2 particle on `H(2)` with the standard
//! conventions:
//!
//! - Computational / `z`-eigenbasis: `|↑> = |0> = (1, 0)^T`, `|↓> = |1> = (0, 1)^T`.
//! - Spin operators: `Ŝ_α = (ħ / 2) σ_α` satisfying `[Ŝ_x, Ŝ_y] = i ħ Ŝ_z`.
//! - Static `z`-field Hamiltonian: `Ĥ_z(ω) = ω Ŝ_z = (ħ ω / 2) σ_z`, where `ω`
//!   is the Larmor precession angular frequency.
//! - General magnetic-field Hamiltonian:
//!   `Ĥ(ω_x, ω_y, ω_z) = ω_x Ŝ_x + ω_y Ŝ_y + ω_z Ŝ_z`, with eigenvalues
//!   `±(ħ / 2) * sqrt(ω_x^2 + ω_y^2 + ω_z^2)`.
//!
//! Canonical eigenstates (`spin_up`, `spin_down`, `spin_plus_x`, `spin_minus_x`,
//! `spin_plus_y`, `spin_minus_y`) are pre-validated inside [`SpinHalf::with_units`]
//! so accessor methods are infallible and panic-free.

use qsim_core::{HermitianOperator, HilbertSpace, StateVector, Units};
use qsim_math::{Tolerance, c64, c64_imag, c64_real};
use qsim_operators::{Hamiltonian, pauli_x, pauli_y, pauli_z, spin_x, spin_y, spin_z};

use crate::error::{SystemError, SystemResult};

/// A single spin-1/2 quantum system on a 2-dimensional qubit Hilbert space.
///
/// # Examples
///
/// ```
/// use qsim_systems::SpinHalf;
///
/// let system = SpinHalf::new()?;
/// let initial_state = system.spin_up();
/// let hamiltonian = system.hamiltonian_z(1.0)?;
/// let energy = hamiltonian.energy_expectation(&initial_state)?;
/// assert!((energy - 0.5).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct SpinHalf {
    space: HilbertSpace,
    units: Units,
    tolerance: Tolerance,
    spin_up: StateVector,
    spin_down: StateVector,
    spin_plus_x: StateVector,
    spin_minus_x: StateVector,
    spin_plus_y: StateVector,
    spin_minus_y: StateVector,
}

impl SpinHalf {
    /// Creates a spin-1/2 system using default natural units (`ħ = 1.0`) and
    /// [`Tolerance::DEFAULT`].
    ///
    /// # Errors
    ///
    /// Propagates validation errors from [`Self::with_units`].
    pub fn new() -> SystemResult<Self> {
        Self::with_units(Units::NATURAL, Tolerance::DEFAULT)
    }

    /// Creates a spin-1/2 system with explicit [`Units`] (`ħ`) and validation
    /// [`Tolerance`].
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::Core`] if canonical eigenstate construction fails
    /// under an overly strict `tolerance` (smaller than IEEE 754 rounding of
    /// `1 / sqrt(2)`).
    pub fn with_units(units: Units, tolerance: Tolerance) -> SystemResult<Self> {
        let space = HilbertSpace::qubits(1)?;
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;

        // Pre-validate canonical eigenstates once at construction time so
        // accessors return cloned StateVectors cleanly without panicking.
        let spin_up = StateVector::basis(space.clone(), 0)?;
        let spin_down = StateVector::basis(space.clone(), 1)?;
        let spin_plus_x = StateVector::new(
            space.clone(),
            vec![c64_real(inv_sqrt2), c64_real(inv_sqrt2)],
            tolerance,
        )?;
        let spin_minus_x = StateVector::new(
            space.clone(),
            vec![c64_real(inv_sqrt2), c64_real(-inv_sqrt2)],
            tolerance,
        )?;
        let spin_plus_y = StateVector::new(
            space.clone(),
            vec![c64_real(inv_sqrt2), c64_imag(inv_sqrt2)],
            tolerance,
        )?;
        let spin_minus_y = StateVector::new(
            space.clone(),
            vec![c64_real(inv_sqrt2), c64_imag(-inv_sqrt2)],
            tolerance,
        )?;

        Ok(Self {
            space,
            units,
            tolerance,
            spin_up,
            spin_down,
            spin_plus_x,
            spin_minus_x,
            spin_plus_y,
            spin_minus_y,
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

    /// Returns the numerical validation tolerance.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }

    /// Returns the `|+z>` eigenstate `|↑> = (1, 0)^T`.
    #[must_use]
    pub fn spin_up(&self) -> StateVector {
        self.spin_up.clone()
    }

    /// Returns the `|-z>` eigenstate `|↓> = (0, 1)^T`.
    #[must_use]
    pub fn spin_down(&self) -> StateVector {
        self.spin_down.clone()
    }

    /// Returns the `|+x>` eigenstate `(|↑> + |↓>) / sqrt(2)`.
    #[must_use]
    pub fn spin_plus_x(&self) -> StateVector {
        self.spin_plus_x.clone()
    }

    /// Returns the `|-x>` eigenstate `(|↑> - |↓>) / sqrt(2)`.
    #[must_use]
    pub fn spin_minus_x(&self) -> StateVector {
        self.spin_minus_x.clone()
    }

    /// Returns the `|+y>` eigenstate `(|↑> + i|↓>) / sqrt(2)`.
    #[must_use]
    pub fn spin_plus_y(&self) -> StateVector {
        self.spin_plus_y.clone()
    }

    /// Returns the `|-y>` eigenstate `(|↑> - i|↓>) / sqrt(2)`.
    #[must_use]
    pub fn spin_minus_y(&self) -> StateVector {
        self.spin_minus_y.clone()
    }

    /// Constructs the pure Bloch-sphere state
    /// `|θ, φ> = cos(θ/2)|↑> + e^{iφ} sin(θ/2)|↓>`.
    ///
    /// Expectation values satisfy:
    /// `<Ŝ> = (ħ/2) * (sin θ cos φ, sin θ sin φ, cos θ)`.
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidParameter`] if `theta` or `phi` is non-finite.
    /// - [`SystemError::Core`] if the resulting state fails unit-norm validation
    ///   under `self.tolerance()`.
    pub fn bloch_state(&self, theta: f64, phi: f64) -> SystemResult<StateVector> {
        if !theta.is_finite() {
            return Err(SystemError::InvalidParameter {
                name: "theta",
                value: theta,
                reason: "polar angle theta must be finite",
            });
        }
        if !phi.is_finite() {
            return Err(SystemError::InvalidParameter {
                name: "phi",
                value: phi,
                reason: "azimuthal angle phi must be finite",
            });
        }
        let half = 0.5 * theta;
        let (sin_phi, cos_phi) = phi.sin_cos();
        let sin_half = half.sin();
        let amps = vec![
            c64_real(half.cos()),
            c64(sin_half * cos_phi, sin_half * sin_phi),
        ];
        Ok(StateVector::new(self.space.clone(), amps, self.tolerance)?)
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

    /// Returns the spin-1/2 operator `Ŝ_x = (ħ / 2) σ_x`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction errors.
    pub fn s_x(&self) -> SystemResult<HermitianOperator> {
        Ok(spin_x(1, self.units)?)
    }

    /// Returns the spin-1/2 operator `Ŝ_y = (ħ / 2) σ_y`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction errors.
    pub fn s_y(&self) -> SystemResult<HermitianOperator> {
        Ok(spin_y(1, self.units)?)
    }

    /// Returns the spin-1/2 operator `Ŝ_z = (ħ / 2) σ_z`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction errors.
    pub fn s_z(&self) -> SystemResult<HermitianOperator> {
        Ok(spin_z(1, self.units)?)
    }

    /// Builds the static `z`-axis field Hamiltonian
    /// `Ĥ_z(ω) = ω Ŝ_z = (ħ ω / 2) σ_z`.
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidParameter`] if `omega` is non-finite.
    /// - [`SystemError::Operator`] or [`SystemError::Core`] on validation or
    ///   overflow failures.
    pub fn hamiltonian_z(&self, omega: f64) -> SystemResult<Hamiltonian> {
        if !omega.is_finite() {
            return Err(SystemError::InvalidParameter {
                name: "omega",
                value: omega,
                reason: "Larmor angular frequency must be finite",
            });
        }
        let sz = self.s_z()?;
        Ok(Hamiltonian::from_weighted_terms(
            &[(omega, &sz)],
            self.units,
            self.tolerance,
        )?)
    }

    /// Builds the general static field Hamiltonian
    /// `Ĥ = ω_x Ŝ_x + ω_y Ŝ_y + ω_z Ŝ_z`.
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidParameter`] if any frequency component is
    ///   non-finite.
    /// - [`SystemError::Operator`] or [`SystemError::Core`] on validation or
    ///   overflow failures.
    pub fn hamiltonian_field(
        &self,
        omega_x: f64,
        omega_y: f64,
        omega_z: f64,
    ) -> SystemResult<Hamiltonian> {
        for (name, value) in [
            ("omega_x", omega_x),
            ("omega_y", omega_y),
            ("omega_z", omega_z),
        ] {
            if !value.is_finite() {
                return Err(SystemError::InvalidParameter {
                    name,
                    value,
                    reason: "field frequency component must be finite",
                });
            }
        }
        let sx = self.s_x()?;
        let sy = self.s_y()?;
        let sz = self.s_z()?;
        Ok(Hamiltonian::from_weighted_terms(
            &[(omega_x, &sx), (omega_y, &sy), (omega_z, &sz)],
            self.units,
            self.tolerance,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qsim_core::Observable;

    #[test]
    fn canonical_eigenstates_and_bloch_expectations() {
        let sys = SpinHalf::new().expect("valid");
        let tol = Tolerance::DEFAULT;
        let sx = sys.s_x().expect("ok");
        let sy = sys.s_y().expect("ok");
        let sz = sys.s_z().expect("ok");

        assert!(tol.approx_eq_real(sz.expectation_value(&sys.spin_up()).expect("ok"), 0.5));
        assert!(tol.approx_eq_real(sz.expectation_value(&sys.spin_down()).expect("ok"), -0.5));
        assert!(tol.approx_eq_real(sx.expectation_value(&sys.spin_plus_x()).expect("ok"), 0.5));
        assert!(tol.approx_eq_real(sx.expectation_value(&sys.spin_minus_x()).expect("ok"), -0.5));
        assert!(tol.approx_eq_real(sy.expectation_value(&sys.spin_plus_y()).expect("ok"), 0.5));
        assert!(tol.approx_eq_real(sy.expectation_value(&sys.spin_minus_y()).expect("ok"), -0.5));

        let theta = 1.1;
        let phi = 0.7;
        let psi = sys.bloch_state(theta, phi).expect("valid");
        assert!(tol.approx_eq_real(
            sx.expectation_value(&psi).expect("ok"),
            0.5 * theta.sin() * phi.cos()
        ));
        assert!(tol.approx_eq_real(
            sy.expectation_value(&psi).expect("ok"),
            0.5 * theta.sin() * phi.sin()
        ));
        assert!(tol.approx_eq_real(sz.expectation_value(&psi).expect("ok"), 0.5 * theta.cos()));
    }

    #[test]
    fn field_hamiltonian_eigenvalues_in_natural_and_si_units() {
        // Natural units
        let nat = SpinHalf::new().expect("valid");
        let h_nat = nat.hamiltonian_field(3.0, 4.0, 12.0).expect("valid");
        let evals = h_nat.eigenvalues().expect("ok");
        // |ω| = sqrt(9 + 16 + 144) = 13 -> eigenvalues ±6.5
        assert!(Tolerance::DEFAULT.approx_eq_real(evals[0], -6.5));
        assert!(Tolerance::DEFAULT.approx_eq_real(evals[1], 6.5));

        // SI units (use relative tolerance so ħ ~ 1e-34 isn't dwarfed by abs = 1e-12)
        let si = SpinHalf::with_units(Units::SI, Tolerance::DEFAULT).expect("valid");
        let omega = 1.0e10_f64;
        let h_si = si.hamiltonian_z(omega).expect("valid");
        let si_evals = h_si.eigenvalues().expect("ok");
        let expected = 0.5 * Units::SI.hbar() * omega;
        let rel_tol = Tolerance::new(0.0, 1e-12).expect("valid");
        assert!(rel_tol.approx_eq_real(si_evals[0], -expected));
        assert!(rel_tol.approx_eq_real(si_evals[1], expected));

        assert!(matches!(
            nat.hamiltonian_z(f64::NAN),
            Err(SystemError::InvalidParameter { .. })
        ));
        assert!(matches!(
            nat.bloch_state(f64::INFINITY, 0.0),
            Err(SystemError::InvalidParameter { .. })
        ));
    }
}
