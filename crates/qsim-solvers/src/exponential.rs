//! Spectral matrix exponentials and cached unitary propagators.
//!
//! For any Hermitian operator `Â = V diag(λ) V†` and scalar `α ∈ ℂ`:
//!
//! ```text
//! exp(α Â) = V * diag(exp(α λ_0), ..., exp(α λ_{N-1})) * V†
//! ```
//!
//! For closed-system quantum evolution under a time-independent Hamiltonian
//! `Ĥ = V diag(E) V†`, setting `α = -i Δt / ħ` yields the exact unitary
//! propagator:
//!
//! ```text
//! Û(Δt) = exp(-i Ĥ Δt / ħ) = V * diag(e^{-i E_j Δt / ħ}) * V†
//! ```
//!
//! # Numerical Details
//!
//! - Pure imaginary exponentials `e^{i θ}` are evaluated via
//!   [`f64::sin_cos`] (`c64(cos θ, sin θ)`) rather than general complex `exp`,
//!   guaranteeing exact unit modulus `cos^2 θ + sin^2 θ = 1` to IEEE 754
//!   precision.
//! - [`SpectralPropagator`] caches the `O(N^3)` eigendecomposition once so
//!   evolving a state over `M` sample times requires only one `O(N^2)`
//!   projection (`c = V† |ψ_0>`) followed by one `O(N^2)` reconstruction per
//!   time point.

use qsim_core::{
    DenseOperator, HermitianOperator, HilbertSpace, StateVector, UnitaryOperator, Units,
};
use qsim_math::{
    Complex64, DenseMatrix, DenseVector, HermitianEigen, Tolerance, c64, is_finite_c64,
};
use qsim_operators::Hamiltonian;

use crate::error::{SolverError, SolverResult};

/// Evaluates the dimensionless phase factor `exp(-i * energy * dt / hbar)` via
/// `sin_cos`, rejecting non-finite phases explicitly.
fn unitary_phase_factor(energy: f64, dt: f64, hbar: f64) -> SolverResult<Complex64> {
    let phase = -energy * dt / hbar;
    if !phase.is_finite() {
        return Err(SolverError::NonFinitePhase { energy, dt, hbar });
    }
    let (sin_p, cos_p) = phase.sin_cos();
    Ok(c64(cos_p, sin_p))
}

/// Computes the dense matrix exponential `exp(alpha * operator)` for any
/// Hermitian operator `Â` and finite complex scalar `alpha`.
///
/// Uses `operator.tolerance()` internally when computing the spectral
/// decomposition via [`HermitianOperator::eigensystem`]. Supports both unitary
/// evolution (`alpha = -i * dt / hbar`) and imaginary-time / thermal density
/// operators (`alpha = -beta`).
///
/// # Errors
///
/// - [`SolverError::Math`] (`NonFiniteScalar`) if `alpha` or any resulting
///   exponential entry `exp(alpha * λ_j)` overflows.
/// - Propagates eigendecomposition errors from [`HermitianOperator::eigensystem`].
///
/// # Examples
///
/// ```
/// use qsim_math::{c64_real, Tolerance};
/// use qsim_operators::pauli_z;
/// use qsim_solvers::hermitian_matrix_exponential;
///
/// let beta = 0.5_f64;
/// let op = hermitian_matrix_exponential(&pauli_z()?, c64_real(-beta))?;
/// // exp(-β σ_z) = diag(e^{-β}, e^{+β})
/// assert!(Tolerance::DEFAULT.approx_eq_complex(op.matrix().get(0, 0)?, c64_real((-beta).exp())));
/// assert!(Tolerance::DEFAULT.approx_eq_complex(op.matrix().get(1, 1)?, c64_real(beta.exp())));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub fn hermitian_matrix_exponential(
    operator: &HermitianOperator,
    alpha: Complex64,
) -> SolverResult<DenseOperator> {
    if !is_finite_c64(alpha) {
        return Err(SolverError::Math(qsim_math::MathError::NonFiniteScalar));
    }
    let eigen = operator.eigensystem()?;
    let mut diag_entries = Vec::with_capacity(eigen.dim());
    for &lambda in eigen.eigenvalues() {
        let value = (alpha * lambda).exp();
        if !is_finite_c64(value) {
            return Err(SolverError::Math(qsim_math::MathError::NonFiniteScalar));
        }
        diag_entries.push(value);
    }
    let diag = DenseMatrix::diagonal(&diag_entries)?;
    let v = eigen.eigenvectors();
    let exp_mat = v.matmul(&diag)?.matmul(&v.adjoint())?;
    let result = DenseOperator::new(operator.space().clone(), exp_mat)?;
    Ok(result)
}

/// Convenience helper constructing the unitary propagator
/// `Û(dt) = exp(-i Ĥ dt / ħ)` for a single time offset `dt`.
///
/// When evaluating multiple time offsets for the same Hamiltonian, construct a
/// [`SpectralPropagator`] once to amortize the `O(N^3)` eigendecomposition.
///
/// # Errors
///
/// Propagates errors from [`SpectralPropagator::new`] and
/// [`SpectralPropagator::operator_at`].
pub fn spectral_unitary_propagator(
    hamiltonian: &Hamiltonian,
    dt: f64,
    tolerance: Tolerance,
) -> SolverResult<UnitaryOperator> {
    SpectralPropagator::new(hamiltonian, tolerance)?.operator_at(dt)
}

/// Cached spectral decomposition enabling repeated exact propagation under a
/// time-independent Hamiltonian `Ĥ = V diag(E) V†`.
///
/// # Complexity
///
/// - Construction ([`Self::new`]): `O(N^3)` time, `O(N^2)` memory.
/// - Per-step state propagation ([`Self::project_state`] +
///   [`Self::reconstruct_evolved_vector`]): `O(N^2)` time, `O(N)` temporary
///   phase buffer.
/// - Full propagator matrix ([`Self::operator_at`]): `O(N^3)` time.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralPropagator {
    space: HilbertSpace,
    units: Units,
    eigen: HermitianEigen,
    tolerance: Tolerance,
}

impl SpectralPropagator {
    /// Diagonalizes `hamiltonian` once and caches the spectral factors.
    ///
    /// # Errors
    ///
    /// Propagates eigendecomposition errors from [`Hamiltonian::eigensystem`].
    pub fn new(hamiltonian: &Hamiltonian, tolerance: Tolerance) -> SolverResult<Self> {
        let eigen = hamiltonian.eigensystem()?;
        Ok(Self {
            space: hamiltonian.space().clone(),
            units: hamiltonian.units(),
            eigen,
            tolerance,
        })
    }

    /// Returns the Hilbert space on which this propagator acts.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.space
    }

    /// Returns the [`Units`] (`ħ` convention) inherited from the Hamiltonian.
    #[must_use]
    pub const fn units(&self) -> Units {
        self.units
    }

    /// Returns the cached energy eigenvalues sorted in nondecreasing order.
    #[must_use]
    pub fn eigenvalues(&self) -> &[f64] {
        self.eigen.eigenvalues()
    }

    /// Returns a reference to the cached [`HermitianEigen`] decomposition.
    #[must_use]
    pub const fn eigensystem(&self) -> &HermitianEigen {
        &self.eigen
    }

    /// Returns the validation tolerance associated with this propagator.
    #[must_use]
    pub const fn tolerance(&self) -> Tolerance {
        self.tolerance
    }

    /// Assembles the validated unitary propagator matrix
    /// `Û(dt) = V diag(e^{-i E_j dt / ħ}) V†`.
    ///
    /// # Errors
    ///
    /// - [`SolverError::NonFinitePhase`] if `dt` is non-finite or any phase
    ///   `-E_j * dt / ħ` overflows.
    /// - [`SolverError::Core`] if the reconstructed matrix fails unitarity
    ///   validation under `self.tolerance()`.
    pub fn operator_at(&self, dt: f64) -> SolverResult<UnitaryOperator> {
        if !dt.is_finite() {
            return Err(SolverError::NonFinitePhase {
                energy: 0.0,
                dt,
                hbar: self.units.hbar(),
            });
        }
        let hbar = self.units.hbar();
        let mut phases = Vec::with_capacity(self.eigen.dim());
        for &energy in self.eigen.eigenvalues() {
            phases.push(unitary_phase_factor(energy, dt, hbar)?);
        }
        let diag = DenseMatrix::diagonal(&phases)?;
        let v = self.eigen.eigenvectors();
        let mat = v.matmul(&diag)?.matmul(&v.adjoint())?;
        let op = DenseOperator::new(self.space.clone(), mat)?;
        Ok(UnitaryOperator::new(op, self.tolerance)?)
    }

    /// Projects a normalized state vector into the Hamiltonian's energy
    /// eigenbasis: `c = V† |ψ>`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::Core`] (`HilbertSpaceMismatch`) if
    /// `state.space() != self.space()`, or [`SolverError::Math`] on overflow.
    pub fn project_state(&self, state: &StateVector) -> SolverResult<DenseVector> {
        if state.space() != &self.space {
            return Err(SolverError::Core(
                qsim_core::CoreError::HilbertSpaceMismatch {
                    expected: self.space.clone(),
                    actual: state.space().clone(),
                },
            ));
        }
        let coeffs = self
            .eigen
            .eigenvectors()
            .adjoint()
            .matvec(state.as_vector())?;
        Ok(coeffs)
    }

    /// Evolves cached eigenbasis coefficients `c` by `dt` and transforms back
    /// to the computational basis: `|ψ(t_0 + dt)> = V (e^{-i E_j dt / ħ} c_j)`.
    ///
    /// Returns a raw [`DenseVector`] so callers (such as
    /// [`EvolutionSolver`](crate::EvolutionSolver)) can inspect norm drift
    /// before enforcing [`StateVector`] normalization checks.
    ///
    /// # Errors
    ///
    /// - [`SolverError::NonFinitePhase`] if `dt` is non-finite or any phase
    ///   overflows.
    /// - [`SolverError::Math`] on length mismatch or numeric overflow.
    pub fn reconstruct_evolved_vector(
        &self,
        eigen_coeffs: &DenseVector,
        dt: f64,
    ) -> SolverResult<DenseVector> {
        if !dt.is_finite() {
            return Err(SolverError::NonFinitePhase {
                energy: 0.0,
                dt,
                hbar: self.units.hbar(),
            });
        }
        if eigen_coeffs.len() != self.eigen.dim() {
            return Err(SolverError::Math(qsim_math::MathError::LengthMismatch {
                expected: self.eigen.dim(),
                actual: eigen_coeffs.len(),
            }));
        }
        let hbar = self.units.hbar();
        let mut phased = Vec::with_capacity(self.eigen.dim());
        for (&energy, &coeff) in self.eigen.eigenvalues().iter().zip(eigen_coeffs.as_slice()) {
            let phase = unitary_phase_factor(energy, dt, hbar)?;
            phased.push(phase * coeff);
        }
        let phased_vec = DenseVector::new(phased)?;
        Ok(self.eigen.eigenvectors().matvec(&phased_vec)?)
    }

    /// Evolves `initial_state` by time offset `dt`, validating norm
    /// preservation without silent renormalization.
    ///
    /// Short-circuits `dt == 0.0` to return `initial_state.clone()` exactly.
    ///
    /// # Errors
    ///
    /// Propagates space-mismatch, non-finite phase, or normalization errors.
    pub fn evolve_state(&self, initial_state: &StateVector, dt: f64) -> SolverResult<StateVector> {
        if initial_state.space() != &self.space {
            return Err(SolverError::Core(
                qsim_core::CoreError::HilbertSpaceMismatch {
                    expected: self.space.clone(),
                    actual: initial_state.space().clone(),
                },
            ));
        }
        if !dt.is_finite() {
            return Err(SolverError::NonFinitePhase {
                energy: 0.0,
                dt,
                hbar: self.units.hbar(),
            });
        }
        if dt == 0.0 {
            return Ok(initial_state.clone());
        }
        let coeffs = self.project_state(initial_state)?;
        let evolved = self.reconstruct_evolved_vector(&coeffs, dt)?;
        Ok(StateVector::from_vector(
            self.space.clone(),
            evolved,
            self.tolerance,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qsim_math::c64_real;
    use qsim_operators::pauli_x;
    use qsim_systems::SpinHalf;

    #[test]
    fn propagator_identity_group_property_and_time_reversal() {
        let sys = SpinHalf::new().expect("valid");
        let h = sys.hamiltonian_field(1.2, -0.7, 2.3).expect("valid");
        let tol = Tolerance::DEFAULT;
        let prop = SpectralPropagator::new(&h, tol).expect("valid");

        // U(0) = I
        let u0 = prop.operator_at(0.0).expect("ok");
        let id = DenseOperator::identity(sys.space().clone()).expect("ok");
        assert!(u0.as_operator().approx_eq(&id, tol));

        // U(t1 + t2) = U(t2) U(t1)
        let t1 = 1.3;
        let t2 = 2.7;
        let u1 = prop.operator_at(t1).expect("ok");
        let u2 = prop.operator_at(t2).expect("ok");
        let u12_direct = prop.operator_at(t1 + t2).expect("ok");
        let u12_composed = u2.compose(&u1, tol).expect("ok");
        assert!(
            u12_direct
                .as_operator()
                .approx_eq(u12_composed.as_operator(), tol)
        );

        // Time reversal: U(-t) U(t) |ψ> = |ψ>
        let psi0 = sys.bloch_state(0.9, 1.4).expect("valid");
        let psi_t = prop.evolve_state(&psi0, t1).expect("ok");
        let back = prop.evolve_state(&psi_t, -t1).expect("ok");
        assert!(back.approx_eq(&psi0, tol));

        // Convenience helper matches cached operator_at
        let u_conv = spectral_unitary_propagator(&h, t1, tol).expect("ok");
        assert!(u_conv.as_operator().approx_eq(u1.as_operator(), tol));
    }

    #[test]
    fn hermitian_matrix_exponential_imaginary_time_and_errors() {
        let tol = Tolerance::DEFAULT;
        // exp(-β σ_x) = cosh(β) I - sinh(β) σ_x
        let beta = 0.8_f64;
        let sx = pauli_x().expect("valid");
        let out = hermitian_matrix_exponential(&sx, c64_real(-beta)).expect("ok");
        assert!(tol.approx_eq_complex(out.matrix().get(0, 0).expect("ok"), c64_real(beta.cosh())));
        assert!(tol.approx_eq_complex(out.matrix().get(0, 1).expect("ok"), c64_real(-beta.sinh())));

        assert!(hermitian_matrix_exponential(&sx, c64_real(f64::NAN)).is_err());

        let sys = SpinHalf::new().expect("valid");
        let h = sys.hamiltonian_z(1.0).expect("valid");
        let prop = SpectralPropagator::new(&h, tol).expect("ok");
        assert!(matches!(
            prop.operator_at(f64::INFINITY),
            Err(SolverError::NonFinitePhase { .. })
        ));
    }
}
