//! Quantum harmonic oscillator truncated to a finite Fock basis.
//!
//! Represents the 1D quantum harmonic oscillator in the truncated energy /
//! number-state basis `{|0>, |1>, ..., |N-1>}` (`N >= 2`):
//!
//! - Annihilation operator: `<n - 1 | â | n> = sqrt(n)` for `n = 1..N`.
//! - Creation operator: `â†`.
//! - Number operator: `N̂ = â† â = diag(0, 1, ..., N - 1)`.
//! - Position operator: `x̂ = sqrt(ħ / (2 m ω)) * (â + â†)`.
//! - Momentum operator: `p̂ = i * sqrt(m ħ ω / 2) * (â† - â)`.
//! - Hamiltonian: `Ĥ = ħ ω (N̂ + (1/2) I)`, with exact eigenvalues
//!   `E_n = ħ ω (n + 1/2)`.
//!
//! # Truncation Artifacts (Important!)
//!
//! Because the infinite-dimensional Fock space is truncated at `|N - 1>`:
//!
//! - The canonical commutator satisfies `[â, â†]_{nn} = 1` for all interior
//!   levels `n < N - 1`, **but equals `-(N - 1)` at the boundary `n = N - 1`**.
//! - Likewise `[x̂, p̂]_{nn} = i ħ` holds on `n < N - 1` and fails at `n = N - 1`.
//! - Coherent states `|α>` have an infinite Poisson tail beyond `N - 1`; use
//!   [`HarmonicOscillator::coherent_truncation_tail_weight`] to inspect how much
//!   probability weight was discarded before renormalization.

use qsim_core::{DenseOperator, HermitianOperator, HilbertSpace, StateVector, Units};
use qsim_math::{
    Complex64, MatrixShape, Tolerance, c64_imag, c64_real, is_finite_c64, norm_sq_c64,
};
use qsim_operators::Hamiltonian;

use crate::error::{SystemError, SystemResult};

/// Minimum allowed Fock-basis truncation dimension (`N >= 2`).
const MIN_TRUNCATION_DIM: usize = 2;

/// Converts a bounded `usize` into `f64` without lossy `as` casts.
fn index_to_f64(index: usize) -> SystemResult<f64> {
    let as_u32 = u32::try_from(index).map_err(|_| SystemError::InvalidTruncation {
        dim: index,
        min_dim: MIN_TRUNCATION_DIM,
    })?;
    Ok(f64::from(as_u32))
}

/// Truncated Fock-basis 1D quantum harmonic oscillator.
///
/// # Examples
///
/// ```
/// use qsim_systems::HarmonicOscillator;
///
/// let sho = HarmonicOscillator::new(10, 2.0)?;
/// let evals = sho.hamiltonian()?.eigenvalues()?;
/// // Ground state E_0 = ħ ω / 2 = 1.0, first excited E_1 = 3.0
/// assert!((evals[0] - 1.0).abs() < 1e-12);
/// assert!((evals[1] - 3.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonicOscillator {
    space: HilbertSpace,
    mass: f64,
    angular_frequency: f64,
    units: Units,
    tolerance: Tolerance,
}

impl HarmonicOscillator {
    /// Creates a harmonic oscillator with `mass = 1.0`, [`Units::NATURAL`], and
    /// [`Tolerance::DEFAULT`].
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidTruncation`] if `dim < 2` or `dim > u32::MAX`.
    /// - [`SystemError::InvalidParameter`] if `angular_frequency` is non-finite
    ///   or `<= 0.0`.
    pub fn new(dim: usize, angular_frequency: f64) -> SystemResult<Self> {
        Self::with_parameters(
            dim,
            1.0,
            angular_frequency,
            Units::NATURAL,
            Tolerance::DEFAULT,
        )
    }

    /// Creates a harmonic oscillator with explicit `mass`, `angular_frequency`,
    /// [`Units`], and [`Tolerance`].
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidTruncation`] if `dim < 2` or `dim > u32::MAX`.
    /// - [`SystemError::InvalidParameter`] if `mass` or `angular_frequency` is
    ///   non-finite or `<= 0.0`.
    pub fn with_parameters(
        dim: usize,
        mass: f64,
        angular_frequency: f64,
        units: Units,
        tolerance: Tolerance,
    ) -> SystemResult<Self> {
        if dim < MIN_TRUNCATION_DIM || u32::try_from(dim).is_err() {
            return Err(SystemError::InvalidTruncation {
                dim,
                min_dim: MIN_TRUNCATION_DIM,
            });
        }
        if !mass.is_finite() || mass <= 0.0 {
            return Err(SystemError::InvalidParameter {
                name: "mass",
                value: mass,
                reason: "mass must be finite and strictly positive",
            });
        }
        if !angular_frequency.is_finite() || angular_frequency <= 0.0 {
            return Err(SystemError::InvalidParameter {
                name: "angular_frequency",
                value: angular_frequency,
                reason: "angular frequency ω must be finite and strictly positive",
            });
        }
        let space = HilbertSpace::new(dim)?;
        Ok(Self {
            space,
            mass,
            angular_frequency,
            units,
            tolerance,
        })
    }

    /// Returns the truncated Fock Hilbert space `H(N)`.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.space
    }

    /// Returns the Fock truncation dimension `N`.
    #[must_use]
    pub const fn dim(&self) -> usize {
        self.space.dim()
    }

    /// Returns the particle mass `m`.
    #[must_use]
    pub const fn mass(&self) -> f64 {
        self.mass
    }

    /// Returns the oscillator angular frequency `ω`.
    #[must_use]
    pub const fn angular_frequency(&self) -> f64 {
        self.angular_frequency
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

    /// Returns the truncated annihilation operator `â` with
    /// `<n - 1 | â | n> = sqrt(n)`.
    ///
    /// # Errors
    ///
    /// Propagates dimension or numeric overflow errors.
    pub fn annihilation(&self) -> SystemResult<DenseOperator> {
        let dim = self.dim();
        let shape = MatrixShape::square(dim)?;
        let mut data = vec![c64_real(0.0); shape.len()];
        for n in 1..dim {
            let n_f = index_to_f64(n)?;
            data[(n - 1) * dim + n] = c64_real(n_f.sqrt());
        }
        Ok(DenseOperator::from_row_major(self.space.clone(), data)?)
    }

    /// Returns the truncated creation operator `â†`.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::annihilation`].
    pub fn creation(&self) -> SystemResult<DenseOperator> {
        Ok(self.annihilation()?.adjoint())
    }

    /// Returns the number operator `N̂ = diag(0, 1, ..., N - 1)`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction or Hermiticity validation errors.
    pub fn number_operator(&self) -> SystemResult<HermitianOperator> {
        let mut diag = Vec::with_capacity(self.dim());
        for n in 0..self.dim() {
            diag.push(c64_real(index_to_f64(n)?));
        }
        let op = DenseOperator::diagonal(self.space.clone(), &diag)?;
        Ok(HermitianOperator::new(op, self.tolerance)?)
    }

    /// Returns the truncated position operator
    /// `x̂ = sqrt(ħ / (2 m ω)) * (â + â†)`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction or Hermiticity validation errors.
    pub fn position_operator(&self) -> SystemResult<HermitianOperator> {
        let a = self.annihilation()?;
        let a_dag = a.adjoint();
        let scale = (self.units.hbar() / (2.0 * self.mass * self.angular_frequency)).sqrt();
        let op = a.add(&a_dag)?.scale(c64_real(scale))?;
        Ok(HermitianOperator::new(op, self.tolerance)?)
    }

    /// Returns the truncated momentum operator
    /// `p̂ = i * sqrt(m ħ ω / 2) * (â† - â)`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction or Hermiticity validation errors.
    pub fn momentum_operator(&self) -> SystemResult<HermitianOperator> {
        let a = self.annihilation()?;
        let a_dag = a.adjoint();
        let scale = (0.5 * self.mass * self.units.hbar() * self.angular_frequency).sqrt();
        let op = a_dag.sub(&a)?.scale(c64_imag(scale))?;
        Ok(HermitianOperator::new(op, self.tolerance)?)
    }

    /// Returns the oscillator Hamiltonian `Ĥ = ħ ω (N̂ + 0.5 I)`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction or Hermiticity validation errors.
    pub fn hamiltonian(&self) -> SystemResult<Hamiltonian> {
        let hbar_omega = self.units.hbar() * self.angular_frequency;
        let mut diag = Vec::with_capacity(self.dim());
        for n in 0..self.dim() {
            diag.push(c64_real(hbar_omega * (index_to_f64(n)? + 0.5)));
        }
        let op = DenseOperator::diagonal(self.space.clone(), &diag)?;
        Ok(Hamiltonian::from_dense(op, self.units, self.tolerance)?)
    }

    /// Returns the Fock energy eigenstate `|n>`.
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::LevelOutOfBounds`] if `n >= self.dim()`.
    pub fn fock_state(&self, n: usize) -> SystemResult<StateVector> {
        if n >= self.dim() {
            return Err(SystemError::LevelOutOfBounds {
                index: n,
                min_index: 0,
                max_index: self.dim() - 1,
            });
        }
        Ok(StateVector::basis(self.space.clone(), n)?)
    }

    /// Returns the truncated, explicitly normalized coherent state `|α>`
    /// with amplitudes proportional to `α^n / sqrt(n!)`.
    ///
    /// Amplitudes are generated via the recurrence `c_n = c_{n-1} * α / sqrt(n)`
    /// rather than evaluating `n!`, avoiding `f64` overflow for `N > 170`.
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidParameter`] if `alpha` has non-finite components.
    /// - [`SystemError::Core`] or [`SystemError::Math`] if recurrence overflow
    ///   occurs or normalization fails.
    pub fn coherent_state(&self, alpha: Complex64) -> SystemResult<StateVector> {
        if !is_finite_c64(alpha) {
            return Err(SystemError::InvalidParameter {
                name: "alpha",
                value: f64::NAN,
                reason: "coherent state displacement α must be finite",
            });
        }
        let mut amps = Vec::with_capacity(self.dim());
        let mut current = c64_real(1.0);
        amps.push(current);
        for n in 1..self.dim() {
            current = current * alpha / index_to_f64(n)?.sqrt();
            if !is_finite_c64(current) {
                return Err(SystemError::Math(qsim_math::MathError::NonFiniteScalar));
            }
            amps.push(current);
        }
        Ok(StateVector::from_amplitudes_normalized(
            self.space.clone(),
            amps,
            self.tolerance,
        )?)
    }

    /// Computes the discarded Poisson tail probability
    /// `1 - exp(-|α|^2) * sum_{n=0}^{N-1} |α|^{2n} / n!` for a coherent state
    /// truncated at dimension `N`.
    ///
    /// Values near `0.0` indicate the Fock truncation captures `|α>` accurately;
    /// large values warn that `dim` should be increased.
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::InvalidParameter`] if `alpha` is non-finite.
    pub fn coherent_truncation_tail_weight(&self, alpha: Complex64) -> SystemResult<f64> {
        if !is_finite_c64(alpha) {
            return Err(SystemError::InvalidParameter {
                name: "alpha",
                value: f64::NAN,
                reason: "coherent state displacement α must be finite",
            });
        }
        let mu = norm_sq_c64(alpha);
        if !mu.is_finite() {
            return Err(SystemError::InvalidParameter {
                name: "alpha",
                value: f64::INFINITY,
                reason: "|α|^2 overflows f64",
            });
        }
        let mut term = (-mu).exp();
        let mut captured = term;
        for n in 1..self.dim() {
            term *= mu / index_to_f64(n)?;
            captured += term;
        }
        // Clamp rounding noise at the boundary of [0, 1].
        Ok((1.0 - captured).clamp(0.0, 1.0))
    }

    /// Returns the exact harmonic-oscillator energy `E_n = ħ ω (n + 1/2)`.
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::LevelOutOfBounds`] if `n >= self.dim()`.
    pub fn analytical_energy(&self, n: usize) -> SystemResult<f64> {
        if n >= self.dim() {
            return Err(SystemError::LevelOutOfBounds {
                index: n,
                min_index: 0,
                max_index: self.dim() - 1,
            });
        }
        Ok(self.units.hbar() * self.angular_frequency * (index_to_f64(n)? + 0.5))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qsim_core::Observable;
    use qsim_math::c64;
    use qsim_operators::commutator;

    #[test]
    fn spectrum_and_truncation_boundary_commutators() {
        let dim = 8;
        let omega = 1.7;
        let sho = HarmonicOscillator::new(dim, omega).expect("valid");
        let tol = Tolerance::DEFAULT;

        // Exact eigenvalues E_n = ħ ω (n + 1/2)
        let evals = sho.hamiltonian().expect("ok").eigenvalues().expect("ok");
        for (n, &e) in evals.iter().enumerate() {
            assert!(tol.approx_eq_real(e, sho.analytical_energy(n).expect("ok")));
        }

        // [â, â†] = diag(1, 1, ..., 1, -(N-1))
        let a = sho.annihilation().expect("ok");
        let a_dag = sho.creation().expect("ok");
        let comm_a = commutator(&a, &a_dag).expect("ok");
        for n in 0..dim {
            let expected = if n + 1 < dim {
                1.0
            } else {
                -f64::from(u32::try_from(dim - 1).expect("small"))
            };
            assert!(
                tol.approx_eq_complex(comm_a.matrix().get(n, n).expect("ok"), c64_real(expected))
            );
        }

        // [x̂, p̂]_{nn} = i ħ for all interior levels n < N - 1
        let x = sho.position_operator().expect("ok");
        let p = sho.momentum_operator().expect("ok");
        let comm_xp = commutator(x.as_operator(), p.as_operator()).expect("ok");
        for n in 0..(dim - 1) {
            assert!(tol.approx_eq_complex(comm_xp.matrix().get(n, n).expect("ok"), c64_imag(1.0)));
        }
    }

    #[test]
    fn coherent_state_moments_and_minimum_uncertainty() {
        let sho =
            HarmonicOscillator::with_parameters(25, 1.5, 2.0, Units::NATURAL, Tolerance::DEFAULT)
                .expect("valid");
        let alpha = c64(1.5, -0.5);
        let tail = sho.coherent_truncation_tail_weight(alpha).expect("ok");
        assert!(tail < 1e-10, "tail weight should be negligible: {tail}");

        let psi = sho.coherent_state(alpha).expect("valid");
        let n_op = sho.number_operator().expect("ok");
        let x_op = sho.position_operator().expect("ok");
        let p_op = sho.momentum_operator().expect("ok");

        let tol = Tolerance::new(1e-8, 1e-8).expect("valid");
        assert!(tol.approx_eq_real(
            n_op.expectation_value(&psi).expect("ok"),
            norm_sq_c64(alpha)
        ));
        let x_expected = (2.0 / (sho.mass() * sho.angular_frequency())).sqrt() * alpha.re;
        let p_expected = (2.0 * sho.mass() * sho.angular_frequency()).sqrt() * alpha.im;
        assert!(tol.approx_eq_real(x_op.expectation_value(&psi).expect("ok"), x_expected));
        assert!(tol.approx_eq_real(p_op.expectation_value(&psi).expect("ok"), p_expected));

        let dx = x_op.std_dev(&psi).expect("ok");
        let dp = p_op.std_dev(&psi).expect("ok");
        // Heisenberg minimum-uncertainty state: Δx * Δp = ħ / 2
        assert!(tol.approx_eq_real(dx * dp, 0.5));
    }

    #[test]
    fn validates_parameters_and_bounds() {
        assert!(matches!(
            HarmonicOscillator::new(1, 1.0),
            Err(SystemError::InvalidTruncation { dim: 1, min_dim: 2 })
        ));
        assert!(matches!(
            HarmonicOscillator::with_parameters(4, 0.0, 1.0, Units::NATURAL, Tolerance::DEFAULT),
            Err(SystemError::InvalidParameter { name: "mass", .. })
        ));
        assert!(matches!(
            HarmonicOscillator::new(4, -2.0),
            Err(SystemError::InvalidParameter {
                name: "angular_frequency",
                ..
            })
        ));
        let sho = HarmonicOscillator::new(4, 1.0).expect("valid");
        assert!(matches!(
            sho.fock_state(4),
            Err(SystemError::LevelOutOfBounds { .. })
        ));
        assert!(matches!(
            sho.analytical_energy(4),
            Err(SystemError::LevelOutOfBounds { .. })
        ));
    }
}
