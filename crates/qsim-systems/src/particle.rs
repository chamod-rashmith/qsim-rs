//! One-dimensional particle in an infinite potential well `[0, L]`.
//!
//! Discretizes the interval `(0, L)` using `M` uniformly spaced interior grid
//! points `x_j = (j + 1) * Δx` (`j = 0..M`, `Δx = L / (M + 1)`) with Dirichlet
//! boundary conditions `ψ(0) = ψ(L) = 0`.
//!
//! The second-order centered finite-difference kinetic operator is:
//!
//! ```text
//! T̂ = (ħ^2 / (2 m Δx^2)) * tridiag(-1, 2, -1)
//! ```
//!
//! # Discrete vs. Continuum Eigenvalues
//!
//! - **Exact continuum spectrum** (1-indexed `n >= 1`):
//!   `E_n = n^2 π^2 ħ^2 / (2 m L^2)`
//! - **Exact finite-difference matrix spectrum** (1-indexed `1 <= n <= M`):
//!   `E_n^FD = (2 ħ^2 / (m Δx^2)) * sin^2(n π / (2 (M + 1)))`
//!
//! As `Δx -> 0`, `E_n^FD` converges to `E_n` at second order `O(Δx^2)` for
//! fixed low-lying quantum numbers `n << M`.
//!
//! Note that [`ParticleInBox::hamiltonian_with_potential`] reuses the same
//! kinetic matrix and adds `diag(V(x_j))`, allowing callers to study finite
//! wells, barriers, or anharmonic potentials on a spatial grid.

use core::f64::consts::PI;

use qsim_core::{DenseOperator, HermitianOperator, HilbertSpace, StateVector, Units};
use qsim_math::{MatrixShape, Tolerance, c64_real};
use qsim_operators::Hamiltonian;

use crate::error::{SystemError, SystemResult};

/// Minimum number of interior grid points (`M >= 2`).
const MIN_INTERIOR_POINTS: usize = 2;

/// Converts a bounded `usize` into `f64` without lossy `as` casts.
fn index_to_f64(index: usize) -> SystemResult<f64> {
    let as_u32 = u32::try_from(index).map_err(|_| SystemError::InvalidTruncation {
        dim: index,
        min_dim: MIN_INTERIOR_POINTS,
    })?;
    Ok(f64::from(as_u32))
}

/// 1D particle in an infinite potential well `[0, L]` on a finite-difference
/// grid with `M` interior points.
///
/// # Examples
///
/// ```
/// use qsim_systems::ParticleInBox;
///
/// let box_sys = ParticleInBox::new(1.0, 20)?;
/// let evals = box_sys.hamiltonian()?.eigenvalues()?;
/// let exact_fd = box_sys.analytical_discrete_energy(1)?;
/// assert!((evals[0] - exact_fd).abs() < 1e-10);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ParticleInBox {
    space: HilbertSpace,
    length: f64,
    mass: f64,
    units: Units,
    tolerance: Tolerance,
}

impl ParticleInBox {
    /// Creates a particle-in-a-box model with `mass = 1.0`, [`Units::NATURAL`],
    /// and [`Tolerance::DEFAULT`].
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidParameter`] if `length` is non-finite or `<= 0.0`.
    /// - [`SystemError::InvalidTruncation`] if `num_interior_points < 2` or
    ///   `num_interior_points >= u32::MAX`.
    pub fn new(length: f64, num_interior_points: usize) -> SystemResult<Self> {
        Self::with_parameters(
            length,
            1.0,
            num_interior_points,
            Units::NATURAL,
            Tolerance::DEFAULT,
        )
    }

    /// Creates a particle-in-a-box model with explicit `length`, `mass`,
    /// `num_interior_points`, [`Units`], and [`Tolerance`].
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidParameter`] if `length` or `mass` is non-finite
    ///   or `<= 0.0`.
    /// - [`SystemError::InvalidTruncation`] if `num_interior_points < 2` or
    ///   `num_interior_points >= u32::MAX` (so `M + 1` fits in `u32`).
    pub fn with_parameters(
        length: f64,
        mass: f64,
        num_interior_points: usize,
        units: Units,
        tolerance: Tolerance,
    ) -> SystemResult<Self> {
        if !length.is_finite() || length <= 0.0 {
            return Err(SystemError::InvalidParameter {
                name: "length",
                value: length,
                reason: "well length L must be finite and strictly positive",
            });
        }
        if !mass.is_finite() || mass <= 0.0 {
            return Err(SystemError::InvalidParameter {
                name: "mass",
                value: mass,
                reason: "particle mass m must be finite and strictly positive",
            });
        }
        if num_interior_points < MIN_INTERIOR_POINTS
            || u32::try_from(num_interior_points + 1).is_err()
        {
            return Err(SystemError::InvalidTruncation {
                dim: num_interior_points,
                min_dim: MIN_INTERIOR_POINTS,
            });
        }
        let space = HilbertSpace::new(num_interior_points)?;
        Ok(Self {
            space,
            length,
            mass,
            units,
            tolerance,
        })
    }

    /// Returns the spatial-grid Hilbert space `H(M)`.
    #[must_use]
    pub const fn space(&self) -> &HilbertSpace {
        &self.space
    }

    /// Returns the well width `L`.
    #[must_use]
    pub const fn length(&self) -> f64 {
        self.length
    }

    /// Returns the particle mass `m`.
    #[must_use]
    pub const fn mass(&self) -> f64 {
        self.mass
    }

    /// Returns the number of interior grid points `M`.
    #[must_use]
    pub const fn num_interior_points(&self) -> usize {
        self.space.dim()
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

    /// Returns the uniform grid spacing `Δx = L / (M + 1)`.
    ///
    /// # Errors
    ///
    /// Propagates conversion errors if `M + 1` exceeds `u32::MAX` (prevented at
    /// construction time).
    pub fn grid_spacing(&self) -> SystemResult<f64> {
        let intervals = index_to_f64(self.num_interior_points() + 1)?;
        Ok(self.length / intervals)
    }

    /// Returns the interior grid coordinates `x_j = (j + 1) * Δx` for
    /// `j = 0..M`.
    ///
    /// # Errors
    ///
    /// Propagates conversion errors from [`Self::grid_spacing`].
    pub fn grid_points(&self) -> SystemResult<Vec<f64>> {
        let dx = self.grid_spacing()?;
        let mut pts = Vec::with_capacity(self.num_interior_points());
        for j in 0..self.num_interior_points() {
            pts.push(index_to_f64(j + 1)? * dx);
        }
        Ok(pts)
    }

    /// Returns the exact continuum infinite-well energy (1-indexed `level >= 1`):
    /// `E_n = n^2 π^2 ħ^2 / (2 m L^2)`.
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::LevelOutOfBounds`] if `level == 0`.
    pub fn analytical_continuum_energy(&self, level: usize) -> SystemResult<f64> {
        if level == 0 {
            return Err(SystemError::LevelOutOfBounds {
                index: 0,
                min_index: 1,
                max_index: self.num_interior_points(),
            });
        }
        let n = index_to_f64(level)?;
        let hbar = self.units.hbar();
        Ok((n * PI * hbar).powi(2) / (2.0 * self.mass * self.length * self.length))
    }

    /// Returns the exact eigenvalue of the finite-difference matrix (1-indexed
    /// `1 <= level <= M`):
    /// `E_n^FD = (2 ħ^2 / (m Δx^2)) * sin^2(n π / (2 (M + 1)))`.
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::LevelOutOfBounds`] if `level == 0` or
    /// `level > self.num_interior_points()`.
    pub fn analytical_discrete_energy(&self, level: usize) -> SystemResult<f64> {
        let m = self.num_interior_points();
        if level == 0 || level > m {
            return Err(SystemError::LevelOutOfBounds {
                index: level,
                min_index: 1,
                max_index: m,
            });
        }
        let dx = self.grid_spacing()?;
        let hbar = self.units.hbar();
        let n = index_to_f64(level)?;
        let denom = 2.0 * index_to_f64(m + 1)?;
        let s = (n * PI / denom).sin();
        Ok(2.0 * hbar * hbar * s * s / (self.mass * dx * dx))
    }

    /// Returns the normalized exact discrete eigenstate `ψ_n(x_j) ∝ sin(n π x_j / L)`
    /// for 1-indexed `1 <= level <= M`.
    ///
    /// Because the discrete sine vectors are exact eigenvectors of the
    /// tridiagonal Toeplitz matrix `tridiag(-1, 2, -1)`, their energy variance
    /// under [`Self::hamiltonian`] vanishes up to floating-point rounding.
    ///
    /// # Errors
    ///
    /// Returns [`SystemError::LevelOutOfBounds`] if `level == 0` or
    /// `level > self.num_interior_points()`.
    pub fn analytical_eigenstate(&self, level: usize) -> SystemResult<StateVector> {
        let m = self.num_interior_points();
        if level == 0 || level > m {
            return Err(SystemError::LevelOutOfBounds {
                index: level,
                min_index: 1,
                max_index: m,
            });
        }
        let n = index_to_f64(level)?;
        let intervals = index_to_f64(m + 1)?;
        let mut amps = Vec::with_capacity(m);
        for j in 0..m {
            // x_j / L = (j + 1) / (M + 1)
            let arg = n * PI * index_to_f64(j + 1)? / intervals;
            amps.push(c64_real(arg.sin()));
        }
        Ok(StateVector::from_amplitudes_normalized(
            self.space.clone(),
            amps,
            self.tolerance,
        )?)
    }

    /// Returns the diagonal grid position operator `x̂ = diag(x_0, ..., x_{M-1})`.
    ///
    /// # Errors
    ///
    /// Propagates operator construction or Hermiticity validation errors.
    pub fn position_operator(&self) -> SystemResult<HermitianOperator> {
        let diag: Vec<_> = self.grid_points()?.into_iter().map(c64_real).collect();
        let op = DenseOperator::diagonal(self.space.clone(), &diag)?;
        Ok(HermitianOperator::new(op, self.tolerance)?)
    }

    /// Returns the finite-difference kinetic energy operator
    /// `T̂ = (ħ^2 / (2 m Δx^2)) * tridiag(-1, 2, -1)`.
    ///
    /// # Errors
    ///
    /// Propagates dimension, overflow, or Hermiticity validation errors.
    pub fn kinetic_operator(&self) -> SystemResult<HermitianOperator> {
        let m = self.num_interior_points();
        let dx = self.grid_spacing()?;
        let hbar = self.units.hbar();
        let coeff = hbar * hbar / (2.0 * self.mass * dx * dx);
        let shape = MatrixShape::square(m)?;
        let mut data = vec![c64_real(0.0); shape.len()];

        for i in 0..m {
            data[i * m + i] = c64_real(2.0 * coeff);
            if i + 1 < m {
                data[i * m + (i + 1)] = c64_real(-coeff);
                data[(i + 1) * m + i] = c64_real(-coeff);
            }
        }
        let op = DenseOperator::from_row_major(self.space.clone(), data)?;
        Ok(HermitianOperator::new(op, self.tolerance)?)
    }

    /// Builds the free-particle infinite-well Hamiltonian `Ĥ = T̂` (`V = 0` on
    /// `(0, L)`).
    ///
    /// # Errors
    ///
    /// Propagates errors from [`Self::kinetic_operator`].
    pub fn hamiltonian(&self) -> SystemResult<Hamiltonian> {
        Ok(Hamiltonian::new(self.kinetic_operator()?, self.units))
    }

    /// Builds `Ĥ = T̂ + diag(V(x_j))` for an arbitrary finite potential function
    /// evaluated at the interior grid coordinates.
    ///
    /// # Errors
    ///
    /// - [`SystemError::InvalidParameter`] if `potential(x_j)` returns `NaN` or
    ///   `±Inf` at any grid point.
    /// - Propagates kinetic-operator or Hermiticity validation errors.
    pub fn hamiltonian_with_potential(
        &self,
        potential: impl Fn(f64) -> f64,
    ) -> SystemResult<Hamiltonian> {
        let kinetic = self.kinetic_operator()?;
        let pts = self.grid_points()?;
        let mut diag = Vec::with_capacity(pts.len());
        for x in pts {
            let v = potential(x);
            if !v.is_finite() {
                return Err(SystemError::InvalidParameter {
                    name: "potential(x)",
                    value: v,
                    reason: "potential energy must be finite at every interior grid point",
                });
            }
            diag.push(c64_real(v));
        }
        let v_op = DenseOperator::diagonal(self.space.clone(), &diag)?;
        let total = kinetic.as_operator().add(&v_op)?;
        Ok(Hamiltonian::from_dense(total, self.units, self.tolerance)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use qsim_core::Observable;

    #[test]
    fn finite_difference_spectrum_and_eigenstates_are_exact() {
        let box_sys = ParticleInBox::new(2.0, 15).expect("valid");
        let h = box_sys.hamiltonian().expect("ok");
        let evals = h.eigenvalues().expect("ok");
        // Tolerance accounts for eigenvalue scale ~ ħ^2 / (2 m Δx^2) ≈ 32.
        let tol = Tolerance::new(1e-10, 1e-10).expect("valid");

        for (idx, &e) in evals.iter().enumerate() {
            let level = idx + 1;
            let expected = box_sys.analytical_discrete_energy(level).expect("ok");
            assert!(tol.approx_eq_real(e, expected));
        }

        // Exact discrete ground state has <x> = L/2 and zero energy variance.
        let gs = box_sys.analytical_eigenstate(1).expect("ok");
        let x_op = box_sys.position_operator().expect("ok");
        assert!(tol.approx_eq_real(x_op.expectation_value(&gs).expect("ok"), 1.0));
        assert!(tol.approx_eq_real(
            h.energy_expectation(&gs).expect("ok"),
            box_sys.analytical_discrete_energy(1).expect("ok")
        ));
        assert!(tol.is_zero_real(h.energy_variance(&gs).expect("ok")));
    }

    #[test]
    fn second_order_spatial_convergence_to_continuum() {
        let errors: Vec<f64> = [19_usize, 39, 79]
            .into_iter()
            .map(|m| {
                let sys = ParticleInBox::new(1.0, m).expect("valid");
                let e_exact = sys.analytical_continuum_energy(1).expect("ok");
                let e_fd = sys.hamiltonian().expect("ok").eigenvalues().expect("ok")[0];
                (e_fd - e_exact).abs()
            })
            .collect();

        // Doubling (M + 1) from 20 -> 40 -> 80 cuts O(Δx^2) error by ~4x each step.
        let ratio_1 = errors[0] / errors[1];
        let ratio_2 = errors[1] / errors[2];
        assert!(ratio_1 > 3.9 && ratio_1 < 4.1, "ratio_1 = {ratio_1}");
        assert!(ratio_2 > 3.9 && ratio_2 < 4.1, "ratio_2 = {ratio_2}");
    }

    #[test]
    fn constant_potential_shifts_spectrum_and_validates_inputs() {
        let box_sys = ParticleInBox::new(1.0, 10).expect("valid");
        let base = box_sys
            .hamiltonian()
            .expect("ok")
            .eigenvalues()
            .expect("ok");
        let shift = 3.25;
        let shifted = box_sys
            .hamiltonian_with_potential(|_| shift)
            .expect("ok")
            .eigenvalues()
            .expect("ok");
        let tol = Tolerance::new(1e-10, 1e-10).expect("valid");
        for (a, b) in base.iter().zip(&shifted) {
            assert!(tol.approx_eq_real(*b, a + shift));
        }

        assert!(matches!(
            box_sys.hamiltonian_with_potential(|_| f64::NAN),
            Err(SystemError::InvalidParameter {
                name: "potential(x)",
                ..
            })
        ));
        assert!(matches!(
            ParticleInBox::new(0.0, 10),
            Err(SystemError::InvalidParameter { name: "length", .. })
        ));
        assert!(matches!(
            ParticleInBox::new(1.0, 1),
            Err(SystemError::InvalidTruncation { dim: 1, min_dim: 2 })
        ));
        assert!(matches!(
            box_sys.analytical_discrete_energy(0),
            Err(SystemError::LevelOutOfBounds { .. })
        ));
        assert!(matches!(
            box_sys.analytical_continuum_energy(0),
            Err(SystemError::LevelOutOfBounds { .. })
        ));
    }
}
