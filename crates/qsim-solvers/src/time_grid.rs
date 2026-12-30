//! Validated, strictly increasing sample-time grids for quantum dynamics.
//!
//! A [`TimeGrid`] specifies the ordered instants `t_0 < t_1 < ... < t_M` at
//! which an evolution solver records `|ψ(t_k)>`.
//!
//! # Uniform Grid Precision
//!
//! [`TimeGrid::uniform`] generates `num_steps + 1` points covering `[t_start, t_end]`
//! **inclusively**, pinning `points[0] = t_start` and
//! `points[num_steps] = t_end` exactly. Interior points are computed as
//! `t_start + span * (k / num_steps)` rather than repeated addition
//! `t += dt`, avoiding cumulative floating-point drift. Every consecutive pair
//! is checked for strict monotonicity (`p > prev`), catching spans too tiny
//! to resolve in `f64`.

use qsim_math::Tolerance;

use crate::error::{SolverError, SolverResult};

/// A validated, non-empty, strictly increasing sequence of finite sample times
/// `t_0 < t_1 < ... < t_M`.
///
/// # Invariants
///
/// - `self.len() >= 1`
/// - Every point is finite (`!NaN && !±Inf`).
/// - For all `i`, `points[i] < points[i + 1]`.
///
/// # Examples
///
/// ```
/// use qsim_solvers::TimeGrid;
///
/// let grid = TimeGrid::uniform(0.0, 10.0, 100)?;
/// assert_eq!(grid.len(), 101);
/// assert_eq!(grid.num_steps(), 100);
/// assert_eq!(grid.t_start(), 0.0);
/// assert_eq!(grid.t_end(), 10.0);
/// # Ok::<(), qsim_solvers::SolverError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct TimeGrid {
    points: Vec<f64>,
}

impl TimeGrid {
    /// Creates a uniform grid of `num_steps + 1` points spanning
    /// `[t_start, t_end]` inclusively.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidTimeGrid`] if:
    /// - `t_start` or `t_end` is non-finite.
    /// - `t_end <= t_start`.
    /// - `t_end - t_start` overflows `f64`.
    /// - `num_steps == 0` or exceeds `u32::MAX`.
    /// - Adjacent grid points collapse to equal `f64` values due to precision
    ///   limits.
    pub fn uniform(t_start: f64, t_end: f64, num_steps: usize) -> SolverResult<Self> {
        if !t_start.is_finite() || !t_end.is_finite() {
            return Err(SolverError::InvalidTimeGrid {
                reason: "t_start and t_end must be finite",
            });
        }
        if t_end <= t_start {
            return Err(SolverError::InvalidTimeGrid {
                reason: "t_end must be strictly greater than t_start",
            });
        }
        if num_steps == 0 {
            return Err(SolverError::InvalidTimeGrid {
                reason: "num_steps must be at least 1",
            });
        }
        let steps_u32 = u32::try_from(num_steps).map_err(|_| SolverError::InvalidTimeGrid {
            reason: "num_steps exceeds u32::MAX",
        })?;
        let span = t_end - t_start;
        if !span.is_finite() {
            return Err(SolverError::InvalidTimeGrid {
                reason: "t_end - t_start overflows f64",
            });
        }

        let steps_f = f64::from(steps_u32);
        let mut points = Vec::with_capacity(num_steps + 1);
        points.push(t_start);
        for k in 1..num_steps {
            let k_u32 = u32::try_from(k).map_err(|_| SolverError::InvalidTimeGrid {
                reason: "step index exceeds u32::MAX",
            })?;
            // Compute directly from `t_start + span * (k / N)` to avoid
            // accumulating rounding error from repeated `t += dt`.
            let t = t_start + span * (f64::from(k_u32) / steps_f);
            let prev = points[k - 1];
            if !t.is_finite() || t <= prev {
                return Err(SolverError::InvalidTimeGrid {
                    reason: "uniform spacing cannot be represented distinctly in f64",
                });
            }
            points.push(t);
        }
        let prev = points[num_steps - 1];
        if t_end <= prev {
            return Err(SolverError::InvalidTimeGrid {
                reason: "uniform spacing cannot be represented distinctly in f64",
            });
        }
        points.push(t_end);
        Ok(Self { points })
    }

    /// Creates a `TimeGrid` from an explicit list of finite, strictly
    /// increasing sample times (allowing adaptive or non-uniform sampling).
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidTimeGrid`] if `points` is empty, contains
    /// any non-finite value, or is not strictly increasing.
    pub fn from_points(points: Vec<f64>) -> SolverResult<Self> {
        let Some(&first) = points.first() else {
            return Err(SolverError::InvalidTimeGrid {
                reason: "time grid must contain at least one point",
            });
        };
        if !first.is_finite() {
            return Err(SolverError::InvalidTimeGrid {
                reason: "all time points must be finite",
            });
        }
        for window in points.windows(2) {
            let prev = window[0];
            let next = window[1];
            if !next.is_finite() {
                return Err(SolverError::InvalidTimeGrid {
                    reason: "all time points must be finite",
                });
            }
            if next <= prev {
                return Err(SolverError::InvalidTimeGrid {
                    reason: "time points must be strictly increasing",
                });
            }
        }
        Ok(Self { points })
    }

    /// Creates a single-point `TimeGrid` containing only `[time]`.
    ///
    /// # Errors
    ///
    /// Returns [`SolverError::InvalidTimeGrid`] if `time` is non-finite.
    pub fn single(time: f64) -> SolverResult<Self> {
        Self::from_points(vec![time])
    }

    /// Returns an immutable slice of all sample times.
    #[must_use]
    pub fn points(&self) -> &[f64] {
        &self.points
    }

    /// Returns the number of sample points (`>= 1`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.points.len()
    }

    /// Always returns `false` because empty time grids cannot be constructed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        false
    }

    /// Returns the initial time `t_0`.
    #[must_use]
    pub fn t_start(&self) -> f64 {
        self.points[0]
    }

    /// Returns the final time `t_M`.
    #[must_use]
    pub fn t_end(&self) -> f64 {
        self.points[self.points.len() - 1]
    }

    /// Returns the total elapsed duration `t_M - t_0` (`>= 0.0`).
    #[must_use]
    pub fn duration(&self) -> f64 {
        self.t_end() - self.t_start()
    }

    /// Returns the number of intervals (`len() - 1`).
    #[must_use]
    pub fn num_steps(&self) -> usize {
        self.points.len() - 1
    }

    /// Returns `true` if all consecutive spacings match within `tol`.
    ///
    /// Grids with 1 or 2 points are trivially uniform.
    #[must_use]
    pub fn is_uniform(&self, tol: Tolerance) -> bool {
        if self.points.len() <= 2 {
            return true;
        }
        let expected_dt = self.points[1] - self.points[0];
        self.points
            .windows(2)
            .all(|w| tol.approx_eq_real(w[1] - w[0], expected_dt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_single_and_custom_grids() {
        let grid = TimeGrid::uniform(-2.0, 8.0, 20).expect("valid");
        assert_eq!(grid.len(), 21);
        assert_eq!(grid.num_steps(), 20);
        assert!(!grid.is_empty());
        assert_eq!(grid.t_start(), -2.0);
        assert_eq!(grid.t_end(), 8.0);
        assert_eq!(grid.duration(), 10.0);
        assert!(grid.is_uniform(Tolerance::DEFAULT));

        let single = TimeGrid::single(3.5).expect("valid");
        assert_eq!(single.len(), 1);
        assert_eq!(single.num_steps(), 0);
        assert_eq!(single.duration(), 0.0);
        assert!(single.is_uniform(Tolerance::STRICT));

        let custom = TimeGrid::from_points(vec![0.0, 0.1, 0.5, 2.0]).expect("valid");
        assert_eq!(custom.points(), &[0.0, 0.1, 0.5, 2.0]);
        assert!(!custom.is_uniform(Tolerance::DEFAULT));
    }

    #[test]
    fn rejects_invalid_and_collapsed_grids() {
        assert!(matches!(
            TimeGrid::uniform(f64::NAN, 1.0, 10),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::uniform(0.0, f64::INFINITY, 10),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::uniform(2.0, 2.0, 10),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::uniform(5.0, 1.0, 10),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::uniform(0.0, 1.0, 0),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::uniform(-f64::MAX, f64::MAX, 10),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        // Span smaller than 1 ULP around 1.0 collapses consecutive points.
        assert!(matches!(
            TimeGrid::uniform(1.0, 1.0 + f64::EPSILON, 4),
            Err(SolverError::InvalidTimeGrid { .. })
        ));

        assert!(matches!(
            TimeGrid::from_points(vec![]),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::from_points(vec![0.0, 1.0, 1.0]),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::from_points(vec![0.0, 2.0, 1.0]),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
        assert!(matches!(
            TimeGrid::single(f64::NEG_INFINITY),
            Err(SolverError::InvalidTimeGrid { .. })
        ));
    }
}
