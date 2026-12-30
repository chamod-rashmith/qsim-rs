//! Physical unit conventions and the reduced Planck constant `ħ`.
//!
//! Quantum dynamics obeys the time-dependent Schrödinger equation:
//!
//! ```text
//! i ħ d/dt |ψ(t)> = Ĥ(t) |ψ(t)>
//! ```
//!
//! Making the value of `ħ` explicit prevents silent unit mismatches when
//! switching between dimensionless natural units (`ħ = 1`, standard in theory and
//! benchmarking) and SI units (`ħ ≈ 1.054571817e-34 J·s`, required when
//! comparing directly against laboratory frequencies and energies).
//!
//! # Design Note
//!
//! [`Units`] wraps a private enum so that callers cannot construct an invalid
//! custom unit system (such as `ħ <= 0`, `NaN`, or `+inf`). Custom values must
//! go through [`Units::custom`].

use core::f64::consts::PI;
use core::fmt;

use crate::error::{CoreError, CoreResult};

/// Exact 2019 SI-redefinition value of the Planck constant `h` in `J·s`.
pub const PLANCK_H_SI: f64 = 6.626_070_15e-34;

/// Reduced Planck constant `ħ = h / (2π)` in `J·s` (CODATA 2018/2022).
///
/// Computed directly from the exact SI value of [`PLANCK_H_SI`] divided by `2π`
/// to full IEEE 754 `f64` precision (`≈ 1.0545718176461565e-34 J·s`).
pub const HBAR_SI: f64 = PLANCK_H_SI / (2.0 * PI);

/// Internal representation ensuring [`Units::Custom`] values are always
/// validated to be finite and strictly positive.
#[derive(Debug, Clone, Copy, PartialEq)]
enum UnitsKind {
    Natural,
    Si,
    Custom(f64),
}

/// Physical unit convention specifying the reduced Planck constant `ħ`.
///
/// Defaults to [`Units::NATURAL`] (`ħ = 1.0`).
///
/// # Examples
///
/// ```
/// use qsim_core::Units;
///
/// assert_eq!(Units::default().hbar(), 1.0);
/// assert!((Units::SI.hbar() - 1.054_571_817_646_156_5e-34).abs() < 1e-49);
///
/// let atomic_like = Units::custom(2.0)?;
/// assert_eq!(atomic_like.hbar(), 2.0);
/// # Ok::<(), qsim_core::CoreError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Units {
    kind: UnitsKind,
}

impl Units {
    /// Natural (dimensionless) units with `ħ = 1.0`.
    pub const NATURAL: Self = Self {
        kind: UnitsKind::Natural,
    };

    /// International System (SI) units with `ħ = HBAR_SI` (`J·s`).
    pub const SI: Self = Self {
        kind: UnitsKind::Si,
    };

    /// Returns natural units (`ħ = 1.0`).
    #[must_use]
    pub const fn natural() -> Self {
        Self::NATURAL
    }

    /// Returns SI units (`ħ = HBAR_SI`).
    #[must_use]
    pub const fn si() -> Self {
        Self::SI
    }

    /// Constructs a custom unit convention with an explicit reduced Planck
    /// constant `hbar`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::InvalidHbar`] if `hbar` is non-finite (`NaN`, `±Inf`)
    /// or not strictly positive (`<= 0.0`).
    pub fn custom(hbar: f64) -> CoreResult<Self> {
        if !hbar.is_finite() || hbar <= 0.0 {
            return Err(CoreError::InvalidHbar { value: hbar });
        }
        Ok(Self {
            kind: UnitsKind::Custom(hbar),
        })
    }

    /// Returns `true` if this is the natural unit system (`ħ = 1.0`).
    #[must_use]
    pub const fn is_natural(&self) -> bool {
        matches!(self.kind, UnitsKind::Natural)
    }

    /// Returns `true` if this is the SI unit system (`ħ = HBAR_SI`).
    #[must_use]
    pub const fn is_si(&self) -> bool {
        matches!(self.kind, UnitsKind::Si)
    }

    /// Returns the numeric value of `ħ` in this unit convention.
    ///
    /// Always finite and strictly positive (`> 0.0`).
    #[must_use]
    pub const fn hbar(&self) -> f64 {
        match self.kind {
            UnitsKind::Natural => 1.0,
            UnitsKind::Si => HBAR_SI,
            UnitsKind::Custom(value) => value,
        }
    }
}

impl Default for Units {
    fn default() -> Self {
        Self::NATURAL
    }
}

impl fmt::Display for Units {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            UnitsKind::Natural => write!(f, "natural (hbar = 1)"),
            UnitsKind::Si => write!(f, "SI (hbar = {HBAR_SI:.9e} J·s)"),
            UnitsKind::Custom(value) => write!(f, "custom (hbar = {value:.9e})"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn natural_and_si_constants() {
        assert_eq!(Units::default(), Units::NATURAL);
        assert!(Units::natural().is_natural());
        assert!(!Units::natural().is_si());
        assert_eq!(Units::NATURAL.hbar(), 1.0);

        assert!(Units::si().is_si());
        assert!(!Units::si().is_natural());
        // Cross-check against published CODATA 2018/2022 value 1.054571817e-34 J·s.
        let rel_err = (Units::SI.hbar() - 1.054_571_817e-34).abs() / 1.054_571_817e-34;
        assert!(rel_err < 1e-9);
    }

    #[test]
    fn custom_validates_positive_finite_hbar() {
        let u = Units::custom(0.5).expect("valid custom hbar");
        assert_eq!(u.hbar(), 0.5);
        assert!(!u.is_natural());
        assert!(!u.is_si());
        assert_eq!(u.to_string(), "custom (hbar = 5.000000000e-1)");

        for bad in [0.0, -0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                Units::custom(bad),
                Err(CoreError::InvalidHbar { .. })
            ));
        }
    }
}
