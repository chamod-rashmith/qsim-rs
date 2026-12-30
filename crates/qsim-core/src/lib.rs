//! Core quantum mechanics abstractions for QSim-RS.
//!
//! `qsim-core` sits directly above `qsim-math` in the workspace dependency
//! graph and encodes fundamental finite-dimensional quantum
//! mechanics concepts **without** depending on any concrete linear-algebra
//! backend crate (such as `faer`).
//!
//! # Modules
//!
//! - [`error`]: [`CoreError`] and [`CoreResult`].
//! - [`units`]: validated [`Units`] specifying the reduced Planck constant `ħ`
//!   (`NATURAL`, `SI`, or positive finite custom values).
//! - [`space`]: [`HilbertSpace`] tracking single/composite subsystem
//!   factorizations and memory-footprint estimates.
//! - [`state`]: strict separation between normalized [`StateVector`] and
//!   arbitrary-norm [`UnnormalizedState`] (no silent normalization).
//! - [`operator`]: [`LinearOperator`] trait, [`DenseOperator`],
//!   [`HermitianOperator`], and [`UnitaryOperator`].
//! - [`observable`]: [`Observable`] trait with real expectation values and
//!   numerically stable variance/uncertainty calculations.
//!
//! # Re-exports
//!
//! For convenience when depending solely on `qsim-core`, [`Complex64`] and
//! [`Tolerance`] are re-exported from `qsim-math`.

pub mod error;
pub mod observable;
pub mod operator;
pub mod space;
pub mod state;
pub mod units;

pub use error::{CoreError, CoreResult};
pub use observable::Observable;
pub use operator::{DenseOperator, HermitianOperator, LinearOperator, UnitaryOperator};
pub use qsim_math::{Complex64, Tolerance};
pub use space::HilbertSpace;
pub use state::{StateVector, UnnormalizedState};
pub use units::{HBAR_SI, PLANCK_H_SI, Units};
