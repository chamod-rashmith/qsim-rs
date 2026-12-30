//! Canonical finite-dimensional physical quantum systems for QSim-RS.
//!
//! `qsim-systems` builds ready-to-simulate textbook models on top of
//! `qsim-core` and `qsim-operators` (with **zero** direct dependency on
//! `faer`). Every model documents its exact Hamiltonian, basis ordering, unit
//! convention, and any truncation or discretization artifacts.
//!
//! # Models
//!
//! - [`SpinHalf`]: single spin-1/2 particle on `H(2)` with canonical `x`/`y`/`z`
//!   eigenstates, Bloch states, spin operators, and static field Hamiltonians.
//! - [`TwoLevelSystem`]: driven Rabi two-level system
//!   `Ĥ = (ħ Δ / 2) σ_z + (ħ Ω / 2) σ_x` with exact effective Rabi frequency and
//!   analytical spectrum.
//! - [`HarmonicOscillator`]: truncated Fock-basis 1D quantum harmonic
//!   oscillator with ladder/number/position/momentum operators and coherent
//!   states.
//! - [`ParticleInBox`]: 1D infinite potential well `[0, L]` discretized via
//!   second-order centered finite differences with exact discrete/continuum
//!   comparison helpers and arbitrary potential overlays.

pub mod error;
pub mod oscillator;
pub mod particle;
pub mod spin_system;
pub mod two_level;

pub use error::{SystemError, SystemResult};
pub use oscillator::HarmonicOscillator;
pub use particle::ParticleInBox;
pub use spin_system::SpinHalf;
pub use two_level::TwoLevelSystem;
