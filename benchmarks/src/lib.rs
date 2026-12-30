//! Reproducible performance benchmark suite for QSim-RS.
//!
//! Run full benchmarks with:
//!
//! ```bash
//! cargo bench -p qsim-benchmarks
//! ```
//!
//! Or execute a fast smoke-check profile:
//!
//! ```bash
//! cargo bench -p qsim-benchmarks -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 10
//! ```
//!
//! # Measured Workloads (`benches/quantum_evolution.rs`)
//!
//! 1. **`hermitian_eigen`**: dense Hermitian diagonalization (`O(N^3)`) of the
//!    1D finite-difference `ParticleInBox` Hamiltonian across
//!    `N ∈ {8, 16, 32, 64}`.
//! 2. **`spectral_evolution`**: full `EvolutionSolver` trajectory propagation
//!    over 50 time intervals (`51` snapshots) for a truncated `HarmonicOscillator`
//!    across `N ∈ {8, 16, 32, 64}`.
//! 3. **`two_site_spin_chain`**: assembling nearest-neighbor `σ_z^(i) σ_z^(i+1)`
//!    Ising interaction Hamiltonians via `embed_two_site` for 4-qubit
//!    (`dim = 16`) and 5-qubit (`dim = 32`) chains.
//!
//! # Scaling Reminder
//!
//! Dense pure states occupy `16 * N` bytes and dense Hamiltonians occupy
//! `16 * N^2` bytes. Use benchmark measurements—not assumptions—when choosing
//! between dense spectral evolution and future sparse/Krylov solvers (Phase 6).
