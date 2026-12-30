//! Deterministic seeded property-based tests for core quantum invariants.
//!
//! Uses `proptest 1.7.0` with fixed 32-byte `ChaCha` seeds so every randomized
//! matrix, vector, and evolution test is 100% reproducible across machines and
//! CI runs (Proposal §10.3).
//!
//! Documented tolerances:
//! - State invariants (probabilities, Cauchy–Schwarz, conjugate symmetry,
//!   global phase): `Tolerance::DEFAULT` (`1e-12`).
//! - Random complex Hermitian spectral invariants (`N = 2..=5`, entries in
//!   `[-2, 2]`): `Tolerance::new(1e-11, 1e-11)` accounting for floating-point
//!   condition numbers of arbitrary random matrices.
//! - Unitary time evolution (`dt ∈ [0.05, 5.0]`): `max_norm_drift < 1e-11`,
//!   energy conservation, Born probability normalization, and time-reversal
//!   recovery within `Tolerance::new(1e-11, 1e-11)`.

use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use qsim::prelude::*;
use qsim_integration_tests::{
    assert_approx_complex, assert_approx_real, assert_valid_probabilities,
};

/// Fixed 32-byte `ChaCha` seed ensuring deterministic property-test execution.
const DETERMINISTIC_SEED: [u8; 32] = [
    0x51, 0x53, 0x69, 0x6d, 0x2d, 0x52, 0x53, 0x00, 0x76, 0x30, 0x2e, 0x31, 0x2e, 0x30, 0x00, 0x42,
    0x19, 0x84, 0x20, 0x26, 0xde, 0xad, 0xbe, 0xef, 0xca, 0xfe, 0xba, 0xbe, 0x01, 0x23, 0x45, 0x67,
];

/// Builds a deterministic `TestRunner` running `cases` iterations.
fn seeded_runner(cases: u32, salt: u8) -> TestRunner {
    let mut seed = DETERMINISTIC_SEED;
    seed[31] ^= salt;
    let rng = TestRng::from_seed(RngAlgorithm::ChaCha, &seed);
    TestRunner::new_with_rng(Config::with_cases(cases), rng)
}

/// Strategy generating a non-negligible random finite state vector of dimension `dim`.
fn state_strategy(dim: usize) -> impl Strategy<Value = StateVector> {
    prop::collection::vec((-2.0_f64..2.0, -2.0_f64..2.0), dim).prop_filter_map(
        "skip near-zero random vector",
        move |entries| {
            let amps: Vec<Complex64> = entries.into_iter().map(|(re, im)| c64(re, im)).collect();
            let space = HilbertSpace::new(dim).ok()?;
            let raw = UnnormalizedState::new(space, amps).ok()?;
            if raw.norm() < 1e-3 {
                return None;
            }
            raw.normalize(Tolerance::DEFAULT).ok()
        },
    )
}

/// Strategy generating a random complex Hermitian matrix of dimension `dim` via
/// `H = 0.5 * (A + A†)`.
fn hermitian_strategy(dim: usize) -> impl Strategy<Value = Hamiltonian> {
    prop::collection::vec((-2.0_f64..2.0, -2.0_f64..2.0), dim * dim).prop_map(move |entries| {
        let shape = MatrixShape::square(dim).expect("valid square");
        let a_data: Vec<Complex64> = entries.into_iter().map(|(re, im)| c64(re, im)).collect();
        let a = DenseMatrix::from_row_major(shape, a_data).expect("valid matrix");
        let h_mat = a
            .add(&a.adjoint())
            .expect("valid")
            .scale(c64_real(0.5))
            .expect("valid");
        let space = HilbertSpace::new(dim).expect("valid space");
        let op = DenseOperator::new(space, h_mat).expect("valid op");
        Hamiltonian::from_dense(op, Units::NATURAL, Tolerance::DEFAULT)
            .expect("Hermitian by design")
    })
}

#[test]
fn property_state_vector_invariants() {
    let mut runner = seeded_runner(32, 0x01);
    let tol = Tolerance::DEFAULT;
    let strategy = (2_usize..=6).prop_flat_map(|dim| {
        (
            state_strategy(dim),
            state_strategy(dim),
            -core::f64::consts::PI..core::f64::consts::PI,
        )
    });

    runner
        .run(&strategy, |(phi, psi, theta)| {
            // Born probabilities are valid and sum to 1.
            assert_valid_probabilities(&phi.probabilities(), tol, "phi probabilities");
            assert_valid_probabilities(&psi.probabilities(), tol, "psi probabilities");

            // Conjugate symmetry: <φ|ψ> = <ψ|φ>*
            let phi_psi = phi.inner_product(&psi).expect("same space");
            let psi_phi = psi.inner_product(&phi).expect("same space");
            assert_approx_complex(phi_psi, psi_phi.conj(), tol, "conjugate symmetry");

            // Cauchy–Schwarz: |<φ|ψ>| <= 1
            let overlap = phi_psi.re.hypot(phi_psi.im);
            assert!(
                overlap <= 1.0 + tol.abs(),
                "Cauchy-Schwarz violated: {overlap}"
            );

            // Global-phase invariance: e^{iθ} |ψ> matches |ψ> up to phase.
            let phase = c64(theta.cos(), theta.sin());
            let phased = psi
                .to_unnormalized()
                .scale(phase)
                .expect("ok")
                .try_into_state(tol)
                .expect("phase preserves norm");
            assert!(psi.approx_eq_up_to_global_phase(&phased, tol));
            Ok(())
        })
        .expect("property test passed");
}

#[test]
fn property_hermitian_spectral_invariants() {
    let mut runner = seeded_runner(32, 0x02);
    let tol = Tolerance::new(1e-11, 1e-11).expect("valid tol");
    let strategy =
        (2_usize..=5).prop_flat_map(|dim| (hermitian_strategy(dim), state_strategy(dim)));

    runner
        .run(&strategy, |(h, state)| {
            let eigen = h.eigensystem().expect("eigendecomposition succeeds");
            let evals = eigen.eigenvalues();
            // Sorted real eigenvalues.
            for w in evals.windows(2) {
                assert!(w[0] <= w[1], "eigenvalues must be nondecreasing");
            }
            // Orthonormal eigenvector matrix V†V = I.
            assert!(
                eigen.eigenvectors().is_unitary(tol).expect("square"),
                "eigenvector matrix must be unitary"
            );
            // Reconstruction V diag(E) V† = H.
            let reconstructed = eigen.reconstruct().expect("ok");
            assert!(
                reconstructed.approx_eq(h.as_operator().matrix(), tol),
                "spectral reconstruction mismatch"
            );
            // Observable variance is always non-negative.
            let var = h.energy_variance(&state).expect("ok");
            assert!(
                var.is_finite() && var >= 0.0,
                "variance must be >= 0, got {var}"
            );
            Ok(())
        })
        .expect("property test passed");
}

#[test]
fn property_unitary_evolution_invariants() {
    let mut runner = seeded_runner(32, 0x03);
    let tol = Tolerance::new(1e-11, 1e-11).expect("valid tol");
    let strategy = (2_usize..=5)
        .prop_flat_map(|dim| (hermitian_strategy(dim), state_strategy(dim), 0.05_f64..5.0));

    let solver = EvolutionSolver::with_tolerance(tol);
    runner
        .run(&strategy, |(h, psi0, duration)| {
            let grid = TimeGrid::uniform(0.0, duration, 12).expect("valid grid");
            let res = solver.evolve(&h, &psi0, grid).expect("evolution succeeds");

            assert!(res.diagnostics().max_norm_drift() < 1e-11);
            assert_approx_real(
                res.diagnostics().final_energy(),
                res.diagnostics().initial_energy(),
                tol,
                "energy conservation",
            );
            for (idx, state) in res.states().iter().enumerate() {
                assert_valid_probabilities(&state.probabilities(), tol, &format!("step {idx}"));
            }

            // Propagator unitarity and time reversal.
            let prop = SpectralPropagator::new(&h, tol).expect("ok");
            let u = prop.operator_at(duration).expect("ok");
            assert!(u.as_operator().is_unitary(tol).expect("ok"));
            let back = prop
                .evolve_state(res.final_state(), -duration)
                .expect("reverse succeeds");
            assert!(
                back.approx_eq(&psi0, tol),
                "time reversal must recover initial state"
            );
            Ok(())
        })
        .expect("property test passed");
}
