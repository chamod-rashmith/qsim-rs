//! Regression tests locking QSim-RS v0.1.0 API contracts and error boundaries.
//!
//! Each test documents a specific scientific, mathematical, or API guarantee
//! that must never regress in future releases.

use qsim::prelude::*;

#[test]
fn regression_proposal_8_2_quick_start_workflow() {
    let system = SpinHalf::new().expect("valid SpinHalf");
    let initial_state = system.spin_up();
    let hamiltonian = system.hamiltonian_z(1.0).expect("valid Hamiltonian");
    let solver = EvolutionSolver::default();

    let result = solver
        .evolve(
            &hamiltonian,
            &initial_state,
            TimeGrid::uniform(0.0, 10.0, 100).expect("valid TimeGrid"),
        )
        .expect("evolution succeeds");

    let expected_phase = c64((-5.0_f64).cos(), (-5.0_f64).sin());
    let expected = StateVector::new(
        system.space().clone(),
        vec![expected_phase, c64_real(0.0)],
        Tolerance::DEFAULT,
    )
    .expect("valid expected state");
    assert!(
        result
            .final_state()
            .approx_eq(&expected, Tolerance::DEFAULT)
    );
    assert!(result.diagnostics().max_norm_drift() < 1e-13);
    assert!(result.diagnostics().max_energy_drift() < 1e-13);
}

#[test]
fn regression_no_silent_normalization() {
    let space = HilbertSpace::qubits(1).expect("valid");
    let non_unit = vec![c64_real(2.0), c64_real(0.0)];
    assert!(matches!(
        StateVector::new(space.clone(), non_unit.clone(), Tolerance::DEFAULT),
        Err(CoreError::NotNormalized { .. })
    ));

    let raw = UnnormalizedState::new(space, non_unit).expect("finite vector valid");
    assert!(matches!(
        raw.try_into_state(Tolerance::DEFAULT),
        Err(CoreError::NotNormalized { .. })
    ));
}

#[test]
fn regression_hilbert_space_factorization_and_unit_mismatch() {
    // Same total dimension (4), distinct tensor factorization => NOT equal.
    assert_ne!(
        HilbertSpace::new(4).expect("valid"),
        HilbertSpace::qubits(2).expect("valid")
    );
    // Single qubit is mathematically identical to H(2).
    assert_eq!(
        HilbertSpace::new(2).expect("valid"),
        HilbertSpace::qubits(1).expect("valid")
    );

    // Mixing natural and SI Hamiltonians must fail explicitly.
    let sz = pauli_z().expect("valid");
    let h_nat = Hamiltonian::new(sz.clone(), Units::NATURAL);
    let h_si = Hamiltonian::new(sz, Units::SI);
    assert!(matches!(
        h_nat.add(&h_si, Tolerance::DEFAULT),
        Err(OperatorError::UnitsMismatch { .. })
    ));
}

#[test]
fn regression_harmonic_oscillator_boundary_commutator() {
    let dim = 6;
    let sho = HarmonicOscillator::new(dim, 1.0).expect("valid");
    let a = sho.annihilation().expect("ok");
    let a_dag = sho.creation().expect("ok");
    let comm = commutator(&a, &a_dag).expect("ok");

    // Interior entries equal +1; truncated boundary entry equals -(N - 1) = -5.
    for n in 0..(dim - 1) {
        assert!(
            Tolerance::STRICT
                .approx_eq_complex(comm.matrix().get(n, n).expect("ok"), c64_real(1.0))
        );
    }
    assert!(Tolerance::STRICT.approx_eq_complex(
        comm.matrix().get(dim - 1, dim - 1).expect("ok"),
        c64_real(-5.0)
    ));
}

#[test]
fn regression_non_finite_inputs_rejected_across_crates() {
    assert!(Tolerance::new(f64::NAN, 0.0).is_err());
    assert!(Tolerance::new(0.0, f64::INFINITY).is_err());
    assert!(DenseVector::new(vec![c64(f64::NAN, 0.0)]).is_err());
    assert!(DenseMatrix::diagonal(&[c64_imag(f64::NEG_INFINITY)]).is_err());
    assert!(Units::custom(0.0).is_err());
    assert!(Units::custom(f64::NAN).is_err());
    assert!(TimeGrid::uniform(0.0, f64::INFINITY, 10).is_err());
    assert!(
        SolverConfig::default()
            .with_max_norm_drift(f64::NAN)
            .is_err()
    );
    assert!(
        SpinHalf::new()
            .expect("ok")
            .hamiltonian_z(f64::NAN)
            .is_err()
    );
    assert!(TwoLevelSystem::new(f64::INFINITY, 1.0).is_err());
    assert!(HarmonicOscillator::new(4, f64::NAN).is_err());
    assert!(ParticleInBox::new(f64::INFINITY, 10).is_err());
}

#[test]
fn regression_norm_drift_limit_enforced_explicitly() {
    let sys = SpinHalf::new().expect("ok");
    let h = sys.hamiltonian_z(1.0).expect("ok");
    // Perturb initial state norm_sq by ~2e-13 (valid under StateVector Tolerance::DEFAULT 1e-12),
    // then require max_norm_drift = 1e-15 to confirm explicit NormDriftExceeded failure.
    let perturbed = StateVector::new(
        sys.space().clone(),
        vec![c64_real(1.0 + 1e-13), c64_real(0.0)],
        Tolerance::DEFAULT,
    )
    .expect("within default norm tol");
    let strict_cfg = SolverConfig::default()
        .with_max_norm_drift(1e-15)
        .expect("valid drift limit");
    let grid = TimeGrid::uniform(0.0, 1.0, 4).expect("valid grid");

    assert!(matches!(
        EvolutionSolver::new(strict_cfg).evolve(&h, &perturbed, grid),
        Err(SolverError::NormDriftExceeded { time_index: 0, .. })
    ));
}
