//! End-to-end analytical benchmark validation suite (Proposal §10.2).
//!
//! Exercises the top-level `qsim` facade against closed-form analytical
//! solutions for all five MVP reference systems:
//!
//! 1. Spin-1/2 in a static magnetic field (tilted Bloch Larmor precession in
//!    natural and SI units, plus general 3D field spectrum).
//! 2. Two-level quantum system (resonant and detuned Rabi oscillations and
//!    avoided-crossing eigenvalues).
//! 3. Truncated quantum harmonic oscillator (spectrum, coherent-state phase
//!    motion, Heisenberg minimum uncertainty, and truncation convergence).
//! 4. 1D particle in an infinite potential well (exact discrete spectrum,
//!    second-order `O(Δx^2)` continuum convergence, and superposition beating).
//! 5. Composite interacting two-spin Heisenberg exchange model (singlet/triplet
//!    spectrum, exact `|↑↓> <-> |↓↑>` spin swap, and closed-system invariants).

use core::f64::consts::PI;

use qsim::prelude::*;
use qsim_integration_tests::{assert_approx_real, assert_valid_probabilities};

#[test]
fn benchmark_1_spin_half_larmor_precession_natural_and_si() {
    let sys = SpinHalf::new().expect("valid SpinHalf");
    let omega = 2.7_f64;
    let theta = 1.05_f64;
    let phi = 0.4_f64;
    let psi0 = sys.bloch_state(theta, phi).expect("valid Bloch state");
    let h = sys.hamiltonian_z(omega).expect("valid H_z");

    let period = 2.0 * PI / omega;
    let grid = TimeGrid::uniform(0.0, period, 64).expect("valid grid");
    let res = EvolutionSolver::default()
        .evolve(&h, &psi0, grid)
        .expect("evolution succeeds");

    let tol = Tolerance::DEFAULT;
    let exp_x = res.expectation_values(&sys.s_x().expect("ok")).expect("ok");
    let exp_y = res.expectation_values(&sys.s_y().expect("ok")).expect("ok");
    let exp_z = res.expectation_values(&sys.s_z().expect("ok")).expect("ok");

    // Analytical: <S(t)> = (ħ/2)(sin θ cos(φ + ωt), sin θ sin(φ + ωt), cos θ)
    for (idx, &t) in res.times().iter().enumerate() {
        let angle = phi + omega * t;
        assert_approx_real(exp_x[idx], 0.5 * theta.sin() * angle.cos(), tol, "<S_x(t)>");
        assert_approx_real(exp_y[idx], 0.5 * theta.sin() * angle.sin(), tol, "<S_y(t)>");
        assert_approx_real(exp_z[idx], 0.5 * theta.cos(), tol, "<S_z(t)>");
        assert_valid_probabilities(&res.state_at(idx).expect("ok").probabilities(), tol, "spin");
    }
    assert!(res.diagnostics().max_norm_drift() < 1e-13);
    assert!(res.diagnostics().max_energy_drift() < 1e-13);

    // 3D field eigenvalues: ±(ħ/2) * sqrt(ω_x^2 + ω_y^2 + ω_z^2)
    let h3d = sys
        .hamiltonian_field(3.0, 4.0, 12.0)
        .expect("valid 3D field");
    let evals = h3d.eigenvalues().expect("ok");
    assert_approx_real(evals[0], -6.5, tol, "3D field E_0");
    assert_approx_real(evals[1], 6.5, tol, "3D field E_1");

    // SI units check using strictly relative tolerance so ħ ~ 1e-34 is tested meaningfully.
    let si_sys = SpinHalf::with_units(Units::SI, Tolerance::DEFAULT).expect("valid SI");
    let si_omega = 1.0e10_f64;
    let si_h = si_sys.hamiltonian_z(si_omega).expect("valid SI H_z");
    let si_grid = TimeGrid::uniform(0.0, 2.0 * PI / si_omega, 24).expect("valid grid");
    let rel_tol = Tolerance::new(0.0, 1e-11).expect("valid rel tol");
    let si_res = EvolutionSolver::new(SolverConfig::new(rel_tol))
        .evolve(&si_h, &si_sys.spin_plus_x(), si_grid)
        .expect("SI evolution succeeds");
    let half_hbar = 0.5 * Units::SI.hbar();
    let si_y = si_res
        .expectation_values(&si_sys.s_y().expect("ok"))
        .expect("ok");
    // Quarter period: idx = 6 -> sin(π/2) = 1
    assert_approx_real(si_y[6], half_hbar, rel_tol, "SI <S_y(T/4)>");
}

#[test]
fn benchmark_2_two_level_rabi_oscillations() {
    let tol = Tolerance::DEFAULT;
    for (detuning, coupling) in [(0.0, 2.0), (1.5, 2.0), (-2.0, 1.0)] {
        let tls = TwoLevelSystem::new(detuning, coupling).expect("valid TLS");
        let omega_eff = tls.effective_rabi_frequency();
        let h = tls.hamiltonian().expect("ok");

        let evals = h.eigenvalues().expect("ok");
        let exact_evals = tls.analytical_eigenvalues();
        assert_approx_real(evals[0], exact_evals[0], tol, "TLS E_-");
        assert_approx_real(evals[1], exact_evals[1], tol, "TLS E_+");

        let grid = TimeGrid::uniform(0.0, 4.0 * PI / omega_eff, 60).expect("valid grid");
        let res = EvolutionSolver::default()
            .evolve(&h, &tls.ground_basis_state(), grid)
            .expect("ok");
        let p0 = res.basis_probabilities(0).expect("ok");
        let p1 = res.basis_probabilities(1).expect("ok");
        let amplitude = (coupling / omega_eff).powi(2);

        for (idx, &t) in res.times().iter().enumerate() {
            let expected_p1 = amplitude * (0.5 * omega_eff * t).sin().powi(2);
            assert_approx_real(p1[idx], expected_p1, tol, "Rabi P_1(t)");
            assert_approx_real(p0[idx] + p1[idx], 1.0, tol, "Rabi P_0 + P_1");
        }
        assert!(res.diagnostics().max_norm_drift() < 1e-13);
        assert!(res.diagnostics().max_energy_drift() < 1e-13);
    }
}

#[test]
fn benchmark_3_harmonic_oscillator_dynamics_and_truncation_convergence() {
    let omega = 2.0_f64;
    let alpha = c64_real(1.5);
    let sho = HarmonicOscillator::new(25, omega).expect("valid SHO");
    let tail = sho.coherent_truncation_tail_weight(alpha).expect("ok");
    assert!(tail < 1e-10, "expected tiny Poisson tail, got {tail}");

    // Verify exact spectrum in natural units.
    let h = sho.hamiltonian().expect("ok");
    for (n, &energy) in h.eigenvalues().expect("ok").iter().enumerate() {
        assert_approx_real(
            energy,
            sho.analytical_energy(n).expect("ok"),
            Tolerance::DEFAULT,
            "SHO E_n",
        );
    }

    // Full-period coherent-state motion with constant <N> and Δx Δp = ħ / 2.
    let psi0 = sho.coherent_state(alpha).expect("ok");
    let period = 2.0 * PI / omega;
    let grid = TimeGrid::uniform(0.0, period, 40).expect("valid grid");
    let res = EvolutionSolver::default()
        .evolve(&h, &psi0, grid)
        .expect("ok");

    let n_op = sho.number_operator().expect("ok");
    let x_op = sho.position_operator().expect("ok");
    let p_op = sho.momentum_operator().expect("ok");
    let x_scale = (2.0 / (sho.mass() * omega)).sqrt();
    let p_scale = (2.0 * sho.mass() * omega).sqrt();
    // Truncation tail (~1e-11) slightly perturbs high moments; 1e-7 bounds it comfortably.
    let tol = Tolerance::new(1e-7, 1e-7).expect("valid tol");
    for (idx, &t) in res.times().iter().enumerate() {
        let state = res.state_at(idx).expect("ok");
        let phase = -omega * t;
        assert_approx_real(
            x_op.expectation_value(state).expect("ok"),
            x_scale * alpha.re * phase.cos(),
            tol,
            "SHO <x(t)>",
        );
        assert_approx_real(
            p_op.expectation_value(state).expect("ok"),
            p_scale * alpha.re * phase.sin(),
            tol,
            "SHO <p(t)>",
        );
        assert_approx_real(
            n_op.expectation_value(state).expect("ok"),
            alpha.re * alpha.re,
            tol,
            "SHO <N(t)>",
        );
        let uncertainty = x_op.std_dev(state).expect("ok") * p_op.std_dev(state).expect("ok");
        assert_approx_real(uncertainty, 0.5, tol, "SHO Δx Δp");
    }
}

#[test]
fn benchmark_3b_harmonic_oscillator_convergence_and_si_spectrum() {
    let omega = 2.0_f64;
    let alpha = c64_real(1.5);
    let period = 2.0 * PI / omega;

    // Truncation convergence: increasing N monotonically reduces both tail weight
    // and coherent-state <x(T/4)> error.
    let mut prev_tail = f64::INFINITY;
    let mut prev_err = f64::INFINITY;
    let quarter_period = 0.25 * period;
    for dim in [6_usize, 10, 16, 24] {
        let sys = HarmonicOscillator::new(dim, omega).expect("valid");
        let current_tail = sys.coherent_truncation_tail_weight(alpha).expect("ok");
        let prop = SpectralPropagator::new(&sys.hamiltonian().expect("ok"), Tolerance::DEFAULT)
            .expect("ok");
        let state_q = prop
            .evolve_state(&sys.coherent_state(alpha).expect("ok"), quarter_period)
            .expect("ok");
        // Analytical <x(T/4)> = 0 for real α.
        let x_err = sys
            .position_operator()
            .expect("ok")
            .expectation_value(&state_q)
            .expect("ok")
            .abs();
        assert!(
            current_tail < prev_tail,
            "tail must decrease with dim={dim}"
        );
        assert!(
            x_err <= prev_err + 1e-12,
            "quarter-period <x> error should converge with dim={dim}"
        );
        prev_tail = current_tail;
        prev_err = x_err;
    }

    // SI units spectrum verification (relative tolerance).
    let si_sho = HarmonicOscillator::with_parameters(
        6,
        9.109_383_7e-31,
        1.0e14,
        Units::SI,
        Tolerance::DEFAULT,
    )
    .expect("valid SI SHO");
    let rel_tol = Tolerance::new(0.0, 1e-11).expect("valid rel tol");
    for (n, &energy) in si_sho
        .hamiltonian()
        .expect("ok")
        .eigenvalues()
        .expect("ok")
        .iter()
        .enumerate()
    {
        assert_approx_real(
            energy,
            si_sho.analytical_energy(n).expect("ok"),
            rel_tol,
            "SI SHO E_n",
        );
    }
}

#[test]
fn benchmark_4_particle_in_box_convergence_and_beating() {
    // Second-order O(Δx^2) convergence for both ground (n=1) and first excited (n=2) levels.
    for level in [1_usize, 2] {
        let errs: Vec<f64> = [15_usize, 31, 63]
            .into_iter()
            .map(|m| {
                let sys = ParticleInBox::new(1.0, m).expect("valid");
                let e_exact = sys.analytical_continuum_energy(level).expect("ok");
                let e_fd = sys.hamiltonian().expect("ok").eigenvalues().expect("ok")[level - 1];
                (e_fd - e_exact).abs()
            })
            .collect();
        // Doubling (M + 1) from 16 -> 32 -> 64 shrinks O(Δx^2) error by ~4x.
        let r1 = errs[0] / errs[1];
        let r2 = errs[1] / errs[2];
        assert!(r1 > 3.9 && r1 < 4.1, "level {level} ratio1={r1}");
        assert!(r2 > 3.9 && r2 < 4.1, "level {level} ratio2={r2}");
    }

    // Superposition beating: |ψ(0)> = (|ψ_1> + |ψ_2>) / sqrt(2)
    let box_sys = ParticleInBox::new(2.0, 24).expect("valid");
    let h = box_sys.hamiltonian().expect("ok");
    let psi1 = box_sys.analytical_eigenstate(1).expect("ok");
    let psi2 = box_sys.analytical_eigenstate(2).expect("ok");
    let e1 = box_sys.analytical_discrete_energy(1).expect("ok");
    let e2 = box_sys.analytical_discrete_energy(2).expect("ok");
    let omega = e2 - e1;

    let psi0 = psi1
        .to_unnormalized()
        .add(&psi2.to_unnormalized())
        .expect("ok")
        .normalize(Tolerance::DEFAULT)
        .expect("ok");
    // Scale tolerance for finite-difference kinetic operator eigenvalues ~ O(100).
    let tol = Tolerance::new(1e-10, 1e-10).expect("valid tol");
    let grid = TimeGrid::uniform(0.0, 2.0 * PI / omega, 40).expect("valid grid");
    let res = EvolutionSolver::with_tolerance(tol)
        .evolve(&h, &psi0, grid)
        .expect("ok");

    let survival = res.overlap_probabilities(&psi0).expect("ok");
    let exp_x = res
        .expectation_values(&box_sys.position_operator().expect("ok"))
        .expect("ok");
    let x_half = 0.5 * box_sys.length();
    // Exact half-period symmetry: <x(0)> - L/2 == -(<x(T/2)> - L/2)
    let dx0 = exp_x[0] - x_half;
    let dx_half = exp_x[20] - x_half;
    assert_approx_real(dx0, -dx_half, tol, "box <x> parity flip at T/2");

    for (idx, &t) in res.times().iter().enumerate() {
        let expected_survival = (0.5 * omega * t).cos().powi(2);
        assert_approx_real(survival[idx], expected_survival, tol, "box survival");
        assert_valid_probabilities(&res.state_at(idx).expect("ok").probabilities(), tol, "box");
    }
}

#[test]
fn benchmark_5_composite_heisenberg_exchange_and_unitary_invariants() {
    let q2 = HilbertSpace::qubits(2).expect("valid");
    let j = 1.6_f64;
    let tol = Tolerance::DEFAULT;

    let sx = spin_x(1, Units::NATURAL).expect("ok");
    let sy = spin_y(1, Units::NATURAL).expect("ok");
    let sz = spin_z(1, Units::NATURAL).expect("ok");

    // H = J (S_x^(0) S_x^(1) + S_y^(0) S_y^(1) + S_z^(0) S_z^(1))
    let xx = embed_two_site(&q2, 0, sx.as_operator(), 1, sx.as_operator()).expect("ok");
    let yy = embed_two_site(&q2, 0, sy.as_operator(), 1, sy.as_operator()).expect("ok");
    let zz = embed_two_site(&q2, 0, sz.as_operator(), 1, sz.as_operator()).expect("ok");
    let h_dense = xx
        .add(&yy)
        .expect("ok")
        .add(&zz)
        .expect("ok")
        .scale(c64_real(j))
        .expect("ok");
    let h = Hamiltonian::from_dense(h_dense, Units::NATURAL, tol).expect("valid Hamiltonian");

    // Exact eigenvalues: singlet -3J/4 (x1), triplet +J/4 (x3)
    let evals = h.eigenvalues().expect("ok");
    let expected = [-0.75 * j, 0.25 * j, 0.25 * j, 0.25 * j];
    for (idx, (&act, &exp)) in evals.iter().zip(&expected).enumerate() {
        assert_approx_real(act, exp, tol, &format!("Heisenberg eigenvalue {idx}"));
    }

    // Evolve |↑↓> (index 1); exact swap probability to |↓↑> (index 2) is sin^2(J t / 2).
    let up_down = StateVector::basis(q2.clone(), 1).expect("ok");
    let down_up = StateVector::basis(q2, 2).expect("ok");
    let period = 2.0 * PI / j;
    let grid = TimeGrid::uniform(0.0, period, 48).expect("valid grid");
    let res = EvolutionSolver::default()
        .evolve(&h, &up_down, grid)
        .expect("ok");

    let swap_probs = res.overlap_probabilities(&down_up).expect("ok");
    for (idx, &t) in res.times().iter().enumerate() {
        let expected_swap = (0.5 * j * t).sin().powi(2);
        assert_approx_real(swap_probs[idx], expected_swap, tol, "swap prob P(|↓↑>)");
        assert_valid_probabilities(
            &res.state_at(idx).expect("ok").probabilities(),
            tol,
            "Heisenberg",
        );
    }

    // Verify propagator unitarity, group law, and time reversal.
    let prop = SpectralPropagator::new(&h, tol).expect("ok");
    let t1 = 0.7;
    let t2 = 1.9;
    let u1 = prop.operator_at(t1).expect("ok");
    let u2 = prop.operator_at(t2).expect("ok");
    assert!(u1.as_operator().is_unitary(tol).expect("ok"));
    let composed = u2.compose(&u1, tol).expect("ok");
    let direct = prop.operator_at(t1 + t2).expect("ok");
    assert!(composed.as_operator().approx_eq(direct.as_operator(), tol));

    let evolved = prop.evolve_state(&up_down, t1).expect("ok");
    let reversed = prop.evolve_state(&evolved, -t1).expect("ok");
    assert!(reversed.approx_eq(&up_down, tol));
}
