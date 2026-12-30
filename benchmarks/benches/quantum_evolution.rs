//! Criterion benchmarks for dense Hermitian eigendecomposition, spectral time
//! evolution, and multi-qubit operator embedding.

// `criterion_group!` expands to `pub fn benches()` without a docstring, and
// outer `#[allow(missing_docs)]` is ignored on macro invocations.
#![allow(missing_docs)]

use core::hint::black_box;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use qsim::prelude::*;

/// Benchmarks `O(N^3)` Hermitian diagonalization on `ParticleInBox` matrices.
fn bench_hermitian_eigen(c: &mut Criterion) {
    let mut group = c.benchmark_group("hermitian_eigen");
    for &dim in &[8_usize, 16, 32, 64] {
        let hamiltonian = ParticleInBox::new(1.0, dim)
            .expect("valid box")
            .hamiltonian()
            .expect("valid Hamiltonian");
        group.bench_with_input(BenchmarkId::from_parameter(dim), &hamiltonian, |b, h| {
            b.iter(|| black_box(h.eigensystem().expect("eigen succeeds")));
        });
    }
    group.finish();
}

/// Benchmarks full `EvolutionSolver::evolve` trajectories (50 intervals) on
/// truncated harmonic oscillators of dimension `N`.
fn bench_spectral_evolution(c: &mut Criterion) {
    let mut group = c.benchmark_group("spectral_evolution");
    let solver = EvolutionSolver::default();
    let grid = TimeGrid::uniform(0.0, 5.0, 50).expect("valid grid");
    for &dim in &[8_usize, 16, 32, 64] {
        let sho = HarmonicOscillator::new(dim, 2.0).expect("valid SHO");
        let hamiltonian = sho.hamiltonian().expect("valid Hamiltonian");
        let initial = sho
            .coherent_state(c64_real(0.8))
            .expect("valid coherent state");
        group.bench_with_input(
            BenchmarkId::from_parameter(dim),
            &(hamiltonian, initial),
            |b, (h, psi0)| {
                b.iter(|| {
                    black_box(
                        solver
                            .evolve(h, psi0, grid.clone())
                            .expect("evolve succeeds"),
                    )
                });
            },
        );
    }
    group.finish();
}

/// Benchmarks assembling nearest-neighbor `σ_z^(i) σ_z^(i+1)` Ising terms using
/// `embed_two_site`.
fn bench_two_site_spin_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("two_site_spin_chain");
    let sz = pauli_z().expect("valid pauli_z");
    for &num_qubits in &[4_usize, 5] {
        let space = HilbertSpace::qubits(num_qubits).expect("valid space");
        group.bench_with_input(BenchmarkId::from_parameter(num_qubits), &space, |b, sp| {
            b.iter(|| {
                let mut acc = DenseOperator::zeros(sp.clone()).expect("valid zeros");
                for site in 0..(num_qubits - 1) {
                    let term =
                        embed_two_site(sp, site, sz.as_operator(), site + 1, sz.as_operator())
                            .expect("valid embedding");
                    acc = acc.add(&term).expect("valid sum");
                }
                black_box(
                    Hamiltonian::from_dense(acc, Units::NATURAL, Tolerance::DEFAULT)
                        .expect("valid H"),
                )
            });
        });
    }
    group.finish();
}

criterion_group!(
    benches,
    bench_hermitian_eigen,
    bench_spectral_evolution,
    bench_two_site_spin_chain
);
criterion_main!(benches);
