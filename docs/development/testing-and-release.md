# Testing, Contributor Extensions & Release Guide

This guide documents QSim-RS's engineering policies, test pyramid, contributor checklists for extending the framework, verification commands, and release process.

---

## 1. Engineering & Code-Quality Standards

- **Rust Edition & MSRV:** edition `2024`, workspace MSRV `1.85`.
  - Dependencies are chosen/pinned to stay within MSRV `1.85`:
    - `faer = "0.24.4"` (`MSRV 1.84`, `default-features = false, features = ["std", "linalg"]`)
    - `num-complex = "0.4.6"` (`MSRV 1.60`)
    - `thiserror = "2.0"` (`2.0.27`, `MSRV 1.77`)
    - `criterion = "0.7.0"` (`MSRV 1.80`, `default-features = false, features = ["cargo_bench_support"]`)
    - `proptest = "=1.7.0"` (`MSRV 1.66`, `default-features = false, features = ["std"]` — exact pin prevents resolving `1.12.0` which requires Rust `1.88`)
- **Workspace Lints (`Cargo.toml`):**
  - `unsafe_code = "forbid"`
  - `missing_docs = "deny"`
  - `clippy::all = "warn"` and `clippy::pedantic = "warn"` (denied in CI via `-D warnings`)
  - `module_name_repetitions = "allow"`
- **Numerical & API Discipline:**
  - Zero `.unwrap()` / `.expect()` in production library code (`crates/*/src/` outside `#[cfg(test)]`).
  - Zero silent normalization, silent unit mixing, or hidden epsilon constants.
  - Validate integer-to-`f64` conversions with `u32::try_from` rather than lossy `usize as f64` casts.
  - Public APIs must include docstrings covering mathematical conventions, `# Errors`, invariants, and runnable doc-test examples.
- **Backend Encapsulation:** only `crates/qsim-math/src/backend.rs` may import `faer`. Verify with `cargo tree -p qsim --edges normal --depth 3`.
- **Dual Licensing:** `MIT OR Apache-2.0` (`LICENSE-MIT` and `LICENSE-APACHE`). Every new dependency must be license-compatible.

---

## 2. Verification Pyramid

| Layer | Location | Count | What It Verifies |
|---|---|---:|---|
| Unit tests | `crates/*/src/*.rs` | 81 | Boundary conditions, error variants, algebraic identities, invariants, and solver edge cases |
| Doc-tests | `crates/*/src/*.rs` | 28 | Compiles and executes every documented code example |
| Analytical benchmarks | `integration-tests/tests/analytical_benchmarks.rs` | 6 | End-to-end validation against closed-form physics: Larmor precession (natural & SI), resonant/detuned Rabi oscillations, truncated SHO coherent motion & convergence & SI spectrum, 1D infinite-well `O(Δx^2)` convergence & beating, and 2-spin Heisenberg exchange (spectrum, swap dynamics, unitarity, group law, time reversal) |
| Property-based tests | `integration-tests/tests/property_invariants.rs` | 3 (×32 cases) | Deterministic `proptest` suites using fixed 32-byte `ChaCha` seeds: state invariants, Hermitian spectral invariants, and unitary evolution invariants |
| Regression tests | `integration-tests/tests/regression_tests.rs` | 6 | Permanent locks on quick-start workflow, no-silent-normalization, `HilbertSpace` factorization & unit mismatch, oscillator truncation boundary commutator, non-finite input rejection, and explicit `NormDriftExceeded` |
| Scientific examples | `examples/{spin_half,two_level_system,harmonic_oscillator}` | 3 binaries | Confirms every documented example compiles and exits `0` |
| Benchmarks | `benchmarks/benches/quantum_evolution.rs` | 3 groups | Criterion harness smoke check (`hermitian_eigen`, `spectral_evolution`, `two_site_spin_chain`) |

### Documented Test Tolerances

Every numerical assertion uses explicit helpers in [`integration-tests/src/lib.rs`](../../integration-tests/src/lib.rs) (`assert_approx_real`, `assert_approx_complex`, `assert_valid_probabilities`) with justified tolerances:
- Natural-unit exact spin/two-level benchmarks: `Tolerance::DEFAULT` (`1e-12`).
- SI-unit benchmarks ($\hbar \approx 1.055 \times 10^{-34}\ \mathrm{J\cdot s}$): purely relative `Tolerance::new(0.0, 1e-11)`.
- Truncated harmonic-oscillator coherent states: tolerances bounded by the discarded Poisson tail weight.
- Finite-difference infinite-well energies: `Tolerance::new(1e-10, 1e-10)` against exact discrete spectrum $E_n^{\mathrm{FD}}$, and convergence ratios checked near `4.0` as $\Delta x$ halves.
- Random complex Hermitian property tests: `Tolerance::new(1e-11, 1e-11)` accounting for matrix conditioning across fixed `ChaCha` seeds.

---

## 3. Contributor Extension Checklists

### Adding a New Operator Family (`qsim-operators`)

1. Add a focused module under `crates/qsim-operators/src/` and re-export it from `lib.rs` (and optionally `crates/qsim/src/lib.rs` `prelude`).
2. Construct via `DenseOperator::from_row_major` / `diagonal`, then wrap in `HermitianOperator`, `UnitaryOperator`, or `ProjectionOperator` as appropriate so invariants are checked at creation.
3. Validate integer bounds with `u32::try_from` before converting to `f64`, and avoid cancellation-prone formulas.
4. Add unit tests verifying algebraic identities (commutators, hermiticity, eigenvalues, unitarity) and error cases.
5. Document exact matrix conventions and basis ordering in module docstrings and [`docs/mathematical-foundations/conventions.md`](../mathematical-foundations/conventions.md).

### Adding a New Physical System Model (`qsim-systems`)

1. Add a focused module under `crates/qsim-systems/src/` and re-export from `lib.rs` (and `qsim::prelude`).
2. Validate all physical parameters (finite, positive where required) and truncation/grid bounds inside constructors; return `SystemError::InvalidParameter` or `SystemError::InvalidTruncation`.
3. Tag constructed `Hamiltonian` objects with the model's `Units` (`ħ`) and `Tolerance`.
4. Expose analytical reference helpers where closed-form solutions exist (e.g., `analytical_eigenvalues`, `analytical_energy`).
5. Add unit tests plus an analytical validation case in `integration-tests/tests/analytical_benchmarks.rs`.

### Adding a New Time-Evolution Solver (`qsim-solvers`)

1. Implement `TimeEvolutionSolver` (`name`, `config`, `evolve`) in a new module under `crates/qsim-solvers/src/`.
2. Check `hamiltonian.space() == initial_state.space()`, preserve `initial_state` at `t_0` verbatim, and never silently renormalize evolved states.
3. Respect `SolverConfig::enforce_norm_conservation()` and `enforce_energy_conservation()`, returning `NormDriftExceeded` or `EnergyDriftExceeded` on violations.
4. Populate `EvolutionDiagnostics` accurately using `self.name()` and `qsim_math::backend_name()`.
5. Validate against analytical benchmarks (Larmor, Rabi, harmonic oscillator, Heisenberg exchange) and `proptest` invariants.

---

## 4. Standard Verification & Benchmark Commands

```bash
# Formatting check
cargo fmt --all -- --check

# Clippy across all workspace targets (warnings denied)
cargo clippy --workspace --all-targets -- -D warnings

# All unit, integration, property, regression, and doc tests
cargo test --workspace

# Benchmark harness compilation / smoke check
cargo test --workspace --benches

# API documentation (warnings denied)
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# Execute all scientific examples
cargo run -p spin_half
cargo run -p two_level_system
cargo run -p harmonic_oscillator

# Run Criterion benchmarks (full vs. fast smoke profile)
cargo bench -p qsim-benchmarks --bench quantum_evolution
cargo bench -p qsim-benchmarks --bench quantum_evolution -- --warm-up-time 0.5 --measurement-time 1.0 --sample-size 10

# Verify acyclic dependency graph and faer isolation
cargo tree -p qsim --edges normal --depth 3
```

---

## 5. Release Checklist

Before publishing crates or tagging a release:

1. Confirm all commands in Section 4 pass cleanly on Linux, macOS, and Windows in `.github/workflows/ci.yml`.
2. Update the provisional `repository` URL in root `Cargo.toml` and `README.md` to the final published GitHub URL.
3. Ensure `Cargo.lock` is tracked and up to date.
4. Confirm `LICENSE-MIT` and `LICENSE-APACHE` copyright notices are accurate and audit transitive dependency licenses (e.g., via `cargo-deny`).
5. Confirm `CHANGELOG.md` contains the matching release entry.
6. Run `cargo publish --dry-run` in topological dependency order:
   `qsim-math` → `qsim-core` → `qsim-operators` → `qsim-systems` → `qsim-solvers` → `qsim`.
7. Tag the release commit after maintainer review.
