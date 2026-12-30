# Testing, Benchmarking, and Release Process

This guide describes QSim-RS's verification layers, code quality policies, MSRV constraints, and `v0.1.0` release checklist.

## 1. Repository Quality Policies

- **Edition & MSRV:** Rust edition `2024`, workspace MSRV `1.85`.
  - Development dependencies are pinned to remain within MSRV `1.85`:
    - `criterion = "0.7.0"` (`MSRV 1.80`, `default-features = false, features = ["cargo_bench_support"]`)
    - `proptest = "1.7.0"` (`MSRV 1.66`, `default-features = false, features = ["std"]`)
- **Workspace Lints (`Cargo.toml`):**
  - `unsafe_code = "forbid"`
  - `missing_docs = "deny"`
  - `clippy::all = "warn"` and `clippy::pedantic = "warn"` (denied in CI via `-D warnings`)
- **No silent approximations or hidden panics:** Library code avoids `.unwrap()` / `.expect()`, checks finiteness eagerly, validates Hermiticity/unitarity/normalization explicitly, and avoids lossy `usize as f64` casts.
- **Backend encapsulation:** Only `crates/qsim-math/src/backend.rs` may import `faer`.

## 2. Test Layers

| Layer | Location | Purpose |
|---|---|---|
| Unit tests & doc-tests | `crates/*/src/*.rs` | Boundary conditions, error variants, operator identities, and runnable API doc examples |
| Analytical benchmarks | `integration-tests/tests/analytical_benchmarks.rs` | End-to-end validation of all 5 Proposal §10.2 reference systems against closed-form formulas and convergence rates |
| Property-based tests | `integration-tests/tests/property_invariants.rs` | Deterministic seeded `proptest` checks of state, spectral, and unitary-evolution invariants |
| Regression tests | `integration-tests/tests/regression_tests.rs` | Permanent locks on Proposal §8.2 API, no-silent-normalization, unit mismatches, truncation boundaries, and non-finite rejection |
| Example smoke runs | `examples/*` | Verifies every documented example compiles and exits `0` |
| Benchmark harness | `benchmarks/benches/quantum_evolution.rs` | Verifies Criterion harness compiles and executes cleanly |

Every numerical assertion must document the tolerance used and why it is appropriate (for example, `Tolerance::DEFAULT` for natural-unit spin systems, strictly relative tolerance for SI units, or Poisson-tail-aware tolerance for truncated coherent states).

## 3. Standard Verification Commands

```bash
# Formatting
cargo fmt --all -- --check

# Clippy (all workspace targets, warnings denied)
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

# Run full Criterion benchmarks
cargo bench -p qsim-benchmarks

# Verify acyclic dependency graph and faer isolation
cargo tree -p qsim --edges normal --depth 3
```

## 4. `v0.1.0` Release Checklist

Before publishing crates or tagging `v0.1.0` on GitHub:

1. Confirm all commands in §3 pass cleanly on Linux, macOS, and Windows via `.github/workflows/ci.yml`.
2. Update the provisional `repository` URL in root `Cargo.toml` and `README.md` to the final published GitHub URL.
3. Verify `Cargo.lock` is committed and up to date.
4. Review `LICENSE-MIT` and `LICENSE-APACHE` copyright lines and verify license compatibility of all transitive dependencies (e.g., with `cargo-deny` once configured).
5. Confirm `CHANGELOG.md` has the `[0.1.0]` entry matching the release notes.
6. Run `cargo publish --dry-run` in topological dependency order:
   `qsim-math` → `qsim-core` → `qsim-operators` → `qsim-systems` → `qsim-solvers` → `qsim`.
7. Tag `v0.1.0` after maintainer review.
