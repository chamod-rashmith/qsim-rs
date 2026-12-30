# Contributing to QSim-RS

Thank you for your interest in contributing to QSim-RS! Contributions are welcome in mathematics, numerical methods, scientific validation, performance benchmarking, documentation, examples, and testing.

## Principles

1. **Scientific correctness first.** Every mathematical or numerical feature must follow documented quantum mechanics conventions and be verified against analytical solutions or known invariants within explicit numerical tolerances.
2. **Modular architecture.** Respect the acyclic dependency graph documented in the [Technical Design Document](docs/architecture/technical-design.md). Keep physics abstractions decoupled from numerical backend internals.
3. **No unverified claims.** Performance claims require reproducible benchmarks. Numerical approximations must be explicitly documented alongside their error bounds and limitations.
4. **Minimal, safe dependencies.** Avoid `unsafe` Rust (`unsafe_code = "forbid"` workspace-wide) and justify any new crate dependency with license, maintenance, and build-cost checks.

## Architectural Changes

Before introducing a new crate, changing core traits, modifying mathematical conventions, or adding/swapping numerical backends:

1. Open an issue or discussion outlining the motivation, trade-offs, and alternatives considered.
2. Wait for maintainer review before merging significant architectural changes.

## Local Development Checks

Before opening a pull request, ensure all checks pass locally:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## Testing Expectations

- Write unit tests alongside new code for normal cases, boundary values, and invalid inputs (`NaN`, `±Inf`, zero dimensions, overflow, dimension mismatches).
- Document numerical tolerances used in floating-point assertions and justify why they are appropriate.
- Use deterministic seeds for any randomized or property-based tests.
- Add analytical benchmark comparisons for new physical models or solvers.

## Licensing

QSim-RS is dual-licensed under `MIT OR Apache-2.0`. All new dependencies must be license-compatible with both MIT and Apache-2.0. Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion shall be dual-licensed as above, without any additional terms or conditions.
