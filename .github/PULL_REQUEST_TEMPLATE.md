## Summary

Briefly describe the changes and the roadmap phase/milestone they belong to.

## Architecture & Dependencies

- [ ] Respects the acyclic crate DAG in `docs/architecture/technical-design.md`
- [ ] No new `unsafe` code introduced
- [ ] New dependencies (if any) are compatible with `MIT OR Apache-2.0`

## Scientific & Numerical Verification

- [ ] Mathematical conventions match `docs/mathematical-foundations/conventions.md`
- [ ] Relevant invariants verified (normalization, Hermiticity, unitarity, energy conservation, probabilities)
- [ ] Numerical tolerances are documented and justified
- [ ] Invalid inputs (`NaN`, `±Inf`, zero/overflowing dimensions, mismatches) return explicit errors

## Checks Run Locally

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace`
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
