# Dependency Evaluation & Workspace Policy

> **Workspace MSRV:** Rust `1.85` (edition `2024`)  
> **Host Toolchain Verified:** `rustc 1.100.0`, `cargo 1.100.0` (`x86_64-unknown-linux-gnu`)  
> **Project License:** Dual `MIT OR Apache-2.0` (`LICENSE-MIT`, `LICENSE-APACHE`)

All dependency versions, licenses, feature flags, and MSRVs below reflect the locked `v0.1.0` workspace (`Cargo.toml` and `Cargo.lock`).

---

## 1. Linear-Algebra Backend Comparison

Three pure-Rust numerical crates were evaluated for dense complex linear algebra and Hermitian eigendecomposition:

| Criterion | `faer 0.24.4` *(Selected)* | `nalgebra 0.35.0` | `ndarray 0.17.2` |
|---|---|---|---|
| **License** | `MIT` | `Apache-2.0` | `MIT OR Apache-2.0` |
| **MSRV** | `1.84.0` *(fits `1.85`)* | `1.89.0` *(exceeds `1.85`)* | `1.64` |
| **Pure Rust (no system BLAS/LAPACK)** | Yes | Yes | Basic ops only; decompositions need `ndarray-linalg` + C/Fortran BLAS/LAPACK |
| **`num-complex` support** | Native `c64 = num_complex::Complex<f64>` (zero conversion) | Required dep `num-complex ^0.4` | Compatible, no built-in eigensolver |
| **Complex Hermitian eigensolver** | Yes (`SelfAdjointEigen::new(..., Side::Lower)`) | Symmetric eigen via unblocked QR; no general complex EVD | None built-in |
| **Non-Hermitian eigensolver** | Yes (`Mat::eigen` / `eigenvalues`) | No general complex eigensolver | None built-in |
| **SVD / QR / LU / Cholesky** | Yes | Yes (tailored to small static matrices) | None built-in |
| **Performance focus** | Medium-to-large dynamic matrices (`pulp`, `gemm`, `nano-gemm`) | Small fixed-size vectors/matrices (robotics/graphics) | N-dimensional strided array container |
| **Sparse / future growth** | Built-in `sparse` (CSC/CSR), matrix-free solvers, optional `rayon` | Basic `sparse` feature | External crates required |
| **Serialization footprint** | Lean (`serde` removed in `0.24`) | Optional `serde-serialize` | Optional `serde` |
| **Build complexity** | Pure Rust; zero C/Fortran toolchain deps | Pure Rust | High native build complexity with `ndarray-linalg` |

### Why `faer 0.24.4` Is Configured Minimally

In root `Cargo.toml`:

```toml
faer = { version = "0.24.4", default-features = false, features = ["std", "linalg"] }
```

Disabling default features drops `rayon`, `sparse-linalg`, `rand`, and `npy`:
- Keeps compile times and transitive dependencies minimal.
- Keeps execution **deterministic and single-threaded** (`Par::Seq`) until multithreaded benchmarks justify enabling `rayon`.
- Isolates `faer` strictly inside private module [`crates/qsim-math/src/backend.rs`](../../crates/qsim-math/src/backend.rs) so future `0.x` API churn never leaks into `qsim-core`, `qsim-operators`, `qsim-systems`, `qsim-solvers`, or `qsim`.

---

## 2. Active Workspace Dependency Inventory

| Crate | `Cargo.toml` Spec | Locked / Evaluated | Features | License | MSRV | Scope | Rationale |
|---|---|---|---|---|---|---|---|
| `faer` | `0.24.4` | `0.24.4` | `std`, `linalg` (`default-features = false`) | `MIT` | `1.84.0` | `qsim-math` only | Pure-Rust dense complex matmul, Kronecker product, and self-adjoint eigensolver. |
| `num-complex` | `0.4.6` | `0.4.6` | default | `MIT OR Apache-2.0` | `1.60` | `qsim-math` (re-exported) | Standard Rust `Complex<f64>` scalar, identical to `faer::c64`. |
| `thiserror` | `2.0` | `2.0.27` | default | `MIT OR Apache-2.0` | `1.77` | All 5 library sub-crates | Zero-cost typed `Error` derives without boxing or stringly-typed errors. |
| `proptest` | `=1.7.0` | `1.7.0` | `std` (`default-features = false`) | `MIT OR Apache-2.0` | `1.66` | `integration-tests` `[dev-dependencies]` | Deterministic seeded (`ChaCha`) property-based testing. **Exact pin `=1.7.0`** is required because `proptest 1.12.0` raises MSRV to `1.88`, exceeding the workspace MSRV `1.85`. |
| `criterion` | `0.7.0` | `0.7.0` | `cargo_bench_support` (`default-features = false`) | `MIT OR Apache-2.0` | `1.80` | `benchmarks` `[dev-dependencies]` | Statistical microbenchmarking with minimal feature footprint and MSRV `<= 1.85`. |

---

## 3. Intentionally Omitted / Deferred Crates

| Crate | Status | Rationale |
|---|---|---|
| `approx` | Not used | QSim-RS uses its own [`Tolerance`](../../crates/qsim-math/src/tolerance.rs) type supporting `f64::hypot`-based complex comparisons, non-finite rejection, and unified use across both runtime validation and tests. |
| `serde` | Deferred | Excluded from core crates so numerical users do not pay serialization compile/API costs. Will be introduced as an optional feature or dedicated `qsim-io` crate once result schemas stabilize. |
| `rayon` | Deferred | Excluded to keep builds lean and execution strictly deterministic (`Par::Seq`). Will be evaluated behind an opt-in feature once benchmarks show net speedup on larger problems. |
| `ndarray-linalg` / BLAS | Rejected | Introduces C/Fortran system library dependencies, hurting cross-platform reproducibility. |

---

## 4. License Compatibility Matrix

Project dual license: **`MIT OR Apache-2.0`**.

| Crate | License | Compatible with `MIT OR Apache-2.0`? |
|---|---|---|
| `faer 0.24.4` *(active)* | `MIT` | Yes |
| `num-complex 0.4.6` *(active)* | `MIT OR Apache-2.0` | Yes |
| `thiserror 2.0.27` *(active)* | `MIT OR Apache-2.0` | Yes |
| `proptest 1.7.0` *(active dev-dep)* | `MIT OR Apache-2.0` | Yes |
| `criterion 0.7.0` *(active bench dev-dep)* | `MIT OR Apache-2.0` | Yes |
| `nalgebra 0.35.0` *(evaluated, not used)* | `Apache-2.0` | Yes |
| `ndarray 0.17.2` *(evaluated, not used)* | `MIT OR Apache-2.0` | Yes |

All direct dependencies are permissive and fully compatible with dual `MIT OR Apache-2.0` licensing. Transitive dependency licenses should be audited periodically (e.g., via `cargo-deny`) whenever new dependencies are introduced.
