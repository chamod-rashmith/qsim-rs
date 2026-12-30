# Dependency Evaluation (Phase 0)

> **Evaluation Date:** 2026-12-30  
> **Host Toolchain Tested:** `rustc 1.100.0`, `cargo 1.100.0` (`x86_64-unknown-linux-gnu`)  
> **License Requirement:** Compatible with `MIT OR Apache-2.0`

All crate versions, licenses, MSRVs, feature flags, and dependency lists below were verified directly against the crates.io API (`https://crates.io/api/v1/crates/`).

---

## 1. Linear Algebra Backend Evaluation

### Candidate Comparison

| Criterion | `faer 0.24.4` | `nalgebra 0.35.0` | `ndarray 0.17.2` |
|---|---|---|---|
| **License** | `MIT` | `Apache-2.0` | `MIT OR Apache-2.0` |
| **MSRV** | `1.84.0` | `1.89.0` | `1.64` |
| **Updated** | 2026-06-24 | 2026-05-24 | 2026-01-10 |
| **Pure Rust (no system BLAS/LAPACK)** | Yes | Yes | Only basic arithmetic; decompositions require `ndarray-linalg` + C/Fortran BLAS/LAPACK |
| **`num-complex` support** | Required dep `num-complex ^0.4.6`; native complex `c64` + conversions | Required dep `num-complex ^0.4` | Works with `num-complex`, no built-in eigensolver |
| **Complex Hermitian eigensolver** | Yes (`Mat::self_adjoint_eigen` / `self_adjoint_eigenvalues` for real and complex) | Symmetric eigen is unblocked QR; no general complex eigendecomposition | None built-in (needs `ndarray-linalg`) |
| **Non-Hermitian eigensolver** | Yes (`Mat::eigen` / `eigenvalues`) | No general complex eigensolver | None built-in |
| **SVD / QR / LU / Cholesky** | Yes | Yes (best on small static matrices) | None built-in |
| **SIMD / Performance focus** | Medium-to-large dynamic matrices (`pulp`, `gemm`, `nano-gemm`) | Small fixed-size vectors/matrices (robotics/graphics) | N-dimensional strided array container |
| **Sparse matrices & future growth** | Built-in `sparse` (CSC/CSR), matrix-free self-adjoint eigensolver, optional `rayon` | Basic `sparse` feature | External crates required |
| **Serialization** | `serde` removed in `0.24` (positive for keeping core lean; QSim-RS owns its public types) | Optional `serde-serialize` | Optional `serde` |
| **Build complexity** | Pure Rust (`bytemuck`, `dyn-stack`, `equator`, `gemm`, `libm`, `nano-gemm`, `num-complex`, `num-traits`, `pulp`, `reborrow`); zero C/Fortran toolchain deps | Pure Rust (`approx ^0.5`, `num-complex`, `num-rational`, `num-traits`, `simba`, `typenum`) | Pure Rust for base crate; high native build complexity with `ndarray-linalg` (OpenBLAS/MKL/Accelerate) |

### Note on `faer 0.24.4` Internal Details

- `faer` exposes `rayon` and `std` as optional features (defaulting to enabled). In Phase 1, `qsim-math` should evaluate enabling `default-features = false, features = ["std", "linalg"]` initially so parallelism remains explicit and deterministic unless opted in, then benchmark `rayon` in Phase 6.
- Note `faer` separates real/imag storage or uses `c64` native complex types; because QSim-RS will keep `faer` strictly behind a private `qsim-math::backend` module, any future API churn in `0.x` releases of `faer` will be isolated to one module and will not affect `qsim-core` or downstream crates.
- `faer`'s MSRV (`1.84.0`) fits comfortably inside the workspace MSRV (`1.85`, needed for Rust edition 2024), whereas `nalgebra 0.35.0` requires `1.89.0`.

### Recommendation

**Selected `faer 0.24.4` as the dense linear algebra backend**, encapsulated privately inside `qsim-math::backend`.

*(Note: No runtime performance benchmark claims are made in Phase 0; `faer` vs alternatives was evaluated on API coverage, complex Hermitian eigendecomposition, pure-Rust cross-platform portability, sparse/matrix-free growth path, and MSRV/license fit.)*

---

## 2. Supporting Crate Evaluation

| Crate | Verified Latest Stable | License | MSRV | Status | Rationale |
|---|---|---|---|---|---|
| `num-complex` | `0.4.6` | `MIT OR Apache-2.0` | `1.60` | **Added in Phase 0** | De facto standard complex scalar type (`Complex<f64>`) across Rust scientific computing and directly compatible with `faer`. |
| `thiserror` | `2.0.27` | `MIT OR Apache-2.0` | `1.77` | **Added in Phase 0** | Zero-runtime-cost `Error` derive macro for explicit, typed library errors without boxing or strings-only errors. |
| `approx` | `0.7.2` | `Apache-2.0` | unspecified | Deferred (dev-dep, Phase 1+) | Useful in tests (note `num_complex` feature); check MSRV before adding as dev-dep. |
| `proptest` | `1.12.0` | `MIT OR Apache-2.0` | `1.88` | Deferred (dev-dep, Phase 1+) | Deterministic seeded property-based testing for mathematical invariants; note MSRV `1.88` > workspace `1.85` (dev-dep only or pin compatible version if MSRV matters for tests). |
| `criterion` | `0.8.2` | `MIT OR Apache-2.0` | — | Deferred (bench dev-dep, Phase 4) | Statistical benchmarking for optimization milestones. |
| `serde` | `1.0.230` | `MIT OR Apache-2.0` | — | Deferred (Phase 7 / optional) | Keep out of core crates per Proposal §6.3 & §13. |
| `rayon` | `1.12.0` | `MIT OR Apache-2.0` | — | Deferred (Phase 6 / optional) | Enable only when benchmarks justify multithreading. |

---

## 3. License Compatibility Matrix

Project dual license: **`MIT OR Apache-2.0`**.

| Crate | License | Compatible with `MIT OR Apache-2.0`? |
|---|---|---|
| `num-complex 0.4.6` | `MIT OR Apache-2.0` | Yes |
| `thiserror 2.0.27` | `MIT OR Apache-2.0` | Yes |
| `faer 0.24.4` *(recommended)* | `MIT` | Yes |
| `nalgebra 0.35.0` *(not selected)* | `Apache-2.0` | Yes |
| `ndarray 0.17.2` *(not selected)* | `MIT OR Apache-2.0` | Yes |
| `approx 0.7.2` *(future dev-dep)* | `Apache-2.0` | Yes |
| `proptest 1.12.0` *(future dev-dep)* | `MIT OR Apache-2.0` | Yes |
| `criterion 0.8.2` *(future bench dep)* | `MIT OR Apache-2.0` | Yes |

All evaluated dependencies are permissive and compatible with dual `MIT OR Apache-2.0` licensing. Transitive dependency licenses should be audited periodically (e.g., via `cargo-deny`) as dependencies are added in later phases.
