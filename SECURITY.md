# Security and Scientific-Correctness Policy

## Reporting a Vulnerability

If you discover a security vulnerability in QSim-RS (for example, denial of service through unchecked allocations, dependency vulnerabilities, or unsafe memory handling), please report it privately rather than opening a public issue:

- Contact the maintainers through GitHub's private vulnerability reporting feature (once the repository is published) or via the designated maintainer contact listed in the published repository.
- Include a minimal reproduction case, affected crate/version, Rust toolchain version, and operating system.

Do not include secrets or private data in reports.

## Reporting Silent Scientific or Numerical Errors

Because QSim-RS is scientific computing infrastructure, **silent mathematical or numerical errors** (such as broken Hermiticity checks, wrong sign/factor conventions, incorrect complex conjugation, undetected non-finite values, or severe norm/energy drift) are treated as high-priority bugs.

Please report them with:

- The mathematical definition and expected analytical result.
- Observed output, tolerance settings, and absolute/relative error.
- A minimal reproducible Rust snippet.
- Toolchain version, target architecture, and `Cargo.lock` state.

## Supported Versions

QSim-RS is currently pre-release (Phase 0, targeting `0.1.0`). Fixes are applied to the `main` branch.
