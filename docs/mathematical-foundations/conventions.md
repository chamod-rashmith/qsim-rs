# Mathematical Foundations & Conventions

This document specifies every mathematical convention, algebraic identity, physical model equation, analytical benchmark formula, and numerical tolerance rule implemented across **QSim-RS `v0.1.0`**.

---

## 1. Complex Scalars & Finiteness

All amplitudes and matrix elements use IEEE 754 double-precision complex numbers:

```rust
pub type Complex64 = num_complex::Complex<f64>;
```

- `norm_sq_c64(z)` computes $|z|^2 = \operatorname{Re}(z)^2 + \operatorname{Im}(z)^2$.
- Complex magnitudes for comparisons and scaling use `f64::hypot(z.re, z.im)` to prevent spurious overflow/underflow.
- **Strict finiteness invariant:** `NaN` and `±Inf` are never permitted inside `DenseVector`, `DenseMatrix`, `UnnormalizedState`, `StateVector`, operators, or solver phase factors. Any operation producing a non-finite scalar returns an explicit error (`MathError::NonFiniteScalar` or `SolverError::NonFinitePhase`).

---

## 2. State Vectors, Inner Products, Born Rule & Global Phase

A pure quantum state in a finite-dimensional Hilbert space $\mathcal{H} \cong \mathbb{C}^N$ is a column vector (ket):

$$|\psi\rangle = \begin{pmatrix} c_0 \\ c_1 \\ \vdots \\ c_{N-1} \end{pmatrix}, \qquad \langle \psi | \psi \rangle = \sum_{i=0}^{N-1} |c_i|^2 = 1$$

### Physics (Dirac) Inner Product

QSim-RS uses the **physics convention**: conjugate-linear in the first argument (bra) and linear in the second (ket):

$$\langle \phi | \psi \rangle = \sum_{i=0}^{N-1} \phi_i^* \psi_i$$

Implemented in `DenseVector::inner_product`, `UnnormalizedState::inner_product`, and `StateVector::inner_product`. For example, $\langle i | 1 \rangle = i^* \cdot 1 = -i$.

### Born Measurement Probabilities

- **Computational basis $\{|i\rangle\}$:** $P_i = |\langle i | \psi \rangle|^2 = |c_i|^2$, satisfying $\sum_{i=0}^{N-1} P_i = 1$ (`StateVector::probabilities`, `StateVector::basis_probability`).
- **Transition / overlap probability:** $P(\phi \leftarrow \psi) = |\langle \phi | \psi \rangle|^2$ (`StateVector::overlap_probability`).

### Global-Phase Equivalence

Two normalized states $|\phi\rangle$ and $|\psi\rangle$ represent the same physical ray when $|\psi\rangle = e^{i\theta} |\phi\rangle$ for some real $\theta$. `StateVector::approx_eq_up_to_global_phase` tests:

$$\big|\langle \phi | \psi \rangle\big|_2 \approx 1$$

using `f64::hypot(overlap.re, overlap.im)` so phase comparisons match `Tolerance`'s Euclidean convention. Strict amplitude equality (including global phase) is tested by `StateVector::approx_eq`.

### Explicit Normalization Policy

`qsim-core` separates normalized and unnormalized states at the type level:
- `UnnormalizedState` holds any non-empty finite vector (returned by linear combinations, scalar scaling, `LinearOperator::apply`, and `ProjectionOperator::project`).
- `StateVector` additionally requires $\|\psi\|_2 \approx 1$ within the configured `Tolerance`.
- Promotion is always explicit: `try_into_state(tol)` verifies unit norm without modifying entries; `normalize(tol)` explicitly rescales $|\psi\rangle \mapsto |\psi\rangle / \|\psi\|_2$ and rejects vectors with $\|\psi\|_2 \le \varepsilon_{\mathrm{abs}}$ (`MathError::ZeroNorm`).

---

## 3. Composite Hilbert Spaces, Kronecker Ordering & Embeddings

`HilbertSpace` stores the ordered subsystem factorization $\mathcal{H} = \mathcal{H}_{d_0} \otimes \mathcal{H}_{d_1} \otimes \cdots \otimes \mathcal{H}_{d_{m-1}}$ with total dimension $N = \prod_{k=0}^{m-1} d_k$. Structural equality compares the full factorization list, so $\mathcal{H}(2 \otimes 2) \ne \mathcal{H}(4)$.

### Left-to-Right (Most-Significant Subsystem First) Ordering

For vectors $|a\rangle \in \mathbb{C}^{d_A}$ and $|b\rangle \in \mathbb{C}^{d_B}$:

$$(|a\rangle \otimes |b\rangle)_{a \cdot d_B + b} = a_a \, b_b$$

For matrices $A \in \mathbb{C}^{m_A \times n_A}$ and $B \in \mathbb{C}^{m_B \times n_B}$:

$$(A \otimes B)_{(i \cdot m_B + k,\; j \cdot n_B + l)} = A_{ij} \, B_{kl}$$

For a 2-qubit space $\mathcal{H}(2 \otimes 2)$, the computational basis order is $|00\rangle = e_0$, $|01\rangle = e_1$, $|10\rangle = e_2$, $|11\rangle = e_3$.

### Single-Site & Two-Site Embeddings

Given a local endomorphism $\hat{O}$ acting on subsystem $k$ of $\mathcal{H}(d_0 \otimes \cdots \otimes d_{m-1})$ (`embed_operator` / `embed_hermitian`):

$$\hat{O}^{(k)} = I_{d_{\mathrm{left}}} \otimes \hat{O} \otimes I_{d_{\mathrm{right}}}, \qquad d_{\mathrm{left}} = \prod_{i < k} d_i, \quad d_{\mathrm{right}} = \prod_{i > k} d_i$$

For two distinct sites $a \ne b$ sorted as $p = \min(a, b) < q = \max(a, b)$ (`embed_two_site`):

$$\hat{O}_a^{(a)} \hat{O}_b^{(b)} = I_{d_{\mathrm{left}}} \otimes \hat{O}_p \otimes I_{d_{\mathrm{mid}}} \otimes \hat{O}_q \otimes I_{d_{\mathrm{right}}}$$

where $d_{\mathrm{mid}} = \prod_{p < i < q} d_i$. Because local operators on distinct sites commute, `embed_two_site` accepts `(site_a, site_b)` in either order. Both helpers preserve the exact target `HilbertSpace` descriptor.

### Non-Interacting Composite Hamiltonians

For independent systems $A$ and $B$ sharing the same `Units` (`Hamiltonian::non_interacting`):

$$\hat{H}_{AB} = \hat{H}_A \otimes I_B + I_A \otimes \hat{H}_B$$

Its spectrum is the Minkowski sum $\{E_A^{(i)} + E_B^{(j)}\}$ and its eigenstates are product states $|E_A^{(i)}\rangle \otimes |E_B^{(j)}\rangle$.

---

## 4. Operators, Adjoints, Hermiticity, Unitarity & Algebra

For a linear map $\hat{A} : \mathcal{H}_{\mathrm{domain}} \to \mathcal{H}_{\mathrm{codomain}}$ with matrix elements $A_{ij} = \langle i | \hat{A} | j \rangle$:

- **Composition (`lhs.compose(&rhs)`):** $(\hat{A} \circ \hat{B})|\psi\rangle = \hat{A}(\hat{B}|\psi\rangle)$, requiring `rhs.codomain() == lhs.domain()`.
- **Adjoint (Hermitian conjugate):** $(\hat{A}^\dagger)_{ij} = A_{ji}^*$, mapping $\mathcal{H}_{\mathrm{codomain}} \to \mathcal{H}_{\mathrm{domain}}$.
- **Trace (square operators):** $\operatorname{Tr}(\hat{A}) = \sum_{i=0}^{N-1} A_{ii}$.
- **Hermiticity (`DenseMatrix::is_hermitian`):** checks $A_{ij} \approx A_{ji}^*$ for all upper-triangular entries $i \le j$ under `Tolerance::approx_eq_complex`. The reported deviation (`hermiticity_deviation`) is:
  $$\delta_{\mathrm{Herm}}(\hat{A}) = \max_{0 \le i \le j < N} \big|A_{ij} - A_{ji}^*\big|_2$$
  Note that on the diagonal ($i = j$), $|A_{ii} - A_{ii}^*|_2 = 2|\operatorname{Im}(A_{ii})|$.
- **Unitarity (`DenseMatrix::is_unitary`):** computes $P = \hat{U}^\dagger \hat{U}$ and checks $P_{ij} \approx \delta_{ij}$ for all $(i, j)$. The reported deviation (`unitarity_deviation`) is the Frobenius norm $\|\hat{U}^\dagger \hat{U} - I\|_F$. In finite dimensions, $\hat{U}^\dagger \hat{U} = I \iff \hat{U} \hat{U}^\dagger = I$.
- **Commutator & Anticommutator (`qsim_operators::algebra`):**
  $$[\hat{A}, \hat{B}] = \hat{A}\hat{B} - \hat{B}\hat{A}, \qquad \{\hat{A}, \hat{B}\} = \hat{A}\hat{B} + \hat{B}\hat{A}$$
- **Integer Operator Powers (`operator_power`):** $\hat{A}^0 = I$, and $\hat{A}^k$ ($k \ge 1$) computed via binary exponentiation in $O(\log k)$ compositions.

---

## 5. Orthogonal Projection Operators & Measurement Collapse

An orthogonal projector $\hat{P}$ (`ProjectionOperator`) satisfies both:

$$\hat{P}^\dagger = \hat{P} \qquad \text{and} \qquad \hat{P}^2 = \hat{P}$$

Verified constructions:
- **Rank-1 state projector (`from_state`):** $\hat{P} = |\psi\rangle\langle\psi|$ with entries $P_{ij} = \psi_i \psi_j^*$.
- **Computational basis projector (`basis`):** $\hat{P}_i = |i\rangle\langle i|$.
- **Subspace projector (`subspace`):** $\hat{P} = \sum_k |\psi_k\rangle\langle\psi_k|$. If the supplied vectors are not mutually orthonormal, $\hat{P}^2 \ne \hat{P}$ fails validation automatically with `OperatorError::NotProjector`.
- **Orthogonal complement (`complement`):** $\hat{Q} = I - \hat{P}$, satisfying $\hat{P} + \hat{Q} = I$ and $\hat{P}\hat{Q} = \hat{Q}\hat{P} = 0$.
- **Rank (`rank`):** because eigenvalues of an orthogonal projector lie in $\{0, 1\}$, $\operatorname{Tr}(\hat{P})$ equals the projected subspace dimension (an exact integer in $0 \dots N$).

For any normalized state $|\psi\rangle$:
- **Born probability:** $p = \langle \psi | \hat{P} | \psi \rangle = \langle \psi | \hat{P}^\dagger \hat{P} | \psi \rangle = \|\hat{P}|\psi\rangle\|_2^2 \in [0, 1]$.
- **Unnormalized projection (`project`):** $\hat{P}|\psi\rangle$ (`UnnormalizedState`).
- **Lüders post-measurement state (`project_and_normalize`):** when $\|\hat{P}|\psi\rangle\|_2 > \varepsilon_{\mathrm{abs}}$, returns $\big(p,\; \hat{P}|\psi\rangle / \sqrt{p}\big)$.

---

## 6. Observables, Expectation Values, Variance & Uncertainty

For any Hermitian observable $\hat{A}$ (`Observable` trait) and normalized state $|\psi\rangle$:

$$\langle A \rangle = \langle \psi | \hat{A} | \psi \rangle \in \mathbb{R}$$

Because finite-precision arithmetic can introduce tiny imaginary residuals, `Observable::expectation_value` verifies:

$$\big|\operatorname{Im}\langle\psi|\hat{A}|\psi\rangle\big| \le \varepsilon_{\mathrm{abs}} + \varepsilon_{\mathrm{rel}} \big|\operatorname{Re}\langle\psi|\hat{A}|\psi\rangle\big|$$

### Cancellation-Free Variance

The textbook identity $\operatorname{Var}(\hat{A}) = \langle \hat{A}^2 \rangle - \langle \hat{A} \rangle^2$ equals the squared norm of the centered residual vector:

$$\begin{aligned}
\big\|(\hat{A} - \langle A\rangle I)|\psi\rangle\big\|_2^2
&= \langle \psi | (\hat{A} - \langle A\rangle I)^\dagger (\hat{A} - \langle A\rangle I) | \psi \rangle \\
&= \langle \psi | (\hat{A}^2 - 2\langle A\rangle \hat{A} + \langle A\rangle^2 I) | \psi \rangle \\
&= \langle \hat{A}^2 \rangle - \langle \hat{A} \rangle^2
\end{aligned}$$

`Observable::variance` evaluates $\big\|(\hat{A} - \langle A\rangle I)|\psi\rangle\big\|_2^2$ directly. This requires only a **single** operator application $\hat{A}|\psi\rangle$, is guaranteed non-negative ($\ge 0.0$), and avoids catastrophic cancellation near eigenstates (yielding $O(\varepsilon_{\mathrm{mach}}^2)$ instead of $O(\varepsilon_{\mathrm{mach}})$). Standard deviation (quantum uncertainty) is $\Delta A = \sqrt{\operatorname{Var}(\hat{A})}$, obeying the Heisenberg–Robertson inequality for any two observables:

$$\Delta A \, \Delta B \ge \frac{1}{2}\big|\langle [\hat{A}, \hat{B}] \rangle\big|$$

For canonical position and momentum (interior harmonic-oscillator modes), $\Delta x \, \Delta p \ge \hbar / 2$, saturated exactly by coherent states $|\alpha\rangle$.

---

## 7. Units & Closed-System Schrödinger Evolution

Closed-system quantum dynamics obey the time-dependent Schrödinger equation:

$$i\hbar \frac{\partial}{\partial t} |\psi(t)\rangle = \hat{H}(t) |\psi(t)\rangle$$

For a time-independent Hermitian Hamiltonian $\hat{H} = V \operatorname{diag}(E_0, \dots, E_{N-1}) V^\dagger$:

$$|\psi(t)\rangle = \hat{U}(t - t_0)|\psi(t_0)\rangle = \exp\!\left(-\frac{i}{\hbar}\hat{H}(t - t_0)\right)|\psi(t_0)\rangle = V \operatorname{diag}\!\left(e^{-i E_j (t - t_0)/\hbar}\right) V^\dagger |\psi(t_0)\rangle$$

Exact properties verified by the test suite:
- **Unitarity:** $\hat{U}(\Delta t)^\dagger \hat{U}(\Delta t) = I$.
- **Norm conservation:** $\langle \psi(t) | \psi(t) \rangle = \langle \psi(t_0) | \psi(t_0) \rangle = 1$.
- **Energy conservation:** $\langle \hat{H} \rangle(t) = \langle \hat{H} \rangle(t_0)$ (since $[\hat{H}, \hat{U}(\Delta t)] = 0$).
- **Group property:** $\hat{U}(t_1 + t_2) = \hat{U}(t_1)\hat{U}(t_2)$.
- **Time reversibility:** $\hat{U}(-\Delta t)\hat{U}(\Delta t) = I$.

### Implemented `Units` API (`qsim_core::Units`)

| Constant / Constructor | Value of $\hbar$ | Notes |
|---|---|---|
| `Units::NATURAL` / `Units::natural()` *(default)* | $1.0$ | Dimensionless natural units |
| `Units::SI` / `Units::si()` | `HBAR_SI = PLANCK_H_SI / (2.0 * PI)` $\approx 1.054\,571\,817 \times 10^{-34}\ \mathrm{J\cdot s}$ | Exact 2019 SI definition `PLANCK_H_SI = 6.626_070_15e-34` |
| `Units::custom(hbar)` | User-supplied $\hbar$ | Validates finite and strictly positive ($\hbar > 0$) |

---

## 8. Pauli Matrices, General Spin-$s$ Algebra & Bloch Sphere

### Spin-1/2 & Pauli Basis

$$|\uparrow\rangle = |0\rangle = \begin{pmatrix} 1 \\ 0 \end{pmatrix}, \qquad |\downarrow\rangle = |1\rangle = \begin{pmatrix} 0 \\ 1 \end{pmatrix}$$

$$\sigma_x = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad \sigma_y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}, \qquad \sigma_z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$$

$$\sigma_+ = \frac{\sigma_x + i\sigma_y}{2} = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix}, \qquad \sigma_- = \frac{\sigma_x - i\sigma_y}{2} = \begin{pmatrix} 0 & 0 \\ 1 & 0 \end{pmatrix}$$

The Pauli matrices are Hermitian, unitary, traceless, involutory ($\sigma_\alpha^2 = I$), and satisfy $[\sigma_\alpha, \sigma_\beta] = 2i\varepsilon_{\alpha\beta\gamma}\sigma_\gamma$ and $\{\sigma_\alpha, \sigma_\beta\} = 2\delta_{\alpha\beta}I$.

### General Spin-$s$ (`qsim_operators::spin`)

Parameterizing half-integer and integer spin by the integer `two_s` $= 2s \ge 1$ gives Hilbert-space dimension $d = 2s + 1$, ordered descending from $|m = +s\rangle$ (index $k = 0$) to $|m = -s\rangle$ (index $k = 2s$):

- Magnetic quantum number at index $k$: $m = s - k = \frac{2s - 2k}{2}$, so $\hat{S}_z = \operatorname{diag}(\hbar m)$.
- **Exact integer radicand for ladder operators:** for $k = 1, \dots, 2s$, the standard raising relation gives $\langle m+1 | \hat{S}_+ | m \rangle = \hbar \sqrt{s(s+1) - m(m+1)}$. Substituting $m = s - k$ cancels the $s^2$ terms algebraically:
  $$s(s+1) - (s-k)(s-k+1) = s^2 + s - (s^2 - 2sk + k^2 + s - k) = 2sk + k - k^2 = k(2s + 1 - k)$$
  Therefore $\langle k-1 | \hat{S}_+ | k \rangle = \hbar \sqrt{k(2s + 1 - k)}$ is computed with exact integer multiplication before taking the square root, eliminating floating-point cancellation.
- Lowering and Cartesian components:
  $$\hat{S}_- = \hat{S}_+^\dagger, \qquad \hat{S}_x = \frac{\hat{S}_+ + \hat{S}_-}{2}, \qquad \hat{S}_y = \frac{\hat{S}_+ - \hat{S}_-}{2i}$$
- Total spin Casimir operator: $\hat{S}^2 = \hbar^2 s(s+1)I = \frac{\hbar^2}{4}(2s)(2s+2)I$.
- $SU(2)$ commutation relations: $[\hat{S}_x, \hat{S}_y] = i\hbar\hat{S}_z$ (and cyclic permutations).

### Bloch Sphere & Larmor Precession (`SpinHalf`)

Any pure single-qubit state is parameterized by polar angle $\theta$ and azimuthal angle $\phi$ (`SpinHalf::bloch_state`):

$$|\theta, \phi\rangle = \cos\!\left(\frac{\theta}{2}\right)|\uparrow\rangle + e^{i\phi}\sin\!\left(\frac{\theta}{2}\right)|\downarrow\rangle, \qquad \langle \vec{\hat{S}} \rangle = \frac{\hbar}{2}\begin{pmatrix} \sin\theta\cos\phi \\ \sin\theta\sin\phi \\ \cos\theta \end{pmatrix}$$

Under a static $z$-axis magnetic field $\hat{H}_z(\omega) = \omega \hat{S}_z = \frac{\hbar\omega}{2}\sigma_z$, an initial state $|+_x\rangle = \frac{1}{\sqrt{2}}(|\uparrow\rangle + |\downarrow\rangle)$ undergoes exact Larmor precession:

$$\langle \hat{S}_x(t) \rangle = \frac{\hbar}{2}\cos(\omega t), \qquad \langle \hat{S}_y(t) \rangle = \frac{\hbar}{2}\sin(\omega t), \qquad \langle \hat{S}_z(t) \rangle = 0$$

The eigenstates $|\uparrow\rangle$ and $|\downarrow\rangle$ are stationary up to global phase $e^{\mp i\omega t/2}$. For a general static field $\hat{H} = \omega_x \hat{S}_x + \omega_y \hat{S}_y + \omega_z \hat{S}_z$ (`hamiltonian_field`), the eigenvalues are $\pm\frac{\hbar}{2}\sqrt{\omega_x^2 + \omega_y^2 + \omega_z^2}$.

---

## 9. Reference Physical Models & Analytical Solutions

### 9.1 Driven Two-Level System (Rabi Model — `TwoLevelSystem`)

$$\hat{H} = \frac{\hbar\Delta}{2}\sigma_z + \frac{\hbar\Omega}{2}\sigma_x$$

- Effective (generalized) Rabi frequency: $\Omega_{\mathrm{eff}} = \sqrt{\Delta^2 + \Omega^2}$ (`f64::hypot`).
- Exact eigenvalues: $E_\pm = \pm \frac{\hbar}{2}\Omega_{\mathrm{eff}}$.
- Starting in $|0\rangle$, the excited-state population evolves exactly as:
  $$P_1(t) = \left(\frac{\Omega}{\Omega_{\mathrm{eff}}}\right)^2 \sin^2\!\left(\frac{\Omega_{\mathrm{eff}} t}{2}\right)$$
  On resonance ($\Delta = 0$), complete population inversion ($P_1 = 1$) occurs at $t = \pi / |\Omega|$.

### 9.2 Truncated Quantum Harmonic Oscillator (`HarmonicOscillator`)

In the finite Fock basis $\{|0\rangle, |1\rangle, \dots, |N-1\rangle\}$ ($N \ge 2$):

- $\langle n-1 | \hat{a} | n \rangle = \sqrt{n}$ for $n = 1, \dots, N-1$, and $\hat{a}^\dagger$ is its adjoint.
- $\hat{N} = \hat{a}^\dagger \hat{a} = \operatorname{diag}(0, 1, \dots, N-1)$.
- $\hat{x} = \sqrt{\frac{\hbar}{2m\omega}}(\hat{a} + \hat{a}^\dagger)$ and $\hat{p} = i\sqrt{\frac{m\hbar\omega}{2}}(\hat{a}^\dagger - \hat{a})$.
- $\hat{H} = \hbar\omega\big(\hat{N} + \frac{1}{2}I\big)$, with exact eigenvalues $E_n = \hbar\omega\big(n + \frac{1}{2}\big)$.

#### Exact Truncation Boundary Anomaly

In infinite dimension, $[\hat{a}, \hat{a}^\dagger] = I$. In any finite dimension $N$, however, the trace of a commutator is identically zero: $\operatorname{Tr}([\hat{a}, \hat{a}^\dagger]) = \operatorname{Tr}(\hat{a}\hat{a}^\dagger) - \operatorname{Tr}(\hat{a}^\dagger\hat{a}) = 0$. Consequently, the truncated ladder operators satisfy:

$$[\hat{a}, \hat{a}^\dagger]_{nn} = \begin{cases} 1 & 0 \le n < N - 1 \\ -(N - 1) & n = N - 1 \end{cases}$$

The same boundary artifact affects $[\hat{x}, \hat{p}]_{N-1,N-1} = -i\hbar(N-1)$. This exact diagonal signature is verified in `integration-tests/tests/regression_tests.rs`.

#### Coherent States & Truncation Tail Weight

An ideal coherent state is:

$$|\alpha\rangle = e^{-|\alpha|^2 / 2} \sum_{n=0}^{\infty} \frac{\alpha^n}{\sqrt{n!}} |n\rangle$$

`HarmonicOscillator::coherent_state` computes unnormalized amplitudes up to $N-1$ via recurrence and explicitly normalizes them. To diagnose truncation fidelity, `coherent_truncation_tail_weight` computes the exact discarded Poisson probability mass:

$$w_{\mathrm{tail}}(N, \alpha) = 1 - e^{-|\alpha|^2} \sum_{n=0}^{N-1} \frac{|\alpha|^{2n}}{n!}$$

When $w_{\mathrm{tail}} \ll 1$, expectation values follow the analytical Ehrenfest trajectories:

$$\langle \hat{x}(t) \rangle = \sqrt{\frac{2\hbar}{m\omega}} \, \operatorname{Re}\!\left(\alpha e^{-i\omega t}\right), \qquad \langle \hat{p}(t) \rangle = \sqrt{2 m \hbar \omega} \, \operatorname{Im}\!\left(\alpha e^{-i\omega t}\right)$$

and saturate the minimum uncertainty product $\Delta x \, \Delta p = \hbar / 2$.

### 9.3 1D Particle in an Infinite Potential Well (`ParticleInBox`)

On $[0, L]$ with Dirichlet boundary conditions $\psi(0) = \psi(L) = 0$ and $M \ge 2$ uniformly spaced interior grid points:

$$\Delta x = \frac{L}{M + 1}, \qquad x_j = (j + 1)\Delta x \quad (j = 0, \dots, M-1)$$

The second-order centered finite-difference approximation to $-\frac{\hbar^2}{2m}\frac{d^2}{dx^2}$ yields the symmetric tridiagonal Toeplitz matrix:

$$\hat{T} = \frac{\hbar^2}{2m\Delta x^2} \begin{pmatrix} 2 & -1 & & \\ -1 & 2 & \ddots & \\ & \ddots & \ddots & -1 \\ & & -1 & 2 \end{pmatrix}$$

For 1-indexed quantum numbers $1 \le n \le M$:
- **Exact discrete matrix eigenvectors:** $\psi_n(x_j) \propto \sin\!\left(\frac{n\pi x_j}{L}\right) = \sin\!\left(\frac{n\pi(j+1)}{M+1}\right)$ (`analytical_eigenstate`). Because these are exact eigenvectors of $\hat{T}$, their energy variance vanishes up to floating-point rounding.
- **Exact discrete matrix eigenvalues (`analytical_discrete_energy`):**
  $$E_n^{\mathrm{FD}} = \frac{2\hbar^2}{m\Delta x^2} \sin^2\!\left(\frac{n\pi}{2(M+1)}\right)$$
- **Exact continuum eigenvalues (`analytical_continuum_energy`):**
  $$E_n = \frac{n^2 \pi^2 \hbar^2}{2mL^2}$$
- **Second-order convergence proof:** substituting $\theta = \frac{n\pi\Delta x}{2L}$ and expanding $\sin^2\theta = \theta^2 - \frac{1}{3}\theta^4 + O(\theta^6)$ gives:
  $$E_n^{\mathrm{FD}} = \frac{2\hbar^2}{m\Delta x^2}\left(\theta^2 - \frac{\theta^4}{3} + O(\theta^6)\right) = E_n \left(1 - \frac{1}{12}\left(\frac{n\pi\Delta x}{L}\right)^2 + O(\Delta x^4)\right)$$
  Halving $\Delta x$ therefore reduces the continuum energy error by a factor of $\approx 4$.
- **Arbitrary potentials:** `hamiltonian_with_potential` builds $\hat{H} = \hat{T} + \operatorname{diag}(V(x_j))$ for any finite real function $V(x)$ evaluated on the interior grid.

### 9.4 Two-Spin Isotropic Heisenberg Exchange (Integration Benchmark)

For two spin-1/2 particles on $\mathcal{H}(2 \otimes 2)$ with exchange coupling $J$:

$$\hat{H} = J\big(\hat{S}_x^{(0)}\hat{S}_x^{(1)} + \hat{S}_y^{(0)}\hat{S}_y^{(1)} + \hat{S}_z^{(0)}\hat{S}_z^{(1)}\big) = \frac{J}{2}\big(\hat{S}_{\mathrm{tot}}^2 - \hat{S}_0^2 - \hat{S}_1^2\big)$$

- **Singlet ($S_{\mathrm{tot}} = 0$, multiplicity 1):** $E_S = -\frac{3}{4} J \hbar^2$, state $\frac{1}{\sqrt{2}}(|\uparrow\downarrow\rangle - |\downarrow\uparrow\rangle)$.
- **Triplet ($S_{\mathrm{tot}} = 1$, multiplicity 3):** $E_T = +\frac{1}{4} J \hbar^2$, states $|\uparrow\uparrow\rangle$, $\frac{1}{\sqrt{2}}(|\uparrow\downarrow\rangle + |\downarrow\uparrow\rangle)$, $|\downarrow\downarrow\rangle$.
- **Exact spin-swap dynamics:** starting in $|\uparrow\downarrow\rangle$ (index `1`), the splitting $E_T - E_S = J\hbar^2$ produces Bohr frequency $\omega_{TS} = J\hbar$ and transition probability to $|\downarrow\uparrow\rangle$ (index `2`):
  $$P_{|\downarrow\uparrow\rangle}(t) = \sin^2\!\left(\frac{J\hbar t}{2}\right)$$
  Full swap occurs at $t = \pi / (|J|\hbar)$ and full revival back to $|\uparrow\downarrow\rangle$ at $t = 2\pi / (|J|\hbar)$.

---

## 10. Numerical Tolerance Specification

`qsim_math::Tolerance { abs, rel }` rejects negative or non-finite bounds (`MathError::InvalidTolerance`) and returns `false` whenever any compared operand is `NaN` or `±Inf`:

| Method | Condition |
|---|---|
| `approx_eq_real(a, b)` | $\|a - b\| \le \varepsilon_{\mathrm{abs}} + \varepsilon_{\mathrm{rel}} \max(\|a\|, \|b\|)$ |
| `approx_eq_complex(a, b)` | $\|a - b\|_2 \le \varepsilon_{\mathrm{abs}} + \varepsilon_{\mathrm{rel}} \max(\|a\|_2, \|b\|_2)$ via `f64::hypot` |
| `is_zero_real(x)` | $\|x\| \le \varepsilon_{\mathrm{abs}}$ (`rel` ignored) |
| `is_zero_complex(z)` | $\|z\|_2 \le \varepsilon_{\mathrm{abs}}$ via `f64::hypot` (`rel` ignored) |

Built-in presets:
- `Tolerance::DEFAULT`: `abs = 1e-12`, `rel = 1e-12`
- `Tolerance::STRICT`: `abs = 1e-14`, `rel = 1e-14`
- `Tolerance::RELAXED`: `abs = 1e-9`, `rel = 1e-9`
- `Tolerance::new(0.0, rel)`: recommended for SI-scale energies ($\sim 10^{-24}\ \mathrm{J}$) where `abs = 1e-12` would mask drift.
