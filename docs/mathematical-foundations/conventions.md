# Mathematical Conventions

This document summarizes the mathematical conventions used throughout QSim-RS.

## 1. Complex Numbers

Scalars use IEEE 754 double-precision complex numbers `Complex64 = num_complex::Complex<f64>`. Any operation encountering `NaN` or `±Inf` fails explicitly rather than propagating silently.

## 2. State Vectors and Hilbert Spaces

A pure state in a finite-dimensional Hilbert space $\mathcal{H} \cong \mathbb{C}^N$ is represented as a column vector (ket):

$$|\psi\rangle = \begin{pmatrix} c_0 \\ c_1 \\ \vdots \\ c_{N-1} \end{pmatrix}$$

Normalization condition:

$$\langle \psi | \psi \rangle = \sum_{i=0}^{N-1} |c_i|^2 = 1$$

The framework never silently normalizes a vector. Normalized states and unnormalized intermediate vectors are represented separately in `qsim-core`.

## 3. Inner Product and Bra-Ket Notation

QSim-RS uses the **physics convention**: conjugate-linear in the first argument (bra), linear in the second (ket):

$$\langle \phi | \psi \rangle = \sum_{i=0}^{N-1} \phi_i^* \psi_i$$

## 4. Operators, Adjoints, Hermiticity, and Unitarity

For a linear operator $\hat{A}$ with matrix elements $A_{ij} = \langle i | \hat{A} | j \rangle$:

- **Hermitian conjugate (adjoint):** $(\hat{A}^\dagger)_{ij} = A_{ji}^*$.
- **Hermitian operator:** $\hat{A}^\dagger = \hat{A}$ within configured `Tolerance`.
- **Unitary operator:** $\hat{U}^\dagger \hat{U} = I$ (and for finite dimensions, $\hat{U} \hat{U}^\dagger = I$) within configured `Tolerance`.

## 5. Observables and Measurement Probabilities

For a Hermitian observable $\hat{A}$ and normalized state $|\psi\rangle$:

$$\langle A \rangle = \langle \psi | \hat{A} | \psi \rangle \in \mathbb{R}$$

In the computational basis $\{|i\rangle\}$, the Born measurement probability of outcome $i$ is:

$$P_i = |\langle i | \psi \rangle|^2 = |c_i|^2, \qquad \sum_{i=0}^{N-1} P_i = 1$$

## 6. Units and the Schrödinger Equation

$$\mathrm{i}\hbar \frac{\partial}{\partial t} |\psi(t)\rangle = \hat{H}(t) |\psi(t)\rangle$$

For a time-independent Hamiltonian $\hat{H}$:

$$|\psi(t)\rangle = e^{-\mathrm{i}\hat{H}(t - t_0)/\hbar} |\psi(t_0)\rangle$$

Supported `Units` variants (to be implemented in `qsim-core`):
- `Units::Natural` (default): $\hbar = 1$.
- `Units::SI`: $\hbar = h / (2\pi) \approx 1.054\,571\,817 \times 10^{-34}\ \mathrm{J \cdot s}$ (exact 2019 SI Planck constant $h = 6.626\,070\,15 \times 10^{-34}\ \mathrm{J \cdot s}$).
- `Units::Custom(hbar)` for strictly positive finite $\hbar$.

## 7. Spin-1/2 and Pauli Matrices

Basis states:

$$|\uparrow\rangle = |0\rangle = \begin{pmatrix} 1 \\ 0 \end{pmatrix}, \qquad |\downarrow\rangle = |1\rangle = \begin{pmatrix} 0 \\ 1 \end{pmatrix}$$

Pauli matrices:

$$\sigma_x = \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}, \qquad \sigma_y = \begin{pmatrix} 0 & -i \\ i & 0 \end{pmatrix}, \qquad \sigma_z = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$$

Spin-1/2 operators: $\hat{S}_\alpha = \frac{\hbar}{2} \sigma_\alpha$, satisfying $[\hat{S}_x, \hat{S}_y] = i\hbar \hat{S}_z$.

Static $z$-field Hamiltonian: $\hat{H}_z(\omega) = \omega \hat{S}_z = \frac{\hbar\omega}{2}\sigma_z$.

## 8. Composite Systems (Kronecker Product)

Subsystems are ordered left-to-right (most significant index first):

$$(|a\rangle \otimes |b\rangle)_{a \cdot d_B + b} = a_a b_b$$

$$(A \otimes B)_{(i \cdot d_{B,\mathrm{rows}} + k,\, j \cdot d_{B,\mathrm{cols}} + l)} = A_{ij} B_{kl}$$

## 9. Numerical Tolerance Convention

`qsim_math::Tolerance { abs, rel }` checks:

- Real scalars: $|a - b| \le \varepsilon_{\mathrm{abs}} + \varepsilon_{\mathrm{rel}} \max(|a|, |b|)$.
- Complex scalars: $|a - b|_2 \le \varepsilon_{\mathrm{abs}} + \varepsilon_{\mathrm{rel}} \max(|a|_2, |b|_2)$ using `f64::hypot`.
- Zero checks: $|x| \le \varepsilon_{\mathrm{abs}}$ (or $|z|_2 \le \varepsilon_{\mathrm{abs}}$).
- Non-finite inputs (`NaN`, `±Inf`) always return `false`.

Default preset: `Tolerance::DEFAULT` (`abs = 1e-12`, `rel = 1e-12`).
