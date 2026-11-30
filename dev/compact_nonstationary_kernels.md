# Non-Stationary, Compactly Supported Kernels by Process Convolution

*A construction recipe with a fully worked closed-form derivation*

---

## 1. Purpose and summary

Exact Gaussian process (GP) inference on large data sets is feasible when the covariance matrix is sparse. Compactly supported kernels provide that sparsity. Non-stationary kernels, whose length scale or shape varies over the input space, are needed for most scientific data. This document describes how to build kernels with both properties so that positive semi-definiteness (PSD) holds by construction, for any choice of the spatially varying hyperparameters.

The construction has three parts:

1. **Validity** comes from writing the kernel as an inner product of feature functions (a Gram matrix). This step works on any input space.
2. **Compact support** comes from choosing feature functions with compact support.
3. **A closed form** comes from choosing feature functions whose pairwise overlap integrals can be evaluated exactly. This is the only step that depends on the input space and its dimension, and it is where most of the design effort goes.

Section 5 carries out step 3 in full for one-dimensional inputs. Section 6 extends it to $p$ dimensions, to anisotropy with spatially varying orientation, and to other input spaces. Section 7 lists the pitfalls we encountered.

---

## 2. Why the common shortcut fails

### 2.1 The Paciorek–Schervish construction

Let $x_i, x_j \in \mathbb{R}^p$ be inputs, let $\Sigma(x)$ be a symmetric positive definite $p \times p$ matrix for every $x$, and write $\Sigma_i = \Sigma(x_i)$. Define the quadratic form

$$
Q_{ij} = (x_i - x_j)^\top \left(\frac{\Sigma_i + \Sigma_j}{2}\right)^{-1} (x_i - x_j).
$$

For an isotropic correlation function $R:[0,\infty) \to \mathbb{R}$, the Paciorek–Schervish kernel is

$$
k(x_i, x_j) = \frac{|\Sigma_i|^{1/4}\,|\Sigma_j|^{1/4}}{\left|(\Sigma_i + \Sigma_j)/2\right|^{1/2}}\; R\!\left(\sqrt{Q_{ij}}\right),
$$

where $|\cdot|$ denotes the determinant. The theorem guarantees positive definiteness only if $R$ is positive definite on $\mathbb{R}^p$ **for every** $p \in \mathbb{N}$ [Paciorek and Schervish, 2006]. The proof writes $R$ as a scale mixture of Gaussians and uses the closed-form convolution of Gaussians with different covariance matrices.

### 2.2 No compactly supported function satisfies the hypothesis

By Schoenberg's theorem [Schoenberg, 1938], $R$ is positive definite on $\mathbb{R}^p$ for every $p$ if and only if

$$
R(\tau) = \int_{[0,\infty)} e^{-s\tau^2}\, dH(s)
$$

for a bounded, non-decreasing function $H$, where $\tau \ge 0$ is the distance and $s \ge 0$ is a scale variable. Every such mixture is strictly positive for all $\tau$ unless $R \equiv 0$. A compactly supported $R$ vanishes for large $\tau$, so it cannot belong to this class. Wendland functions [Wendland, 1995] are therefore outside the theorem's guarantee.

### 2.3 The failure is real

Let $\varphi_{3,3}(r) = (1-r)_+^8\,(32r^3 + 25r^2 + 8r + 1)$, where $(z)_+ = \max(z, 0)$. In one dimension with local length scales $\ell_i = \ell(x_i)$, the Gibbs–Wendland kernel is (up to a rescaling of $\ell$)

$$
k_{\mathrm{GW}}(x_i, x_j) = \sqrt{\frac{2\ell_i\ell_j}{\ell_i^2 + \ell_j^2}}\;\varphi_{3,3}\!\left(\frac{|x_i - x_j|}{\sqrt{\ell_i^2 + \ell_j^2}}\right).
$$

For $x = (0,\, 0.21,\, 0.38,\, 0.385,\, 0.56,\, 0.77)$ and $\ell = (0.86,\, 0.52,\, 0.42,\, 1.52,\, 0.52,\, 0.86)$, the smallest eigenvalue of the $6 \times 6$ matrix $[k_{\mathrm{GW}}(x_i, x_j)]$ is $-2.69 \times 10^{-3}$, verified in 50-digit arithmetic. The Gaussian version is PSD on the same configuration. Failures appear even when all length scales lie within 5% of each other, provided nearby inputs carry different values.

The failure carries over to every dimension. With $\Sigma(x) = \mathrm{diag}(\ell(x)^2, c^2, \dots, c^2)$ for a constant $c > 0$ and all inputs on the first coordinate axis, the $c$-dependence cancels and the $p$-dimensional kernel reduces exactly to the 1D kernel above. The same negative eigenvalue appears for $p = 2, 3, 5, 10$.

Small violations of this kind are often hidden by a noise variance $\sigma_n^2 > -\lambda_{\min}$ added to the diagonal. The model then trains without numerical errors, but the prior covariance remains indefinite.

---

## 3. The core principle: kernels as Gram matrices

### 3.1 Statement

Let $\mathcal{X}$ be any input space and let $(\mathcal{U}, \mu)$ be a measure space, called the **integration space** below. Assign to every input $x \in \mathcal{X}$ a feature function $g_x \in L^2(\mathcal{U}, \mu)$ and a scalar $s(x) \in \mathbb{R}$. Define

$$
k(x, x') = s(x)\, s(x') \int_{\mathcal{U}} g_x(u)\, g_{x'}(u)\, d\mu(u).
$$

**Lemma 1 (validity).** $k$ is PSD for every choice of the map $x \mapsto g_x$ and every function $s$.

*Proof.* For inputs $x_1, \dots, x_n$ and a vector $v \in \mathbb{R}^n$,

$$
\sum_{i,j} v_i v_j\, k(x_i, x_j) = \int_{\mathcal{U}} \Big(\sum_i v_i\, s(x_i)\, g_{x_i}(u)\Big)^2 d\mu(u) \;\ge\; 0. \qquad \square
$$

This is the process-convolution construction [Higdon, 1998; Higdon et al., 1999], generalized to arbitrary measure spaces. The functions $g_x$ may be indefinite, asymmetric, non-smooth, or sign-changing; square integrability is the only requirement.

### 3.2 Consequences

- **Normalization.** Replacing $g_x$ by $g_x / \|g_x\|_{L^2}$ gives $k(x, x) = s(x)^2$. The signal variance and the correlation structure then decouple. Without normalization the prior variance inherits the size of $g_x$, for example $k(x,x) \propto \ell(x)$ for 1D bumps of half-width $\ell(x)$.
- **Compact support.** If $\operatorname{supp} g_x$ is compact, then $k(x, x') = 0$ whenever the supports of $g_x$ and $g_{x'}$ do not intersect.
- **Sums.** A sum $\sum_m k_m$ of kernels of this form is again of this form, with the feature function in the direct sum $\bigoplus_m L^2(\mathcal{U}_m, \mu_m)$. Products correspond to tensor products of feature spaces.
- **Stationary special case.** If $\mathcal{U} = \mathbb{R}^p$ and $g_x(u) = f(u - x)$ for one fixed $f \in L^2(\mathbb{R}^p)$, then $k$ is stationary and equals the autocorrelation of $f$. Its Fourier transform is $|\hat f|^2 \ge 0$, where $\hat f$ is the Fourier transform of $f$. Every square-integrable $f$ therefore yields a valid stationary kernel [Wu, 1995; Gaspari and Cohn, 1999].

### 3.3 Two requirements on the integration space

1. **It must be fixed independently of the training data.** If the integration space is replaced by a sum over the training inputs, the prior depends on the data, and pathologies follow. Section 7 gives an example.
2. **The integral must be evaluated exactly, or with a quadrature that is shared by all pairs.** A quadrature rule whose nodes depend on the pair $(x, x')$ breaks the Gram structure, and PSD then holds only up to the quadrature error. A fixed set of nodes $\{u_q\}$ with nonnegative weights $\{w_q\}$, shared by all pairs, gives $k(x,x') = s\,s' \sum_q w_q\, g_x(u_q)\, g_{x'}(u_q)$. This is an exact Gram matrix in $\mathbb{R}^{Q}$, where $Q$ is the number of nodes (the discrete process convolution).

---

## 4. A general recipe

The following steps apply to any input space. Section 5 executes them for one-dimensional inputs.

**Step 1. Choose the integration space $(\mathcal{U}, \mu)$.** For Euclidean inputs, use $\mathcal{U} = \mathbb{R}^p$ with Lebesgue measure. For a manifold, use the manifold with its volume measure. For a graph, use the node set with counting measure. For inputs without a natural geometry, compose with a fixed map $z: \mathcal{X} \to \mathbb{R}^m$ and work in $\mathbb{R}^m$.

**Step 2. Choose a parametric family of compactly supported feature functions.** Each $g_x$ is centered at $x$ (or at $z(x)$) and carries local hyperparameters such as size, shape, and orientation, which are functions of $x$.

**Step 3. Validity.** PSD follows from Lemma 1 with no further work.

**Step 4. Derive the overlap integral $\int g_x\, g_{x'}\, d\mu$.** The following properties make a closed form possible:

- (a) *Polynomial on the support with no interior breakpoints.* Functions of the squared distance, such as $(1 - |u - x|^2/\ell^2)_+^q$, have this property. Functions of the distance, such as $\varphi(|u - x|/\ell)$, have a kink at the center, which splits the integral into pieces and degrades numerical stability.
- (b) *Factorization into terms that vanish at the support boundary.* In one dimension, $1 - ((u - x)/\ell)^2 = (u - x + \ell)(x + \ell - u)/\ell^2$. Each factor becomes a simple coordinate on the overlap interval (Section 5).
- (c) *Separability.* If $g_x(u) = \prod_r g_{x,r}(u_r)$, Fubini's theorem reduces a $p$-dimensional integral to a product of 1D integrals.
- (d) *Symmetry reduction.* For radial bumps, slicing perpendicular to the line joining the two centers reduces the integral to one dimension, with the cross-sectional measure as a weight.
- (e) *Invariance of the measure.* Lebesgue measure is invariant under rotations, so separable bumps in a rotated frame keep the product structure.

**Step 5. Rewrite the result in variables that are nonnegative by construction.** Expressions in raw distances and length scales tend to mix signs and divide by small quantities. Rewriting in overlap lengths and offsets yields sums of nonnegative terms, which are free of cancellation.

**Step 6. Normalize and add the signal field.** Divide by $\sqrt{\|g_x\|^2\,\|g_{x'}\|^2}$ and multiply by $s(x)\,s(x')$.

**Step 7. Control sparsity.** The support of $k$ is the set of pairs whose bump supports intersect. Upper bounds on the size hyperparameters therefore bound the number of nonzeros per row of the covariance matrix.

**Step 8. Determine smoothness.** In the stationary limit, the kernel is the autocorrelation of the bump. Its differentiability at the origin and at the support edge follows from the decay of $|\hat f|^2$ or from a direct expansion.

**Step 9. Verify numerically** (Section 8).

---

## 5. Worked derivation: one-dimensional inputs

### 5.1 Definition

Inputs are $x \in \mathbb{R}$. Let $\ell(x) > 0$ be the local half-width, $s(x) > 0$ the local signal standard deviation, and $q \in \mathbb{N}$ the bump order. Write $\ell_i = \ell(x_i)$ and $s_i = s(x_i)$. The feature function is

$$
g_i(u) = \left(1 - \left(\frac{u - x_i}{\ell_i}\right)^2\right)_+^{q}
       = \left(\frac{(u - a_i)(b_i - u)}{\ell_i^2}\right)_+^{q},
\qquad a_i = x_i - \ell_i,\quad b_i = x_i + \ell_i,
$$

so its support is the interval $[a_i, b_i]$. The kernel is

$$
k(x_i, x_j) = \frac{s_i\, s_j}{c_q \sqrt{\ell_i \ell_j}} \int_{\mathbb{R}} g_i(u)\, g_j(u)\, du,
\qquad
c_q = \int_{-1}^{1} (1 - t^2)^{2q}\, dt = \frac{2^{4q+1}\,\big((2q)!\big)^2}{(4q+1)!}.
$$

The substitution $u = x + \ell t$ gives $\int g^2\, du = \ell\, c_q$, hence $k(x, x) = s(x)^2$.

### 5.2 Overlap coordinates

When the supports intersect, the overlap is $[\lambda, \mu]$ with $\lambda = \max(a_i, a_j)$ and $\mu = \min(b_i, b_j)$. Define

$$
e = (\mu - \lambda)_+, \qquad L = |a_i - a_j|, \qquad R = |b_i - b_j|.
$$

Here $e$ is the overlap length, $L$ is the offset between the two left ends, and $R$ is the offset between the two right ends.

**Lemma 2 (factorization).** For $u \in [\lambda, \mu]$ and $w = u - \lambda \in [0, e]$,

$$
g_i(u)\, g_j(u) = \frac{\big[\, w\,(w + L)\,(e - w)\,(e + R - w)\,\big]^q}{(\ell_i \ell_j)^{2q}}.
$$

*Proof.* The larger of $a_i, a_j$ equals $\lambda$, so $\{u - a_i,\, u - a_j\} = \{w,\, w + L\}$. The smaller of $b_i, b_j$ equals $\mu = \lambda + e$, so $\{b_i - u,\, b_j - u\} = \{e - w,\, e + R - w\}$. $\square$

The lemma holds for partial overlap and for nested supports. Only the values of $L$ and $R$ differ between the two cases, so no case distinction is needed. All four factors are nonnegative on $[0, e]$.

### 5.3 Integration

Substitute $w = e\,t$ with $t \in [0, 1]$. Then $w(e - w) = e^2 t(1-t)$, $w + L = e t + L$, $e + R - w = e(1-t) + R$, and $dw = e\, dt$:

$$
\int_{\mathbb{R}} g_i g_j\, du = \frac{e^{2q+1}}{(\ell_i\ell_j)^{2q}} \int_0^1 t^q (1-t)^q\, (e t + L)^q \big(e(1-t) + R\big)^q\, dt.
$$

Expand both binomials,

$$
(e t + L)^q = \sum_{m=0}^{q} \binom{q}{m} e^m t^m L^{q-m}, \qquad
\big(e(1-t) + R\big)^q = \sum_{n=0}^{q} \binom{q}{n} e^n (1-t)^n R^{q-n},
$$

and use the Beta integral $\int_0^1 t^{q+m} (1-t)^{q+n}\, dt = \dfrac{(q+m)!\,(q+n)!}{(2q+m+n+1)!}$.

### 5.4 Result

**Theorem (1D closed form).** Let $\bar\ell = \sqrt{\ell_i \ell_j}$ and $E = e/\bar\ell$, $A = L/\bar\ell$, $B = R/\bar\ell$. Then

$$
k(x_i, x_j) = \frac{s_i\, s_j}{c_q}\, J_q(E, A, B),
\qquad
J_q(E, A, B) = E^{2q+1} \sum_{m=0}^{q} \sum_{n=0}^{q} C_{mn}\, E^{m+n} A^{q-m} B^{q-n},
$$

$$
C_{mn} = \binom{q}{m}\binom{q}{n} \frac{(q+m)!\,(q+n)!}{(2q+m+n+1)!}.
$$

The scaling by $\bar\ell$ uses the homogeneity of $J_q$ (degree $4q+1$) and the identity $\sqrt{\ell_i \ell_j}\,(\ell_i\ell_j)^{2q} = \bar\ell^{\,4q+1}$.

**Example ($q = 1$).** $c_1 = 16/15$ and

$$
k(x_i, x_j) = \frac{15}{16}\, s_i s_j\, E^3 \left(\frac{AB}{6} + \frac{E(A+B)}{12} + \frac{E^2}{30}\right).
$$

At $x_i = x_j$: $E = 2$, $A = B = 0$, and $k = s_i^2$.

### 5.5 Numerically stable inputs

In terms of the separation $d = x_i - x_j$ and the length-scale difference $\delta = \ell_i - \ell_j$,

$$
e = \Big(\min\big(\ell_i + \ell_j - |d|,\; 2\min(\ell_i, \ell_j)\big)\Big)_+, \qquad L = |d - \delta|, \qquad R = |d + \delta|.
$$

The second argument of the minimum equals $\ell_i + \ell_j - |\delta|$ and covers nested supports. Computing $e$, $L$, $R$ from the endpoints $a_i, b_i$ directly loses accuracy when $\ell_i / \ell_j$ is large (errors of about $10^{-13}$ at ratio $10^5$). The form above, combined with the nonnegative terms of $J_q$, keeps the error at machine precision for every ratio tested.

### 5.6 Properties

- **Support:** $k = 0$ whenever $|x_i - x_j| \ge \ell_i + \ell_j$. Near that edge, $k$ vanishes like $e^{2q+1}$.
- **Smoothness:** for constant $\ell$, $L = R = |d|$ and $e = (2\ell - |d|)_+$. The expansion at $d = 0$ contains no odd power of $|d|$ below $|d|^{2q+1}$, so the stationary kernel is $C^{2q}$ (verified symbolically for $q \le 3$). GP sample paths are then $q$ times mean-square differentiable. The case $q = 3$ matches the smoothness of $\varphi_{3,3}$.
- **Stationary limit:** the autocorrelation of $(1-t^2)_+^q$, which is Wu's construction [Wu, 1995].
- **Cost:** $(q+1)^2$ products of precomputed powers of $E$, $A$, $B$ per nonzero entry.

### 5.7 Reference implementation (NumPy)

```python
import numpy as np
from math import comb, factorial

def kappa_1d(xi, xj, li, lj, q=3):
    """Unit-variance closed form; arrays of equal shape."""
    C = np.array([[comb(q, m) * comb(q, n) * factorial(q + m) * factorial(q + n)
                   / factorial(2*q + m + n + 1) for n in range(q + 1)] for m in range(q + 1)])
    c_q = 2.0**(4*q + 1) * factorial(2*q)**2 / factorial(4*q + 1)
    lbar, d, dl = np.sqrt(li * lj), xi - xj, li - lj
    E = np.maximum(np.minimum(li + lj - np.abs(d), 2*np.minimum(li, lj)), 0.0) / lbar
    A, B = np.abs(d - dl) / lbar, np.abs(d + dl) / lbar
    Ep = np.stack([E**m for m in range(q + 1)])
    Ap = np.stack([A**(q - m) for m in range(q + 1)])
    Bp = np.stack([B**(q - n) for n in range(q + 1)])
    J = E**(2*q + 1) * np.einsum('m...,mn,n...->...', Ep * Ap, C, Ep * Bp)
    return J / c_q
```

The kernel is `s_i * s_j * kappa_1d(x_i, x_j, l_i, l_j, q)`.

---

## 6. Extensions to other dimensions and input spaces

### 6.1 Axis-aligned anisotropy in $\mathbb{R}^p$

Use a separable bump with a half-width field $\ell_r(x)$ per coordinate $r = 1, \dots, p$:

$$
g_x(u) = \prod_{r=1}^{p} \left(1 - \left(\frac{u_r - x_r}{\ell_r(x)}\right)^2\right)_+^{q}.
$$

By Fubini's theorem,

$$
k(x_i, x_j) = s_i\, s_j \prod_{r=1}^{p} \kappa_q\big(x_{ir}, x_{jr};\, \ell_r(x_i), \ell_r(x_j)\big),
$$

where $\kappa_q = J_q / c_q$ is the unit-variance 1D closed form. The support of each bump is a box, and $k(x_i, x_j) \neq 0$ exactly when the two boxes overlap.

### 6.2 Anisotropy with spatially varying orientation

Fix orthogonal matrices $R_1, \dots, R_M$ whose columns are the principal axes of $M$ reference frames, and write $y^{(m)} = R_m^\top x$ for the coordinates in frame $m$. Let $\pi_m(x) \ge 0$ with $\sum_m \pi_m(x) = 1$ be orientation weights. Use the feature map $x \mapsto \big(\sqrt{\pi_m(x)}\, g^{(m)}_x\big)_{m=1}^{M}$ in the direct sum of $M$ copies of $L^2(\mathbb{R}^p)$, where $g^{(m)}_x$ is the separable bump of Section 6.1 in frame $m$. Lebesgue measure is invariant under rotation, so each frame keeps the product structure:

$$
k(x_i, x_j) = s_i\, s_j \sum_{m=1}^{M} \sqrt{\pi_m(x_i)\,\pi_m(x_j)}\; \prod_{r=1}^{p} \kappa_q\big(y^{(m)}_{ir}, y^{(m)}_{jr};\, \ell_r(x_i), \ell_r(x_j)\big).
$$

PSD follows from Lemma 1, and $k(x, x) = s(x)^2$ because the weights sum to one.

**Choice of weights.** Weights that are positive for every frame (for example a softmax) make every frame contribute to every pair. The exact support then becomes nearly round and much larger than the anisotropic correlation shape, which destroys sparsity. A partition that activates at most two frames per input keeps the support tight. In 2D, with frames at angles $\alpha_m = m\pi/M$, let $\theta(x)$ be the local angle of the first principal axis. Write $\theta(x)/(\pi/M) = m_0 + f$ with $m_0$ an integer and $f \in [0, 1)$, and let $S(f) = 6f^5 - 15f^4 + 10f^3$. Set

$$
\sqrt{\pi_{m_0}} = \cos\!\big(\tfrac{\pi}{2} S(f)\big), \qquad \sqrt{\pi_{m_0+1}} = \sin\!\big(\tfrac{\pi}{2} S(f)\big),
$$

with frame indices taken modulo $M$, and all other weights zero. The squared weights sum to one, and $\sqrt{\pi_m}$ is $C^2$ in $\theta$. A doubled-angle representation $\theta(x) = \tfrac12 \operatorname{atan2}\big(b(x), a(x)\big)$, with smooth fields $a$ and $b$, avoids the ambiguity between $\theta$ and $\theta + \pi$.

**Accuracy of the orientation.** At angles between two frames, the correlation shape is a weighted blend of two rotated boxes. Increasing $M$ reduces the angular spacing at proportional cost. In $p > 2$ dimensions, a smooth partition over orientations (the rotation group SO($p$)) requires its own design.

### 6.3 Isotropic (round) bumps in $\mathbb{R}^p$

Use $g_x(u) = \big(1 - |u - x|^2/\ell(x)^2\big)_+^q$. Slice the lens-shaped intersection of the two balls perpendicular to the line joining the centers. Each slice is a $(p-1)$-dimensional ball, and both bumps are polynomials in the squared radial coordinate $\rho^2$ on that slice. The radial integral carries the weight $\rho^{p-2}\, d\rho$:

- **Odd $p$:** the slice integral is a polynomial in the slice position, and the result is a rational function of the two radii and the distance.
- **Even $p$:** the slice integral contains half-integer powers of $(\ell^2 - z^2)$, where $z$ is the slice position, and the result contains $\arcsin$ terms and the square root $\sqrt{(a+b+d)(-a+b+d)(a-b+d)(a+b-d)}$, with $a, b$ the two radii and $d$ the distance.

This construction, with normalized weights $(a^2 - 4|x|^2)_+^q$ and spatially varying range $a$, is due to Liang and Marcotte [Liang and Marcotte, 2016]. They give closed forms for $q = 0$ in $\mathbb{R}^n$ and for $q = 1, 2$ in $\mathbb{R}^3$. Their expressions mix signs and divide by the distance, so a rewrite in nonnegative overlap variables (Step 5) is advisable before large-scale use.

### 6.4 Ellipsoidal bumps

Use $g_x(u) = \big(1 - (u - x)^\top \Sigma(x)^{-1} (u - x)\big)_+^q$ with a symmetric positive definite matrix field $\Sigma(x)$. PSD holds for every $\Sigma(x)$ by Lemma 1. The evaluation depends on the dimension:

- **2D:** exact evaluation is possible. Green's theorem converts the area integral of a polynomial into line integrals over the boundary of the intersection, which consists of elliptic arcs. On each arc, parameterized by angle, the integrand is a trigonometric polynomial. The arc endpoints are the intersection points of two ellipses, the roots of a quartic, which can be computed to machine precision from a companion-matrix eigenvalue problem. The case analysis (0, 2, or 4 intersection points, containment, near-tangency) is substantial.
- **3D and higher:** the intersection of two ellipsoids is bounded by a quartic space curve, and the integrals lead to elliptic integrals. A fixed, shared quadrature (Section 3.3) preserves exact PSD.
- **Common shape and orientation:** if $\Sigma(x) = c(x)\, \Sigma_0$ for a fixed matrix $\Sigma_0$ and a scalar field $c(x)$, a single linear map turns all ellipsoids into balls, and Section 6.3 applies.

Liang and Marcotte state that closed forms for the anisotropic case could not be obtained [Liang and Marcotte, 2016]. Sections 6.2 and 6.4 (2D) address that problem.

### 6.5 Other input spaces

The recipe of Section 4 applies unchanged. Only the integration space and the bump family differ.

| Input space | Integration space $(\mathcal{U}, \mu)$ | Bump family | Overlap integral |
|---|---|---|---|
| Product spaces, e.g. space × time | product of the factor spaces | product of factor bumps | product of factor closed forms (Fubini) |
| Graphs, discrete sets | node set with counting measure | $g_x$ supported on a $k$-hop neighborhood | finite sum, exact |
| Sphere $S^2$ | $S^2$ with surface measure | polynomial in $u \cdot x$ on a spherical cap | not derived here; slicing along the great circle through both centers is the natural starting point |
| Manifolds via coordinates | $\mathbb{R}^m$ after a fixed map $z(x)$ | any bump of Sections 5–6.4 applied to $z(x)$ | as in the Euclidean case |
| Inputs with only a distance available | requires a fixed embedding $z(x)$ | as above | as above |

Composition with a fixed map $z$ preserves PSD and compact support. If $z$ is built from the training data (for example with landmarks), the prior inherits a dependence on the data.

---

## 7. Pitfalls

1. **Substituting a compactly supported function into a Gibbs or Paciorek–Schervish kernel.** Not covered by the theorem and demonstrably indefinite (Section 2).
2. **Cross-correlation of two different functions.** $\int f(t)\, h(t + \tau)\, dt$ has Fourier transform $\overline{\hat f}\,\hat h$, which can be negative or complex. Only the product of a function with itself (or a family evaluated at two inputs, as in Lemma 1) is safe.
3. **Autoconvolution of an asymmetric function.** $(f * f)(\tau)$ has Fourier transform $\hat f^{\,2}$, which is nonnegative only when $\hat f$ is real, i.e. when $f$ is even.
4. **Feature families centered at the training data.** For example, $k(x, x') = \frac{1}{N}\sum_{n=1}^{N} \big(1 - b(x_n, x)\big)\big(1 - b(x_n, x')\big)$ with bumps $b$ centered at the $N$ training inputs $x_n$ is PSD, but the covariance matrix is dense. Far from the data the process reduces to a single random constant that the data determine, so the posterior variance there collapses (about $2 \times 10^{-4}$ in a test, against a prior variance of 1). The prior also changes whenever data are added.
5. **Pair-dependent quadrature.** It breaks the Gram structure; negative eigenvalues of the size of the quadrature error can appear.
6. **Orientation weights without exact zeros.** They destroy the sparsity of anisotropic kernels (Section 6.2).
7. **Closed forms with mixed signs.** Evaluate them in nonnegative overlap variables, or test them against high-precision quadrature over the full range of length-scale ratios.
8. **Bump families without a closed overlap integral.** For example, the bump $e^{\beta}\exp\!\big(-\beta/(1 - d^2/r^2)\big)$, with $d$ the distance to the center, $r$ the support radius, and $\beta > 0$ a sharpness parameter, has a normalizing constant $\int b^2 = r\sqrt{\pi}\,U(\tfrac12, 0, 2\beta)$, where $U$ is Tricomi's confluent hypergeometric function. Its autocorrelation at nonzero lag has no known closed form. The polynomial family reproduces its shape closely: for $\beta = 0.5, 1, 2, 4$ the best orders are $q = 1, 2, 3, 5$, with maximal differences between 0.012 and 0.057 in the normalized autocorrelation. Linear combinations of polynomial bumps provide continuous shape control and keep a closed form.

---

## 8. Verification protocol

Each new instance of the construction should pass the following checks.

1. **Exactness.** Compare the closed form with high-precision quadrature of the defining integral (30–50 digits, for example with `mpmath`). Include extreme length-scale ratios (up to $10^5$), nested and partially overlapping supports, and the transition between them.
2. **PSD stress test.** Minimize the smallest eigenvalue of the correlation matrix over the inputs and the local hyperparameters (for example Nelder–Mead with many restarts, $n \le 20$ points). Eigenvalues should stay at round-off level. Include the configuration of Section 2.3 as a fixed test case.
3. **Diagonal.** Check $k(x, x) = s(x)^2$.
4. **Support pattern.** Check that the nonzero pattern of the covariance matrix equals the exact overlap pattern of the bump supports.
5. **Smoothness.** Expand the stationary limit symbolically at the origin and at the support edge.
6. **Sparsity.** Measure the number of nonzeros per row at the hyperparameter bounds for the intended data size.
7. **End-to-end.** Train and predict in the target GP software.

---

## 9. Implementation notes

- **Kernel signature.** gpNova expects `kernel(x1, x2, hps)` and a float64 NumPy array of shape `(len(x1), len(x2))`. Fixed settings (bump order, frames, basis centers) can be defined inside the kernel.
- **Hyperparameter fields.** A practical parameterization writes each field as a nonnegative combination of fixed basis functions, $f(x) = \sum_k h_k\, \psi_k(x)$, with weights $h_k$ as hyperparameters. Positive lower bounds on the half-width weights guarantee $\ell(x) > 0$. A small floor on $\ell$ prevents division by zero where the basis functions underflow.
- **Sparse evaluation.** Determine the candidate pairs first (exact box test for axis-aligned bumps, bounding-ball test for rotated ones) and evaluate the closed form only for those pairs.
- **Sparsity bound (1D, uniform inputs on $[0,1]$).** With $N$ points and all half-widths at most $\ell_{\max}$, the number of nonzeros per row is approximately $1 + 4N\bar\ell$, where $\bar\ell$ is the typical half-width, and at most about $1 + 4N\ell_{\max}$. In $p$ dimensions with box supports the bound scales like $N\,(4\ell_{\max})^p$.
- **GPUs.** With one GPU visible per worker (for example `CUDA_VISIBLE_DEVICES=$SLURM_LOCALID` set in a launch wrapper), every kernel call can use device `cuda:0`.

---

## 10. References

*(Placeholders in the form [Author, Year].)*

- [Gaspari and Cohn, 1999] Construction of correlation functions in two and three dimensions.
- [Gaspari et al., 2006] Construction of covariance functions with variable length fields.
- [Gilpin et al., 2023] A generalized, compactly supported correlation function for data assimilation applications.
- [Gneiting, 2002] Compactly supported correlation functions.
- [Higdon, 1998] A process-convolution approach to modelling temperatures in the North Atlantic Ocean.
- [Higdon et al., 1999] Non-stationary spatial modeling.
- [Liang and Marcotte, 2016] A class of non-stationary covariance functions with compact support. *Stoch. Environ. Res. Risk Assess.* 30:973–987.
- [Paciorek, 2003] Nonstationary Gaussian processes for regression and spatial modelling. PhD thesis.
- [Paciorek and Schervish, 2006] Spatial modelling using a new class of nonstationary covariance functions.
- [Schoenberg, 1938] Metric spaces and completely monotone functions.
- [Wendland, 1995] Piecewise polynomial, positive definite and compactly supported radial functions of minimal degree.
- [Wu, 1995] Compactly supported positive definite radial functions.
