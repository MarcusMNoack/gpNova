# Fixed-Rank Fourier Kernel in $d$ Dimensions for gpNova

**Variant:** fixed frequency directions, learned length scales (random Fourier features with an ARD parameterization)
**Tested against:** `fvgp` 4.11.1 from PyPI (`GP(..., kernel_function, kernel_function_grad, linalg_mode="low_rank_<r>")`). The gpNova API is assumed to be identical; replace `from fvgp import GP` with the gpNova import.

---

## 1. Model

The kernel is a finite sum of cosines of projected input differences:

$$
k(x, x') = \frac{\sigma^2}{M} \sum_{j=1}^{M} \cos\!\big(\omega_j^\top (x - x')\big),
\qquad
\omega_j = \Lambda^{-1} z_j .
$$

The directions $z_j$ are drawn once and held fixed. Training adjusts only $\sigma^2$ and the length scales in $\Lambda$. Through the identity $\cos(a - b) = \cos a \cos b + \sin a \sin b$, the kernel factors as

$$
k(x, x') = \phi(x)^\top \phi(x'),
\qquad
\phi(x) = \sqrt{\tfrac{\sigma^2}{M}}\,\big[\cos(\omega_1^\top x), \dots, \cos(\omega_M^\top x),\ \sin(\omega_1^\top x), \dots, \sin(\omega_M^\top x)\big]^\top \in \mathbb{R}^{2M}.
$$

As a result:

- $k$ is positive semi-definite for any choice of $z_j$ and any positive $\sigma^2, \ell_i$, since it is an inner product of features.
- The covariance matrix $K = \Phi_1 \Phi_2^\top$ has rank at most $r = 2M$, independent of the input dimension $d$.
- $k(x, x) = \sigma^2$ exactly, because $\cos^2 + \sin^2 = 1$.
- As $M \to \infty$, $k$ converges to the stationary kernel whose spectral density is the distribution of $\omega_j$ (Bochner's theorem). Gaussian $z_j$ give the ARD squared exponential kernel; Student-$t$ $z_j$ give an ARD Matérn kernel.

## 2. Notation

| Symbol | Meaning | Shape |
|---|---|---|
| $d$ | input dimension | scalar |
| $x, x'$ | input points | $\mathbb{R}^d$ |
| $\tau = x - x'$ | difference vector | $\mathbb{R}^d$ |
| $\tau_i$ | $i$-th component of $\tau$ | scalar |
| $M$ | number of frequencies | scalar |
| $r = 2M$ | kernel rank | scalar |
| $z_j$ | fixed direction of frequency $j$; row $j$ of $Z$ | $\mathbb{R}^d$ |
| $z_{ji}$ | $i$-th component of $z_j$ | scalar |
| $Z$ | matrix of all directions | $M \times d$ |
| $\ell_i$ | length scale of input dimension $i$ | scalar, $>0$ |
| $\Lambda = \mathrm{diag}(\ell_1, \dots, \ell_d)$ | length-scale matrix | $d \times d$ |
| $\omega_j = \Lambda^{-1} z_j$ | frequency vector $j$; components $\omega_{ji} = z_{ji}/\ell_i$ | $\mathbb{R}^d$ |
| $\sigma^2$ | signal variance | scalar, $>0$ |
| $\phi(x)$ | feature vector | $\mathbb{R}^{2M}$ |
| $X_1, X_2$ | input arrays passed to the kernel | $N_1 \times d$, $N_2 \times d$ |
| $P^{(1)}, P^{(2)}$ | projection matrices, $P^{(1)}_{aj} = \omega_j^\top x_{1,a}$ | $N_1 \times M$, $N_2 \times M$ |
| $C^{(k)} = \cos P^{(k)}$, $S^{(k)} = \sin P^{(k)}$ | elementwise cosine and sine of $P^{(k)}$, $k \in \{1, 2\}$ | as $P^{(k)}$ |
| $N$ | number of training points | scalar |
| $\nu$ | Matérn smoothness parameter | scalar, $>0$ |
| `hps` | hyperparameter vector passed by gpNova | $\mathbb{R}^{d+1}$ (or longer) |

## 3. Hyperparameter Layout

| Index | Parameter | Suggested bounds (inputs scaled to $[0,1]^d$) |
|---|---|---|
| `hps[0]` | $\sigma^2$ | $[10^{-3},\ 10^{2}]$, or scaled by $\mathrm{Var}(y)$ |
| `hps[1:d+1]` | $\ell_1, \dots, \ell_d$ | $[10^{-2},\ 10^{1}]$ |

The kernel reads only indices $0, \dots, d$. Noise or mean-function hyperparameters can occupy higher indices, and the gradient function returns zeros for them (Section 6). The number of hyperparameters is $d + 1$, the same as for the default ARD Matérn kernel.

Scale every input dimension to $[0, 1]$ before training. The length-scale bounds are then comparable across dimensions, and the lower bound sets the highest frequency the model can represent.

## 4. Fixed Directions

The directions $Z$ are generated **once**, at module level, from a fixed seed. Regenerating $Z$ inside the kernel call, or changing the seed between calls, makes the marginal likelihood a random function of the hyperparameters and breaks gradient-based training. Store $M$, the seed, the sampling method, and $\nu$ with any saved model so that predictions can be reproduced.

### 4.1 Base distribution (target kernel)

- **Squared exponential:** $z_j \sim \mathcal{N}(0, I_d)$, where $I_d$ is the $d \times d$ identity matrix. The limit kernel is $\sigma^2 \exp\!\big(-\tfrac{1}{2}\lVert \Lambda^{-1}\tau \rVert^2\big)$.
- **Matérn-$\nu$:** $z_j = g_j \sqrt{2\nu / u_j}$, with $g_j \sim \mathcal{N}(0, I_d)$ and $u_j \sim \chi^2_{2\nu}$ ($\chi^2$ distribution with $2\nu$ degrees of freedom), drawn independently. This makes $z_j$ a multivariate Student-$t$ vector with $2\nu$ degrees of freedom, whose limit kernel is the ARD Matérn-$\nu$ kernel in the distance $\lVert \Lambda^{-1}\tau \rVert$. Common choices are $\nu = 1/2, 3/2, 5/2$.

### 4.2 Sampling method (variance of the approximation)

Three samplers produce the Gaussian vectors $g_j$ (or $z_j$ directly in the squared exponential case):

1. **i.i.d.:** $z_j \sim \mathcal{N}(0, I_d)$ independently. Monte Carlo error of order $M^{-1/2}$.
2. **Orthogonal random features** (Yu et al., 2016): directions are drawn in blocks of $d$. Each block is $\mathrm{diag}(\rho_1, \dots, \rho_d)\, Q^\top$, where $Q$ is the orthogonal factor of the QR decomposition of a $d \times d$ standard Gaussian matrix and $\rho_i \sim \chi_d$ are independent radii ($\chi$ distribution with $d$ degrees of freedom). The marginal distribution of each $z_j$ is unchanged, and orthogonality within a block reduces the variance of the kernel estimate. This is the recommended default.
3. **Quasi-Monte Carlo** (Yang et al., 2014): scrambled Sobol points $u_j \in (0,1)^d$ mapped through the inverse standard normal CDF, $z_j = \Phi_{\mathcal{N}}^{-1}(u_j)$ componentwise. $M$ should be a power of 2 to preserve the balance properties of the Sobol sequence.

The Matérn rescaling $\sqrt{2\nu/u_j}$ multiplies the rows produced by any of the three samplers.

## 5. Kernel Evaluation

The covariance matrix between $X_1$ and $X_2$ is evaluated through projections:

1. Form $W = Z\Lambda^{-1}$, i.e. divide column $i$ of $Z$ by $\ell_i$. Row $j$ of $W$ is $\omega_j^\top$.
2. Compute $P^{(1)} = X_1 W^\top$ ($N_1 \times M$) and $P^{(2)} = X_2 W^\top$ ($N_2 \times M$).
3. Return $K = \dfrac{\sigma^2}{M}\big(C^{(1)} C^{(2)\top} + S^{(1)} S^{(2)\top}\big)$.

Cost: $O\big((N_1 + N_2) M d + N_1 N_2 M\big)$ operations, $O\big((N_1 + N_2) M + N_1 N_2\big)$ memory. Evaluating $\cos\!\big(P^{(1)}_{aj} - P^{(2)}_{bj}\big)$ directly would require an $N_1 \times N_2 \times M$ array and should be avoided.

## 6. Gradient

With $\theta_j = \omega_j^\top \tau = \sum_{i=1}^{d} z_{ji}\tau_i / \ell_i$:

$$
\frac{\partial k}{\partial \sigma^2} = \frac{1}{M}\sum_{j=1}^{M}\cos\theta_j = \frac{k}{\sigma^2},
\qquad
\frac{\partial k}{\partial \ell_i} = \frac{\sigma^2\,\tau_i}{M\,\ell_i^2}\sum_{j=1}^{M} z_{ji}\,\sin\theta_j .
$$

The length-scale derivative follows from $\partial \theta_j / \partial \ell_i = -z_{ji}\tau_i/\ell_i^2$ and $\partial \cos\theta_j/\partial \theta_j = -\sin\theta_j$.

The sum over $j$ is computed in matrix form through $\sin(a - b) = \sin a \cos b - \cos a \sin b$. Let $D_i = \mathrm{diag}(z_{1i}, \dots, z_{Mi})$, the $M \times M$ diagonal matrix of the $i$-th components of all directions. Then

$$
\Big[\textstyle\sum_j z_{ji}\sin\theta_j\Big]_{ab} = \big(S^{(1)} D_i\, C^{(2)\top} - C^{(1)} D_i\, S^{(2)\top}\big)_{ab},
$$

and the gradient slice for $\ell_i$ is this matrix multiplied elementwise by $\sigma^2 \tau_i^{(ab)} / (M \ell_i^2)$, where $\tau_i^{(ab)} = x_{1,a,i} - x_{2,b,i}$.

The output shape expected by gpNova with `gradient_per_direction=False` is `(len(hps), N1, N2)`. Cost: $O(d\,N_1 N_2 M)$ operations. Memory for the returned array is $8\cdot\mathrm{len(hps)}\cdot N_1 N_2$ bytes, e.g. 2.2 GB for $N = 5000$ and $d = 10$. For large $N$ or $d$, `gradient_per_direction=True` returns one slice at a time.

## 7. Reference Implementation

File `rff_kernel.py`. This code was used for the tests in Section 11.

```python
import numpy as np
from scipy.stats import qmc, norm

# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------
d = 3                                   # input dimension (inputs scaled to [0, 1]^d)
hps_bounds = np.array(
    [[1e-3, 1e2]]                       # hps[0]       signal variance sigma^2
    + [[1e-2, 1e1]] * d                 # hps[1:d+1]   length scales ell_1, ..., ell_d
)
init_hps = np.array([1.0] + [0.2] * d)

# ---------------------------------------------------------------------------
# Fixed settings (generated once, never changed during training)
# ---------------------------------------------------------------------------
M = 200                                 # number of frequencies; kernel rank r = 2M
SEED = 42


def make_directions(M, d, method="orthogonal", nu=None, seed=SEED):
    """Return Z with shape (M, d); row j is the fixed direction z_j.

    method : "iid"        z_j ~ N(0, I_d), independent
             "orthogonal" orthogonal random features: blocks of d mutually
                          orthogonal rows with chi_d-distributed norms
             "sobol"      scrambled Sobol points mapped through the inverse
                          standard normal CDF
    nu     : None -> squared exponential (Gaussian spectral density)
             float -> Matern-nu (multivariate Student-t, 2*nu degrees of freedom)
    """
    rng = np.random.default_rng(seed)
    if method == "iid":
        Z = rng.standard_normal((M, d))
    elif method == "orthogonal":
        blocks = []
        for _ in range(int(np.ceil(M / d))):
            Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
            radii = np.sqrt(rng.chisquare(df=d, size=d))
            blocks.append(radii[:, None] * Q.T)       # rows of Q.T are orthonormal
        Z = np.vstack(blocks)[:M]
    elif method == "sobol":
        u = qmc.Sobol(d, scramble=True, seed=rng).random(M)
        Z = norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12))
    else:
        raise ValueError(method)
    if nu is not None:
        u = rng.chisquare(df=2.0 * nu, size=M)
        Z = Z * np.sqrt(2.0 * nu / u)[:, None]
    return Z


Z = make_directions(M, d)


# ---------------------------------------------------------------------------
# Kernel and gradient
# ---------------------------------------------------------------------------
def _projections(x, hps):
    """P[a, j] = omega_j^T x_a with omega_j = Lambda^{-1} z_j."""
    ell = hps[1:d + 1]
    return x @ (Z / ell).T                            # (N, M)


def kernel(x1, x2, hps):
    """k(x, x') = (sigma^2 / M) sum_j cos(omega_j^T (x - x'))."""
    P1, P2 = _projections(x1, hps), _projections(x2, hps)
    return (hps[0] / M) * (np.cos(P1) @ np.cos(P2).T + np.sin(P1) @ np.sin(P2).T)


def kernel_grad(x1, x2, hps):
    """dK/dhps with shape (len(hps), N1, N2); zero for indices the kernel does not use."""
    sigma2, ell = hps[0], hps[1:d + 1]
    P1, P2 = _projections(x1, hps), _projections(x2, hps)
    c1, s1, c2, s2 = np.cos(P1), np.sin(P1), np.cos(P2), np.sin(P2)
    grad = np.zeros((len(hps), len(x1), len(x2)))
    grad[0] = (c1 @ c2.T + s1 @ s2.T) / M
    for i in range(d):
        zi = Z[:, i]
        S = (s1 * zi) @ c2.T - (c1 * zi) @ s2.T       # sum_j z_ji sin(omega_j^T (x - x'))
        tau_i = x1[:, i][:, None] - x2[:, i][None, :]
        grad[1 + i] = sigma2 / (M * ell[i] ** 2) * tau_i * S
    return grad
```

Multiplying `s1 * zi` scales column $j$ of $S^{(1)}$ by $z_{ji}$, which implements $S^{(1)} D_i$ without forming $D_i$.

## 8. Use in gpNova

```python
import numpy as np
from fvgp import GP                     # replace with the gpNova import
from rff_kernel import kernel, kernel_grad, init_hps, hps_bounds, M

# x_data: (N, d) array scaled to [0, 1]^d; y_data: (N,) array
noise = np.full(len(y_data), 0.05 ** 2)          # vector, strictly positive

gp = GP(x_data, y_data,
        init_hyperparameters=init_hps,
        noise_variances=noise,
        kernel_function=kernel,
        kernel_function_grad=kernel_grad,
        linalg_mode=f"low_rank_{2 * M}")          # rank r = 2M

gp.train(hyperparameter_bounds=hps_bounds, method="global")   # or "local", "hgdl", "mcmc"

mean = gp.posterior_mean(x_pred)["m(x)"]
var = gp.posterior_covariance(x_pred, variance_only=True)["v(x)"]
```

Requirements and behavior of `linalg_mode="low_rank_<r>"`:

- Set $r = 2M$. The kernel has rank at most $2M$ by construction, so the rank-$r$ pivoted Cholesky factor is exact. If $K$ is numerically of lower rank (e.g. $N < 2M$, or large length scales), the factorization stops early and stays exact.
- The noise must be a vector of strictly positive variances (`noise_variances`, or a `noise_function` returning a vector). Matrix-valued noise is rejected in this mode.
- Solves use the Woodbury identity, and $\log\lvert K + V\rvert$ uses the matrix determinant lemma, with $V$ the diagonal noise matrix. Both are exact and deterministic.
- gpNova still forms the dense $N \times N$ matrix $K$, at $O(N^2 M)$ cost, before factoring it at $O(N r^2)$. A weight-space path that accepts $\phi(X)$ directly would reduce training to $O(N r^2 + r^3)$ and remove the $N^2$ memory requirement. This would be a worthwhile extension of the low-rank mode for $N \gtrsim 10^4$.

## 9. Choosing $M$ and Related Settings

- **Approximation accuracy.** For a target stationary kernel $k_\infty$, each entry of $K$ has a Monte Carlo error with standard deviation of approximately $\sigma^2\big/\sqrt{2M}$ at large separations, where the target kernel is near zero (Section 11, test 4). Approximation quality matters when the model must reproduce $k_\infty$ (comparison against an exact GP, transfer of length scales). The finite-$M$ kernel is valid without that interpretation.
- **Dimension.** The kernel error at fixed $M$ does not depend on $d$ explicitly. The number of frequencies needed to resolve a function with structure in all $d$ directions does grow with $d$. A starting range of $M = 100$–$500$ ($r = 200$–$1000$) is reasonable for $d \le 10$.
- **Rank versus data size.** For $N \le 2M$ the low-rank mode provides no speedup. The approach is useful for $N \gg 2M$.
- **Sampler.** Use orthogonal features by default. Use Sobol points with $M$ a power of 2 for the squared exponential target when kernel accuracy at small $M$ matters most.
- **Length-scale lower bound.** A small $\ell_i$ produces frequencies $\lvert\omega_{ji}\rvert \sim 1/\ell_i$. Keep the lower bound near the typical spacing of the data in dimension $i$ to avoid fitting noise with high-frequency components.

## 10. Known Limitations

1. **Far-field correlation.** At finite $M$, $k(x, x')$ does not decay to zero as $\lVert \tau \rVert \to \infty$; it fluctuates around zero with standard deviation $\approx \sigma^2/\sqrt{2M}$. Predictions far from the data inherit weak, spurious correlations.
2. **Variance starvation** (Wang et al., 2018). The posterior is a Gaussian over the $2M$ feature weights. Every feature is nonzero over the entire domain, so each observation reduces the posterior weight covariance globally. For $N \gg 2M$, the posterior variance becomes too small in regions without data. This is relevant for autonomous experimentation and Bayesian optimization in gpCAM, where acquisition functions depend on the posterior variance. Monitor calibration (e.g. PIT histograms, coverage of predictive intervals) and compare with an exact GP on a subset before relying on the variance for decisions.
3. **Anisotropy at finite $M$.** The kernel depends on the direction of $\tau$ as well as on $\lVert \Lambda^{-1}\tau\rVert$, with directional ripples that decrease as $M$ increases.
4. **Flat likelihood directions.** When one input enters approximately linearly, $\sigma^2$ and the corresponding $\ell_i$ trade off along a ridge of nearly constant likelihood. Different optimizer runs can then return different hyperparameters with near-identical likelihood and predictions (Section 11, test 5b).

## 11. Validation Tests and Results

All tests ran on CPU with `fvgp` 4.11.1, NumPy 2.5.3, SciPy 1.18.1, $d = 3$, inputs uniform on $[0,1]^3$.

| # | Test | Setup | Result |
|---|---|---|---|
| 1 | PSD, rank, diagonal | $N = 300$, $M = 200$, $\ell_i = 0.2$ | min eigenvalue $2.8\times10^{-12}$; numerical rank 261 ($\le \min(N, 2M) = 300$); $\max\lvert K_{aa} - \sigma^2\rvert = 6.7\times10^{-16}$ |
| 2 | Analytic gradient vs. central finite differences | $\mathrm{hps} = (1.3, 0.15, 0.3, 0.07)$ | max relative error $1.4\times10^{-10}$ ($\sigma^2$), $\le 2.0\times10^{-8}$ ($\ell_i$) |
| 3 | Convergence to ARD SE, $\max\lvert K - K_{\mathrm{SE}}\rvert/\sigma^2$ | $M = 50, 200, 800, 3200$ | i.i.d.: 0.421, 0.187, 0.095, 0.043; orthogonal: 0.329, 0.178, 0.096, 0.046; Sobol: 0.360, 0.187, 0.078, 0.031 |
| 3b | Convergence to ARD Matérn-3/2 | orthogonal, $\nu = 1.5$, $M = 3200$ | $\max\lvert K - K_{\mathrm{Mat}}\rvert/\sigma^2 = 0.049$ |
| 4 | Far-field fluctuation, $\mathrm{std}\,k(x, x')$ at $\lVert\tau\rVert \gg \ell$ | 2000 pairs | $M = 100$: 0.072 (predicted 0.071); $M = 200$: 0.050 (0.050); $M = 800$: 0.024 (0.025) |
| 5 | `low_rank_400` vs. `Chol` at fixed hps | $N = 1500$, $M = 200$ | identical log-likelihood (2222.503622), likelihood gradient, posterior mean, and posterior variance to the printed precision; likelihood + gradient evaluation 0.65 s vs. 1.68 s |
| 5b | Training, local optimizer, 200 iterations | same data | `Chol`: 171 s, test RMSE 0.0089; `low_rank_400`: 64 s, test RMSE 0.0086. Final hps differ along the $(\sigma^2, \ell_3)$ ridge (limitation 4) with log-likelihoods 2249.3 and 2247.5 |

Test 5 used $f(x) = \sin(6x_1)\cos(4x_2) + 0.5x_3$ with Gaussian noise of standard deviation 0.05. The kernel-accuracy improvement from orthogonal features is small at $d = 3$, since the blocks contain only three orthogonal directions; it grows with $d$.

Minimal checks to include in the gpNova test suite:

```python
import numpy as np
from rff_kernel import kernel, kernel_grad, init_hps

X = np.random.default_rng(0).random((300, init_hps.size - 1))

# PSD and exact diagonal
K = kernel(X, X, init_hps)
assert np.linalg.eigvalsh(K).min() > -1e-10 * init_hps[0]
assert np.allclose(np.diag(K), init_hps[0])

# gradient vs. finite differences
h = init_hps * 1.1
G = kernel_grad(X[:50], X[50:90], h)
for k in range(h.size):
    e = np.zeros_like(h); e[k] = 1e-6 * max(1.0, h[k])
    fd = (kernel(X[:50], X[50:90], h + e) - kernel(X[:50], X[50:90], h - e)) / (2 * e[k])
    assert np.abs(G[k] - fd).max() < 1e-6 * np.abs(fd).max()
```

## 12. References

- A. Rahimi and B. Recht, "Random features for large-scale kernel machines," *NeurIPS*, 2007.
- M. Lázaro-Gredilla, J. Quiñonero-Candela, C. E. Rasmussen, and A. R. Figueiras-Vidal, "Sparse spectrum Gaussian process regression," *JMLR* 11, 2010.
- J. Yang, V. Sindhwani, H. Avron, and M. Mahoney, "Quasi-Monte Carlo feature maps for shift-invariant kernels," *ICML*, 2014.
- F. X. Yu, A. T. Suresh, K. Choromanski, D. Holtmann-Rice, and S. Kumar, "Orthogonal random features," *NeurIPS*, 2016.
- Z. Wang, C. Gehring, P. Kohli, and S. Jegelka, "Batched large-scale Bayesian optimization in high-dimensional spaces," *AISTATS*, 2018.
