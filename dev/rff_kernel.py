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
