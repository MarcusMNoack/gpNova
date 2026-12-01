"""Jacobi scaling and the Lanczos degree of the stochastic log-determinant, at gp2Scale size.

Roadmap 3.2.10 (Dec 1, 2026). For a 2-D Wendland K + V at N points (~40 entries per row), with
three diagonals -- constant; a signal variance varying 0.1-10 over the inputs (non-stationary
amplitude); heteroscedastic noise 1e-3-1 under a unit signal -- it compares imate's estimate of
log|K+V| with and without Jacobi scaling at several Lanczos degrees against the exact value
(sparse LU), over repeated estimates with a fixed probe count. Reported: bias (mean error),
probe standard deviation, and seconds per estimate.

    PYTHONPATH=. python3 dev/experiments/jacobi_lanczos.py [--n 100000] [--reps 6] [--probes 30]
"""
import argparse
import time
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from gpnova.gp_lin_alg import calculate_random_logdet
from gpnova.kernels import wendland_anisotropic_gp2Scale_cpu_sparse


def exact_logdet(A):
    lu = splu(A.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    return float(np.sum(np.log(lu.U.diagonal())))


def matrices(n, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    x = x[np.lexsort((x[:, 1], x[:, 0]))]
    r = np.sqrt(40 / (np.pi * n))
    K = sp.csr_matrix(wendland_anisotropic_gp2Scale_cpu_sparse(x, x, np.array([1.0, r, r])))
    amp = np.sqrt(10 ** rng.uniform(-1, 1, n))
    return {
        "constant diagonal": (K + sp.diags(np.full(n, 0.01))).tocsr(),
        "signal variance 0.1-10": (sp.diags(amp) @ K @ sp.diags(amp) + sp.diags(np.full(n, 0.01))).tocsr(),
        "noise 1e-3-1": (K + sp.diags(10 ** rng.uniform(-3, 0, n))).tocsr(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--reps", type=int, default=6)
    p.add_argument("--probes", type=int, default=30)
    p.add_argument("--degrees", default="20,50,100")
    args = p.parse_args()
    warnings.simplefilter("ignore")
    for name, A in matrices(args.n).items():
        t = time.perf_counter()
        exact = exact_logdet(A)
        print(f"\n{name}: N={args.n}, nnz/row {A.nnz / args.n:.0f}, exact log|K+V| {exact:.1f} "
              f"({time.perf_counter() - t:.1f} s)", flush=True)
        for degree in map(int, args.degrees.split(",")):
            for jacobi in (False, True):
                opts = {"logdet": {"lanczos_degree": degree, "min_num_samples": args.probes,
                                   "max_num_samples": args.probes, "jacobi": jacobi}}
                errors, seconds = [], []
                for _ in range(args.reps):
                    t = time.perf_counter()
                    errors.append(calculate_random_logdet(A, "cpu", options=opts) - exact)
                    seconds.append(time.perf_counter() - t)
                e = np.array(errors)
                print(f"  degree {degree:3d}  jacobi {str(jacobi):5s}  bias {e.mean():9.2f}  "
                      f"std {e.std(ddof=1):7.2f}  {np.mean(seconds):6.2f} s", flush=True)


if __name__ == "__main__":
    main()
