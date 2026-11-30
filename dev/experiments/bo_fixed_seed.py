"""Does BO need the noise model once imate runs with a fixed seed?

Background (Nov 30, 2026): with the same probe vectors (a fixed imate seed, one thread),
the stochastic log-determinant becomes a deterministic, smooth function of the
hyperparameters. For small steps its error of differences drops 10-100x (good for MCMC);
for the jumps BO makes (factors 2-10) it is nearly as large as with fresh probes, but it
is a smooth bias rather than noise. The question this script answers: does BO find as
good an optimum when it trusts that deterministic objective (no noise model) as it does
today, with fresh probes and the estimator's variance fed in as observation noise?

Arms, all with the same BO budget and BO seeds:

    default        today's behavior: fresh probes, adaptive probe count (1% relative
                   target), imate's default threading, noise model on
    fresh+noise    fresh probes, fixed probe count, one thread, noise model on
    fixed+none     fixed seed, fixed probe count, one thread, noise model off
    fixed+noise    fixed seed, fixed probe count, one thread, noise model on
    exact          exact sparse-LU log-determinant: BO's own error floor

Score: the exact log-likelihood of the returned hyperparameters, against the optimum of the
exact likelihood (found by local optimization of the exact objective from the best points),
and the distance in log-hyperparameters. gpNova itself is not modified: the log-determinant
is swapped by patching ``gpnova.gp_kv.calculate_random_logdet`` and the imate entry point.

Run from the repository root:

    PYTHONPATH=. python3 dev/experiments/bo_fixed_seed.py [--reps 5] [--max-iter 60] [--probes 30]
"""
import argparse
import gc
import json
import time
import warnings

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.linalg import splu
from dask.distributed import Client

import gpnova.gp_kv as kv_module
import gpnova.gp_lin_alg as la
from gpnova import GP
from gpnova.kernels import wendland_anisotropic_gp2Scale_cpu_sparse

# ----------------------------------------------------------------------------- patches
STATE = {"exact": False, "seed": None, "threads": 1}
_real_import = la._import_imate_logdet
_real_random_logdet = kv_module.calculate_random_logdet


def _seeded_import():
    real = _real_import()

    def logdet(KV, **kwargs):
        if STATE["threads"]:
            kwargs["num_threads"] = STATE["threads"]
        if STATE["seed"] is not None:
            kwargs["seed"] = STATE["seed"]
        return real(KV, **kwargs)
    return logdet


def exact_logdet(KV):
    lu = splu(sp.csc_matrix(KV), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    return float(np.sum(np.log(np.abs(lu.U.diagonal()))))


def _logdet(KV, compute_device, options=None, info_out=None):
    if STATE["exact"]:
        if info_out is not None:
            info_out.update({"variance": None})
        return exact_logdet(KV)
    return _real_random_logdet(KV, compute_device, options=options, info_out=info_out)


la._import_imate_logdet = _seeded_import
kv_module.calculate_random_logdet = _logdet


# ----------------------------------------------------------------------------- problem
#: the data are a draw from the model itself, so the exact optimum lies near these, inside the box
TRUE_H = np.array([1.0, 0.06, 0.12, 0.01])


def make_data(n, seed=0):
    """A draw from the Wendland GP with TRUE_H, plus noise.

    A smooth test function pushed the support radii onto their upper bound -- a compactly
    supported kernel's likelihood tends to want more correlation than any affordable box
    allows -- which would test BO on a box corner rather than on an interior optimum.
    """
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    x = x[np.lexsort((x[:, 1], x[:, 0]))]
    K = sp.csr_matrix(wendland_anisotropic_gp2Scale_cpu_sparse(x, x, TRUE_H[:3])).toarray()
    L = np.linalg.cholesky(K + 1e-8 * np.eye(n))
    f = L @ rng.standard_normal(n)
    return x, f + np.sqrt(TRUE_H[3]) * rng.standard_normal(n)


def noise(x, h):
    return np.full(len(x), h[3])


def kernel(x1, x2, h):
    """Anisotropic Wendland on [signal variance, two length scales]; h[3] is the noise."""
    return wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, h[:3])


BOUNDS = np.array([[0.1, 10.0], [0.01, 0.25], [0.01, 0.25], [1e-4, 0.1]])
INIT = np.array([1.0, 0.05, 0.05, 0.01])


def build_gp(x, y, client, probes, adaptive):
    logdet = ({} if adaptive else {"min_num_samples": probes, "max_num_samples": probes})
    return GP(x, y, INIT.copy(), kernel_function=kernel,
              noise_function=noise, gp2Scale=True, gp2Scale_batch_size=2000,
              dask_client=client, linalg_mode="sparseMINRES",
              options={"krylov": {"minres_tol": 1e-8}, "logdet": logdet})


def flush(client):
    """After the caller's ``del gp``: one gp2Scale GP per client, so let the old one go."""
    gc.collect()
    client.run(lambda: None)


def exact_loglik(gp, h):
    STATE["exact"] = True
    try:
        return float(gp.log_likelihood(hyperparameters=np.asarray(h, dtype=float)))
    finally:
        STATE["exact"] = False


ARMS = {
    #              exact  seeded  threads  adaptive  noise model
    "default":     (False, False, 0,       True,     True),
    "fresh+noise": (False, False, 1,       False,    True),
    "fixed+none":  (False, True,  1,       False,    False),
    "fixed+noise": (False, True,  1,       False,    True),
    "exact":       (True,  False, 1,       False,    False),
}


def run_arm(name, rep, x, y, client, args):
    exact, seeded, threads, adaptive, noise_model = ARMS[name]
    STATE.update(exact=exact, seed=(1000 + rep) if seeded else None, threads=threads)
    # patience=None: no early stop, BO spends the whole budget (its default stopped every
    # arm after 20-25 of 80 evaluations, often on the warm start, which compared BO's own
    # failure mode rather than the noise handling)
    bo_args = {"seed": rep, "patience": args.max_iter if args.patience is None else args.patience}
    if not noise_model:
        bo_args["noise_function"] = lambda hps: None   # BO then learns one homoscedastic level
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = build_gp(x, y, client, args.probes, adaptive)
        t0 = time.perf_counter()
        gp.train(hyperparameter_bounds=BOUNDS, method="bo", max_iter=args.max_iter, bo_args=bo_args)
        seconds = time.perf_counter() - t0
    STATE.update(exact=False, seed=None, threads=1)
    h = gp.hyperparameters.copy()
    result = {"arm": name, "rep": rep, "h": h.tolist(), "seconds": seconds,
              "n_evaluations": int(gp.bo_info["n_evaluations"]),
              "exact_loglik": exact_loglik(gp, h)}
    del gp
    flush(client)
    return result


def reference_optimum(x, y, client, starts):
    """Local optimization of the exact log-likelihood in log-hyperparameters."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = build_gp(x, y, client, 10, False)
    lo, hi = np.log(BOUNDS[:, 0]), np.log(BOUNDS[:, 1])

    def nll(u):
        return -exact_loglik(gp, np.exp(np.clip(u, lo, hi)))

    # L-BFGS-B on finite differences: the exact objective is smooth and starts near the
    # optimum, so this needs tens of evaluations where a derivative-free polish needed hundreds
    best = None
    for h0 in starts:
        res = minimize(nll, np.log(h0), method="L-BFGS-B", bounds=list(zip(lo, hi)),
                       options={"eps": 1e-5, "maxiter": 60})
        print(f"  reference start {np.round(h0, 4).tolist()}: loglik {-res.fun:.3f} "
              f"({res.nfev} evaluations)", flush=True)
        if best is None or res.fun < best.fun:
            best = res
    h_ref = np.exp(best.x)
    ll_ref = -best.fun
    del gp
    flush(client)
    return h_ref, ll_ref


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=4000)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--max-iter", type=int, default=60)
    parser.add_argument("--probes", type=int, default=30)
    parser.add_argument("--patience", type=int, default=None,
                        help="BO early-stopping patience; default: the budget (never stop early)")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--out", default="bo_fixed_seed_results.json")
    args = parser.parse_args()

    x, y = make_data(args.n)
    client = Client(n_workers=2, threads_per_worker=2, processes=True, dashboard_address=None)
    try:
        results = []
        for name in args.arms.split(","):
            for rep in range(args.reps):
                r = run_arm(name, rep, x, y, client, args)
                results.append(r)
                print(f"{name:12s} rep {rep}: exact loglik {r['exact_loglik']:.3f}  "
                      f"h {np.round(r['h'], 4).tolist()}  {r['seconds']:.0f}s "
                      f"({r['n_evaluations']} evaluations)", flush=True)

        # the reference optimum, polished from the best results of every arm
        ranked = sorted(results, key=lambda r: -r["exact_loglik"])
        starts = [np.array(r["h"]) for r in ranked[:2]]
        print("\nreference optimum of the exact likelihood ...", flush=True)
        h_ref, ll_ref = reference_optimum(x, y, client, starts)
        ll_ref = max(ll_ref, ranked[0]["exact_loglik"])
        print(f"\nreference optimum: exact loglik {ll_ref:.3f}  h {np.round(h_ref, 5).tolist()}\n")

        print(f"{'arm':12s} {'mean gap':>9s} {'median':>8s} {'max gap':>8s} "
              f"{'mean |dlog h|max':>17s} {'mean s':>7s}")
        for name in args.arms.split(","):
            rows = [r for r in results if r["arm"] == name]
            gaps = np.array([ll_ref - r["exact_loglik"] for r in rows])
            dist = np.array([np.max(np.abs(np.log(r["h"]) - np.log(h_ref))) for r in rows])
            secs = np.array([r["seconds"] for r in rows])
            print(f"{name:12s} {gaps.mean():9.3f} {np.median(gaps):8.3f} {gaps.max():8.3f} "
                  f"{dist.mean():17.3f} {secs.mean():7.0f}")
        with open(args.out, "w") as fh:
            json.dump({"args": vars(args), "reference": {"h": h_ref.tolist(), "exact_loglik": ll_ref},
                       "results": results}, fh, indent=1)
        print(f"\nwritten to {args.out}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
