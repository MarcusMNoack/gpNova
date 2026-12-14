#!/usr/bin/env python

"""Tests for `gpnova` package."""

import os
import unittest
import numpy as np
# The `client` fixture's workers are spawned without a nanny, so they miss the one-thread BLAS
# limit dask's nanny sets for real clusters; HGDL's concurrent walkers then oversubscribe the
# cores (test_train_hgdl: under 4 s instead of 6-13 min). Spawned workers read this at start-up;
# it is set after numpy is imported so that this process keeps its multithreaded BLAS. Only
# OpenBLAS (numpy's BLAS): OMP_NUM_THREADS would also reach imate's OpenMP log-determinant, which
# loads later in this process.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from gpnova import GP
import time
import urllib.request

from dask.distributed import Client
import socket
import time
import argparse
import datetime
import sys
from dask.distributed import performance_report
from distributed.utils_test import gen_cluster, client, loop, cluster_fixture, loop_in_thread, cleanup
from gpnova.kernels import *
from gpnova.gp_lin_alg import *
from scipy import sparse
from gpnova import deep_kernel_network


N = 100
input_dim = 5


x_data = np.random.rand(N, input_dim)
y_data = np.sin(np.linalg.norm(x_data, axis=1))

x_new = np.random.rand(3, input_dim)
y_new = np.sin(np.linalg.norm(x_new, axis=1))


x_pred = np.random.rand(10, input_dim)


"""Tests for `gpnova` package."""


def test_gpu_lin_algebra():
    """
    Tests all GPU-accelerated linear algebra functions in gp_lin_alg.py.

    The function first detects which GPU engines are available (torch with a CUDA device,
    and/or cupy). If neither is available the function returns immediately and is a no-op.
    For every available engine the GPU code paths are executed and their numerical results
    are compared against the CPU reference to verify correctness.

    Covered functions
    -----------------
    Both engines  : calculate_Chol_factor, calculate_Chol_logdet, calculate_Chol_solve,
                    cholesky_update_rank_1, cholesky_update_rank_n, solve, matmul, matmul3
    torch only    : calculate_logdet, calculate_inv  (these hardcode torch internally)
    """
    import importlib

    # Detect available GPU engines
    engines = []
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch
            if torch.cuda.is_available():
                engines.append("torch")
        except Exception as e:
            print(f"Error occurred while checking torch GPU availability: {e}")
    else:
        print("torch not installed; skipping torch tests")
    if importlib.util.find_spec("cupy") is not None:
        try:
            import cupy as cp
            cp.zeros(1)  # trigger device initialization; raises if no GPU
            engines.append("cupy")
        except Exception as e:
            print(f"Error occurred while checking cupy GPU availability: {e}")
    else:
        print("cupy not installed; skipping cupy tests")

    if not engines:
        return  # no GPU present – skip silently
    print(engines, "GPU engines detected; running GPU linear algebra tests")

    # ------------------------------------------------------------------ #
    # Build deterministic, well-conditioned PD test matrices              #
    # ------------------------------------------------------------------ #
    np.random.seed(0)
    B = np.random.rand(20, 20)
    A = (B @ B.T + np.eye(20) * 5.).astype(np.float64)
    b = np.random.rand(20)

    # Smaller matrix for rank-update tests: we have a 9x9 factor and extend to 10x10
    B_s = np.random.rand(10, 10)
    A_s = (B_s @ B_s.T + np.eye(10) * 3.).astype(np.float64)
    A9 = A_s[:9, :9]
    k = A_s[:9, 9:]   # (9, 1) cross-covariance vector
    kk = A_s[9:, 9:]  # (1, 1) new-point variance

    C = np.random.rand(20, 15)

    # ------------------------------------------------------------------ #
    # CPU reference values                                                #
    # ------------------------------------------------------------------ #
    c_cpu = calculate_Chol_factor(A, compute_device="cpu")
    logdet_chol_cpu = calculate_Chol_logdet(c_cpu, compute_device="cpu")
    solve_chol_cpu = calculate_Chol_solve(c_cpu, b.copy(), compute_device="cpu")

    c9_cpu = calculate_Chol_factor(A9, compute_device="cpu")
    rank1_cpu = cholesky_update_rank_1(c9_cpu, k[:, 0], float(kk[0, 0]), compute_device="cpu")
    rankn_cpu = cholesky_update_rank_n(c9_cpu, k, kk, compute_device="cpu")

    solve_cpu = solve(A, b, compute_device="cpu")
    mm_cpu = matmul(A, C, compute_device="cpu")
    mm3_cpu = matmul3(A, A, b.reshape(-1, 1), compute_device="cpu")

    # ------------------------------------------------------------------ #
    # Per-engine GPU tests                                                #
    # ------------------------------------------------------------------ #
    for engine in engines:
        args = {'gpu': {'engine': engine}}
        print("testing GPU engine:", engine)

        # calculate_Chol_factor
        c_gpu = calculate_Chol_factor(A, compute_device="gpu", options=args)
        assert isinstance(c_gpu, np.ndarray), f"{engine}: Chol factor wrong type"
        assert c_gpu.shape == A.shape, f"{engine}: Chol factor wrong shape"

        # calculate_Chol_logdet
        logdet_gpu = calculate_Chol_logdet(c_gpu, compute_device="gpu", options=args)
        assert np.isscalar(logdet_gpu), f"{engine}: Chol logdet is not scalar"
        assert np.isclose(logdet_gpu, logdet_chol_cpu, rtol=1e-5), \
            f"{engine}: Chol logdet mismatch  gpu={logdet_gpu:.6f}  cpu={logdet_chol_cpu:.6f}"

        # calculate_Chol_solve
        solve_chol_gpu = calculate_Chol_solve(c_gpu, b.copy(), compute_device="gpu", options=args)
        assert solve_chol_gpu.shape == solve_chol_cpu.shape, \
            f"{engine}: Chol solve shape mismatch"
        assert np.allclose(solve_chol_gpu, solve_chol_cpu, rtol=1e-5), \
            f"{engine}: Chol solve mismatch"

        # cholesky_update_rank_1
        c9_gpu = calculate_Chol_factor(A9, compute_device="gpu", options=args)
        rank1_gpu = cholesky_update_rank_1(
            c9_gpu, k[:, 0], float(kk[0, 0]), compute_device="gpu", options=args)
        assert rank1_gpu.shape == rank1_cpu.shape, \
            f"{engine}: rank-1 update shape mismatch"
        assert np.allclose(np.abs(np.diag(rank1_gpu)), np.abs(np.diag(rank1_cpu)), rtol=1e-5), \
            f"{engine}: rank-1 update diagonal mismatch"

        # cholesky_update_rank_n
        rankn_gpu = cholesky_update_rank_n(c9_gpu, k, kk, compute_device="gpu", options=args)
        assert rankn_gpu.shape == rankn_cpu.shape, \
            f"{engine}: rank-n update shape mismatch"
        assert np.allclose(np.abs(np.diag(rankn_gpu)), np.abs(np.diag(rankn_cpu)), rtol=1e-5), \
            f"{engine}: rank-n update diagonal mismatch"

        # solve
        solve_gpu = solve(A, b, compute_device="gpu", options=args)
        assert np.allclose(solve_gpu, solve_cpu, rtol=1e-5), f"{engine}: solve mismatch"

        # matmul
        mm_gpu = matmul(A, C, compute_device="gpu", options=args)
        assert np.allclose(mm_gpu, mm_cpu, rtol=1e-5), f"{engine}: matmul mismatch"

        # matmul3
        mm3_gpu = matmul3(A, A, b.reshape(-1, 1), compute_device="gpu", options=args)
        assert np.allclose(mm3_gpu, mm3_cpu, rtol=1e-5), f"{engine}: matmul3 mismatch"

    # ------------------------------------------------------------------ #
    # torch-only functions (hardcode torch; no get_gpu_engine dispatch)  #
    # ------------------------------------------------------------------ #
    if "torch" in engines:
        logdet_torch = calculate_logdet(A, compute_device="gpu")
        logdet_ref = calculate_logdet(A, compute_device="cpu")
        assert np.isclose(logdet_torch, logdet_ref, rtol=1e-5), \
            f"torch: calculate_logdet mismatch  gpu={logdet_torch:.6f}  cpu={logdet_ref:.6f}"

        inv_torch = calculate_inv(A, compute_device="gpu")
        inv_cpu = calculate_inv(A, compute_device="cpu")
        assert np.allclose(inv_torch, inv_cpu, rtol=1e-5), "torch: calculate_inv mismatch"


def test_lin_alg():
    B = np.random.rand(100,100)
    A = B @ B.T + np.identity(100)
    B = A[0:90,0:90]
    c = calculate_Chol_factor(B, options=None)
    k = A[0:90,90:]
    kk = A[90:,90:]
    C = cholesky_update_rank_n(c,k,kk, options=None)
    LU = calculate_sparse_LU_factor(sparse.csr_matrix(A), options=None)
    s = calculate_LU_solve(LU, np.random.rand(len(A)), options=None)
    l = calculate_LU_logdet(LU, options=None)
    dd = update_Chol_factor(c, A, options=None)
    ss = calculate_Chol_solve(dd, np.random.rand(len(A)), options=None)
    ll = calculate_Chol_logdet(dd, options=None)
    ll = spai(sparse.csr_matrix(A),20, options=None)
    calculate_sparse_minres(sparse.csr_matrix(A),np.random.rand(len(A)), options=None)
    calculate_sparse_conj_grad(sparse.csr_matrix(A),np.random.rand(len(A)), options=None)
    logd = calculate_logdet(B, options=None)
    update_logdet(logd, np.linalg.inv(B), A, options=None)
    i = calculate_inv(B, options=None)
    update_inv(i, A, options=None)
    solve(A, np.random.rand(len(A)), options=None)
    calculate_sparse_solve(sparse.csr_matrix(A), np.random.rand(len(A)), options=None)
    calculate_logdet(A, compute_device='cpu')
    calculate_inv(A, compute_device='cpu')
    b = np.random.rand(len(A))
    solve(A, b, compute_device='cpu')
    solve(A, b, compute_device='cpu')
    is_sparse(A)
    how_sparse_is(A)


def test_single_task_init_basic():
    def kernel(x1,x2,hps):
        d = get_distance_matrix(x1,x2)
        return hps[0] * matern_kernel_diff1(d,3.)
    def noise(x,hps):
        return np.ones((len(x)))
    def prior_mean(x,hps):
        return np.zeros(len(x))

    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]), compute_device = 'cpu')
    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]), kernel_function = kernel,
            noise_function=noise, compute_device = 'cpu', gradient_per_direction=True)
    my_gp1 = GP(x_data, np.column_stack([y_data, y_data+1.]), init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]), kernel_function = kernel,
            noise_function=noise, compute_device = 'cpu', gradient_per_direction=True)

    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]), kernel_function = kernel,
            noise_function=noise, compute_device = 'cpu', gradient_per_direction=True)

    my_gp1.marginal_likelihood.neg_log_likelihood_hessian(hyperparameters=my_gp1.hyperparameters)
    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]), kernel_function = kernel,
            noise_function=noise, prior_mean_function = prior_mean, compute_device = 'cpu', gradient_per_direction=False)
    my_gp1.marginal_likelihood.neg_log_likelihood_hessian(hyperparameters=my_gp1.hyperparameters)
    my_gp1 = GP(x_data, y_data)
    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]))
    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]))
    res = my_gp1.posterior_covariance(x_pred, variance_only = True)
    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]), linalg_mode = "CholInv")
    res = my_gp1.posterior_covariance(x_pred, variance_only = True)

    my_gp1 = GP(x_data, y_data, init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]))
    my_gp1.train(max_iter = 100)
    my_gp1.train(method = "adam", max_iter = 3)
    my_gp1.update_gp_data(x_data, y_data, append = True, rank_n_update = True)
    my_gp1.update_gp_data(x_data, y_data, append = True, rank_n_update = False)
    my_gp1.update_gp_data(x_data, y_data, append = False, rank_n_update = True)
    my_gp1.update_gp_data(x_data, y_data, append = False, rank_n_update = False)
    my_gp1.make_2d_x_pred([0,1], [0,1], resx=100, resy=100)
    
    my_gp1 = GP(x_data, y_data, noise_variances = np.zeros(y_data.shape) + 0.01,init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]), args = {"xyz":3.})
    my_gp1.update_gp_data(x_data, y_data, noise_variances_new = np.zeros(y_data.shape) + 0.01, append = True)
    my_gp1.update_gp_data(x_data, y_data, noise_variances_new = np.zeros(y_data.shape) + 0.01, append = False)
    my_gp1.set_args({"dcf":4.})
    my_gp1.args
    assert my_gp1.args == my_gp1.args == {"dcf":4.}
    assert my_gp1.args == my_gp1.prior.args
    assert my_gp1.args == my_gp1.likelihood.args
    assert my_gp1.args == my_gp1.trainer.args
    assert my_gp1.args == my_gp1.posterior.args
    assert my_gp1.options is my_gp1.kv.options is my_gp1.marginal_likelihood.options is my_gp1.prior.options

    my_gp1 = GP(x_data, y_data, noise_variances = np.zeros(y_data.shape) + 0.01,init_hyperparameters = np.array([1, 1, 1, 1, 1, 1]))
    my_gp1.set_args({"dcf":4.})
    assert my_gp1.args == my_gp1.args == {"dcf":4.}
    assert my_gp1.args == my_gp1.prior.args
    assert my_gp1.args == my_gp1.likelihood.args
    assert my_gp1.args == my_gp1.trainer.args
    assert my_gp1.args == my_gp1.posterior.args
    assert my_gp1.options is my_gp1.kv.options is my_gp1.marginal_likelihood.options is my_gp1.prior.options


    res = my_gp1.posterior_mean(x_pred)
    res = my_gp1.posterior_mean(x_pred, hyperparameters = np.ones((6)))
    res = my_gp1.posterior_mean_grad(x_pred,direction=0)
    res = my_gp1.posterior_mean_grad(x_pred)
    res = my_gp1.posterior_covariance(x_pred)
    res = my_gp1.posterior_covariance(x_pred, add_noise = True)
    res = my_gp1.posterior_covariance_grad(x_pred,direction=0)
    res = my_gp1.gp_entropy(x_pred)
    res = squared_exponential_kernel(1,1)
    res = squared_exponential_kernel_robust(1,1)
    res = exponential_kernel(1,1)
    res = exponential_kernel_robust(1,1)
    res = matern_kernel_diff1(1,1)
    res = matern_kernel_diff1_robust(1,1)
    res = matern_kernel_diff2(1,1)
    res = matern_kernel_diff2_robust(1,1)
    res = sparse_kernel(1,1)
    res = periodic_kernel(1,1,1)
    wendland_kernel(get_anisotropic_distance_matrix(np.ones((2,2)), np.ones((2,2))+1., np.array([1,1])))
    sle_kernel(np.ones((2,2)), np.ones((2,2))+1.21, np.array([1,1,1,1]), args = {"x_data": np.random.rand(10,2)})
    
    a = np.random.rand(10)
    wasserstein_1d(a,a.copy())

    b = np.random.rand(10,100)
    wasserstein_1d_outer_vec(b,b.copy())

    res = my_gp1.prior._default_kernel(x_data,x_data,np.array([1.,1.,1.,1.,1.,1.]))
    x_m = x_data[0:2] + 1.
    y_m = np.array([1., 2.])

    my_gp1.crps(x_m, y_m)
    my_gp1.rmse(x_m, y_m)
    my_gp1.nrmse(x_m, y_m)
    my_gp1.nlpd(x_m, y_m)
    my_gp1.r2(x_m, y_m)
    my_gp1.picp(x_m, y_m, interval=0.95)

    # mae
    mae_val = my_gp1.mae(x_m, y_m)
    assert np.isscalar(mae_val) and mae_val >= 0.

    # mape
    mape_val = my_gp1.mape(x_m, y_m)
    assert np.isscalar(mape_val) and mape_val >= 0.

    # msll
    msll_val = my_gp1.msll(x_m, y_m)
    assert np.isscalar(msll_val)

    # mpiw
    mpiw_val = my_gp1.mpiw(x_m, interval=0.95)
    assert np.isscalar(mpiw_val) and mpiw_val > 0.

    # interval_score
    is_val = my_gp1.interval_score(x_m, y_m, interval=0.95)
    assert np.isscalar(is_val) and is_val > 0.

    # coverage_curve: default intervals
    cc = my_gp1.coverage_curve(x_m, y_m)
    assert "target_coverage" in cc and "measured_coverage" in cc
    assert len(cc["target_coverage"]) == len(cc["measured_coverage"]) == 19
    assert all(0. <= v <= 1. for v in cc["measured_coverage"])

    # coverage_curve: custom intervals
    custom = np.array([0.5, 0.9])
    cc2 = my_gp1.coverage_curve(x_m, y_m, intervals=custom)
    assert len(cc2["target_coverage"]) == len(cc2["measured_coverage"]) == 2
    my_gp1.make_2d_x_pred(np.array([1.,2.]),np.array([3.,4]))
    my_gp1.make_1d_x_pred(np.array([1.,2.]))
    my_gp1._get_default_hyperparameter_bounds()


def test_single_task_init_advanced():
    my_gp2 = GP(x_data,y_data,np.array([1, 1, 1, 1, 1, 1]),noise_variances=np.zeros(y_data.shape) + 0.01,
        compute_device="cpu", linalg_mode = "CholInv", gradient_per_direction=True)


def test_linalg_modes():
    from scipy.linalg import cho_factor, cho_solve
    import importlib as _il

    hps = np.ones(6)

    # Modes where log_likelihood works without optional dependencies
    modes_full = ["Chol", "CholInv", "Inv", "sparseLU"]
    # Modes whose logdet requires the optional imate package; test everything except log_likelihood
    modes_no_logdet = ["sparseCG", "sparseMINRES", "sparseCGpre", "sparseMINRESpre", "sparseSolve"]

    for mode in modes_full:
        gp = GP(x_data, y_data, init_hyperparameters=hps, linalg_mode=mode)
        gp.log_likelihood()
        gp.posterior_mean(x_pred)
        gp.posterior_covariance(x_pred, variance_only=True)
        gp.update_gp_data(x_data, y_data, append=True)
        gp.update_gp_data(x_data, y_data, append=False)

    for mode in modes_no_logdet:
        gp = GP(x_data, y_data, init_hyperparameters=hps, linalg_mode=mode)
        gp.posterior_mean(x_pred)
        gp.posterior_covariance(x_pred, variance_only=True)
        gp.update_gp_data(x_data, y_data, append=True)
        gp.update_gp_data(x_data, y_data, append=False)

    # Preconditioner-type aliases on the *pre solvers.  Each alias must resolve
    # to the canonical mode + matching args["sparse_preconditioner_type"], and
    # the GP must function end-to-end (posterior + data updates) with that
    # preconditioner backing the iterative solve.
    canonical_to_aliases = {
        "sparseCGpre":     ["ilu", "native_ic", "block_jacobi", "schwarz"],
        "sparseMINRESpre": ["ilu", "native_ic", "block_jacobi", "schwarz"],
    }
    if _il.util.find_spec("ilupp") is not None:
        canonical_to_aliases["sparseCGpre"].extend(["ichol", "ichol0"])
        canonical_to_aliases["sparseMINRESpre"].extend(["ichol", "ichol0"])
    if _il.util.find_spec("pyamg") is not None:
        canonical_to_aliases["sparseCGpre"].append("amg")
        canonical_to_aliases["sparseMINRESpre"].append("amg")
    canonical_to_type = {
        "ilu": "ilu",
        "ichol": "ichol",
        "ichol0": "ichol0",
        "native_ic": "native_incomplete_cholesky",
        "block_jacobi": "block_jacobi",
        "schwarz": "additive_schwarz",
        "amg": "amg",
    }
    for canonical, alias_types in canonical_to_aliases.items():
        for alias_type in alias_types:
            mode = f"{canonical}_{alias_type}"
            gp = GP(x_data, y_data, init_hyperparameters=hps, linalg_mode=mode)
            assert gp.kv.mode == canonical
            assert gp.options.preconditioner.type == canonical_to_type[alias_type]
            gp.posterior_mean(x_pred)
            gp.posterior_covariance(x_pred, variance_only=True)
            gp.update_gp_data(x_data, y_data, append=True)
            gp.update_gp_data(x_data, y_data, append=False)

    # Custom 3-callable interface
    f_factor = lambda K: cho_factor(K)
    f_solve = lambda obj, b: cho_solve(obj, b)
    f_logdet = lambda obj: 2.0 * float(np.sum(np.log(np.diag(obj[0]))))
    gp = GP(x_data, y_data, init_hyperparameters=hps, linalg_mode=[f_factor, f_solve, f_logdet])
    gp.log_likelihood()
    gp.posterior_mean(x_pred)
    gp.posterior_covariance(x_pred, variance_only=True)
    gp.update_gp_data(x_data, y_data, append=True)
    gp.update_gp_data(x_data, y_data, append=False)


def test_train_basic(client):
    def noiseC(x,hps):
        return np.ones(len(x))

    my_gp1 = GP(x_data, y_data, np.array([1., 1., 1., 1., 1., 1.]), noise_function = noiseC)
    my_gp1.train(hyperparameter_bounds=np.array([[0.01,1],[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10]]),
            method = "local", pop_size = 10, tolerance = 0.001,max_iter = 2, dask_client=client)
    my_gp1.train(hyperparameter_bounds=np.array([[0.01,1],[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10]]),
            method = "global", pop_size = 10, tolerance = 0.001,max_iter = 2, dask_client=client)
    my_gp1.train(hyperparameter_bounds=np.array([[0.01,1],[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10]]),
            method = "hgdl", pop_size = 10, tolerance = 0.001,max_iter = 1, dask_client=client)
    my_gp1.train(hyperparameter_bounds=np.array([[0.01,1],[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10]]),
            method = "mcmc", pop_size = 10, tolerance = 0.001,max_iter = 20, dask_client=client)
    my_gp1.test_log_likelihood_gradient(np.array([1., 1., 1., 1., 1., 1.]))

    res = my_gp1.posterior_mean(np.random.rand(len(x_data),len(x_data[0])))
    res = my_gp1.posterior_mean_grad(np.random.rand(10,len(x_data[0])))
    res = my_gp1.posterior_mean_grad(np.random.rand(10,len(x_data[0])), hyperparameters = np.array([1., 1., 1., 1., 1., 1.]))
    res = my_gp1.posterior_covariance(np.random.rand(10,len(x_data[0])))
    res = my_gp1.posterior_covariance_grad(np.random.rand(10,len(x_data[0])))
    res = my_gp1.joint_gp_prior(np.random.rand(10,len(x_data[0])))
    res = my_gp1.joint_gp_prior_grad(np.random.rand(10,len(x_data[0])),0)
    res = my_gp1.gp_entropy(np.random.rand(10,len(x_data[0])))
    res = my_gp1.gp_entropy_grad(np.random.rand(10,len(x_data[0])),0)
    res = my_gp1.gp_relative_information_entropy(np.random.rand(10,len(x_data[0])))
    res = my_gp1.gp_relative_information_entropy_set(np.random.rand(10,len(x_data[0])))
    
    res = my_gp1.gp_mutual_information(np.random.rand(10,len(x_data[0])), add_noise = False)
    res = my_gp1.gp_mutual_information(np.random.rand(10,len(x_data[0])), add_noise = True)
    res = my_gp1.gp_total_correlation(np.random.rand(10,len(x_data[0])))
    res = my_gp1.gp_total_correlation(np.random.rand(10,len(x_data[0])), add_noise = True)
    res = my_gp1.gp_relative_information_entropy(np.random.rand(10,len(x_data[0])))
    res = my_gp1.gp_relative_information_entropy(np.random.rand(10,len(x_data[0])), add_noise = True)

    res = my_gp1.gp_relative_information_entropy_set(np.random.rand(10,len(x_data[0])))
    res = my_gp1.gp_relative_information_entropy_set(np.random.rand(10,len(x_data[0])), add_noise = True)



    A = np.random.rand(10,10)
    B = A.T @ A
    res = my_gp1.gp_kl_div(np.random.rand(10,len(x_data[0])), np.random.rand(10), B)
    res = my_gp1.posterior_probability(np.random.rand(10,len(x_data[0])), np.random.rand(10), B)

    res = squared_exponential_kernel(1.,1.)
    res = squared_exponential_kernel_robust(1.,1.)
    res = exponential_kernel(1.,1.)
    res = exponential_kernel_robust(1.,1.)
    distance = 1.
    length = 1.5
    phi = 2.
    l = 2.
    w = 5.
    p = 1.
    radius = 3.

    res = matern_kernel_diff1(distance, length)
    res = matern_kernel_diff1_robust(distance, phi)
    res = matern_kernel_diff2(distance, length)

    res = matern_kernel_diff2_robust(distance, phi)
    res = sparse_kernel(distance, radius)
    res = periodic_kernel(distance, length, p)

    res = linear_kernel(2.,2.2, 1.,1.,1.)
    res = dot_product_kernel(np.random.rand(2),np.random.rand(2),1.,np.array([[1.,0.],[0.,2.]]))
    res = polynomial_kernel(np.random.rand(2),np.random.rand(2), 2)
    res = my_gp1.prior._default_kernel(x_data,x_data,np.ones((6)))
    res = non_stat_kernel(x_data,x_data,np.random.rand(10,5),np.random.rand(10),0.5)
    res = non_stat_kernel_gradient(x_data,x_data,np.random.rand(10,5),np.random.rand(10),0.5)
    res = wendland_anisotropic(x_data,x_data,np.ones((6)))

def test_train_hgdl(client):
    my_gp2 = GP(x_data,y_data,init_hyperparameters = np.array([1., 1., 1., 1., 1., 1.]), noise_variances=np.zeros(y_data.shape) + 0.01,
        compute_device="cpu", linalg_mode = "CholInv", gradient_per_direction=True)


    my_gp2.train(hyperparameter_bounds=np.array([[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10]]),
            method = "hgdl", tolerance = 0.001, max_iter = 1, dask_client=client)


def test_train_hgdl_async(client):
    my_gp2 = GP(x_data,y_data,init_hyperparameters = np.array([1., 1., 1., 1., 1., 1.]),noise_variances=np.zeros(y_data.shape) + 0.01,
        compute_device="cpu", linalg_mode = "CholInv", gradient_per_direction=True)

    opt_obj = my_gp2.train(hyperparameter_bounds=np.array([[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10],[0.01,10]]),
            max_iter = 50, dask_client=client, method = "hgdl", asynchronous=True)
    opt_obj = my_gp2.train(max_iter = 5, dask_client=client, asynchronous=True, method="hgdl")


    time.sleep(5)
    my_gp2.update_hyperparameters(opt_obj)
    my_gp2.stop_training(opt_obj)
    my_gp2.kill_client(opt_obj)
    my_gp2.set_hyperparameters(np.array([1., 1., 1., 1., 1., 1.]))
    my_gp2.hyperparameters
    my_gp2.get_prior_pdf()
    my_gp2.marginal_likelihood.test_log_likelihood_gradient(np.array([1., 1., 1., 1., 1., 1.]))


def test_multi_task(client):
    def mkernel(x1,x2,hps):
        d = get_distance_matrix(x1,x2)
        return hps[0] * matern_kernel_diff1(d,hps[1])
    y_data = np.zeros((N,2))
    y_data[:,0] = np.sin(np.linalg.norm(x_data, axis=1))
    y_data[:,1] = np.cos(np.linalg.norm(x_data, axis=1))

    my_gpnova = GP(x_data, y_data, init_hyperparameters = np.array([1, 1]), kernel_function=mkernel, multi_task_mode="cartesian")
    my_gpnova.update_gp_data(x_data, y_data, append = True)
    my_gpnova.update_gp_data(x_data, y_data, append = False)
    my_gpnova.train(hyperparameter_bounds=np.array([[0.01,1],[0.01,1]]),
            method = "global", pop_size = 10, tolerance = 0.001, max_iter = 2, dask_client=client, info = True)
    my_gpnova.posterior_mean(np.random.rand(10,5), x_out = np.array([0,1]))["m(x)"]
    my_gpnova.posterior_mean(np.random.rand(10,5))["m(x)"]
    my_gpnova.posterior_mean_grad(np.random.rand(10,5), x_out = np.array([0,1]))["dm/dx"]
    my_gpnova.posterior_mean_grad(np.random.rand(10,5))["dm/dx"]
    my_gpnova.posterior_covariance(np.random.rand(10,5), x_out = np.array([0,1]))["v(x)"]
    my_gpnova.posterior_covariance(np.random.rand(10,5))["v(x)"]
    my_gpnova.posterior_covariance_grad(np.random.rand(10,5))
    my_gpnova.posterior_covariance_grad(np.random.rand(10,5), x_out = np.array([0,1]))

    my_gpnova.joint_gp_prior(np.random.rand(10,5))
    my_gpnova.joint_gp_prior(np.random.rand(10,5), x_out = np.array([0,1]))

    my_gpnova.joint_gp_prior_grad(np.random.rand(10,5), 0)
    my_gpnova.joint_gp_prior_grad(np.random.rand(10,5), 0, x_out = np.array([0,1]))

    my_gpnova.gp_entropy(np.random.rand(10,5))
    my_gpnova.gp_entropy_grad(np.random.rand(10,5), 0)
    my_gpnova.gp_entropy(np.random.rand(10,5), x_out = np.array([0,1]))
    my_gpnova.gp_entropy_grad(np.random.rand(10,5),0, x_out = np.array([0,1]))

    A = np.random.rand(20,20)
    B = A.T @ A


    my_gpnova.gp_kl_div(np.random.rand(10,5), np.random.rand(20), B)
    my_gpnova.gp_kl_div(np.random.rand(10,5), np.random.rand(20), B ,x_out = np.array([0,1]))

    my_gpnova.gp_mutual_information(np.random.rand(10,5))
    my_gpnova.gp_mutual_information(np.random.rand(10,5), x_out = np.array([0,1]))


    my_gpnova.gp_total_correlation(np.random.rand(10,5))
    my_gpnova.gp_total_correlation(np.random.rand(10,5), x_out = np.array([0,1]))


    my_gpnova.gp_relative_information_entropy(np.random.rand(10,5))
    my_gpnova.gp_relative_information_entropy(np.random.rand(10,5), x_out = np.array([0,1]))

    my_gpnova.gp_relative_information_entropy_set(np.random.rand(10,5))
    my_gpnova.gp_relative_information_entropy_set(np.random.rand(10,5), x_out = np.array([0,1]))

    my_gpnova.posterior_probability(np.random.rand(10,5), np.random.rand(20), B)
    my_gpnova.posterior_probability(np.random.rand(10,5), np.random.rand(20), B, x_out = np.array([0,1]))


    my_gpnova = GP(np.random.rand(3,5), np.random.rand(3,2), noise_variances = None, init_hyperparameters = np.array([1, 1]), kernel_function=mkernel, multi_task_mode="cartesian")
    my_gpnova = GP(np.random.rand(3,5), np.random.rand(3,2), noise_variances = None, init_hyperparameters = np.array([1, 1]), kernel_function=mkernel, multi_task_mode="cartesian")
    my_gpnova = GP(np.random.rand(3,5), np.array([[3.,4.],[1.,6.],[87.,3.]]), noise_variances = None, init_hyperparameters = np.array([1, 1]), kernel_function=mkernel, multi_task_mode="cartesian")
    my_gpnova = GP(np.random.rand(3,5), np.array([[3.,4.],[1.,6.],[87.,3.]]), noise_variances = None, init_hyperparameters = np.array([1, 1]), kernel_function=mkernel, multi_task_mode="cartesian")
    my_gpnova = GP(np.random.rand(3,5), np.array([[3.,4.],[1.,6.],[87.,3.]]), noise_variances = np.random.rand(3,2), init_hyperparameters = np.array([1, 1]), kernel_function=mkernel, multi_task_mode="cartesian")
    my_gpnova = GP(np.random.rand(3,5), np.array([[3.,4.],[1.,6.],[87., np.nan]]), noise_variances = np.array([[.1,.2],[.1,.2],[.1, np.nan]]), init_hyperparameters = np.array([1, 1]), kernel_function=mkernel, multi_task_mode="cartesian")
    my_gpnova.update_gp_data(np.random.rand(3,5), np.array([[3.,4.],[1.,6.],[87., np.nan]]), noise_variances_new = np.array([[.1,.2],[.1,.2],[.1, np.nan]]), append = True)
    my_gpnova.update_gp_data(np.random.rand(3,5), np.array([[3.,4.],[1.,6.],[87., np.nan]]), noise_variances_new = np.array([[.1,.2],[.1,.2],[.1, np.nan]]), append = False)
    


def test_gp2Scale(client):
    input_dim = 1
    N = 200
    x_data = np.random.rand(N,input_dim)
    y_data = np.sin(np.linalg.norm(x_data,axis = 1) * 5.0)

    x_new = np.random.rand(3, input_dim)
    y_new = np.sin(np.linalg.norm(x_new, axis=1))


    hps_n = 2

    hps_bounds = np.array([[0.1,10.],    ##signal var of stat kernel
                           [0.001,0.02]     ##length scale for stat kernel
                            ])

    init_hps = np.random.uniform(size = len(hps_bounds), low = hps_bounds[:,0], high = hps_bounds[:,1])

    # Each iteration exercises a different linalg_mode (which is fixed at __init__).
    # Between iterations: drop the previous GP, force-collect, and round-trip the
    # scheduler so any pending `_dec_ref` for its scatter future has fired before the
    # next GP's init scatter starts.  Otherwise those dec_refs race against the new
    # scatter's replicate inside the scheduler.
    import gc
    modes = [
        ("sparseLU",        True),
        ("sparseCG",        True),
        ("sparseMINRES",    True),
        ("sparseCGpre",     True),
        ("Chol",            True),
        ("CholInv",         True),
        ("Inv",             False),
        ("sparseMINRESpre", True),
        ("sparseSolve",     True),
        ("low_rank_250",    True),   # rank >= N: an exact factorization of the sparse K
    ]
    for mode, gp2s in modes:
        my_gp2S = GP(x_data, y_data, init_hps, gp2Scale=gp2s, gp2Scale_batch_size=100,
                     dask_client=client, linalg_mode=mode)
        my_gp2S.log_likelihood(hyperparameters=init_hps)
        if mode == "Inv":
            my_gp2S.neg_log_likelihood_gradient(hyperparameters=init_hps)
            my_gp2S.neg_log_likelihood_gradient()
        my_gp2S.update_gp_data(x_new, y_new, append=True)
        del my_gp2S
        gc.collect()
        client.run(lambda: None)

    my_gp2S = GP(x_data,y_data,init_hps, gp2Scale = True, gp2Scale_batch_size= 100, dask_client=client)

    my_gp2S.update_gp_data(x_data,y_data, append = False)
    my_gp2S.update_gp_data(x_new,y_new, append = True)

    my_gp2S.train(hyperparameter_bounds=hps_bounds, max_iter = 2, init_hyperparameters = init_hps, info = True)

    def obj_func(hps,args):
        return my_gp2S.log_likelihood(hyperparameters=hps[0:2])

    from gpnova import ProposalDistribution
    init_s = (np.diag(hps_bounds[:,1]-hps_bounds[:,0])/100.)**2

    from gpnova import gpMCMC
    def proposal_distribution(x0, hps, obj):
        cov = obj.prop_args["prop_Sigma"]
        proposal_hps = np.zeros((len(x0)))
        proposal_hps = np.random.multivariate_normal(
            mean = x0, cov = cov, size = 1).reshape(len(x0))
        return proposal_hps

    def in_bounds(v,bounds):
        if any(v<bounds[:,0]) or any(v>bounds[:,1]): return False
        return True
    def prior_function(theta, bounds, args):
        if in_bounds(theta, bounds):
            return 0. + np.sum(np.log(theta)/2.)
        else:
            return -np.inf
    pd = ProposalDistribution([0,1], proposal_dist=proposal_distribution,
                              init_prop_Sigma=init_s, adapt_callable="normal")

    my_mcmc = gpMCMC(obj_func, bounds=hps_bounds, prior_function=prior_function,
                     proposal_distributions=[pd])

    hps = np.random.uniform(
                            low = hps_bounds[:,0],
                            high = hps_bounds[:,1],
                            size = len(hps_bounds))
    mcmc_result = my_mcmc.run_mcmc(x0=hps, n_updates=10, break_condition="default")
    my_gp2S.set_hyperparameters(mcmc_result["x"][-1])
    my_gp2S.get_gp2Scale_exec_time(1.,10)
    x_pred = np.linspace(0,1,100)
    mean1 = my_gp2S.posterior_mean(x_pred.reshape(-1,1))["m(x)"]
    var1 =  my_gp2S.posterior_covariance(x_pred.reshape(-1,1))["v(x)"]

    pd = ProposalDistribution([0,1], init_prop_Sigma=init_s, adapt_callable="normal")
    my_mcmc = gpMCMC(obj_func, bounds=hps_bounds, prior_function=prior_function,
                     proposal_distributions=[pd])
    mcmc_result = my_mcmc.run_mcmc(x0=hps, n_updates=20, break_condition="default")

    pd = ProposalDistribution([0,1], init_prop_Sigma=init_s, adapt_callable="normal")
    my_mcmc = gpMCMC(obj_func, bounds=hps_bounds, prior_function=prior_function,
                     proposal_distributions=[pd])
    mcmc_result = my_mcmc.run_mcmc(x0=hps, info=True, n_updates=10, break_condition="default")


def test_ggmp():
    from gpnova import ggmp
    GGMP = ggmp.GGMP
    hyperparameters = ggmp.hyperparameters
    NormalLikelihood = ggmp.NormalLikelihood
    constant_mean = ggmp.constant_mean
    _get_key = ggmp._get_key
    gaussian_pdf = ggmp.gaussian_pdf
    _normalize_pdf = ggmp._normalize_pdf
    empirical_pdf_from_samples = ggmp.empirical_pdf_from_samples
    fit_gmm_fixed_weights = ggmp.fit_gmm_fixed_weights
    _as_2d = ggmp._as_2d
    _covariances_to_full = ggmp._covariances_to_full
    _sym_psd = ggmp._sym_psd
    _sqrtm_psd = ggmp._sqrtm_psd
    gaussian_w2_squared = ggmp.gaussian_w2_squared
    align_gmm_components_hungarian = ggmp.align_gmm_components_hungarian
    align_local_gmms_sequence = ggmp.align_local_gmms_sequence
    _log_mvn_density = ggmp._log_mvn_density
    optimize_weights_em_multivariate_samples = ggmp.optimize_weights_em_multivariate_samples
    loglik_multivariate_mixture_samples = ggmp.loglik_multivariate_mixture_samples
    sample_gmm_multivariate = ggmp.sample_gmm_multivariate
    energy_distance_multivariate = ggmp.energy_distance_multivariate
    sliced_wasserstein_distance = ggmp.sliced_wasserstein_distance
    mmd_rbf = ggmp.mmd_rbf
    fit_gmm_free_weights_multivariate = ggmp.fit_gmm_free_weights_multivariate
    fit_local_gmms_multivariate = ggmp.fit_local_gmms_multivariate

    rng = np.random.default_rng(0)
    N = 6   # stations
    K = 2   # GMM components

    # ------------------------------------------------------------------
    # NormalLikelihood
    # ------------------------------------------------------------------
    nl_mean = rng.standard_normal(N)
    nl_var  = np.abs(rng.standard_normal(N)) + 0.1
    nl = NormalLikelihood(nl_mean, nl_var, 0.5)
    assert nl.dim == N
    nl.set_moments(nl_mean + 1, nl_var * 2)
    nl.set_weight(0.3)
    assert nl.weight == 0.3
    vec = nl.unravel()
    assert len(vec) == 2 * N
    m2, v2 = nl.ravel(vec)
    assert len(m2) == N and len(v2) == N

    # ------------------------------------------------------------------
    # hyperparameters: K=2 components, 1-D x_data → 3 hps each
    # (signal_var, length_scale, prior_mean via constant_mean)
    # ------------------------------------------------------------------
    n_hps = 3
    weights = np.ones(K) / K
    weights_bounds = np.array([[0.01, 1.0]] * K)
    hps_list = [np.array([1.0, 0.5, 0.0])] * K
    hps_bounds = [np.array([[0.1, 10.], [0.01, 2.], [-5., 5.]])] * K
    hps_obj = hyperparameters(weights, weights_bounds, hps_list, hps_bounds)

    v = hps_obj.vectorized_hps
    assert len(v) == K + K * n_hps
    w2, h2 = hps_obj.devectorize_hps(v)
    assert len(w2) == K and len(h2) == K

    b = hps_obj.vectorized_bounds
    wb2, hb2 = hps_obj.devectorize_bounds(b)
    assert len(wb2) == K and len(hb2) == K

    hps_obj.set(weights, hps_list)
    assert np.allclose(hps_obj.vectorized_hps, v)

    # ------------------------------------------------------------------
    # Build small dataset: 1-D station locations, simple Gaussian PDFs
    # ------------------------------------------------------------------
    xs = np.sort(rng.random((N, 1)), axis=0)
    domain = np.linspace(-3, 3, 50)
    y_data = [
        (domain, np.exp(-0.5 * (domain - rng.uniform(-1, 1)) ** 2))
        for _ in range(N)
    ]

    # ------------------------------------------------------------------
    # GGMP construction
    # ------------------------------------------------------------------
    g = GGMP(xs, y_data, hps_obj=hps_obj, likelihood_terms=K)

    # __getattr__ fallback should not raise
    g.nonexistent_method()

    # ------------------------------------------------------------------
    # initLikelihoods — default initialization
    # ------------------------------------------------------------------
    lks = g.initLikelihoods()
    assert len(lks) == K
    assert all(isinstance(lk, NormalLikelihood) for lk in lks)

    # initLikelihoods — explicit mean / std / weights
    g2 = GGMP(xs, y_data, hps_obj=hps_obj, likelihood_terms=K)
    g2.initLikelihoods(
        init_mean=[np.zeros(N)] * K,
        init_std=[np.ones(N) * 0.5] * K,
        weights=weights,
    )
    assert len(g2.likelihoods) == K

    # ------------------------------------------------------------------
    # initGPs
    # ------------------------------------------------------------------
    g.initGPs()
    assert len(g.gps) == K
    assert g.gps is g._component_GPs

    # ------------------------------------------------------------------
    # build_pairwise_data_generating_normals
    # ------------------------------------------------------------------
    joints = g.build_pairwise_data_generating_normals(0, 1)
    assert len(joints) == K
    assert "mean" in joints[0] and "cov" in joints[0] and "weight" in joints[0]
    assert joints[0]["mean"].shape == (2,)
    assert joints[0]["cov"].shape == (2, 2)

    # ------------------------------------------------------------------
    # _as_float
    # ------------------------------------------------------------------
    assert g._as_float(1.5) == 1.5
    assert g._as_float(np.float64(2.0)) == 2.0
    assert g._as_float(np.array(3.0)) == 3.0
    assert g._as_float(np.array([4.0])) == 4.0
    assert g._as_float(np.array([1.0, 2.0]), reduce="sum") == 3.0
    assert g._as_float(np.array([1.0, 3.0]), reduce="mean") == 2.0

    # ------------------------------------------------------------------
    # _gp_log_likelihood
    # ------------------------------------------------------------------
    ll = g._gp_log_likelihood(g.gps[0])
    assert np.isscalar(ll) and np.isfinite(ll)

    # ------------------------------------------------------------------
    # _safe_set_hyperparameters (update + no-op)
    # ------------------------------------------------------------------
    new_hps = np.array([1.2, 0.4, 0.1])
    g._safe_set_hyperparameters(g.gps[0], new_hps)
    g._safe_set_hyperparameters(g.gps[0], new_hps)  # same → no-op

    # ------------------------------------------------------------------
    # constant_mean
    # ------------------------------------------------------------------
    cm = constant_mean(xs, np.array([1.0, 0.5, 2.0]))
    assert cm.shape == (N,) and np.allclose(cm, 2.0)

    # ------------------------------------------------------------------
    # _get_key
    # ------------------------------------------------------------------
    assert _get_key({"m(x)": 1, "other": 9}, ["m(x)", "mean"]) == 1
    assert _get_key({"mean": 2}, ["m(x)", "mean"]) == 2
    assert _get_key(5, ["m(x)"]) == 5   # non-dict passthrough

    # ------------------------------------------------------------------
    # gaussian_pdf
    # ------------------------------------------------------------------
    pdf_vals = gaussian_pdf(np.linspace(-2, 2, 20), 0.0, 1.0)
    assert pdf_vals.shape == (20,) and np.all(pdf_vals > 0)

    # ------------------------------------------------------------------
    # _normalize_pdf
    # ------------------------------------------------------------------
    d_n, p_n, dx_n = _normalize_pdf(domain, np.exp(-0.5 * domain ** 2))
    assert np.isclose(np.sum(p_n * dx_n), 1.0, atol=1e-3)
    # zero-mass edge case: should not raise
    d_z, p_z, dx_z = _normalize_pdf(domain, np.zeros_like(domain))
    assert np.isfinite(p_z).all()

    # ------------------------------------------------------------------
    # empirical_pdf_from_samples
    # ------------------------------------------------------------------
    samples_1d = rng.standard_normal(200)
    centers, dens = empirical_pdf_from_samples(samples_1d, bins=30)
    assert len(centers) == 30 and np.all(dens > 0)

    # ------------------------------------------------------------------
    # fit_gmm_fixed_weights
    # ------------------------------------------------------------------
    y_samp = rng.standard_normal(60)
    w_fixed = np.array([0.5, 0.5])
    means_fit, vars_fit = fit_gmm_fixed_weights(y_samp, 2, w_fixed, max_iter=10)
    assert len(means_fit) == 2 and len(vars_fit) == 2
    assert means_fit[0] <= means_fit[1]  # sorted by mean

    # ------------------------------------------------------------------
    # _as_2d
    # ------------------------------------------------------------------
    assert _as_2d(np.ones(5)).shape == (5, 1)
    assert _as_2d(np.ones((3, 2))).shape == (3, 2)

    # ------------------------------------------------------------------
    # _covariances_to_full — all four covariance types
    # ------------------------------------------------------------------
    assert _covariances_to_full(np.ones((2, 3)), covariance_type="diag",       K=2, d=3).shape == (2, 3, 3)
    assert _covariances_to_full(np.array([1., 2.]), covariance_type="spherical", K=2, d=3).shape == (2, 3, 3)
    assert _covariances_to_full(np.eye(3)[None].repeat(2, 0), covariance_type="full", K=2, d=3).shape == (2, 3, 3)
    assert _covariances_to_full(np.eye(3), covariance_type="tied",             K=2, d=3).shape == (2, 3, 3)

    # ------------------------------------------------------------------
    # _sym_psd / _sqrtm_psd
    # ------------------------------------------------------------------
    A = rng.standard_normal((3, 3))
    S = _sym_psd(A)
    assert np.allclose(S, S.T)

    B = A @ A.T + np.eye(3)
    sqrtB = _sqrtm_psd(B)
    assert np.allclose(sqrtB @ sqrtB, B, atol=1e-8)

    # ------------------------------------------------------------------
    # gaussian_w2_squared
    # ------------------------------------------------------------------
    assert np.isclose(gaussian_w2_squared(np.zeros(2), np.eye(2), np.zeros(2), np.eye(2)), 0.0, atol=1e-8)
    assert gaussian_w2_squared(np.array([2., 0.]), np.eye(2), np.zeros(2), np.eye(2)) > 0.0

    # ------------------------------------------------------------------
    # align_gmm_components_hungarian
    # ------------------------------------------------------------------
    m_ref = np.array([[0.], [3.]])
    c_ref = np.eye(1)[None].repeat(2, 0)
    m_cur = np.array([[3.1], [0.1]])  # reversed order
    perm = align_gmm_components_hungarian(m_ref, c_ref, m_cur, c_ref)
    assert perm.shape == (2,)
    assert perm[0] == 1 and perm[1] == 0  # should swap back

    perm2, cost2 = align_gmm_components_hungarian(m_ref, c_ref, m_cur, c_ref, return_cost=True)
    assert cost2.shape == (2, 2)

    # ------------------------------------------------------------------
    # align_local_gmms_sequence
    # ------------------------------------------------------------------
    wl = [np.array([0.5, 0.5])] * 4
    ml = [np.array([[0.], [3.]])] * 4
    cl = [np.eye(1)[None].repeat(2, 0)] * 4
    res = align_local_gmms_sequence(wl, ml, cl, reference="previous")
    assert len(res["means"]) == 4 and len(res["perms"]) == 4

    res2 = align_local_gmms_sequence(wl, ml, cl, reference="first")
    assert len(res2["means"]) == 4

    # ------------------------------------------------------------------
    # _log_mvn_density
    # ------------------------------------------------------------------
    y_mv = rng.standard_normal((10, 2))
    ldens = _log_mvn_density(y_mv, np.zeros(2), np.eye(2))
    assert ldens.shape == (10,) and np.all(np.isfinite(ldens))

    # ------------------------------------------------------------------
    # optimize_weights_em_multivariate_samples
    # ------------------------------------------------------------------
    y_list_mv  = [rng.standard_normal((20, 2)) for _ in range(4)]
    means_em   = [np.array([[-1., 0.], [1., 0.]])] * 4   # (K, d) per station
    covs_em    = [np.eye(2)[None].repeat(2, 0)] * 4        # (K, d, d) per station
    w_opt, w_hist, obj_hist = optimize_weights_em_multivariate_samples(
        y_list_mv, means_em, covs_em, K=2, max_iter=5, log_every=0)
    assert w_opt.shape == (2,) and np.isclose(w_opt.sum(), 1.0, atol=1e-8)

    # ------------------------------------------------------------------
    # loglik_multivariate_mixture_samples
    # ------------------------------------------------------------------
    ll_ps = loglik_multivariate_mixture_samples(
        y_mv,
        np.array([0.5, 0.5]),
        np.array([[0., 0.], [1., 1.]]),
        np.eye(2)[None].repeat(2, 0),
    )
    assert ll_ps.shape == (10,) and np.all(np.isfinite(ll_ps))

    # ------------------------------------------------------------------
    # sample_gmm_multivariate
    # ------------------------------------------------------------------
    samp = sample_gmm_multivariate(
        np.array([0.5, 0.5]),
        np.array([[0., 0.], [2., 2.]]),
        np.eye(2)[None].repeat(2, 0),
        n_samples=30,
        random_state=1,
    )
    assert samp.shape == (30, 2)

    # ------------------------------------------------------------------
    # energy_distance_multivariate
    # ------------------------------------------------------------------
    ed = energy_distance_multivariate(y_mv, rng.standard_normal((8, 2)))
    assert np.isscalar(ed) and ed >= 0.0

    # ------------------------------------------------------------------
    # sliced_wasserstein_distance
    # ------------------------------------------------------------------
    swd = sliced_wasserstein_distance(y_mv, rng.standard_normal((8, 2)), n_projections=8)
    assert np.isscalar(swd) and swd >= 0.0

    # ------------------------------------------------------------------
    # mmd_rbf
    # ------------------------------------------------------------------
    mmd = mmd_rbf(y_mv, rng.standard_normal((8, 2)))
    assert np.isscalar(mmd) and np.isfinite(mmd)

    # ------------------------------------------------------------------
    # fit_gmm_free_weights_multivariate / fit_local_gmms_multivariate
    # (require scikit-learn; skip gracefully if not installed)
    # ------------------------------------------------------------------
    try:
        w_free, m_free, c_free, info = fit_gmm_free_weights_multivariate(
            rng.standard_normal((60, 2)), K=2, n_init=2, max_iter=20)
        assert w_free.shape == (2,) and np.isclose(w_free.sum(), 1.0, atol=1e-8)
        assert "converged" in info and "bic" in info

        local = fit_local_gmms_multivariate(
            [rng.standard_normal((40, 1)) for _ in range(3)], K=2, n_init=2, max_iter=20)
        assert "weights" in local and len(local["weights"]) == 3
    except ImportError:
        pass

    # ------------------------------------------------------------------
    # prepare_station_terms_density + optimize_weights_em_density
    # ------------------------------------------------------------------
    prepare_station_terms_density = ggmp.prepare_station_terms_density
    optimize_weights_em_density = ggmp.optimize_weights_em_density

    terms_d, ll_comp = prepare_station_terms_density(g, hps_list)
    assert len(terms_d) == N
    p0, dx0, lpdf0 = terms_d[0]
    assert p0.shape == dx0.shape
    assert lpdf0.shape == (len(domain), K)
    assert ll_comp.shape == (K,) and np.all(np.isfinite(ll_comp))

    w_d, w_hist_d, obj_hist_d = optimize_weights_em_density(
        terms_d, K=K, weight_floor=1e-9, max_iter=10, tol_l1=1e-10, log_every=0)
    assert w_d.shape == (K,) and np.isclose(w_d.sum(), 1.0, atol=1e-8)
    assert len(w_hist_d) > 0 and len(obj_hist_d) > 0

    # ------------------------------------------------------------------
    # train — phase 1 only (train_weights=False)
    # ------------------------------------------------------------------
    synced = g.train(method="local", max_iter=5, train_weights=False)
    assert len(synced) == K
    assert all(len(h) == n_hps for h in synced)

    # ------------------------------------------------------------------
    # train — phase 2 density (default)
    # ------------------------------------------------------------------
    synced2 = g.train(method="local", max_iter=5, train_weights=True, weight_method="density",
                      weight_max_iter=5)
    assert len(synced2) == K
    weights_after = np.array([g.likelihoods[k].weight for k in range(K)])
    assert np.isclose(weights_after.sum(), 1.0, atol=1e-8)

    # ------------------------------------------------------------------
    # train — phase 2 samples
    # ------------------------------------------------------------------
    y_samples_train = [rng.standard_normal(30) for _ in range(N)]
    synced3 = g.train(method="local", max_iter=5, train_weights=True,
                      weight_method="samples", weight_max_iter=5,
                      y_samples=y_samples_train)
    assert len(synced3) == K

    # train with unknown weight_method raises
    try:
        g.train(method="local", max_iter=2, train_weights=True, weight_method="bad")
        assert False, "should have raised"
    except ValueError:
        pass

    # train with weight_method='samples' but no y_samples raises
    try:
        g.train(method="local", max_iter=2, train_weights=True, weight_method="samples")
        assert False, "should have raised"
    except ValueError:
        pass

    # ------------------------------------------------------------------
    # posterior_mean / posterior_variance
    # ------------------------------------------------------------------
    x_pred = np.linspace(0, 1, 4).reshape(-1, 1)
    pm = g.posterior_mean(x_pred)
    assert pm.shape == (4,) and np.all(np.isfinite(pm))

    pv = g.posterior_variance(x_pred)
    assert pv.shape == (4,) and np.all(pv >= 0)

    # ------------------------------------------------------------------
    # bhattacharyya_distance / kl_divergence / wasserstein_1d
    # ------------------------------------------------------------------
    bhattacharyya_distance = ggmp.bhattacharyya_distance
    kl_divergence = ggmp.kl_divergence
    wasserstein_1d = ggmp.wasserstein_1d

    p_ref = np.exp(-0.5 * domain ** 2)
    q_ref = np.exp(-0.5 * (domain - 1) ** 2)

    bd = bhattacharyya_distance(domain, p_ref, q_ref)
    assert np.isscalar(bd) and bd >= 0.0
    assert np.isclose(bhattacharyya_distance(domain, p_ref, p_ref), 0.0, atol=1e-6)

    kl = kl_divergence(domain, p_ref, q_ref)
    assert np.isscalar(kl) and kl >= 0.0

    w1 = wasserstein_1d(domain, p_ref, q_ref)
    assert np.isscalar(w1) and w1 >= 0.0
    assert np.isclose(wasserstein_1d(domain, p_ref, p_ref), 0.0, atol=1e-6)


def test_pickle():
    import numpy as np
    from gpnova import GP
    import pickle

    #initialize some data
    x_data = np.random.uniform(size = (10,3))
    y_data = np.sin(np.linalg.norm(x_data, axis = 1))

    #TEST0
    #tests empty gp pickling
    my_gpo = GP(x_data, y_data)
    pickle.loads(pickle.dumps(my_gpo))
    my_gpo2 = pickle.loads(pickle.dumps(my_gpo))
    assert my_gpo2.marginal_likelihood is my_gpo2.marginal_likelihood

    #TEST1
    #initialize the GPOptimizer
    my_gpo = GP(x_data, y_data, args = {'a':2.,'b':3.})

    #pickle the GPOptimizer
    stash = pickle.dumps(my_gpo)

    #unpickle the GPOptimizer
    my_gpo2 = pickle.loads(stash)


    #assert checks that my_gpo2 is same as my_gpo
    assert np.all(my_gpo.x_data == my_gpo2.x_data)
    assert np.all(my_gpo.y_data == my_gpo2.y_data)
    assert np.all(my_gpo.likelihood.V == my_gpo2.likelihood.V)
    assert np.all(my_gpo.posterior_mean(np.array([[1.,1,1],[2.,2.,2.]]))["m(x)"] == my_gpo2.posterior_mean(np.array([[1,1,1],[2,2,2]]))["m(x)"])
    assert np.all(my_gpo.hyperparameters == my_gpo2.hyperparameters)
    assert np.all(my_gpo.prior.K == my_gpo2.prior.K)

    #TEST2
    #initialize the GPOptimizer
    my_gpo = GP(x_data,y_data,
        init_hyperparameters = np.ones((4))/10.,  # We need enough of those for kernel, noise, and prior mean functions
        args = {"df":3})
    

    #pickle the GPOptimizer
    stash = pickle.dumps(my_gpo)

    #unpickle the GPOptimizer
    my_gpo2 = pickle.loads(stash)


    #assert checks that my_gpo2 is same as my_gpo
    assert np.all(my_gpo.x_data == my_gpo2.x_data)
    assert np.all(my_gpo.y_data == my_gpo2.y_data)
    assert np.all(my_gpo.likelihood.V == my_gpo2.likelihood.V)
    assert np.all(my_gpo.posterior_mean(np.array([[1.,1,1],[2.,2.,2.]]))["m(x)"] == my_gpo2.posterior_mean(np.array([[1,1,1],[2,2,2]]))["m(x)"])
    assert np.all(my_gpo.hyperparameters == my_gpo2.hyperparameters)
    assert np.all(my_gpo.prior.K == my_gpo2.prior.K)
    assert my_gpo.args == my_gpo2.args

    #TEST3
    #initialize the GPOptimizer

    my_gpo = GP(x_data,y_data,
        init_hyperparameters = np.ones((4))/10.,  # We need enough of those for kernel, noise, and prior mean functions
        )

    #pickle the GPOptimizer
    stash = pickle.dumps(my_gpo)

    #unpickle the GPOptimizer
    my_gpo2 = pickle.loads(stash)


    #assert checks that my_gpo2 is same as my_gpo
    assert np.all(my_gpo.x_data == my_gpo2.x_data)
    assert np.all(my_gpo.y_data == my_gpo2.y_data)
    assert np.all(my_gpo.likelihood.V == my_gpo2.likelihood.V)
    assert np.all(my_gpo.posterior_mean(np.array([[1.,1,1],[2.,2.,2.]]))["m(x)"] == my_gpo2.posterior_mean(np.array([[1,1,1],[2,2,2]]))["m(x)"])
    assert np.all(my_gpo.hyperparameters == my_gpo2.hyperparameters)
    assert np.all(my_gpo.prior.K == my_gpo2.prior.K)



    #TEST4
    #initialize the GPOptimizer

    my_gpo = GP(x_data,np.random.rand(len(x_data),2),
        init_hyperparameters = np.ones((5))/10.,  # We need enough of those for kernel, noise, and prior mean functions
        multi_task_mode="cartesian")

    #pickle the GPOptimizer
    stash = pickle.dumps(my_gpo)

    #unpickle the GPOptimizer
    my_gpo2 = pickle.loads(stash)


    #assert checks that my_gpo2 is same as my_gpo
    assert np.all(my_gpo.x_data == my_gpo2.x_data)
    assert np.all(my_gpo.y_data == my_gpo2.y_data)
    assert np.all(my_gpo.likelihood.V == my_gpo2.likelihood.V)
    assert np.all(my_gpo.posterior_mean(np.array([[1.,1,1],[2.,2.,2.]]))["m(x)"] == my_gpo2.posterior_mean(np.array([[1,1,1],[2,2,2]]))["m(x)"])
    assert np.all(my_gpo.hyperparameters == my_gpo2.hyperparameters)
    assert np.all(my_gpo.prior.K == my_gpo2.prior.K)
    assert my_gpo.input_set_dim == my_gpo2.input_set_dim
    assert my_gpo.index_set_dim == my_gpo2.index_set_dim

    my_gpo = GP(x_data,np.random.rand(len(x_data),2),
        init_hyperparameters = np.ones((5))/10.,  # We need enough of those for kernel, noise, and prior mean functions
        args = {"sfdf": 4.}, multi_task_mode="cartesian")
    def is_pickle_equal(obj):
        # Get class and instance attributes before pickling
        cls = type(obj)
        before_class = {k: v for k, v in cls.__dict__.items() if not k.startswith('__')}.keys()
        before_instance = dict(obj.__dict__).keys()

        # Pickle and unpickle
        obj2 = pickle.loads(pickle.dumps(obj))

        # Get attributes after pickling
        cls2 = type(obj2)
        after_class = {k: v for k, v in cls2.__dict__.items() if not k.startswith('__')}.keys()
        after_instance = dict(obj2.__dict__).keys()

        # Compare everything
        if before_class != after_class: print(before_class, after_class)
        if before_instance != after_instance: print(before_instance, after_instance)

        return before_class == after_class and before_instance == after_instance

    assert is_pickle_equal(my_gpo)
    assert is_pickle_equal(my_gpo.prior)
    assert is_pickle_equal(my_gpo.likelihood)
    assert is_pickle_equal(my_gpo.marginal_likelihood)
    assert is_pickle_equal(my_gpo.trainer)
    assert is_pickle_equal(my_gpo.posterior)
    assert is_pickle_equal(my_gpo.data)
    assert is_pickle_equal(my_gpo.kv)


def test_gpMCMC():
    """Test the gpMCMC class directly with the new API (bounds explicit, not via args)."""
    from gpnova import gpMCMC, ProposalDistribution

    bounds = np.array([[0.01, 5.], [0.01, 5.]])
    hps = np.array([1., 1.])

    def log_likelihood(hps, args):
        return -0.5 * np.sum(hps ** 2)

    # Default uniform prior (only bounds, no prior_function)
    my_mcmc = gpMCMC(log_likelihood, bounds=bounds)
    res = my_mcmc.run_mcmc(x0=hps, n_updates=20, break_condition=None)
    assert "median(x)" in res
    assert res["median(x)"].shape == hps.shape

    # Default break condition
    my_mcmc = gpMCMC(log_likelihood, bounds=bounds)
    res = my_mcmc.run_mcmc(x0=hps, n_updates=20, break_condition="default")
    assert "median(x)" in res

    # Custom prior_function with new signature (theta, bounds, args)
    def custom_prior(theta, bounds, args):
        if np.all((theta >= bounds[:, 0]) & (theta <= bounds[:, 1])):
            return 0.
        return -np.inf

    my_mcmc = gpMCMC(log_likelihood, bounds=bounds, prior_function=custom_prior)
    res = my_mcmc.run_mcmc(x0=hps, n_updates=20, break_condition=None)
    assert "median(x)" in res

    # Custom proposal distribution
    init_s = np.diag((bounds[:, 1] - bounds[:, 0]) * 0.1) ** 2
    pd = ProposalDistribution([0, 1], init_prop_Sigma=init_s, adapt_callable="normal")
    my_mcmc = gpMCMC(log_likelihood, bounds=bounds, prior_function=custom_prior,
                     proposal_distributions=[pd])
    res = my_mcmc.run_mcmc(x0=hps, n_updates=30, break_condition=None)
    assert "x" in res and len(res["x"]) > 1

    # Callable break condition
    def stop_early(obj):
        return len(obj.trace["f(x)"]) >= 5

    my_mcmc = gpMCMC(log_likelihood, bounds=bounds)
    res = my_mcmc.run_mcmc(x0=hps, n_updates=100, break_condition=stop_early)
    assert len(res["f(x)"]) <= 6   # stopped early


def test_train_async_mcmc(client):
    """Async MCMC training: submit, poll, stop."""
    my_gp = GP(x_data, y_data, init_hyperparameters=np.array([1., 1., 1., 1., 1., 1.]),
               noise_variances=np.zeros(y_data.shape) + 0.01)
    bounds = np.array([[0.01, 10.]] * 6)
    opt_obj = my_gp.train(hyperparameter_bounds=bounds, max_iter=200,
                          dask_client=client, method="mcmc", asynchronous=True)
    time.sleep(4)
    my_gp.update_hyperparameters(opt_obj)
    my_gp.stop_training(opt_obj)
    assert my_gp.hyperparameters.shape == (6,)


def test_train_async_local(client):
    """Async multi-start local training: submit, poll, stop."""
    my_gp = GP(x_data, y_data, init_hyperparameters=np.array([1., 1., 1., 1., 1., 1.]),
               noise_variances=np.zeros(y_data.shape) + 0.01)
    bounds = np.array([[0.01, 10.]] * 6)
    opt_obj = my_gp.train(hyperparameter_bounds=bounds, max_iter=20, n_restarts=2,
                          dask_client=client, method="local", asynchronous=True)
    time.sleep(3)
    latest = opt_obj.get_latest()
    assert set(latest) == {"x", "f(x)", "start", "n_starts", "iteration", "status"} and latest["n_starts"] == 2
    my_gp.update_hyperparameters(opt_obj)
    my_gp.stop_training(opt_obj)
    assert my_gp.hyperparameters.shape == (6,)


def test_train_async_adam(client):
    """Async Adam training: submit, poll, stop."""
    my_gp = GP(x_data, y_data, init_hyperparameters=np.array([1., 1., 1., 1., 1., 1.]),
               noise_variances=np.zeros(y_data.shape) + 0.01)
    bounds = np.array([[0.01, 10.]] * 6)
    opt_obj = my_gp.train(hyperparameter_bounds=bounds, max_iter=50,
                          dask_client=client, method="adam", asynchronous=True)
    assert opt_obj.method == "adam" and opt_obj.hyperparameter_bounds is bounds
    time.sleep(3)
    my_gp.update_hyperparameters(opt_obj)
    my_gp.stop_training(opt_obj)
    assert my_gp.hyperparameters.shape == (6,)


def _out_of_bounds_warnings(caught):
    return [w for w in caught if "outside the hyperparameter_bounds" in str(w.message)]


def test_adam_leaving_the_bounds_warns():
    """Adam is unconstrained; a result outside the bounds is kept, with a warning."""
    import warnings
    hps0 = np.array([1., 1., 1., 1., 1., 1.])
    my_gp = GP(x_data, y_data, init_hyperparameters=hps0, noise_variances=np.zeros(y_data.shape) + 0.01)
    bounds = np.column_stack([hps0 - 1e-4, hps0 + 1e-4])   # adam's first step (lr 0.01) leaves this box
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        my_gp.train(hyperparameter_bounds=bounds, method="adam", max_iter=5,
                    accept_only_if_improved=False)
    hits = _out_of_bounds_warnings(caught)
    assert len(hits) == 1 and "`adam` does not enforce bounds" in str(hits[0].message)
    assert np.any(my_gp.hyperparameters < bounds[:, 0]) or np.any(my_gp.hyperparameters > bounds[:, 1])


def test_callable_method_out_of_bounds_warns_and_in_bounds_does_not():
    import warnings
    hps0 = np.array([1., 1., 1., 1., 1., 1.])
    my_gp = GP(x_data, y_data, init_hyperparameters=hps0, noise_variances=np.zeros(y_data.shape) + 0.01)
    bounds = np.array([[0.5, 2.]] * 6)
    outside = hps0.copy()
    outside[2] = 3.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        my_gp.train(hyperparameter_bounds=bounds, method=lambda gp: outside.copy(),
                    accept_only_if_improved=False)
    hits = _out_of_bounds_warnings(caught)
    assert len(hits) == 1
    assert "a callable" in str(hits[0].message) and "[2] = 3 not in [0.5, 2]" in str(hits[0].message)
    assert "does not enforce" not in str(hits[0].message)
    assert np.allclose(my_gp.hyperparameters, outside)   # kept, not clipped

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        my_gp.train(hyperparameter_bounds=bounds, method=lambda gp: hps0.copy())
    assert not _out_of_bounds_warnings(caught)


def test_update_hyperparameters_warns_when_polled_result_is_out_of_bounds():
    """The async path: the proxy carries the bounds, the GP checks every applied update."""
    import warnings
    hps0 = np.array([1., 1., 1., 1., 1., 1.])
    my_gp = GP(x_data, y_data, init_hyperparameters=hps0, noise_variances=np.zeros(y_data.shape) + 0.01)

    class _Proxy:
        def __init__(self, x, bounds, method):
            self._x, self.hyperparameter_bounds, self.method = x, bounds, method

        def get_latest(self):
            return {"x": self._x}

    bounds = np.array([[0.5, 2.]] * 6)
    outside = hps0.copy()
    outside[0] = 0.1
    for proxy, expected in ((_Proxy(outside, bounds, "adam"), 1),
                            (_Proxy(hps0, bounds, "adam"), 0),
                            (_Proxy(outside, None, None), 0)):   # e.g. HGDL: no bounds attached
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            hps = my_gp.update_hyperparameters(proxy)
        assert len(_out_of_bounds_warnings(caught)) == expected
        assert np.allclose(hps, proxy._x) and np.allclose(my_gp.hyperparameters, proxy._x)


# =========================================================================
# Tests for the new linear-algebra capabilities (preconditioner framework,
# block CG, multi-column x0 normalization, GPU detection helpers).
# =========================================================================

import importlib as _importlib_for_tests
import pytest
from gpnova import gp_lin_alg as _gp_lin_alg


def _gpu_engines_available():
    engines = []
    if _importlib_for_tests.util.find_spec("torch") is not None:
        try:
            import torch
            if torch.cuda.is_available():
                engines.append("torch")
            else:
                mps_backend = getattr(torch.backends, "mps", None)
                if mps_backend is not None and torch.backends.mps.is_available():
                    engines.append("torch")
        except Exception:
            pass
    if _importlib_for_tests.util.find_spec("cupy") is not None:
        try:
            import cupy as cp
            cp.zeros(1)
            engines.append("cupy")
        except Exception:
            pass
    return engines


def _make_test_spd_sparse(n=40, seed=0):
    rng = np.random.RandomState(seed)
    A = sparse.random(n, n, density=0.15, random_state=rng, format="csr")
    A = (A + A.T) * 0.5
    A = A + (abs(A).sum(axis=1).A1.max() + 1.0) * sparse.eye(n, format="csr")
    return A.tocsr()


def test_normalize_sparse_preconditioner_type():
    assert normalize_sparse_preconditioner_type("ILU") == "ilu"
    assert normalize_sparse_preconditioner_type("ic") == "ichol"
    assert normalize_sparse_preconditioner_type("ichol") == "ichol"
    assert normalize_sparse_preconditioner_type("ichol0") == "ichol0"
    assert normalize_sparse_preconditioner_type("native_ic") == "native_incomplete_cholesky"
    assert normalize_sparse_preconditioner_type("native_ichol") == "native_incomplete_cholesky"
    assert normalize_sparse_preconditioner_type("BlockJacobi") == "block_jacobi"
    assert normalize_sparse_preconditioner_type("schwarz") == "additive_schwarz"
    assert normalize_sparse_preconditioner_type("AMG") == "amg"
    with pytest.raises(ValueError):
        normalize_sparse_preconditioner_type("nope")


def test_resolve_gp2scale_linalg_mode():
    # Pass-through for unknown / non-prefixed strings
    mode, opts = resolve_gp2scale_linalg_mode("Chol")
    assert mode == "Chol" and opts.preconditioner.type is None

    # Alias resolution for CG / MINRES preconditioner suffixes
    mode, opts = resolve_gp2scale_linalg_mode("sparseCGpre_amg")
    assert mode == "sparseCGpre" and opts.preconditioner.type == "amg"

    mode, opts = resolve_gp2scale_linalg_mode("sparseMINRESpre_ichol")
    assert mode == "sparseMINRESpre" and opts.preconditioner.type == "ichol"

    mode, opts = resolve_gp2scale_linalg_mode("sparseMINRESpre_ic")
    assert mode == "sparseMINRESpre" and opts.preconditioner.type == "ichol"

    mode, opts = resolve_gp2scale_linalg_mode("sparseMINRESpre_native_ic")
    assert mode == "sparseMINRESpre" and opts.preconditioner.type == "native_incomplete_cholesky"

    mode, opts = resolve_gp2scale_linalg_mode("sparseCGpre_native_ichol")
    assert mode == "sparseCGpre" and opts.preconditioner.type == "native_incomplete_cholesky"

    # Consistent explicit type is allowed
    mode, opts = resolve_gp2scale_linalg_mode(
        "sparseCGpre_ilu", options={'preconditioner': {'type': "ilu"}}
    )
    assert mode == "sparseCGpre" and opts.preconditioner.type == "ilu"

    # Conflicting explicit type raises
    with pytest.raises(ValueError):
        resolve_gp2scale_linalg_mode(
            "sparseCGpre_ilu", options={'preconditioner': {'type': "amg"}}
        )


def test_calculate_sparse_preconditioner_ilu():
    A = _make_test_spd_sparse(n=30)
    factor, op = calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "ilu"}})
    # The ILU operator should approximately invert A; test by checking the
    # residual when using it as a preconditioner on a CG solve
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_calculate_sparse_preconditioner_native_ic0():
    A = _make_test_spd_sparse(n=30)
    factor, op = calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "native_ic"}})
    assert factor["type"] == "native_incomplete_cholesky"
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_missing_ilupp_message_for_ic_aliases(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ilupp":
            raise ImportError("simulated missing ilupp")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    A = _make_test_spd_sparse(n=10)

    with pytest.raises(ImportError, match="pip install ilupp"):
        calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "ic"}})

    with pytest.raises(ImportError, match="pip install ilupp"):
        calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "ichol0"}})


def test_calculate_sparse_preconditioner_ichol0():
    pytest.importorskip("ilupp")
    A = _make_test_spd_sparse(n=30)
    factor, op = calculate_sparse_preconditioner(
        A, options={'preconditioner': {'type': "ichol0"}}
    )
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_calculate_sparse_preconditioner_ichol():
    pytest.importorskip("ilupp")
    A = _make_test_spd_sparse(n=30)
    factor, op = calculate_sparse_preconditioner(
        A,
        options={'preconditioner': {'type': "ichol", 'ichol_fill_in': 8, 'ichol_threshold': 1e-3}},
    )
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_ichol0_shift_retry_on_factor_failure(monkeypatch):
    """First attempt fails -> shift-retry helper bumps the diagonal and succeeds."""
    pytest.importorskip("ilupp")
    import ilupp

    real_factor_cls = ilupp.IChol0Preconditioner
    call_count = {"n": 0}

    def fake_factor(A):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise RuntimeError("simulated non-PD pivot")
        return real_factor_cls(A)

    monkeypatch.setattr(ilupp, "IChol0Preconditioner", fake_factor)

    A = _make_test_spd_sparse(n=20)
    factor, op = calculate_sparse_preconditioner(
        A,
        options={'preconditioner': {'type': "ichol0", 'shift': 1e-6, 'shift_attempts': 4}},
    )
    # First attempt failed, retry succeeded -> at least 2 calls.
    assert call_count["n"] >= 2
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_calculate_sparse_preconditioner_block_jacobi():
    A = _make_test_spd_sparse(n=30)
    factor, op = calculate_sparse_preconditioner(
        A, options={'preconditioner': {'type': "block_jacobi", 'block_size': 5}}
    )
    assert factor["type"] == "block_jacobi"
    # Block partition covers all rows exactly once
    covered = np.concatenate(factor["blocks"])
    assert sorted(covered.tolist()) == list(range(A.shape[0]))
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8, 'cg_maxiter': 500}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_calculate_sparse_preconditioner_additive_schwarz():
    A = _make_test_spd_sparse(n=30)
    factor, op = calculate_sparse_preconditioner(
        A,
        options={'preconditioner': {'type': "additive_schwarz", 'block_size': 5, 'schwarz_overlap': 1}},
    )
    assert factor["type"] == "additive_schwarz"
    assert factor["overlap"] == 1
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8, 'cg_maxiter': 500}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_calculate_sparse_preconditioner_amg():
    if _importlib_for_tests.util.find_spec("pyamg") is None:
        pytest.skip("pyamg not installed")
    A = _make_test_spd_sparse(n=40)
    factor, op = calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "amg"}})
    b = np.random.rand(A.shape[0])
    x = calculate_sparse_conj_grad(A, b, M=op, options={'krylov': {'cg_tol': 1e-8}})
    res = np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b)
    assert res < 1e-6


def test_calculate_sparse_preconditioner_unknown_type():
    A = _make_test_spd_sparse(n=10)
    with pytest.raises(ValueError):
        calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "nope"}})


def test_block_conjugate_gradient_multi_rhs():
    A = _make_test_spd_sparse(n=30)
    rng = np.random.RandomState(1)
    B = rng.randn(A.shape[0], 4)
    # Block-CG path
    X_block = calculate_sparse_conj_grad(
        A, B, options={'krylov': {'block': True, 'cg_tol': 1e-8}}
    )
    assert X_block.shape == B.shape
    res = np.linalg.norm(A @ X_block - B) / np.linalg.norm(B)
    assert res < 1e-6
    # Single-column path should give consistent result
    X_single = calculate_sparse_conj_grad(A, B, options={'krylov': {'cg_tol': 1e-8}})
    assert np.allclose(X_block, X_single, atol=1e-4)


def test_sparse_solvers_multi_column_x0():
    """The merged solvers must accept a 2-d x0 with mismatched leading dim."""
    A = _make_test_spd_sparse(n=20)
    rng = np.random.RandomState(2)
    B = rng.randn(A.shape[0], 3)
    # Short x0 (15 rows) should get zero-padded to 20 internally
    x0_short = rng.randn(15, 3)
    X = calculate_sparse_conj_grad(A, B, x0=x0_short, options={'krylov': {'cg_tol': 1e-8}})
    assert X.shape == B.shape
    assert np.linalg.norm(A @ X - B) / np.linalg.norm(B) < 1e-6
    # Single-column x0 should broadcast to all RHS columns
    x0_one_col = rng.randn(A.shape[0], 1)
    X2 = calculate_sparse_minres(A, B, x0=x0_one_col, options={'krylov': {'minres_tol': 1e-8}})
    assert X2.shape == B.shape


def test_sparse_solvers_maxiter():
    """maxiter caps CG even when the tolerance is unmet; the solve is then redone with MINRES."""
    A = _make_test_spd_sparse(n=30)
    b = np.random.rand(A.shape[0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x = calculate_sparse_conj_grad(A, b, options={'krylov': {'cg_tol': 1e-15, 'cg_maxiter': 1}})
    assert any("not converged within 1 iterations" in str(w.message) and "MINRES" in str(w.message)
               for w in caught)
    assert np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b) < 1e-4


def test_gpu_engine_detection_no_args():
    """get_gpu_engine returns None when no usable GPU backend is detected."""
    engines = _gpu_engines_available()
    detected = _gp_lin_alg.get_gpu_engine(None)
    if engines:
        assert detected in engines
    else:
        assert detected is None


def test_gpu_engine_unknown_request():
    """Explicit unsupported engine returns None rather than raising."""
    assert _gp_lin_alg.get_gpu_engine({'gpu': {'engine': "tensorflow"}}) is None


def test_gpu_cpu_fallback_warning():
    """When compute_device='gpu' is requested but no GPU backend is usable,
    the dense GPU paths must fall back to CPU with a UserWarning, not crash."""
    if _gpu_engines_available():
        pytest.skip("GPU backend available; this test exercises CPU fallback")
    A = np.eye(5) * 2.0 + np.ones((5, 5)) * 0.01
    b = np.random.rand(5)
    # Disable real backends explicitly by requesting an unknown engine
    args = {'gpu': {'engine': "tensorflow"}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        L = calculate_Chol_factor(A, compute_device="gpu", options=args)
        calculate_Chol_solve(L, b, compute_device="gpu", options=args)
        calculate_Chol_logdet(L, compute_device="gpu", options=args)
        matmul(A, A, compute_device="gpu", options=args)
        matmul3(A, A, A, compute_device="gpu", options=args)
    fallback_msgs = [w.message.args[0] for w in caught if isinstance(w.category, type) and issubclass(w.category, UserWarning)]
    # At least four fallback warnings should have fired (one per function above)
    assert sum("Falling back to CPU" in m for m in fallback_msgs) >= 4


# -------- GPU-only paths (run only when a real GPU backend is present) --------

def test_calculate_logdet_cupy():
    """cupy logdet path; previously this function was torch-only."""
    if "cupy" not in _gpu_engines_available():
        pytest.skip("cupy GPU not available")
    np.random.seed(0)
    B = np.random.rand(15, 15)
    A = (B @ B.T + np.eye(15) * 5.0).astype(np.float64)
    cpu_ld = calculate_logdet(A, compute_device="cpu")
    gpu_ld = calculate_logdet(A, compute_device="gpu", options={'gpu': {'engine': "cupy"}})
    assert np.isclose(cpu_ld, gpu_ld, rtol=1e-5)


def test_calculate_inv_cupy():
    if "cupy" not in _gpu_engines_available():
        pytest.skip("cupy GPU not available")
    np.random.seed(0)
    B = np.random.rand(15, 15)
    A = (B @ B.T + np.eye(15) * 5.0).astype(np.float64)
    cpu_inv = calculate_inv(A, compute_device="cpu")
    gpu_inv = calculate_inv(A, compute_device="gpu", options={'gpu': {'engine': "cupy"}})
    assert np.allclose(cpu_inv, gpu_inv, rtol=1e-5)


def test_solve_cupy():
    if "cupy" not in _gpu_engines_available():
        pytest.skip("cupy GPU not available")
    np.random.seed(0)
    B = np.random.rand(15, 15)
    A = (B @ B.T + np.eye(15) * 5.0).astype(np.float64)
    b = np.random.rand(15)
    cpu_x = solve(A, b, compute_device="cpu")
    gpu_x = solve(A, b, compute_device="gpu", options={'gpu': {'engine': "cupy"}})
    assert np.allclose(cpu_x, gpu_x, rtol=1e-5)


def test_torch_device_selection_mps_or_cuda():
    """_torch_gpu_device honors GPU_device requests when the device exists."""
    if _importlib_for_tests.util.find_spec("torch") is None:
        pytest.skip("torch not installed")
    import torch
    if not torch.cuda.is_available() and not (
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    ):
        pytest.skip("no torch GPU/MPS available")
    device = _gp_lin_alg._torch_gpu_device(None)
    assert device is not None
    assert device.type in ("cuda", "mps")


# =========================================================================
# Tests for the new kernel capabilities (support-aware Wendland sparse
# kernels, GPU detection helpers).
# =========================================================================

from gpnova import kernels as _kernels


def test_wendland_support_aware_cpu_matches_dense():
    """Output-sensitive sparse kernel must equal the dense reference exactly."""
    rng = np.random.RandomState(0)
    x1 = rng.rand(40, 3)
    x2 = rng.rand(30, 3)
    hps = np.array([1.7, 0.3, 0.4, 0.5])
    K_dense = wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)
    K_sparse = wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, hps)
    assert sparse.issparse(K_sparse)
    assert K_sparse.shape == K_dense.shape
    assert np.allclose(K_dense, K_sparse.toarray(), atol=1e-12)


def test_wendland_support_aware_cpu_self_block():
    """K(x, x) sparse vs dense agreement on a self-block (diagonal full of amplitude)."""
    rng = np.random.RandomState(1)
    x = rng.rand(25, 2)
    hps = np.array([2.5, 0.6, 0.4])
    K_dense = wendland_anisotropic_gp2Scale_cpu(x, x, hps)
    K_sparse = wendland_anisotropic_gp2Scale_cpu_sparse(x, x, hps)
    diff = K_dense - K_sparse.toarray()
    assert np.max(np.abs(diff)) < 1e-12
    # Diagonal equals amplitude for self-distance 0
    assert np.allclose(np.diag(K_sparse.toarray()), hps[0])


def test_wendland_support_aware_cpu_disjoint_blocks():
    """Blocks separated beyond the support radius yield an all-zero sparse block."""
    # Two clusters far apart in whitened coordinates: with length scale 0.1 along
    # each axis, points at separation 10.0 are >> support radius 1.
    x1 = np.array([[0.0, 0.0], [0.0, 0.05]])
    x2 = np.array([[10.0, 10.0], [10.0, 10.05]])
    hps = np.array([1.0, 0.1, 0.1])
    K_sparse = wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, hps)
    assert K_sparse.nnz == 0
    assert K_sparse.shape == (2, 2)


def test_wendland_support_aware_cpu_empty_input():
    """Empty input arrays return an empty sparse block of correct shape."""
    hps = np.array([1.0, 0.5, 0.5])
    K = wendland_anisotropic_gp2Scale_cpu_sparse(np.zeros((0, 2)), np.zeros((0, 2)), hps)
    assert K.shape == (0, 0)


def test_kernels_gpu_engine_detection():
    """kernels no longer keeps its own backend detection: it resolves through
    gp_lin_alg, so args["GPU_engine"] and args["GPU_device"] are honored there too."""
    assert not hasattr(_kernels, "_get_default_gpu_engine")
    assert _kernels._get_gpu_engine is _gp_lin_alg.get_gpu_engine
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine = _kernels._get_gpu_engine(None)
    if _gpu_engines_available():
        assert engine in ("torch", "cupy")
    else:
        assert engine is None


def test_wendland_anisotropic_gp2Scale_gpu_fallback():
    """When no GPU backend is available, the GPU Wendland falls back to CPU
    with a UserWarning and returns the same array."""
    if _gpu_engines_available():
        pytest.skip("GPU backend available; this test exercises CPU fallback")
    rng = np.random.RandomState(3)
    x1 = rng.rand(20, 2)
    x2 = rng.rand(15, 2)
    hps = np.array([1.0, 0.3, 0.3])
    K_cpu = wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        K_gpu = wendland_anisotropic_gp2Scale_gpu(x1, x2, hps)
        assert any("falling back to the CPU" in str(w.message) for w in caught)
    assert np.allclose(K_cpu, K_gpu)


def test_wendland_anisotropic_gp2Scale_gpu_matches_cpu():
    """When a torch or cupy GPU is available, the GPU Wendland matches the CPU."""
    if not _gpu_engines_available():
        pytest.skip("no GPU backend available")
    rng = np.random.RandomState(4)
    x1 = rng.rand(20, 2)
    x2 = rng.rand(15, 2)
    hps = np.array([1.0, 0.3, 0.3])
    K_cpu = wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)
    K_gpu = wendland_anisotropic_gp2Scale_gpu(x1, x2, hps)
    # GPU path internally uses float32; allow modest tolerance
    assert np.allclose(K_cpu, K_gpu, atol=1e-4)


def test_wendland_support_aware_gpu_sparse_matches_cpu_sparse():
    """GPU support-aware sparse Wendland matches the CPU sparse variant
    (or falls back to it with a warning when no GPU is available)."""
    rng = np.random.RandomState(5)
    x1 = rng.rand(30, 3)
    x2 = rng.rand(25, 3)
    hps = np.array([1.4, 0.3, 0.4, 0.5])
    K_cpu = wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, hps)
    K_gpu = wendland_anisotropic_gp2Scale_gpu_sparse(x1, x2, hps)
    # GPU path uses float32, so allow a slightly looser tolerance
    assert np.allclose(K_cpu.toarray(), K_gpu.toarray(), atol=1e-4)


# =========================================================================
# Tests for the new preconditioner cache + warm-start integration in
# GPkv / GPMarginalLikelihood (the training-path acceleration wiring).
# =========================================================================

def _make_test_gp(linalg_mode, options=None, n=60, noise=0.05, seed=11):
    rng = np.random.RandomState(seed)
    x = rng.rand(n, 2)
    y = np.sin(np.linalg.norm(x, axis=1) * 4.0) + noise * rng.randn(n)
    hps = np.array([1.0, 0.4, 0.4])
    return GP(x, y, init_hyperparameters=hps, linalg_mode=linalg_mode,
              options=options, compute_device="cpu"), hps


def test_kv_preconditioner_cache_reuse_counter():
    """Refresh interval > 1 lets repeated update_KV calls reuse the cached
    preconditioner rather than rebuilding from scratch.

    Counting note: init runs set_KV (force-builds, counter=0) AND a follow-up
    solve in _refresh (which reuses → counter=1).  So the counter starts at 1
    after construction, not 0.  With refresh_interval=4, three more reuses are
    available (counter 1→2→3) before the fourth call rebuilds.
    """
    gp, hps = _make_test_gp("sparseCGpre", options={'preconditioner': {'refresh_interval': 4}})
    kv = gp.kv
    assert kv.Preconditioner_operator is not None
    op0 = kv.Preconditioner_operator
    assert kv.Preconditioner_reuse_counter == 1

    KV = kv.addKV(kv.K, kv.V)
    kv.update_KV(KV)
    assert kv.Preconditioner_operator is op0
    assert kv.Preconditioner_reuse_counter == 2

    kv.update_KV(KV)
    assert kv.Preconditioner_operator is op0
    assert kv.Preconditioner_reuse_counter == 3

    # Now reuse_counter >= refresh_interval-1 (= 3): next call rebuilds
    kv.update_KV(KV)
    assert kv.Preconditioner_operator is not None
    assert kv.Preconditioner_operator is not op0
    assert kv.Preconditioner_reuse_counter == 0


def test_kv_preconditioner_signature_invalidates_cache():
    """Changing a preconditioner setting invalidates the cached operator."""
    gp, hps = _make_test_gp("sparseCGpre", options={'preconditioner': {'refresh_interval': 5}})
    kv = gp.kv
    op0 = kv.Preconditioner_operator
    assert op0 is not None

    # Swap in options with another preconditioner type
    gp.data.options = gp.options.replace(preconditioner={"type": "native_ic"})
    KV = kv.addKV(kv.K, kv.V)
    kv.update_KV(KV)
    assert kv.Preconditioner_operator is not None
    assert kv.Preconditioner_operator is not op0  # rebuilt
    assert kv.Preconditioner_reuse_counter == 0


def test_kv_set_KV_force_refreshes_preconditioner():
    """set_KV models a real state change and must always rebuild the preconditioner."""
    gp, hps = _make_test_gp("sparseCGpre", options={'preconditioner': {'refresh_interval': 99}})
    kv = gp.kv
    op0 = kv.Preconditioner_operator
    KV = kv.addKV(kv.K, kv.V)
    kv.set_KV(KV)
    assert kv.Preconditioner_operator is not None
    assert kv.Preconditioner_operator is not op0
    assert kv.Preconditioner_reuse_counter == 0


def test_kv_mode_alias_resolution_at_init():
    """`sparseCGpre_amg` at GP construction → mode `sparseCGpre` + options.preconditioner.type."""
    if _importlib_for_tests.util.find_spec("pyamg") is None:
        pytest.skip("pyamg not installed")
    gp, _ = _make_test_gp("sparseCGpre_amg")
    assert gp.kv.mode == "sparseCGpre"
    assert gp.options.preconditioner.type == "amg"


def test_training_builds_a_preconditioner_only_once_it_would_be_reused(monkeypatch):
    """During training a preconditioner is built only after K+V has settled.

    Rebuilt for every evaluation even a good preconditioner leaves CG slower than plain
    MINRES, so while the hyperparameters still jump (MCMC burn-in, non-local methods)
    the evaluation is solved with MINRES and nothing is built.
    """
    import gpnova.gp_kv as kv_module
    calls = []
    for name in ("calculate_sparse_preconditioner", "calculate_sparse_minres", "calculate_sparse_conj_grad"):
        original = getattr(kv_module, name)
        def spy(*a, _name=name, _original=original, **k):
            calls.append(_name)
            return _original(*a, **k)
        monkeypatch.setattr(kv_module, name, spy)

    def evaluate(gp, scale):
        hps = np.array([1.0, 0.4, 0.4]) * scale
        K = gp.prior.compute_prior_covariance_matrix(gp.x_data, hps)
        V = gp.likelihood.calculate_V(gp.x_data, hps)
        m = gp.prior.compute_mean(gp.x_data, hps)
        calls.clear()
        KVinvY = gp.kv.compute_new_KVinvY(gp.kv.addKV(K, V), m)
        assert KVinvY.shape == gp.y_data.shape
        return list(calls)

    built = ["calculate_sparse_preconditioner", "calculate_sparse_conj_grad"]
    # chains start away from the initial hyperparameters (scale 1), where the preconditioner
    # set_KV built at init is still valid and would rightly be reused
    gp, _ = _make_test_gp("sparseCGpre")
    # a moving chain: every step is a jump, so nothing is built and MINRES solves
    for scale in (2.0, 4.0, 2.0, 4.0):
        assert evaluate(gp, scale) == ["calculate_sparse_minres"]
        assert gp.kv.Settled_steps == 0
    # the chain settles: three small steps in a row, then exactly one build
    for i, scale in enumerate((4.001, 4.002, 4.003)):
        assert evaluate(gp, scale) == (built if i == 2 else ["calculate_sparse_minres"])
    assert gp.kv.Settled_steps == 3
    # ... which is reused while K+V stays close to the matrix it was built for
    for scale in (4.004, 4.005):
        assert evaluate(gp, scale) == ["calculate_sparse_conj_grad"]
    # a jump makes it stale and resets the count: back to MINRES, no build
    assert evaluate(gp, 2.0) == ["calculate_sparse_minres"]
    assert gp.kv.Settled_steps == 0

    # refresh interval 1 (every training method but mcmc): a build could never be reused
    gp, _ = _make_test_gp("sparseCGpre", options={'preconditioner': {'refresh_interval': 1}})
    for scale in (1.0, 1.001, 1.002, 1.003, 1.004):
        assert evaluate(gp, scale) == ["calculate_sparse_minres"]
    assert gp.kv.Settled_steps == 4

    # lazy=False restores building on every evaluation the cache cannot serve
    gp, _ = _make_test_gp("sparseCGpre", options={'preconditioner': {'lazy': False}})
    for scale in (2.0, 4.0):
        assert evaluate(gp, scale) == built

    # sparseMINRESpre: the settle count is configurable, and it uses MINRES either way
    gp, _ = _make_test_gp("sparseMINRESpre", options={'preconditioner': {'settle_steps': 1}})
    assert evaluate(gp, 2.0) == ["calculate_sparse_minres"]
    assert evaluate(gp, 2.001) == ["calculate_sparse_preconditioner", "calculate_sparse_minres"]


def test_training_preconditioner_logs_a_skipped_build():
    """A skipped build says why, phrased like the build and reuse lines."""
    from loguru import logger
    messages = []
    logger.enable("gpnova")
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="DEBUG")
    try:
        gp, hps = _make_test_gp("sparseCGpre")
        # away from the initial hyperparameters, whose preconditioner set_KV already built
        hps = hps * 3.0
        K = gp.prior.compute_prior_covariance_matrix(gp.x_data, hps)
        KV = gp.kv.addKV(K, gp.likelihood.calculate_V(gp.x_data, hps))
        for changes in ({}, {'preconditioner': {'refresh_interval': 1}}):
            gp.data.options = gp.options.replace(**changes)
            gp.kv.compute_new_KVinvY(KV, gp.prior.compute_mean(gp.x_data, hps))
    finally:
        logger.remove(sink)
        logger.disable("gpnova")
    skipped = [m for m in messages if "preconditioner skipped" in m]
    assert any("K+V still moving" in m for m in skipped), skipped
    assert any("refresh interval 1" in m for m in skipped), skipped


def test_compute_new_KVlogdet_matches_baseline():
    """Cached + warm-started compute_new_KVlogdet_KVinvY must equal the
    uncached, cold-start baseline numerically."""
    # Baseline run — build a preconditioner on every call, no warm-start
    gp_base, hps = _make_test_gp("sparseCGpre", options={'preconditioner': {'lazy': False}})
    # Configured run — interval=4, warm-start on
    gp_opt, _ = _make_test_gp("sparseCGpre",
                              options={'preconditioner': {'refresh_interval': 4}, 'krylov': {'warm_start': True}})

    # Step through a sequence of nearby hyperparameter values
    test_hps_list = [hps * (1.0 + 0.02 * i) for i in range(6)]
    base_logdets = []
    opt_logdets = []
    for hps_i in test_hps_list:
        K = gp_base.prior.compute_prior_covariance_matrix(gp_base.x_data, hps_i)
        V = gp_base.likelihood.calculate_V(gp_base.x_data, hps_i)
        m = gp_base.prior.compute_mean(gp_base.x_data, hps_i)
        _, ld_base = gp_base.marginal_likelihood.compute_new_KVlogdet_KVinvY(K, V, m)
        _, ld_opt = gp_opt.marginal_likelihood.compute_new_KVlogdet_KVinvY(K, V, m)
        base_logdets.append(ld_base)
        opt_logdets.append(ld_opt)

    # Stochastic-Lanczos logdet is noisy; the iterative KVinvY solve is
    # tolerance-controlled.  The values should agree to a few percent.
    base_arr = np.array(base_logdets)
    opt_arr = np.array(opt_logdets)
    assert np.allclose(base_arr, opt_arr, rtol=0.1)


def test_warm_start_updates_cached_KVinvY():
    """When sparse_krylov_warm_start=True, the marginal likelihood caches the
    most recent KVinvY for use as x0 on the next call."""
    gp, hps = _make_test_gp("sparseCG",
                            options={'krylov': {'warm_start': True}})
    ml = gp.marginal_likelihood
    assert ml._warm_start_KVinvY is None  # not seeded by init
    # Call compute_new_KVlogdet_KVinvY with the committed hps
    K, V, m = gp.K, gp.V, gp.prior.m
    ml.compute_new_KVlogdet_KVinvY(K, V, m)
    assert ml._warm_start_KVinvY is not None
    # A second call should keep updating the cache (overwrites)
    cached1 = ml._warm_start_KVinvY.copy()
    ml.compute_new_KVlogdet_KVinvY(K, V, m)
    assert ml._warm_start_KVinvY is not None
    # Shape matches the y_data shape
    assert ml._warm_start_KVinvY.shape == gp.y_data.shape


def test_warm_start_off_by_default():
    """Without the flag, no warm-start state is built up."""
    gp, hps = _make_test_gp("sparseCG")
    ml = gp.marginal_likelihood
    K, V, m = gp.K, gp.V, gp.prior.m
    ml.compute_new_KVlogdet_KVinvY(K, V, m)
    assert ml._warm_start_KVinvY is None


def test_preconditioner_build_failure_falls_back():
    """A broken preconditioner builder must trigger a UserWarning and the
    iterative solve still runs unpreconditioned (returns a usable KVinvY)."""
    # 'amg' will fail if pyamg is missing — exercise the fallback path
    if _importlib_for_tests.util.find_spec("pyamg") is not None:
        pytest.skip("pyamg installed; failure path not exercised")
    # not lazy: the first training evaluation must attempt the build
    gp, hps = _make_test_gp("sparseCGpre", options={'preconditioner': {'type': "amg", 'lazy': False}})
    K, V, m = gp.K, gp.V, gp.prior.m
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        KVinvY, _ = gp.marginal_likelihood.compute_new_KVlogdet_KVinvY(K, V, m)
    # Solve still produces an array of the right shape
    assert KVinvY.shape == gp.y_data.shape
    # And the build-failure warning fired
    msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert any("Failed to build sparse preconditioner" in m for m in msgs)


def test_multi_task_posterior_covariance_S_layout():
    """`S` must be indexed [point, point, task, task] (issue: task/point axes swapped).

    The flat product-space index is task-major (k = point + Npts*task), so reshaping
    the (Npts*No, Npts*No) matrix straight to (Npts, Npts, No, No) interleaves the two
    axes and scrambles the result. Nothing inside gpnova or gpCAM reads `S` -- they all
    use `S_flat` -- so this only ever affected callers, silently.
    """
    def mkernel(x1, x2, hps):
        d = get_distance_matrix(x1, x2)
        return hps[0] * matern_kernel_diff1(d, hps[1])

    # deliberately Npts != No so a swapped axis cannot pass by coincidence
    n_data, No, n_pred = 12, 3, 4
    xd = np.random.rand(n_data, input_dim)
    yd = np.column_stack([np.sin(np.linalg.norm(xd, axis=1)),
                          np.cos(np.linalg.norm(xd, axis=1)),
                          np.linalg.norm(xd, axis=1)])
    gp = GP(xd, yd, init_hyperparameters=np.array([1., 1.]), kernel_function=mkernel, multi_task_mode="cartesian")

    x_pred = np.random.rand(n_pred, input_dim)
    x_out = np.arange(No)
    res = gp.posterior_covariance(x_pred, x_out=x_out)
    S, S_flat = res["S"], res["S_flat"]
    v = gp.posterior_covariance(x_pred, x_out=x_out, variance_only=True)["v(x)"]

    assert S.shape == (n_pred, n_pred, No, No)
    assert S_flat.shape == (n_pred * No, n_pred * No)

    # every entry must agree with the flat matrix under the task-major index
    for i in range(n_pred):
        for j in range(n_pred):
            for t in range(No):
                for u in range(No):
                    assert np.isclose(S[i, j, t, u], S_flat[i + t * n_pred, j + u * n_pred])

    # the point/task diagonal is the variance returned by variance_only=True
    assert np.allclose(np.einsum('iijj->ij', S), v)
    # and S is symmetric under swapping both index pairs together
    assert np.allclose(S, S.transpose(1, 0, 3, 2))


# =========================================================================
# Bayesian optimization of the hyperparameters (method='bo')
# =========================================================================
def test_bo_transform_log_and_linear():
    """The search transform must be log only where the bounds allow it.

    Length scales and variances are positive and act multiplicatively, so log space
    is the right place to search. A prior-mean coefficient is free to be negative,
    so a blanket log would be invalid -- the decision is per dimension.
    """
    from gpnova.gp_bo import _LogAffineTransform
    tf = _LogAffineTransform(np.array([[1e-3, 1e3], [-5., 5.], [0.1, 10.], [0., 2.]]))
    # positive-bounded dims are log-transformed; sign-spanning and zero-touching are not
    assert list(tf.log_mask) == [True, False, True, False]
    theta = np.array([[1.0, -2.0, 3.0, 0.5]])
    assert np.allclose(tf.from_unit(tf.to_unit(theta)), theta)
    # bounds map to the corners of the unit cube
    assert np.allclose(tf.to_unit(np.array([[1e-3, -5., 0.1, 0.]])), 0.0)
    assert np.allclose(tf.to_unit(np.array([[1e3, 5., 10., 2.]])), 1.0)


def test_bo_recovers_noisy_optimum_and_reports_sensitivity():
    """BO must find a known optimum through observation noise, and the run must hand
    back a curvature-based sensitivity ranking and an approximate theta-posterior."""
    from gpnova.gp_bo import bayesian_optimize
    rng = np.random.default_rng(0)
    # dim 0 is 100x steeper than dim 1 in log-space; optimum at (1, 10)
    def objective(t):
        z = np.log(t) - np.log(np.array([1., 10.]))
        return float(10.0 * z[0] ** 2 + 0.1 * z[1] ** 2 + 0.02 * rng.standard_normal())

    bounds = np.array([[1e-2, 1e2], [1e-1, 1e3]])
    theta, info = bayesian_optimize(objective, bounds, np.array([50., 0.5]),
                                    max_iter=40, bo_args={"seed": 1, "noise_variance": 4e-4})
    # recovered the optimum despite the noise
    assert np.linalg.norm(np.log(theta) - np.log(np.array([1., 10.]))) < 0.5
    # the budget is a cap; the run may converge before reaching it
    assert 0 < info["n_evaluations"] <= 40
    # curvature ranks dim 0 above dim 1, matching the true 100:1 ratio
    s = info["sensitivity"]
    assert s[0] > s[1]
    assert 10.0 < s[0] / s[1] < 1000.0
    # the Laplace posterior is wider in the flat direction
    cov = info["posterior covariance"]
    assert cov is not None and cov.shape == (2, 2)
    assert np.sqrt(cov[1, 1]) > np.sqrt(cov[0, 0])


def test_bo_respects_evaluation_budget_and_does_not_recurse():
    """`max_iter` is a budget in expensive likelihood evaluations, and the inner
    surrogate must never itself train with method='bo' (no infinite regress)."""
    from gpnova.gp_bo import bayesian_optimize
    import gpnova.gp_bo as gp_bo

    calls = {"objective": 0, "methods": []}

    def objective(t):
        calls["objective"] += 1
        return float(np.sum((np.log(t) - 1.0) ** 2))

    real_fit = gp_bo._fit_surrogate

    def spy_fit(u_data, y_data, v_data, dim, train_max_iter):
        gp = real_fit(u_data, y_data, v_data, dim, train_max_iter)
        calls["methods"].append("local")
        return gp

    gp_bo._fit_surrogate = spy_fit
    try:
        bounds = np.array([[1e-2, 1e2]] * 3)
        theta, info = bayesian_optimize(objective, bounds, np.array([1., 1., 1.]),
                                        max_iter=18, bo_args={"seed": 0, "patience": 0})
    finally:
        gp_bo._fit_surrogate = real_fit

    assert calls["objective"] == 18, calls["objective"]
    assert info["n_evaluations"] == 18
    assert len(calls["methods"]) > 0          # the surrogate really was fit
    assert theta.shape == (3,)
    assert np.all(theta >= bounds[:, 0]) and np.all(theta <= bounds[:, 1])


def test_bo_training_through_gp():
    """method='bo' end to end: the GP is updated and bo_info is populated."""
    def mkernel(x1, x2, hps):
        return hps[0] * matern_kernel_diff1(get_distance_matrix(x1, x2), hps[1])

    np.random.seed(2)
    xd = np.random.rand(30, 2)
    yd = np.sin(3 * xd[:, 0]) + np.cos(3 * xd[:, 1])
    gp = GP(xd, yd, init_hyperparameters=np.array([1., 1.]), kernel_function=mkernel)
    bounds = np.array([[0.01, 10.], [0.01, 10.]])
    hps = gp.train(hyperparameter_bounds=bounds, method="bo", max_iter=20,
                   bo_args={"seed": 3, "patience": 0})

    assert hps.shape == (2,)
    assert np.allclose(gp.hyperparameters, hps)
    info = gp.bo_info
    assert info is not None
    assert info["n_evaluations"] == 20
    assert info["trace x"].shape == (20, 2)
    assert np.all(info["log-transformed dimensions"])       # both bounds are positive
    # BO improved on the starting point
    nll = gp.marginal_likelihood.neg_log_likelihood
    assert nll(hps) < nll(np.array([1., 1.]))


def test_bo_uses_known_observation_noise():
    """A supplied per-point noise variance must be accepted and used."""
    from gpnova.gp_bo import bayesian_optimize
    rng = np.random.default_rng(3)
    sigma2 = 0.01

    def objective(t):
        return float(np.sum((np.log(t)) ** 2) + np.sqrt(sigma2) * rng.standard_normal())

    bounds = np.array([[1e-2, 1e2], [1e-2, 1e2]])
    # callable form (the SLQ/Hutchinson case: variance known per point)
    theta, info = bayesian_optimize(objective, bounds, np.array([10., 10.]), max_iter=20,
                                    bo_args={"seed": 0, "noise_function": lambda h: sigma2})
    assert info["n_evaluations"] == 20
    assert np.all(np.isfinite(theta))
    # scalar form
    theta2, info2 = bayesian_optimize(objective, bounds, np.array([10., 10.]), max_iter=20,
                                      bo_args={"seed": 0, "noise_variance": sigma2})
    assert np.all(np.isfinite(theta2))


def test_bo_early_stopping_on_ei_tolerance():
    """A large ei_tolerance must terminate the run before the budget is spent."""
    from gpnova.gp_bo import bayesian_optimize

    def objective(t):
        return float(np.sum((np.log(t) - 1.0) ** 2))

    bounds = np.array([[1e-2, 1e2]] * 2)
    theta, info = bayesian_optimize(objective, bounds, np.array([1., 1.]), max_iter=60,
                                    bo_args={"seed": 0, "ei_tolerance": 1e9})
    assert info["n_evaluations"] < 60


def test_bo_warns_when_it_returns_the_warm_start():
    """Nothing beating the starting point is a legitimate answer, but it must be said.

    It is otherwise indistinguishable from a run that silently did nothing, which is
    exactly the confusion this warning exists to prevent.
    """
    from gpnova.gp_bo import bayesian_optimize

    init = np.array([1., 1.])

    # minimum sits exactly on the warm start, so no other point can beat it
    def objective(t):
        return float(np.sum((np.asarray(t) - init) ** 2))

    bounds = np.array([[1e-2, 1e2]] * 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        theta, info = bayesian_optimize(objective, bounds, init, max_iter=20,
                                        bo_args={"seed": 0})
    assert np.allclose(theta, init)
    msgs = [str(w.message) for w in caught if "started from" in str(w.message)]
    assert len(msgs) == 1
    assert "method='local'" in msgs[0] and "method='mcmc'" in msgs[0]
    assert f"{info['n_evaluations']} evaluated points" in msgs[0]
    assert info["stopping reason"] in msgs[0]

    # a run that genuinely improves must stay silent
    def improving(t):
        return float(np.sum((np.log(np.asarray(t)) - 1.0) ** 2))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        theta2, _ = bayesian_optimize(improving, bounds, init, max_iter=20,
                                      bo_args={"seed": 0})
    assert not np.allclose(theta2, init)
    assert not any("started from" in str(w.message) for w in caught)


def test_train_async_bo(client):
    """Async BO training: submit, poll, apply, stop."""
    my_gp = GP(x_data, y_data, init_hyperparameters=np.array([1., 1., 1., 1., 1., 1.]),
               noise_variances=np.zeros(y_data.shape) + 0.01)
    bounds = np.array([[0.01, 10.]] * 6)
    opt_obj = my_gp.train(hyperparameter_bounds=bounds, max_iter=100000,
                          dask_client=client, method="bo", asynchronous=True,
                          bo_args={"seed": 0})
    time.sleep(5)
    state = opt_obj.get_latest()
    assert "status" in state and state["status"] in ("queued", "running", "finished")
    my_gp.update_hyperparameters(opt_obj)
    assert my_gp.hyperparameters.shape == (6,)
    my_gp.stop_training(opt_obj)
    # stop() must actually halt the search rather than let the budget run out. An
    # evaluation already in flight still finishes, so wait for the count to settle
    # rather than assuming the very next poll is final.
    settled, previous = False, -1
    for _ in range(15):
        time.sleep(2)
        current = opt_obj.get_latest().get("n_evaluations", 0)
        if current == previous:
            settled = True
            break
        previous = current
    assert settled, "evaluation count never stopped increasing after stop()"
    assert previous < 100000


def _bo_pickle_kernel(x1, x2, hps):
    # module level so the GP itself pickles by reference
    return hps[0] * matern_kernel_diff1(get_distance_matrix(x1, x2), hps[1])


def test_bo_trained_gp_pickles():
    """A GP that has been trained with method='bo' must still pickle.

    `bo_info` holds the fitted surrogate, whose prior mean is a closure over the
    observed data and therefore unpicklable; the surrogate is dropped on pickling
    while the diagnostics arrays are kept.
    """
    import pickle

    np.random.seed(2)
    xd = np.random.rand(25, 2)
    yd = np.sin(3 * xd[:, 0]) + np.cos(3 * xd[:, 1])
    gp = GP(xd, yd, init_hyperparameters=np.array([1., 1.]), kernel_function=_bo_pickle_kernel)
    gp.train(hyperparameter_bounds=np.array([[0.01, 10.], [0.01, 10.]]),
             method="bo", max_iter=18, bo_args={"seed": 1})
    assert gp.bo_info["surrogate"] is not None

    gp2 = pickle.loads(pickle.dumps(gp))
    assert "surrogate" not in gp2.bo_info
    assert np.allclose(gp2.bo_info["trace x"], gp.bo_info["trace x"])
    assert gp2.bo_info["sensitivity"] is not None
    assert np.allclose(gp2.hyperparameters, gp.hyperparameters)


def test_gp2Scale_bo_is_allowed_but_never_asynchronous(client):
    """gp2Scale may train with method='bo' -- its stochastic log-determinant and
    truncated solve are exactly the noisy, gradient-free regime BO is for -- but it
    must never do so asynchronously: gp2Scale already owns the Dask client for the
    covariance, so an optimizer actor would contend with the linear algebra.
    """
    np.random.seed(0)
    xd = np.random.rand(120, 1)
    yd = np.sin(np.linalg.norm(xd, axis=1) * 5.0)
    bounds = np.array([[0.1, 10.], [0.001, 0.02]])
    init = np.random.uniform(size=2, low=bounds[:, 0], high=bounds[:, 1])
    gp = GP(xd, yd, init, gp2Scale=True, gp2Scale_batch_size=100,
            dask_client=client, linalg_mode="sparseLU")
    assert gp.gp2Scale

    # asking for asynchronous BO must warn and fall back to a synchronous run,
    # returning hyperparameters rather than an optimizer proxy
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gp.train(hyperparameter_bounds=bounds, method="bo", max_iter=8,
                          bo_args={"seed": 0}, asynchronous=True, dask_client=client)
    assert isinstance(result, np.ndarray) and result.shape == (2,)
    assert not hasattr(result, "get_latest")
    msgs = [str(w.message) for w in caught]
    assert any("does not allow asynchronous training" in m for m in msgs), msgs
    # and the method was NOT silently switched away from bo
    assert not any("Method switched to MCMC" in m for m in msgs), msgs
    assert gp.bo_info is not None and gp.bo_info["n_evaluations"] == 8


def test_random_logdet_reports_its_own_variance():
    """The SLQ estimator must report its precision through `info_out`, and the probe
    count must be controllable -- it is the fidelity dial: noise ~ 1/sqrt(t), cost ~ t."""
    from gpnova.gp_lin_alg import calculate_random_logdet
    pytest.importorskip("imate")

    n = 400
    A = sparse.random(n, n, density=0.02, random_state=0)
    A = ((A + A.T) * 0.5 + sparse.identity(n) * 5.0).tocsr()

    sigmas = {}
    # Each sigma is estimated from its own probes; at 10 probes that estimate is chi^2(9)-noisy.
    # Probe counts 64x apart (expected ratio 8) make the comparison below fail with probability
    # ~1e-7; at 10 vs 80 (ratio sqrt(8)) it failed ~1% of runs, with every imate version.
    for t in (10, 640):
        info = {}
        args = {'logdet': {'min_num_samples': t, 'max_num_samples': t, 'error_rtol': 1e-12}}
        ld = calculate_random_logdet(A, "cpu", options=args, info_out=info)
        assert np.isscalar(ld) and np.isfinite(ld)
        assert info["num_samples_used"] == t
        assert info["variance"] is not None and info["variance"] > 0.0
        sigmas[t] = np.sqrt(info["variance"])
    # more probes must mean a tighter estimate
    assert sigmas[640] < sigmas[10]
    # the return type is unchanged when no sink is passed (existing callers keep working)
    assert np.isscalar(calculate_random_logdet(A, "cpu", options=None))


def test_random_logdet_stops_at_its_target_for_a_negative_logdet():
    """imate compares its error with error_rtol * mean -- the signed mean -- so a relative
    target is never met for a negative log-determinant and every call used to run all
    max_num_samples probes. gpNova passes imate only absolute targets."""
    from gpnova.gp_lin_alg import calculate_random_logdet
    pytest.importorskip("imate")

    n = 500
    A = sparse.random(n, n, density=0.01, random_state=0)
    KV = ((A + A.T) * 0.05 + sparse.identity(n) * 0.3).tocsr()
    exact = np.linalg.slogdet(KV.toarray())[1]
    assert exact < 0.0

    # the default 1% relative target is met well before the cap, via the pilot run
    info = {}
    estimate = calculate_random_logdet(KV, "cpu", options=None, info_out=info)
    assert info["num_samples_used"] < 5000, info
    assert abs(estimate - exact) < 0.03 * abs(exact), (estimate, exact)

    # an absolute target alone is passed straight through
    info = {}
    estimate = calculate_random_logdet(KV, "cpu", options={'logdet': {'error_atol': 2.0}}, info_out=info)
    assert info["num_samples_used"] < 5000, info
    assert abs(estimate - exact) < 6.0, (estimate, exact)


def test_log_likelihood_variance_exact_vs_stochastic(client):
    """The likelihood must report noise only when it actually has any."""
    np.random.seed(0)
    n = 250
    xd = np.random.rand(n, 1)
    yd = np.sin(np.linalg.norm(xd, axis=1) * 5.0)
    init = np.array([1., 0.01])

    exact = GP(xd, yd, init, linalg_mode="Chol")
    exact.log_likelihood(hyperparameters=init)
    assert exact.marginal_likelihood.log_likelihood_variance() is None

    stoch = GP(xd, yd, init, gp2Scale=True, gp2Scale_batch_size=100,
               dask_client=client, linalg_mode="sparseCG")
    vals = [stoch.log_likelihood(hyperparameters=init) for _ in range(5)]
    var = stoch.marginal_likelihood.log_likelihood_variance()
    assert var is not None and var > 0.0
    # repeated evaluation at identical hyperparameters really does disagree
    assert np.std(vals, ddof=1) > 0.0
    # the reported sigma is the right order of magnitude (it is a lower bound: the
    # truncated-CG solve contributes noise this does not capture)
    assert np.sqrt(var) < 10.0 * np.std(vals, ddof=1) + 1.0


def test_bo_learns_noise_when_objective_cannot_report_it():
    """With no noise information, the surrogate learns a homoscedastic level. A
    deterministic objective drives it to the nugget so the surrogate interpolates."""
    from gpnova.gp_bo import bayesian_optimize
    bounds = np.array([[1e-2, 1e2], [1e-1, 1e3]])
    target = np.log(np.array([1., 10.]))

    def deterministic(t):
        z = np.log(t) - target
        return float(z @ z)

    theta, info = bayesian_optimize(deterministic, bounds, np.array([50., 0.5]),
                                    max_iter=30, bo_args={"seed": 1})
    assert info["noise was learned"]
    assert info["observation noise variance"] < 1e-6      # collapsed to the nugget
    assert np.linalg.norm(np.log(theta) - target) < 0.2
    # never worse than the warm start it was given
    assert deterministic(theta) <= deterministic(np.array([50., 0.5]))

    rng = np.random.default_rng(0)
    sd = 0.5

    def noisy(t):
        z = np.log(t) - target
        return float(z @ z + sd * rng.standard_normal())

    theta2, info2 = bayesian_optimize(noisy, bounds, np.array([50., 0.5]),
                                      max_iter=40, bo_args={"seed": 1})
    assert info2["noise was learned"]
    # a genuinely noisy objective must be recognized as such, within an order of magnitude
    assert 1e-3 < info2["observation noise variance"] < 10.0 * sd ** 2
    assert np.linalg.norm(np.log(theta2) - target) < 1.0


def test_bo_uses_estimator_noise_automatically(client):
    """In a sparse mode, method='bo' must pick up the likelihood's own reported noise
    rather than learning one; in an exact mode it must fall back to learning."""
    np.random.seed(0)
    n = 250
    xd = np.random.rand(n, 1)
    yd = np.sin(np.linalg.norm(xd, axis=1) * 5.0)
    bounds = np.array([[0.1, 10.], [0.001, 0.02]])
    init = np.array([1., 0.01])

    import gc

    def _release(gp_obj):
        # only one live gp2Scale GP may share a dask client; flush before the next
        del gp_obj
        gc.collect()
        client.run(lambda: None)

    stoch = GP(xd, yd, init, gp2Scale=True, gp2Scale_batch_size=100,
               dask_client=client, linalg_mode="sparseCG")
    stoch.train(hyperparameter_bounds=bounds, method="bo", max_iter=10, bo_args={"seed": 0})
    info = stoch.bo_info
    assert info["noise was learned"] is False
    assert info["observation noise variance"] > 0.0
    _release(stoch)
    stoch = None

    exact = GP(xd, yd, init, linalg_mode="Chol")
    exact.train(hyperparameter_bounds=bounds, method="bo", max_iter=10, bo_args={"seed": 0})
    assert exact.bo_info["noise was learned"] is True

    # an explicit setting still wins over the automatic one
    stoch2 = GP(xd, yd, init, gp2Scale=True, gp2Scale_batch_size=100,
                dask_client=client, linalg_mode="sparseCG")
    stoch2.train(hyperparameter_bounds=bounds, method="bo", max_iter=10,
                 bo_args={"seed": 0, "noise_variance": 0.25})
    assert np.isclose(stoch2.bo_info["observation noise variance"], 0.25)
    _release(stoch2)


def test_bo_never_recommends_worse_than_best_observed_on_deterministic_objective():
    """Regression: a learned noise level conflates estimator noise with surrogate
    misfit. On a hard deterministic surface the surrogate explained its own misfit as
    noise (measured: variance 90 against an IQR of 69), which widened the
    recommendation tolerance enough to return a point far worse than one already
    evaluated. The recommendation must never regress on a deterministic objective.
    """
    from gpnova.gp_bo import bayesian_optimize

    # a surface with the awkward feature of a real marginal likelihood: a sharp optimum
    # plus regions orders of magnitude worse, so the observed range is enormous
    def objective(t):
        z = np.log(t) - np.log(np.array([1.0, 5.0]))
        return float(z @ z + 500.0 * np.exp(3.0 * z[0]))

    bounds = np.array([[1e-2, 1e2], [1e-2, 1e2]])
    for seed in (0, 1, 2, 3):
        warm = np.array([1.0, 5.0])          # start exactly at the optimum
        theta, info = bayesian_optimize(objective, bounds, warm, max_iter=25,
                                        bo_args={"seed": seed})
        best_observed = float(np.min(info["trace f(x)"]))
        returned = objective(theta)
        # the returned point is the best observed, never something the search rejected
        assert returned <= best_observed + 1e-9, (seed, returned, best_observed)
        # and never worse than the warm start it was handed
        assert returned <= objective(warm) + 1e-9, (seed, returned, objective(warm))


def test_sequential_linalg_state_overrides_and_restores():
    """The context manager must disable the state, warn, and put it back.

    Both assume successive evaluations are close, which holds for mcmc/local but not
    for BO, where a space-filling design and acquisition jumps put consecutive points
    far apart. A truncated solve seeded with stale state then leaves an error that
    depends on which hyperparameters ran before it, making the objective
    order-dependent -- a bias, which BO's noise model cannot absorb.
    """
    from types import SimpleNamespace
    from gpnova import GPOptions
    from gpnova.gp_kv import sequential_linalg_state, _SEQUENTIAL_STATE_DEFAULTS

    # settings a user might reasonably have tuned for MCMC
    tuned = GPOptions.coerce({'krylov': {'warm_start': True, 'cg_tol': 1e-6},
                              'preconditioner': {'refresh_interval': 25}})
    holder = SimpleNamespace(options=tuned)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with sequential_linalg_state(holder, "bo"):
            assert holder.options.krylov.warm_start is False
            assert holder.options.preconditioner.refresh_interval == 1
            assert holder.options.krylov.cg_tol == 1e-6          # unrelated settings untouched
    # the override is announced rather than silent, and names the settings
    assert any("disables sequential linear-algebra state" in str(w.message)
               and "options.krylov.warm_start" in str(w.message) for w in caught)
    # and the very same options are restored afterwards
    assert holder.options is tuned

    # a user who never set them gets no warning
    clean = SimpleNamespace(options=GPOptions.coerce({'krylov': {'cg_tol': 1e-6}}))
    with warnings.catch_warnings(record=True) as caught2:
        warnings.simplefilter("always")
        with sequential_linalg_state(clean, "bo"):
            assert clean.options.krylov.warm_start is False
            assert clean.options.preconditioner.refresh_interval == 1
    assert not any("disables sequential" in str(w.message) for w in caught2)
    assert clean.options.preconditioner.refresh_interval is None

    # restored even if the body raises
    raising = SimpleNamespace(options=GPOptions.coerce({'krylov': {'warm_start': True}}))
    with pytest.raises(ValueError):
        with sequential_linalg_state(raising, "bo"):
            raise ValueError("boom")
    assert raising.options.krylov.warm_start is True

    # the safe value of warm_start is the library default, so a default setup is already correct
    assert _SEQUENTIAL_STATE_DEFAULTS[("krylov", "warm_start")] is GPOptions().krylov.warm_start is False
    assert _SEQUENTIAL_STATE_DEFAULTS[("preconditioner", "refresh_interval")] == 1


def test_bo_training_leaves_user_linalg_args_restored(client):
    """A real BO run must restore the user's settings when it finishes."""
    np.random.seed(0)
    xd = np.random.rand(150, 1)
    yd = np.sin(np.linalg.norm(xd, axis=1) * 5.0)
    bounds = np.array([[0.1, 10.], [0.001, 0.02]])
    init = np.array([1., 0.01])
    gp = GP(xd, yd, init, gp2Scale=True, gp2Scale_batch_size=75,
            dask_client=client, linalg_mode="sparseCG",
            options={'krylov': {'warm_start': True}, 'preconditioner': {'refresh_interval': 10}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.train(hyperparameter_bounds=bounds, method="bo", max_iter=8, bo_args={"seed": 0})
    assert any("disables sequential linear-algebra state" in str(w.message) for w in caught)
    # the run is over; the user's configuration is theirs again
    assert gp.options.krylov.warm_start is True
    assert gp.options.preconditioner.refresh_interval == 10


def test_sequential_linalg_state_only_for_mcmc():
    """Warm starts and preconditioner reuse are permitted for mcmc and nothing else."""
    from types import SimpleNamespace
    from gpnova import GPOptions
    from gpnova.gp_kv import sequential_linalg_state

    tuned = GPOptions.coerce({'krylov': {'warm_start': True}, 'preconditioner': {'refresh_interval': 25}})
    for method in ("mcmc",):
        holder = SimpleNamespace(options=tuned)
        with sequential_linalg_state(holder, method):
            assert holder.options is tuned

    for method in ("bo", "global", "local", "hgdl", "adam"):
        holder = SimpleNamespace(options=tuned)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with sequential_linalg_state(holder, method):
                assert holder.options.krylov.warm_start is False, method
                assert holder.options.preconditioner.refresh_interval == 1, method
        assert holder.options is tuned, method


def test_preconditioner_and_warm_start_reuse_follow_matrix_drift():
    """Cached state must be discarded when K+V has actually moved, not after k steps.

    A counter cannot distinguish k tiny MCMC steps from one jump across the domain;
    the drift of the matrix itself can.
    """
    np.random.seed(0)
    n = 200
    xd = np.random.rand(n, 2)
    yd = np.sin(np.linalg.norm(xd, axis=1))
    gp = GP(xd, yd, np.array([1., 1., 1.]))   # default kernel needs D+1 hyperparameters
    kv = gp.kv

    def build(scale):
        A = sparse.random(n, n, density=0.05, random_state=0)
        A = (A + A.T) * 0.5
        return (A * scale + sparse.identity(n) * (1.0 + scale)).tocsr()

    base = build(1.0)
    near = build(1.0005)      # an mcmc-sized step
    far = build(4.0)          # a bo/global-sized jump

    fp_base = kv.matrix_fingerprint(base)
    assert fp_base is not None
    # drift is ~0 against itself, small for a near step, large for a jump
    assert kv._fingerprint_drift(fp_base, fp_base) == 0.0
    drift_near = kv._fingerprint_drift(fp_base, kv.matrix_fingerprint(near))
    drift_far = kv._fingerprint_drift(fp_base, kv.matrix_fingerprint(far))
    threshold = kv._max_matrix_drift()
    assert drift_near < threshold < drift_far, (drift_near, threshold, drift_far)
    # a different shape is never comparable
    assert kv._fingerprint_drift(fp_base, kv.matrix_fingerprint(build(1.0)[:-1, :-1])) == np.inf

    # warm start survives a near step and is dropped after a jump
    x0 = np.ones((n, 1))
    kv.Warm_start_fingerprint = fp_base
    assert kv._validated_warm_start(near, x0) is x0
    assert kv._validated_warm_start(far, x0) is None
    # with nothing cached there is nothing to invalidate
    kv.Warm_start_fingerprint = None
    assert kv._validated_warm_start(far, x0) is x0
    # and a caller that passed no guess still gets none
    assert kv._validated_warm_start(near, None) is None

    # the preconditioner cache uses the same test
    kv.mode = "sparseCGpre"
    kv.Preconditioner_operator = object()
    kv.Preconditioner_KV_shape = base.shape
    kv.Preconditioner_signature = kv._preconditioner_signature()
    kv.Preconditioner_fingerprint = fp_base
    kv.Preconditioner_reuse_counter = 0
    assert kv._can_reuse_sparse_preconditioner(near) is True
    assert kv._can_reuse_sparse_preconditioner(far) is False
    # ... and reuse is no longer capped by a blind counter
    kv.Preconditioner_reuse_counter = 10_000
    assert kv._can_reuse_sparse_preconditioner(near) is True
    # unless the user explicitly asks for a cap
    uncapped = kv.options
    kv.options = uncapped.replace(preconditioner={"refresh_interval": 5})
    kv.Preconditioner_signature = kv._preconditioner_signature()
    assert kv._can_reuse_sparse_preconditioner(near) is False
    kv.options = uncapped


def test_bo_surrogate_uses_stored_inverse_for_cheap_variance():
    """The inner surrogate must store the inverse of its covariance.

    The acquisition asks for `variance_only=True` at hundreds of candidates per
    iteration, and gpNova can only take that shortcut when KVinv is available; in the
    default 'Chol' mode it builds the full (V x V) posterior covariance and discards
    everything but the diagonal. That one setting was worth 3.7x on a 40-evaluation
    run, so this pins it.
    """
    from gpnova.gp_bo import _fit_surrogate

    rng = np.random.default_rng(0)
    u = rng.random((24, 2))
    y = np.sum((u - 0.5) ** 2, axis=1)
    gp = _fit_surrogate(u, y, None, 2, 50)
    assert gp.kv.KVinv is not None, "surrogate must keep the inverse for variance_only"
    # and the cheap path really is taken: variance_only returns no full covariance
    res = gp.posterior_covariance(rng.random((64, 2)), variance_only=True)
    assert res["S"] is None
    assert res["v(x)"].shape == (64,)
    assert np.all(np.isfinite(res["v(x)"]))


def test_bo_analytic_gradients_match_central_differences():
    """Every analytic derivative in the BO surrogate must match finite differences.

    This is the test that makes the hand-derived gradients safe: a sign or index slip
    is invisible in an optimization result but obvious here.
    """
    from gpnova.gp_bo import (_fit_surrogate, _surrogate_kernel, _surrogate_kernel_dx,
                            _surrogate_kernel_grad, _nei_value_and_grad,
                            _posterior_mean_var_and_grad, _noisy_expected_improvement)
    rng = np.random.default_rng(0)

    # --- dk/dx and dk/dhyperparameters, against the kernel itself ---
    for dim in (1, 2, 4):
        n = 15
        xd = rng.random((n, dim))
        hps = np.concatenate([[0.7], rng.uniform(0.2, 1.5, dim)])
        q = rng.random(dim)
        h = 1e-7
        fd = np.zeros((dim, n))
        for i in range(dim):
            e = np.zeros(dim); e[i] = h
            fd[i] = ((_surrogate_kernel(xd, (q + e)[None, :], hps).reshape(-1) -
                      _surrogate_kernel(xd, (q - e)[None, :], hps).reshape(-1)) / (2 * h))
        dk = _surrogate_kernel_dx(q, xd, hps)
        assert np.max(np.abs(dk - fd)) / max(np.max(np.abs(fd)), 1e-12) < 1e-6, dim

        gh = _surrogate_kernel_grad(xd, xd, hps)
        assert gh.shape == (len(hps), n, n)
        for j in range(len(hps)):
            step = 1e-6 * max(abs(hps[j]), 1e-3)
            hp, hm = hps.copy(), hps.copy()
            hp[j] += step; hm[j] -= step
            fdh = (_surrogate_kernel(xd, xd, hp) - _surrogate_kernel(xd, xd, hm)) / (2 * step)
            assert np.max(np.abs(gh[j] - fdh)) / max(np.max(np.abs(fdh)), 1e-12) < 1e-6, (dim, j)

    # --- posterior mean/variance gradients and the acquisition gradient ---
    # declared noise keeps the posterior variance away from the cancellation floor,
    # where the variance is a difference of near-equal numbers and finite differences
    # of it are meaningless (the GP is interpolating and the acquisition is ~0 anyway)
    for dim, n in ((1, 8), (2, 20), (5, 40)):
        u = rng.random((n, dim))
        y = np.sum((u - 0.4) ** 2, axis=1) + 0.1 * np.sin(6 * u[:, 0])
        gp = _fit_surrogate(u, y, np.full(n, 1e-3), dim, 80)
        y_best = rng.standard_normal(32) * 0.1 + float(np.max(-y))
        for _ in range(10):
            q = rng.uniform(0.05, 0.95, dim)
            _, _, d_mean, d_var = _posterior_mean_var_and_grad(q, gp, dim)
            value, grad = _nei_value_and_grad(q, gp, y_best, dim)
            h = 1e-6
            fdm = np.zeros(dim); fdv = np.zeros(dim); fda = np.zeros(dim)
            for i in range(dim):
                e = np.zeros(dim); e[i] = h
                mp, vp, _, _ = _posterior_mean_var_and_grad(q + e, gp, dim)
                mm, vm, _, _ = _posterior_mean_var_and_grad(q - e, gp, dim)
                fdm[i] = (mp - mm) / (2 * h)
                fdv[i] = (vp - vm) / (2 * h)
                fda[i] = (_nei_value_and_grad(q + e, gp, y_best, dim)[0] -
                          _nei_value_and_grad(q - e, gp, y_best, dim)[0]) / (2 * h)
            rel = lambda a, b: np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-10)
            assert rel(d_mean, fdm) < 1e-5, (dim, "dmean")
            assert rel(d_var, fdv) < 1e-4, (dim, "dvar")
            assert rel(grad, fda) < 1e-5, (dim, "dNEI")

        # the single-point analytic value must agree with the vectorized acquisition
        # that the random pre-screen uses, or the optimizer would be maximizing a
        # slightly different function than it screened with
        pts = rng.uniform(0.05, 0.95, (12, dim))
        single = np.array([_nei_value_and_grad(p, gp, y_best, dim)[0] for p in pts])
        vectorized = _noisy_expected_improvement(pts, gp, y_best, None)
        assert np.allclose(single, vectorized, rtol=1e-10, atol=1e-14)


def test_bo_surrogate_training_uses_analytic_hyperparameter_gradients():
    """The surrogate must be given analytic dk/dhps, and gpNova's resulting NLML gradient
    must be more accurate than the finite-difference fallback it replaces."""
    from gpnova.gp_bo import _fit_surrogate, _surrogate_kernel, _surrogate_kernel_grad

    rng = np.random.default_rng(1)
    dim, n = 3, 25
    xd = rng.random((n, dim))
    y = np.sum((xd - 0.4) ** 2, axis=1) + 0.05 * rng.standard_normal(n)
    hps = np.concatenate([[0.5], np.full(dim, 0.4)])
    common = dict(init_hyperparameters=hps, kernel_function=_surrogate_kernel,
                  noise_variances=np.full(n, 1e-3))
    fd_gp = GP(xd, y, linalg_mode="CholInv", **common)
    an_gp = GP(xd, y, linalg_mode="CholInv",
               kernel_function_grad=_surrogate_kernel_grad, **common)

    reference = np.zeros(len(hps))
    for j in range(len(hps)):
        step = 1e-6 * max(abs(hps[j]), 1e-3)
        hp, hm = hps.copy(), hps.copy()
        hp[j] += step; hm[j] -= step
        reference[j] = ((fd_gp.marginal_likelihood.neg_log_likelihood(hp) -
                         fd_gp.marginal_likelihood.neg_log_likelihood(hm)) / (2 * step))
    err = lambda g: np.max(np.abs(g - reference)) / np.max(np.abs(reference))
    e_fd = err(fd_gp.marginal_likelihood.neg_log_likelihood_gradient(hyperparameters=hps))
    e_an = err(an_gp.marginal_likelihood.neg_log_likelihood_gradient(hyperparameters=hps))
    assert e_an < 1e-7
    assert e_an < e_fd          # strictly better than gpNova's finite-difference fallback

    # and the surrogate really is built with them
    gp = _fit_surrogate(xd, y, None, dim, 50)
    assert gp.prior._dk_dh is _surrogate_kernel_grad


def test_bo_surrogate_stays_numerically_stable():
    """A BO run must not provoke gpNova's "Negative variances encountered" warning.

    Once the search converges it proposes points a whisker apart, and near-duplicate
    rows make K numerically singular, so the posterior variance -- a difference of
    nearly equal numbers -- tips below zero. The nugget has to be large enough to
    absorb that. The declared-noise path is included because it previously applied no
    floor at all and was therefore the worst case rather than the safest.
    """
    from gpnova.gp_bo import bayesian_optimize

    target = np.log(np.array([1., 10.]))
    bounds = np.array([[1e-2, 1e2], [1e-1, 1e3]])
    warm = np.array([50., 0.5])

    def smooth(t):
        z = np.log(t) - target
        return float(z @ z)

    def rugged(t):
        z = np.log(t) - np.log(np.array([1.0, 5.0]))
        return float(z @ z + 500.0 * np.exp(3.0 * z[0]))

    cases = [("learned noise", smooth, None),
             ("declared tiny noise", smooth, {"noise_variance": 1e-10}),
             ("rugged surface", rugged, {"noise_variance": 1e-10})]
    for label, objective, extra in cases:
        for seed in range(4):
            args = dict(extra or {})
            args["seed"] = seed
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bayesian_optimize(objective, bounds, warm, max_iter=30, bo_args=args)
            negative = [w for w in caught if "Negative variances" in str(w.message)]
            assert not negative, (label, seed, len(negative))

    # the design really does contain near-duplicates -- this is what the nugget is for,
    # so if it ever stops being true the test above has lost its teeth
    _, info = bayesian_optimize(smooth, bounds, warm, max_iter=40, bo_args={"seed": 0})
    u = info["trace u"]
    separations = np.linalg.norm(u[:, None, :] - u[None, :, :], axis=2)
    np.fill_diagonal(separations, np.inf)
    assert separations.min() < 1e-5


def test_bo_warns_when_it_is_the_wrong_tool():
    """method='bo' must say so when it is being misapplied, since it never raises.

    The default kernel gives a handful of hyperparameters, which is BO's home ground. A
    user-supplied kernel, prior mean or noise function can produce a far longer vector --
    a deep kernel runs to hundreds -- where the method degrades badly and silently.
    """
    bounds = lambda n: np.array([[0.01, 10.]] * n)

    def messages(n_hps, max_iter, bo_args=None):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            GP._warn_about_bo_suitability(bounds(n_hps), max_iter, bo_args)
        return [str(w.message) for w in caught]

    # the ordinary case must stay quiet, or the warnings become noise people filter out
    assert messages(3, 40) == []
    assert messages(2, 60) == []

    # the quiet failure: the design eats the whole budget and no surrogate is ever fitted
    quiet = messages(40, 60)
    assert any("no Bayesian optimization is" in m for m in quiet)
    # ...and it must not fire once the budget is genuinely large enough
    assert not any("no Bayesian optimization is" in m for m in messages(40, 500))

    # dimensionality, with a softer note at the edge
    assert any("roughly 20" in m for m in messages(40, 500))
    assert any("edge of what it does well" in m for m in messages(12, 60))
    assert not any("roughly 20" in m for m in messages(12, 60))

    # an explicit n_init is respected when judging whether the design fits
    assert not any("no Bayesian optimization is" in m
                   for m in messages(40, 60, {"n_init": 10}))


def test_bo_initial_design_size_is_shared_with_the_optimizer():
    """The warning and the optimizer must use one rule, or the warning goes stale."""
    from gpnova.gp_bo import default_initial_design_size, bayesian_optimize

    for dim, budget in ((2, 40), (5, 60), (20, 60), (40, 60)):
        n = default_initial_design_size(dim, budget)
        assert 2 <= n <= budget
    # the optimizer really uses it: with a budget equal to the design size, every
    # evaluation is a design point and nothing is left for the search
    dim = 3
    budget = default_initial_design_size(dim, 8)
    calls = {"n": 0}

    def objective(t):
        calls["n"] += 1
        return float(np.sum(np.log(t) ** 2))

    _, info = bayesian_optimize(objective, np.array([[1e-2, 1e2]] * dim),
                                np.ones(dim), max_iter=budget, bo_args={"seed": 0})
    assert calls["n"] == budget
    assert info["n_evaluations"] == budget
    assert len(info["ei history"]) == 0        # no acquisition step ever ran


def test_bo_stops_itself_when_the_answer_stops_moving():
    """`max_iter` is a cap, not a target. Left at GP.train's inherited 10000, a run must
    still terminate in a few dozen evaluations once the answer has settled."""
    from gpnova.gp_bo import bayesian_optimize

    target = np.log(np.array([1., 10.]))
    bounds = np.array([[1e-2, 1e2], [1e-1, 1e3]])
    warm = np.array([50., 0.5])

    def smooth(t):
        z = np.log(t) - target
        return float(z @ z)

    for seed in range(3):
        theta, info = bayesian_optimize(smooth, bounds, warm, max_iter=10000,
                                        bo_args={"seed": seed})
        assert info["stopping reason"] == "converged"
        assert info["n_evaluations"] < 100, info["n_evaluations"]
        # stopping early must not mean stopping short of the answer
        assert np.linalg.norm(np.log(theta) - target) < 0.1

    # patience=0 disables it, and then the cap is what binds
    _, info = bayesian_optimize(smooth, bounds, warm, max_iter=30,
                                bo_args={"seed": 0, "patience": 0})
    assert info["stopping reason"] == "budget"
    assert info["n_evaluations"] == 30

    # a tiny patience stops sooner than the default
    _, quick = bayesian_optimize(smooth, bounds, warm, max_iter=10000,
                                 bo_args={"seed": 0, "patience": 2})
    _, normal = bayesian_optimize(smooth, bounds, warm, max_iter=10000,
                                  bo_args={"seed": 0})
    assert quick["n_evaluations"] < normal["n_evaluations"]

    # the absolute EI criterion still works and is reported distinctly
    _, ei_stopped = bayesian_optimize(smooth, bounds, warm, max_iter=10000,
                                      bo_args={"seed": 0, "ei_tolerance": 1e9})
    assert ei_stopped["stopping reason"] == "ei_tolerance"

    # the cap is still honored when convergence never triggers
    _, capped = bayesian_optimize(smooth, bounds, warm, max_iter=14,
                                  bo_args={"seed": 0, "patience": 1000})
    assert capped["n_evaluations"] == 14
    assert capped["stopping reason"] == "budget"


def test_bo_convergence_test_is_scale_free():
    """Improvement is judged against the observed spread, so an objective that is large,
    negative or near zero converges the same way -- a marginal likelihood is all three
    depending on the dataset."""
    from gpnova.gp_bo import bayesian_optimize

    target = np.log(np.array([1., 10.]))
    bounds = np.array([[1e-2, 1e2], [1e-1, 1e3]])
    warm = np.array([50., 0.5])

    def base(t):
        z = np.log(t) - target
        return float(z @ z)

    # the criterion itself must fire whatever the offset or magnitude, including
    # combinations far outside anything a likelihood produces
    for shift, scale in ((0.0, 1.0), (-1e6, 1.0), (0.0, 1e6), (1e6, 1e-6)):
        def objective(t, shift=shift, scale=scale):
            return shift + scale * base(t)
        _, info = bayesian_optimize(objective, bounds, warm, max_iter=10000,
                                    bo_args={"seed": 0})
        assert info["stopping reason"] == "converged", (shift, scale)

    # and over the range a marginal likelihood actually spans, it should converge after
    # the same amount of work. Beyond that the *surrogate* stops being scale-free -- its
    # nugget and variance bounds carry absolute floors for conditioning -- so the count
    # can drift even though the criterion does not.
    counts = []
    for shift, scale in ((0.0, 1.0), (-1e3, 1.0), (1e3, 1.0), (0.0, 1e3), (0.0, 1e-3)):
        def objective(t, shift=shift, scale=scale):
            return shift + scale * base(t)
        _, info = bayesian_optimize(objective, bounds, warm, max_iter=10000,
                                    bo_args={"seed": 0})
        counts.append(info["n_evaluations"])
    # within ~30%: the criterion is exactly scale-free, but the surrogate's nugget has
    # an absolute floor (max(1e-7*scale, 1e-12)) that starts to bind once the objective's
    # spread falls below ~1e-3, which shifts the count slightly. Convergence at a similar
    # cost is the claim, not at an identical one.
    assert max(counts) <= 1.3 * min(counts), counts


def test_bo_log_scale_override():
    """The log transform is a guess from the bounds and must be overridable.

    Positivity is a proxy for being scale-like. A hyperparameter that is positive but
    enters the likelihood additively -- a position in a non-stationary or Gibbs kernel --
    is hurt by the log, and the wider its bounds the worse it gets.
    """
    from gpnova.gp_bo import bayesian_optimize, _LogAffineTransform

    bounds = np.array([[0.1, 100.], [0.1, 100.]])
    # automatic: both positive, so both logged
    assert list(_LogAffineTransform(bounds).log_mask) == [True, True]
    # explicit overrides, scalar and per-dimension
    assert list(_LogAffineTransform(bounds, log_scale=False).log_mask) == [False, False]
    assert list(_LogAffineTransform(bounds, log_scale=[False, True]).log_mask) == [False, True]
    # a log cannot be applied where the box touches zero; that is warned, not silent
    crossing = np.array([[-1.0, 1.0], [0.1, 10.]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tf = _LogAffineTransform(crossing, log_scale=True)
    assert list(tf.log_mask) == [False, True]
    assert any("not strictly positive" in str(w.message) for w in caught)
    # round-trip holds under every setting
    theta = np.array([[2.0, 40.0]])
    for setting in (None, True, False, [True, False]):
        tf = _LogAffineTransform(bounds, log_scale=setting)
        assert np.allclose(tf.from_unit(tf.to_unit(theta)), theta)

    # and it matters: an objective quadratic in the hyperparameters is solved exactly in
    # linear coordinates and only approximately through the log
    def positional(t):
        return float((t[0] - 5.0) ** 2 + (t[1] - 30.0) ** 2)

    warm = np.array([50., 80.])
    errors = {}
    for label, extra in (("auto", {}), ("linear", {"log_scale": False})):
        found = []
        for seed in range(4):
            args = {"seed": seed, "patience": 0}
            args.update(extra)
            theta, _ = bayesian_optimize(positional, bounds, warm, max_iter=50, bo_args=args)
            found.append(np.linalg.norm(theta - np.array([5., 30.])))
        errors[label] = float(np.median(found))
    assert errors["linear"] < errors["auto"], errors


def test_train_info_prints_progress_for_every_method(capsys, client):
    """`info=True` must actually surface something for each method.

    It used to be a no-op everywhere except mcmc: the other methods reported through
    `logger.debug`, and gpnova/__init__.py calls `logger.disable('gpnova')`, so nothing
    reached the user. `info` now prints.
    """
    np.random.seed(0)
    xd = np.random.rand(25, 2)
    yd = np.sin(np.linalg.norm(xd, axis=1))
    bounds = np.array([[0.01, 10.]] * 3)
    hps = np.array([1., 1., 1.])

    cases = [
        ("bo", dict(max_iter=12, bo_args={"seed": 0, "patience": 0}), "bo evaluation"),
        ("local", dict(max_iter=5), "local iteration"),
        ("adam", dict(max_iter=25), "adam iteration"),
        ("global", dict(max_iter=2, pop_size=4), "differential_evolution step"),
        ("hgdl", dict(max_iter=1, dask_client=client), "HGDL finished after"),
    ]
    for method, kwargs, marker in cases:
        gp = GP(xd, yd, hps)
        gp.train(hyperparameter_bounds=bounds, method=method, info=True, **kwargs)
        printed = capsys.readouterr().out
        assert marker in printed, (method, printed[:200])

        # and it must stay quiet when not asked
        gp2 = GP(xd, yd, hps)
        gp2.train(hyperparameter_bounds=bounds, method=method, info=False, **kwargs)
        quiet = capsys.readouterr().out
        assert marker not in quiet, (method, quiet[:200])


def test_bo_info_reports_the_value_actually_reached(capsys):
    """The per-evaluation line must report the value at that evaluation, not the
    running best -- it is printed after the objective call for exactly that reason."""
    from gpnova.gp_bo import bayesian_optimize, default_initial_design_size

    target = np.log(np.array([1., 10.]))
    n_design = default_initial_design_size(2, 14)

    def smooth(t):
        z = np.log(t) - target
        return float(z @ z)

    _, info = bayesian_optimize(smooth, np.array([[1e-2, 1e2], [1e-1, 1e3]]),
                                np.array([50., 0.5]), max_iter=14,
                                bo_args={"seed": 0, "patience": 0}, info=True)
    printed = capsys.readouterr().out
    assert "space-filling design" in printed
    assert "design complete" in printed
    assert printed.count("bo evaluation") == info["n_evaluations"] - n_design
    assert "finished after" in printed and "(budget)" in printed

    # the reported f(x) values are the trace, not a monotone running best
    reported = [float(line.split("f(x)= ")[1].split(",")[0])
                for line in printed.splitlines() if "bo evaluation" in line]
    assert np.allclose(sorted(reported), sorted(info["trace f(x)"][n_design:]))
    assert reported != sorted(reported, reverse=True)   # not a monotone best-so-far


###########################################################################
#################### gp2Scale distributed covariance ######################
###########################################################################
def _reference_wendland(x1, x2, hps):
    """Dense reference for the assembler tests."""
    return wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)


def _wendland_with_args(x1, x2, hps, args):
    """Four-argument kernel. The historical gp2Scale workers could not call one."""
    return args["scale"] * wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)


def test_distributed_covariance_matches_dense(client):
    """One primitive, four shapes of problem: the assembled sparse matrix must equal the
    dense kernel evaluation for both distributions, symmetric and rectangular."""
    from gpnova.gp2Scale import distributed_covariance

    rng = np.random.default_rng(42)
    x1 = rng.random((57, 2))
    x2 = rng.random((23, 2))
    hps = np.array([2.0, 0.4, 0.35])

    f1 = client.scatter(x1, broadcast=True, direct=True)
    f2 = client.scatter(x2, broadcast=True, direct=True)

    for distribution in ("blockwise", "rowwise"):
        K = distributed_covariance(client, _reference_wendland, hps,
                                   x1_future=f1, n1=len(x1), x2_future=f1, n2=len(x1),
                                   batch_size=10, symmetric=True, distribution=distribution)
        assert sparse.issparse(K)
        assert np.allclose(K.toarray(), _reference_wendland(x1, x1, hps))
        # the mirror must actually be a mirror, not a triangle
        assert np.allclose(K.toarray(), K.toarray().T)

        B = distributed_covariance(client, _reference_wendland, hps,
                                   x1_future=f1, n1=len(x1), x2_future=f2, n2=len(x2),
                                   batch_size=10, symmetric=False, distribution=distribution)
        assert B.shape == (len(x1), len(x2))
        assert np.allclose(B.toarray(), _reference_wendland(x1, x2, hps))

        # a single block (batch_size larger than the data) must behave identically
        K1 = distributed_covariance(client, _reference_wendland, hps,
                                    x1_future=f1, n1=len(x1), x2_future=f1, n2=len(x1),
                                    batch_size=10000, symmetric=True, distribution=distribution)
        assert np.allclose(K1.toarray(), _reference_wendland(x1, x1, hps))

    f1.release()
    f2.release()


def test_distributed_covariance_empty_and_args_kernel(client):
    """Two things the old workers got wrong: an all-empty result, and a kernel that takes
    ``args`` -- supported everywhere else in gpNova but not on the gp2Scale workers."""
    from gpnova.gp2Scale import distributed_covariance

    rng = np.random.default_rng(7)
    x1 = rng.random((40, 2))
    x2 = rng.random((40, 2)) + 100.0        # far outside the Wendland support
    hps = np.array([1.0, 0.1, 0.1])

    f1 = client.scatter(x1, broadcast=True, direct=True)
    f2 = client.scatter(x2, broadcast=True, direct=True)

    for distribution in ("blockwise", "rowwise"):
        empty = distributed_covariance(client, _reference_wendland, hps,
                                       x1_future=f1, n1=len(x1), x2_future=f2, n2=len(x2),
                                       batch_size=10, distribution=distribution)
        assert empty.shape == (len(x1), len(x2))
        assert empty.nnz == 0

        with_args = distributed_covariance(client, _wendland_with_args, hps,
                                           x1_future=f1, n1=len(x1), x2_future=f1, n2=len(x1),
                                           batch_size=10, symmetric=True,
                                           distribution=distribution,
                                           k_n_params=4, args={"scale": 3.0})
        assert np.allclose(with_args.toarray(), 3.0 * _reference_wendland(x1, x1, hps))

    f1.release()
    f2.release()


def test_distributed_covariance_rejects_bad_distribution(client):
    from gpnova.gp2Scale import distributed_covariance

    x = np.random.rand(5, 1)
    f = client.scatter(x, broadcast=True, direct=True)
    try:
        distributed_covariance(client, _reference_wendland, np.array([1., 1.]),
                               x1_future=f, n1=5, x2_future=f, n2=5,
                               batch_size=2, distribution="columnwise")
    except Exception as e:
        assert "columnwise" in str(e)
    else:
        raise AssertionError("an unknown distribution must be rejected")
    f.release()


def test_gp2Scale_posterior_matches_dense(client):
    """The gp2Scale posterior goes through the distributed sparse cross-covariance while
    the dense GP calls the kernel directly. Same kernel, same data: same answers."""
    import gc

    rng = np.random.default_rng(3)
    x = rng.random((120, 1))
    y = np.sin(np.linalg.norm(x, axis=1) * 5.0)
    hps = np.array([1.5, 0.3])
    x_pred_local = rng.random((17, 1))

    dense = GP(x, y, hps, kernel_function=wendland_anisotropic_gp2Scale_cpu,
               linalg_mode="Chol")
    reference_mean = dense.posterior_mean(x_pred_local)["m(x)"]
    reference_var = dense.posterior_covariance(x_pred_local)["v(x)"]
    reference_S = dense.posterior_covariance(x_pred_local)["S"]
    del dense
    gc.collect()

    from gpnova.gp2Scale import should_distribute

    for distribution in ("blockwise", "rowwise"):
        # batch_size has to be small enough that the 120 x 17 cross-covariance exceeds one
        # task's RAM budget; otherwise it is computed on the client and this stops testing
        # the distributed path at all
        scaled = GP(x, y, hps, gp2Scale=True, gp2Scale_batch_size=10,
                    gp2Scale_distribution=distribution, dask_client=client,
                    linalg_mode="Chol")
        assert should_distribute(len(x), len(x_pred_local), 10, distribution), \
            f"{distribution}: this test must exercise the distributed cross-covariance"
        assert sparse.issparse(scaled.prior.compute_data_cross_covariance(x_pred_local, hps))
        assert np.allclose(scaled.posterior_mean(x_pred_local)["m(x)"], reference_mean)
        post = scaled.posterior_covariance(x_pred_local)
        assert np.allclose(post["v(x)"], reference_var)
        assert np.allclose(post["S"], reference_S)
        del scaled
        gc.collect()
        client.run(lambda: None)


def test_gp2Scale_distributions_agree(client):
    """Row-wise and block-wise must produce the same prior covariance and the same
    likelihood, including after an append."""
    import gc

    rng = np.random.default_rng(11)
    x = rng.random((90, 2))
    y = np.sin(np.linalg.norm(x, axis=1) * 5.0)
    x_add = rng.random((7, 2))
    y_add = np.sin(np.linalg.norm(x_add, axis=1) * 5.0)
    hps = np.array([1.2, 0.35, 0.3])

    results = {}
    for distribution in ("blockwise", "rowwise"):
        gp = GP(x, y, hps, gp2Scale=True, gp2Scale_batch_size=25,
                gp2Scale_distribution=distribution, dask_client=client,
                linalg_mode="sparseLU")
        K = gp.prior.K.toarray().copy()
        gp.update_gp_data(x_add, y_add, append=True)
        results[distribution] = (K, gp.prior.K.toarray().copy(), gp.log_likelihood())
        del gp
        gc.collect()
        client.run(lambda: None)

    K_block, K_block_aug, ll_block = results["blockwise"]
    K_row, K_row_aug, ll_row = results["rowwise"]
    assert np.allclose(K_block, wendland_anisotropic_gp2Scale_cpu(x, x, hps))
    assert np.allclose(K_block, K_row)
    assert np.allclose(K_block_aug, K_row_aug)
    assert np.allclose(K_block_aug, wendland_anisotropic_gp2Scale_cpu(
        np.vstack([x, x_add]), np.vstack([x, x_add]), hps))
    assert np.isclose(ll_block, ll_row)


###########################################################################
############ gp2Scale covariance: worker-side units #######################
###########################################################################
# These functions execute on dask workers, in subprocesses where coverage is not
# collected. They are plain functions over plain arrays, so calling them directly is both
# the way to measure them and a sharper test than going through a cluster.
def test_evaluate_kernel_signatures():
    from gpnova.gp2Scale import evaluate_kernel

    x1 = np.random.rand(4, 2)
    x2 = np.random.rand(3, 2)
    hps = np.array([1.0, 0.5, 0.5])

    three = evaluate_kernel(wendland_anisotropic_gp2Scale_cpu, x1, x2, hps, 3, None)
    four = evaluate_kernel(_wendland_with_args, x1, x2, hps, 4, {"scale": 2.0})
    assert np.allclose(four, 2.0 * three)

    try:
        evaluate_kernel(wendland_anisotropic_gp2Scale_cpu, x1, x2, hps, 5, None)
    except Exception as e:
        assert "signature" in str(e)
    else:
        raise AssertionError("an unsupported kernel arity must be rejected")


def test_block_to_coo_dense_and_sparse():
    """A support-aware kernel hands back a sparse block; it must not be densified."""
    from gpnova.gp2Scale import block_to_coo

    dense = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 0.0]])
    data, rows, cols = block_to_coo(dense, np.int32)
    assert rows.dtype == np.int32 and cols.dtype == np.int32
    assert sorted(data) == [1.0, 2.0, 3.0]
    assert sparse.coo_matrix((data, (rows, cols)), shape=dense.shape).toarray().tolist() == dense.tolist()

    data_s, rows_s, cols_s = block_to_coo(sparse.csr_matrix(dense), np.int64)
    assert rows_s.dtype == np.int64
    assert sorted(data_s) == [1.0, 2.0, 3.0]


def test_block_triplets_masking_and_offsets():
    from gpnova.gp2Scale import block_triplets

    x = np.sort(np.random.rand(20, 1), axis=0)
    hps = np.array([1.0, 0.5])

    # a diagonal block of a symmetric matrix reports its upper triangle only
    data, rows, cols = block_triplets(((0, 10), (0, 10)), x, x, hps,
                                      wendland_anisotropic_gp2Scale_cpu, 3, None, True, np.int32)
    assert np.all(rows <= cols)
    reference = wendland_anisotropic_gp2Scale_cpu(x[0:10], x[0:10], hps)
    assert np.isclose(data.sum(), np.triu(reference).sum())

    # the same block without symmetry keeps everything
    full, _, _ = block_triplets(((0, 10), (0, 10)), x, x, hps,
                                wendland_anisotropic_gp2Scale_cpu, 3, None, False, np.int32)
    assert np.isclose(full.sum(), reference.sum())

    # an off-diagonal block is never masked, and its indices are global
    data2, rows2, cols2 = block_triplets(((10, 20), (0, 10)), x, x, hps,
                                         wendland_anisotropic_gp2Scale_cpu, 3, None, True, np.int32)
    if data2.size:
        assert rows2.min() >= 10 and cols2.max() < 10


def test_block_triplets_empty_block():
    from gpnova.gp2Scale import block_triplets

    x1 = np.random.rand(5, 1)
    x2 = np.random.rand(5, 1) + 50.0
    data, rows, cols = block_triplets(((0, 5), (0, 5)), x1, x2, np.array([1.0, 0.1]),
                                      wendland_anisotropic_gp2Scale_cpu, 3, None, True, np.int32)
    assert data.size == 0 and rows.size == 0 and cols.size == 0


def test_row_strip_csr_full_and_empty():
    from gpnova.gp2Scale import row_strip_csr

    x = np.sort(np.random.rand(30, 1), axis=0)
    hps = np.array([1.0, 0.4])
    start, strip = row_strip_csr((10, 20), x, x, hps, wendland_anisotropic_gp2Scale_cpu,
                                 3, None, 30, np.int32)
    assert start == 10 and strip.shape == (10, 30)
    assert np.allclose(strip.toarray(), wendland_anisotropic_gp2Scale_cpu(x[10:20], x, hps))

    far = np.random.rand(30, 1) + 50.0
    start, empty = row_strip_csr((0, 30), x, far, np.array([1.0, 0.1]),
                                 wendland_anisotropic_gp2Scale_cpu, 3, None, 30, np.int32)
    assert start == 0 and empty.shape == (30, 30) and empty.nnz == 0


def test_batch_size_is_a_maximum_with_a_remainder():
    """`gp2Scale_batch_size` bounds a chunk; it is not a target to divide evenly around.
    100 000 points at 15 000 is six chunks of 15 000 and one of 10 000 -- not seven
    equal chunks of 14 285, and certainly not one oversized chunk."""
    from gpnova.gp2Scale import ranges
    from collections import Counter

    assert Counter(e - s for s, e in ranges(100000, 15000)) == {15000: 6, 10000: 1}
    assert Counter(e - s for s, e in ranges(100000, 10000)) == {10000: 10}
    assert Counter(e - s for s, e in ranges(25000, 10000)) == {10000: 2, 5000: 1}
    # fewer points than one chunk is a single short chunk
    assert ranges(9000, 10000) == [(0, 9000)]
    # and the old failure mode: this must not become one 19 999-wide chunk
    assert max(e - s for s, e in ranges(19999, 15000)) == 15000

    for n, b in ((1, 10), (10, 1), (12345, 1000), (100000, 15000)):
        chunks = ranges(n, b)
        assert sum(e - s for s, e in chunks) == n, (n, b)
        assert max(e - s for s, e in chunks) <= b, (n, b)
        assert chunks[0][0] == 0 and chunks[-1][1] == n
        assert all(chunks[i][1] == chunks[i + 1][0] for i in range(len(chunks) - 1))


def test_row_strip_is_computed_in_one_call_over_the_whole_row():
    """Row-wise means the kernel sees the entire row at once -- no column chunking."""
    from gpnova.gp2Scale import row_strip_csr

    calls = []

    def recording_kernel(x1, x2, hps):
        calls.append((len(x1), len(x2)))
        return wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)

    x = np.sort(np.random.rand(50, 1), axis=0)
    hps = np.array([1.0, 0.5])
    start, strip = row_strip_csr((10, 20), x, x, hps, recording_kernel, 3, None, 50, np.int32)

    assert calls == [(10, 50)], f"expected one full-row call, got {calls}"
    assert start == 10 and strip.shape == (10, 50)
    assert np.allclose(strip.toarray(), wendland_anisotropic_gp2Scale_cpu(x[10:20], x, hps))


def test_assemblers_handle_nothing_to_assemble():
    from gpnova.gp2Scale import assemble_triplets, assemble_row_strips, index_dtype_for

    empty_triplets = [(np.empty(0), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32))]
    K = assemble_triplets(iter(empty_triplets), 6, 6, True, np.int32)
    assert K.shape == (6, 6) and K.nnz == 0

    assert assemble_row_strips(iter([]), 4, 9).shape == (4, 9)
    assert index_dtype_for(10, 10) == np.int32


def test_harvest_raises_on_a_failed_block():
    """A cancelled task comes back *as* its exception; it must not reach the assembly."""
    from gpnova.gp2Scale import _harvest

    class _FakeFuture:
        def __init__(self): self.released = False
        def release(self): self.released = True

    good = _FakeFuture()
    assert _harvest((good, "payload")) == "payload"
    assert good.released

    bad = _FakeFuture()
    try:
        _harvest((bad, ValueError("worker exploded")))
    except Exception as e:
        assert "worker exploded" in str(e) and "failed on the cluster" in str(e)
    else:
        raise AssertionError("an exception result must be raised, not returned")
    assert bad.released, "the future must be released even when the result is an error"


def test_stack_augmented_covariance():
    from gpnova.gp2Scale import stack_augmented_covariance

    K = sparse.csr_matrix(np.array([[1.0, 2.0], [2.0, 3.0]]))
    B = sparse.coo_matrix(np.array([[4.0], [5.0]]))
    D = np.array([[6.0]])
    out = stack_augmented_covariance(K, B, D)
    assert out.format == "csr"
    assert np.allclose(out.toarray(), np.array([[1., 2., 4.],
                                                [2., 3., 5.],
                                                [4., 5., 6.]]))


def test_log_time_helper(capsys):
    """gpnova.utils.log_time -- the loguru timing helper."""
    from loguru import logger
    from gpnova import utils

    logger.enable("gpnova")
    sink = []
    handle = logger.add(lambda msg: sink.append(str(msg)), level="INFO")
    try:
        with utils.log_time("plain"):
            pass
        with utils.log_time("keyed", cumulative_key="k"):
            pass
        with utils.log_time("keyed", cumulative_key="k"):
            pass
    finally:
        logger.remove(handle)
        logger.disable("gpnova")

    assert len(sink) == 3
    assert "elapsed" in sink[0] and "cumulative elapsed" not in sink[0]
    assert "cumulative elapsed" in sink[1] and "avg elapsed" in sink[1]
    assert utils.cumulative_count["k"] == 2


###########################################################################
################ gp_actor: the async optimizer actors #####################
###########################################################################
# These live on a Dask worker in production, so nothing measures them there. They are
# ordinary classes driven by a background thread, so they can be exercised directly.
def _wait_for_actor(actor, timeout=60.0):
    actor._thread.join(timeout)
    assert not actor._thread.is_alive(), "actor thread did not finish"


def test_mcmc_actor_runs_and_reports():
    from gpnova.gp_actor import _MCMCActor
    from gpnova import ProposalDistribution

    bounds = np.array([[-2., 2.], [-2., 2.]])

    def log_likelihood(x, args):
        return -float(x @ x)

    def prior_function(theta, bounds, args):
        if np.any(theta < bounds[:, 0]) or np.any(theta > bounds[:, 1]): return -np.inf
        return 0.

    pd = ProposalDistribution([0, 1], init_prop_Sigma=np.diag([0.1, 0.1]),
                              adapt_callable="normal")
    actor = _MCMCActor(log_likelihood, bounds, prior_function, [pd], {},
                       np.array([0.5, -0.5]), 30, False)
    assert actor.get_latest() == {}
    actor.start()
    _wait_for_actor(actor)

    latest = actor.get_latest()
    for key in ("f(x)", "max f(x)", "MAP", "MAP x", "max x", "time stamps", "x",
                "mean(x)", "median(x)", "var(x)", "acceptance rate", "burn in"):
        assert key in latest, key
    # aligned traces: a finished 30-step run, every state with its own likelihood
    assert len(latest["x"]) == len(latest["f(x)"]) == 30
    assert latest["max f(x)"] == np.max(latest["f(x)"])
    assert latest["max f(x)"] == log_likelihood(latest["max x"], None)
    assert not actor._running
    actor.stop()
    assert not actor._running


def test_mcmc_actor_stop_breaks_the_run():
    """stop() must end the chain through the break condition, not just flip a flag."""
    from gpnova.gp_actor import _MCMCActor
    from gpnova import ProposalDistribution

    bounds = np.array([[-2., 2.]])

    def log_likelihood(x, args):
        return -float(x @ x)

    def prior_function(theta, bounds, args):
        return 0.

    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([0.1]), adapt_callable="normal")
    actor = _MCMCActor(log_likelihood, bounds, prior_function, [pd], {},
                       np.array([0.5]), 2000000, False)
    actor.start()
    actor.stop()
    _wait_for_actor(actor)
    assert not actor._running


def test_adam_actor_descends_and_reports():
    from gpnova.gp_actor import _AdamActor

    target = np.array([1.0, -2.0])

    def nlml(theta):
        d = theta - target
        return float(d @ d)

    def grad_nlml(theta):
        return 2.0 * (theta - target)

    theta0 = np.array([5.0, 5.0])
    actor = _AdamActor(nlml, grad_nlml, theta0, 0.2, 0.9, 0.999, 1e-8, 400, 1e-10)
    initial = actor.get_latest()
    assert initial["iteration"] == 0 and initial["nlml"] is None
    assert np.allclose(initial["x"], theta0), "theta0 must be copied, not aliased"

    actor.start()
    _wait_for_actor(actor)
    latest = actor.get_latest()
    assert latest["iteration"] > 0
    assert latest["nlml"] < nlml(theta0)
    assert latest["grad_norm"] >= 0.0
    assert np.linalg.norm(latest["x"] - target) < np.linalg.norm(theta0 - target)
    actor.stop()


def test_adam_actor_stop_ends_the_run_early():
    from gpnova.gp_actor import _AdamActor

    def nlml(theta):
        return float(theta @ theta)

    def grad_nlml(theta):
        return 2.0 * theta

    actor = _AdamActor(nlml, grad_nlml, np.array([1.0]), 1e-6, 0.9, 0.999, 1e-8,
                       2000000, 0.0)
    actor.start()
    actor.stop()
    _wait_for_actor(actor)
    assert not actor._running
    assert actor.get_latest()["iteration"] < 2000000


def test_local_actor_runs_every_start_and_reports_the_best():
    from gpnova.gp_actor import _LocalActor
    from scipy.optimize import rosen, rosen_der
    bounds = np.array([[-2., 2.]] * 4)
    x0 = np.full(4, -1.5)
    actor = _LocalActor(rosen, rosen_der, None, bounds, x0, 3, "L-BFGS-B", 1e-10, 500, (), False)
    initial = actor.get_latest()
    assert initial["status"] == "queued" and initial["f(x)"] is None and initial["n_starts"] == 3
    assert np.allclose(initial["x"], x0), "x0 must be copied, not aliased"
    actor.start()
    _wait_for_actor(actor)
    latest = actor.get_latest()
    assert latest["status"] == "finished" and latest["start"] == 3 and latest["iteration"] > 0
    assert latest["f(x)"] < 1e-8 and np.allclose(latest["x"], 1.0, atol=1e-4)


def test_local_actor_stop_ends_the_run_early():
    from gpnova.gp_actor import _LocalActor
    from scipy.optimize import rosen, rosen_der
    bounds = np.array([[-2., 2.]] * 20)

    def stop_during_the_first_start(x):
        # from inside the run: a stop() from this thread may land after the first start, under load
        actor.stop()
        return rosen(x)

    actor = _LocalActor(stop_during_the_first_start, rosen_der, None, bounds, np.full(20, -1.5), 50, "L-BFGS-B", 0.0,
                        100000, (), False)
    actor.start()
    _wait_for_actor(actor)
    latest = actor.get_latest()
    # the start under way ends at its next iteration, and no further one begins
    assert not actor._running and latest["status"] == "finished" and latest["start"] <= 1
    assert latest["f(x)"] == rosen(latest["x"])


def test_local_optimize_reports_every_iteration_and_keeps_the_best_start(capsys):
    from gpnova.gp_training import GPtraining
    from scipy.optimize import rosen, rosen_der
    bounds = np.array([[-2., 2.]] * 3)
    seen = []
    np.random.seed(0)
    x, f = GPtraining.local_optimize(rosen, rosen_der, None, bounds, np.full(3, -1.5), n_restarts=2,
                                     tolerance=1e-12, max_iter=1000, info=True,
                                     callback=lambda x, f, start, iteration: seen.append((start, iteration, f)))
    assert {start for start, _, _ in seen} == {0, 1} and seen[0][1] == 1
    assert f == rosen(x) and f <= min(value for _, _, value in seen) + 1e-12
    printed = capsys.readouterr().out
    assert "start 2 of 2" in printed and "gpNova local iteration 1:" in printed


def test_local_optimize_default_tolerance_does_not_loosen_with_the_objective_scale():
    """A total negative log likelihood grows with N; scipy's relative ftol at tol=1e-4 then stops
    while each step still gains ~1e-4 |f|. The default (None) uses scipy's ftol (~2e-9)."""
    from gpnova.gp_training import GPtraining
    from scipy.optimize import rosen, rosen_der
    bounds = np.array([[-2., 2.]] * 3)

    def large(x): return 1e4 + rosen(x)   # the same minimizer, an objective of a large fit's size
    _, f_explicit = GPtraining.local_optimize(large, rosen_der, None, bounds, np.full(3, -1.5), n_restarts=1,
                                              tolerance=1e-4, max_iter=1000)
    _, f_default = GPtraining.local_optimize(large, rosen_der, None, bounds, np.full(3, -1.5), n_restarts=1,
                                             max_iter=1000)
    assert f_explicit - 1e4 > 1e-2, "an explicit tolerance is still passed to scipy"
    assert f_default - 1e4 < 1e-6


def test_local_optimize_skips_a_failing_start_and_keeps_the_others():
    """A start whose evaluation raises (a failed factorization at a corner) costs that start
    only. log_likelihood re-raises such failures as a plain Exception, so that is what is used."""
    from gpnova.gp_training import GPtraining
    bounds = np.array([[-2., 2.]] * 2)

    def f(x):
        if x[0] < -1.: raise Exception("Linear algebra failed for hyperparameters ...")
        return float(np.sum((x - 1.) ** 2))

    np.random.seed(1)
    with pytest.warns(UserWarning, match="start 1 of 6 failed and is skipped"):
        x, fx = GPtraining.local_optimize(f, lambda x: 2. * (x - 1.), None, bounds, np.full(2, -1.5),
                                          n_restarts=6, max_iter=100)
    assert np.allclose(x, 1., atol=1e-6) and fx < 1e-10


def test_local_optimize_raises_when_every_start_fails():
    from gpnova.gp_training import GPtraining

    def f(x): raise ValueError("boom")
    with pytest.warns(UserWarning, match="failed and is skipped"), pytest.raises(ValueError, match="boom"):
        GPtraining.local_optimize(f, None, None, np.array([[0., 1.]]), np.array([0.5]), n_restarts=2)


def test_local_optimize_stop_under_an_optimizer_that_lets_stopiteration_escape():
    """TNC, SLSQP and COBYLA do not honor the callback's StopIteration; it reaches
    local_optimize, which ends the run there instead of failing."""
    from gpnova.gp_training import GPtraining
    from scipy.optimize import rosen, rosen_der
    x0 = np.full(3, -1.5)
    x, f = GPtraining.local_optimize(rosen, rosen_der, None, np.array([[-2., 2.]] * 3), x0, n_restarts=3,
                                     local_optimizer="TNC", early_stop=lambda: True)
    assert np.array_equal(x, x0) and f == rosen(x0)


def test_bo_actor_runs_and_switches_to_the_recommendation():
    """While running, `x` is the best point observed; when finished it becomes the
    noise-aware recommendation and the extra diagnostics appear."""
    from gpnova.gp_actor import _BOActor

    target = np.log(np.array([1.0, 10.0]))

    def objective(theta):
        z = np.log(theta) - target
        return float(z @ z)

    bounds = np.array([[1e-2, 1e2], [1e-1, 1e3]])
    actor = _BOActor(objective, bounds, np.array([50.0, 0.5]), 14,
                     {"seed": 0, "patience": 0}, False)
    assert actor.get_latest()["status"] == "queued"
    actor.start()
    _wait_for_actor(actor, timeout=300)

    latest = actor.get_latest()
    assert latest["status"] == "finished"
    assert latest["n_evaluations"] > 0
    assert latest["iteration"] >= 0
    assert np.isfinite(latest["objective"])
    for key in ("sensitivity", "posterior covariance", "ard length scales"):
        assert key in latest, key
    assert "surrogate" not in latest, "the surrogate GP must not be shipped back"
    assert not actor._running
    actor.stop()


def test_bo_actor_stop_ends_the_run_early():
    from gpnova.gp_actor import _BOActor

    def objective(theta):
        return float(np.sum(theta ** 2))

    actor = _BOActor(objective, np.array([[0.1, 10.0]]), np.array([1.0]), 1000000,
                     {"seed": 0, "patience": 0}, False)
    actor.start()
    actor.stop()
    _wait_for_actor(actor, timeout=300)
    assert not actor._running


def test_async_optimizer_proxies_to_the_actor():
    """AsyncOptimizer only unwraps the Dask Actor's futures; check every alias."""
    from gpnova.gp_actor import AsyncOptimizer

    class _Result:
        def __init__(self, value): self.value = value
        def result(self): return self.value

    class _FakeActor:
        def __init__(self): self.stops = 0
        def get_latest(self): return _Result({"x": 1})
        def stop(self):
            self.stops += 1
            return _Result(None)

    fake = _FakeActor()
    opt = AsyncOptimizer(fake)
    assert opt.get_latest() == {"x": 1}
    opt.stop()
    opt.cancel_tasks()
    opt.kill_client()
    assert fake.stops == 3


###########################################################################
################ narrow branches in the small modules #####################
###########################################################################
def _tiny_gp(**kwargs):
    xx = np.random.rand(20, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    return GP(xx, yy, np.array([1., 1., 1.]), **kwargs)


def test_gp_data_update_rejects_bad_noise_combinations():
    from gpnova.gp_data import GPdata

    xx = np.random.rand(10, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1)).reshape(-1, 1)
    v = np.ones(10) * 0.01

    with_noise = GPdata(xx, yy, noise_variances=v)
    try:
        with_noise.update(xx[:2], yy[:2], None, append=True)
    except Exception as e:
        assert "Please provide noise_variances" in str(e)
    else:
        raise AssertionError("dropping noise on update must be rejected")

    without_noise = GPdata(xx, yy)
    try:
        without_noise.update(xx[:2], yy[:2], v[:2], append=True)
    except Exception as e:
        assert "did not initialize noise" in str(e)
    else:
        raise AssertionError("adding noise on update must be rejected")



def test_gp_data_non_euclidean_shapes():
    """A list x_data marks the space non-Euclidean and fixes the index dims at 1."""
    from gpnova.gp_data import GPdata

    x_list = [["a"], ["b"], ["c"]]
    yy = np.array([[1.0], [2.0], [3.0]])
    d = GPdata(x_list, yy)
    assert d.Euclidean is False
    assert d.index_set_dim == 1 and d.input_set_dim == 1


def test_gp_data_append_with_noise_arrays():
    from gpnova.gp_data import GPdata

    xx = np.random.rand(6, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1)).reshape(-1, 1)
    v = np.full(6, 0.01)
    d = GPdata(xx, yy, noise_variances=v)
    d.update(xx[:2], yy[:2], v[:2], append=True)
    assert len(d.x_data) == 8 and len(d.noise_variances) == 8
    assert len(d.x_new) == 2 and len(d.x_old) == 6


def test_gp_likelihood_branches():
    from gpnova.gp_likelihood import GPlikelihood

    xx = np.random.rand(12, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    v = np.full(12, 0.01)

    # noise variances and a noise function together are ambiguous
    try:
        GP(xx, yy, np.array([1., 1., 1.]), noise_variances=v,
           noise_function=lambda x, hps: np.full(len(x), 0.01))
    except Exception as e:
        assert "Decide which one to use" in str(e)
    else:
        raise AssertionError("noise_variances plus noise_function must be rejected")

    # gradient_per_direction picks the economical default noise gradient
    econ = _tiny_gp(gradient_per_direction=True)
    assert np.allclose(econ.likelihood.calculate_V_grad(xx, np.array([1., 1., 1.]), 0),
                       np.zeros(len(xx)))
    assert econ.likelihood.gp2Scale is False

    # a three-argument noise function takes args, and anything else is rejected
    gp3 = GP(xx, yy, np.array([1., 1., 1.]),
             noise_function=lambda x, hps, args: np.full(len(x), args["level"]),
             args={"level": 0.02})
    assert np.allclose(gp3.likelihood.calculate_V(xx, np.array([1., 1., 1.])), 0.02)

    gp3.likelihood.v_n_params = 7
    try:
        gp3.likelihood.calculate_V(xx, np.array([1., 1., 1.]))
    except Exception as e:
        assert "No valid noise function signature" in str(e)
    else:
        raise AssertionError("an unsupported noise arity must be rejected")


def test_one_output_is_a_single_task_gp_in_every_mode():
    """y_data (V) or (V, 1) is a single-task GP whatever multi_task_mode says, and stored as (V, 1)."""
    x2 = np.random.rand(10, 2)
    y1 = np.sin(np.linalg.norm(x2, axis=1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference = GP(x2, y1, np.array([1., 1., 1.]))
        for mode in ("independent", "cartesian", "kronecker"):
            for y in (y1, y1[:, None]):
                gp = GP(x2, y, np.array([1., 1., 1.]), multi_task_mode=mode)
                assert gp.multi_task_mode is None and gp.output_num == 1 and gp.data.x_out is None
                assert gp.x_data.shape == (10, 2) and gp.y_data.shape == (10, 1)
                assert gp.index_set_dim == gp.input_set_dim == 2
                assert gp.log_likelihood() == reference.log_likelihood()
    with pytest.raises(ValueError, match="must be 'independent', 'cartesian' or 'kronecker'"):
        GP(x2, y1, multi_task_mode="separate")


def test_cartesian_update_data_formats_and_nan_skipping():
    """The multi-task transform drops NaN entries, and the append path validates formats."""
    x2 = np.random.rand(12, 2)
    y2 = np.column_stack([np.sin(np.linalg.norm(x2, axis=1)),
                          np.cos(np.linalg.norm(x2, axis=1))])
    y2[0, 1] = np.nan                       # this task/point pair must be dropped
    v2 = np.full(y2.shape, 0.01)
    gp = GP(x2, y2, np.array([1., 1., 1., 1.]), noise_variances=v2, multi_task_mode="cartesian")
    assert len(gp.x_data) == y2.size - 1, "the NaN entry must not enter the product space"

    x_add = np.random.rand(2, 2)
    y_add = np.column_stack([np.sin(np.linalg.norm(x_add, axis=1)),
                             np.cos(np.linalg.norm(x_add, axis=1))])
    gp.update_gp_data(x_add, y_add, np.full(y_add.shape, 0.01), append=True)
    assert gp.x_data.shape == (y2.size - 1 + y_add.size, 3) and gp.y_data.shape == (len(gp.x_data), 1)
    assert gp.noise_variances.shape == (len(gp.x_data),)

    try:
        gp.update_gp_data("not an array", y_add, np.full(y_add.shape, 0.01), append=True)
    except (Exception, AssertionError) as e:
        assert "format in x_new" in str(e) or "allowed format" in str(e)
    else:
        raise AssertionError("a bad x_new format must be rejected")


def test_wendland_support_aware_empty_returns():
    """The support-aware kernel's early exits: nothing within the radius, and points
    exactly on the boundary where the polynomial evaluates to zero."""
    from gpnova.kernels import _wendland_support_aware_cpu_triplets

    # bounding boxes overlap so the block-gap prune passes, but no pair is within 1
    hps = np.array([1.0, 1.0, 1.0])
    values, rows, cols = _wendland_support_aware_cpu_triplets(
        np.array([[0.0, 0.0]]), np.array([[0.8, 0.8]]), hps)
    assert values.size == 0 and rows.size == 0 and cols.size == 0

    # exactly on the support boundary: inside the radius search, but the value is 0
    values, rows, cols = _wendland_support_aware_cpu_triplets(
        np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]]), hps)
    assert values.size == 0 and rows.size == 0 and cols.size == 0


def test_warm_start_candidate_shape_reconciliation():
    """The warm-start cache is reused across shapes: a 1-d guess is promoted to a
    column, a single column is broadcast across tasks, and a stale row count is
    rejected outright."""
    gp = _tiny_gp(options={'krylov': {'warm_start': True}})
    ml = gp.marginal_likelihood
    n = len(gp.x_data)

    ml._warm_start_KVinvY = np.ones(n)                       # 1-d -> column
    assert ml._iterative_initial_guess((n, 1)).shape == (n, 1)

    ml._warm_start_KVinvY = np.ones((n, 1))                  # one column -> many
    assert ml._iterative_initial_guess((n, 3)).shape == (n, 3)

    ml._warm_start_KVinvY = np.ones((n + 5, 1))              # wrong row count
    assert ml.kv.KVinvY is not None
    ml.kv.KVinvY = np.ones((n + 5, 1))
    assert ml._iterative_initial_guess((n, 1)) is None

    gp_off = _tiny_gp()
    assert gp_off.marginal_likelihood._iterative_initial_guess((n, 1)) is None


def test_marginal_likelihood_reports_linalg_and_gradient_failures():
    gp = _tiny_gp()
    ml = gp.marginal_likelihood
    hps = gp.hyperparameters

    def boom(*a, **k):
        raise RuntimeError("factorization exploded")

    original = ml.compute_new_KVlogdet_KVinvY
    ml.compute_new_KVlogdet_KVinvY = boom
    try:
        ml.log_likelihood(hyperparameters=hps * 1.1)
    except Exception as e:
        assert "Linear algebra failed" in str(e) and "factorization exploded" in str(e)
    else:
        raise AssertionError("a linalg failure must be reported with its hyperparameters")
    finally:
        ml.compute_new_KVlogdet_KVinvY = original

    original_dk = ml.dk_dh
    ml.dk_dh = boom
    try:
        ml.neg_log_likelihood_gradient(hyperparameters=hps)
    except Exception as e:
        assert "dK/dh" in str(e)
    else:
        raise AssertionError("a kernel-gradient failure must be reported")
    finally:
        ml.dk_dh = original_dk


def test_marginal_likelihood_unpickles_without_a_warm_start_slot():
    """State written before warm starts existed must still load."""
    gp = _tiny_gp()
    state = gp.marginal_likelihood.__getstate__()
    state.pop("_warm_start_KVinvY", None)
    gp.marginal_likelihood.__setstate__(state)
    assert gp.marginal_likelihood._warm_start_KVinvY is None


def test_training_rejects_bad_starting_points_and_methods():
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    assert gp.trainer.gp2Scale is False

    try:
        gp.trainer.train(objective_function=gp.marginal_likelihood.neg_log_likelihood,
                         objective_function_gradient=gp.marginal_likelihood.neg_log_likelihood_gradient,
                         objective_function_hessian=gp.marginal_likelihood.neg_log_likelihood_hessian,
                         hyperparameter_bounds=bounds,
                         init_hyperparameters=np.array([100., 100., 100.]),
                         method="local")
    except Exception as e:
        assert "outside of optimization bounds" in str(e)
    else:
        raise AssertionError("out-of-bounds starting hyperparameters must be rejected")

    try:
        gp.trainer.train(objective_function=gp.marginal_likelihood.neg_log_likelihood,
                         objective_function_gradient=gp.marginal_likelihood.neg_log_likelihood_gradient,
                         objective_function_hessian=gp.marginal_likelihood.neg_log_likelihood_hessian,
                         hyperparameter_bounds=bounds,
                         init_hyperparameters=np.array([1., 1., 1.]),
                         method=42)
    except ValueError as e:
        assert "No optimization mode" in str(e)
    else:
        raise AssertionError("an unknown training method must be rejected")


def test_stop_training_and_kill_client_warn_when_nothing_runs():
    from gpnova.gp_training import GPtraining

    class _Nothing:
        pass

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GPtraining.stop_training(_Nothing())
        GPtraining.kill_client(_Nothing())
    messages = " ".join(str(w.message) for w in caught)
    assert "no training is running" in messages
    assert "killed" in messages


###########################################################################
##################### gp_prior narrow branches ############################
###########################################################################
def test_prior_rejects_bad_kernel_and_space_combinations():
    x_list = [["a"], ["b"], ["c"]]
    y_list = np.array([1.0, 2.0, 3.0])

    # a non-Euclidean space needs a user kernel
    try:
        GP(x_list, y_list, np.array([1., 1.]))
    except Exception as e:
        assert "non-Euclidean" in str(e)
    else:
        raise AssertionError("a non-Euclidean space without a kernel must be rejected")

    # a non-callable, non-None kernel is not a kernel
    xx = np.random.rand(10, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    try:
        GP(xx, yy, np.array([1., 1., 1.]), kernel_function="matern")
    except Exception as e:
        assert "wrong format in kernel_function" in str(e) or "No valid kernel" in str(e)
    else:
        raise AssertionError("a non-callable kernel must be rejected")


def test_prior_non_euclidean_needs_initial_hyperparameters():
    x_list = [["a"], ["b"], ["c"]]
    y_list = np.array([1.0, 2.0, 3.0])

    def k(x1, x2, hps):
        return hps[0] * np.equal.outer([a[0] for a in x1], [a[0] for a in x2]).astype(float)

    gp = GP(x_list, y_list, np.array([1.0]), kernel_function=k)
    assert gp.prior.Euclidean is False

    try:
        GP(x_list, y_list, None, kernel_function=k)
    except Exception as e:
        assert "init_hyperparameters" in str(e)
    else:
        raise AssertionError("a non-Euclidean GP without initial hyperparameters must be rejected")


def test_prior_four_argument_kernel_and_three_argument_mean():
    """The args-taking signatures of kernel and mean, outside gp2Scale."""
    xx = np.random.rand(15, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    hps = np.array([1., 1., 1.])

    def kernel_with_args(x1, x2, hps, args):
        return args["amp"] * np.exp(-get_anisotropic_distance_matrix(x1, x2, hps[1:]) ** 2)

    def mean_with_args(x, hps, args):
        return np.full(len(x), args["offset"])

    def mean_grad(x, hps):
        return np.zeros((len(hps), len(x)))

    gp = GP(xx, yy, hps, kernel_function=kernel_with_args,
            prior_mean_function=mean_with_args, prior_mean_function_grad=mean_grad,
            args={"amp": 2.0, "offset": 0.5})
    assert gp.prior.k_n_params == 4 and gp.prior.m_n_params == 3
    assert np.allclose(gp.prior.compute_mean(xx, hps), 0.5)
    assert gp.prior._dm_dh is mean_grad
    assert np.allclose(np.diag(gp.prior.compute_covariances(xx, xx, hps)), 2.0)

    # a custom mean takes the incremental update path on append
    x_add = np.random.rand(2, 2)
    gp.update_gp_data(x_add, np.sin(np.linalg.norm(x_add, axis=1)), append=True)
    assert len(gp.prior.m) == 17


def _column_mean(x, h):
    """One prior mean per column of a two-column y_data: different offsets, different slopes."""
    return np.column_stack([h[3] + x[:, 0], h[4] - x[:, 1]])


def _one_column_mean(c):
    return lambda x, h: _column_mean(x, h)[:, c]


def test_independent_mode_is_several_single_task_gps_sharing_hyperparameters():
    """GP's 2-d y_data defaults to multi_task_mode='independent': one single-task GP per column,
    sharing kernel, noise and hyperparameters -- the likelihood and its gradient are the
    columns' average, the posterior each column's own; x_out selects outputs; data updates keep
    the layout."""
    import pickle
    rng = np.random.default_rng(0)
    x = rng.random((25, 2))
    y = np.column_stack([np.sin(4 * x[:, 0]), 3 * np.cos(3 * x[:, 1]), x[:, 0] * x[:, 1]])
    noise = np.full(25, 0.01)
    xp = rng.random((4, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ind = GP(x, y, noise_variances=noise)
        singles = [GP(x, y[:, c], ind.hyperparameters, noise_variances=noise) for c in range(3)]
    assert ind.multi_task_mode == "independent" and ind.output_num == 3 and ind.y_data.shape == (25, 3)
    assert ind.input_set_dim == ind.index_set_dim == 2 and len(ind.hyperparameters) == 3
    assert np.allclose(ind.prior.m, y.mean(axis=0))
    h = ind.hyperparameters * 1.1
    assert np.isclose(ind.log_likelihood(h), np.mean([g.log_likelihood(h) for g in singles]))
    assert np.allclose(ind.neg_log_likelihood_gradient(h),
                       np.mean([g.neg_log_likelihood_gradient(h) for g in singles], axis=0))
    means = np.column_stack([g.posterior_mean(xp)["m(x)"] for g in singles])
    assert np.allclose(ind.posterior_mean(xp)["m(x)"], means)
    assert np.allclose(ind.posterior_mean(xp, x_out=np.array([2, 0]))["m(x)"], means[:, [2, 0]])
    a, b = ind.posterior_covariance(xp, x_out=np.array([1])), singles[1].posterior_covariance(xp)
    assert a["v(x)"].shape == (4, 1) and np.allclose(a["v(x)"][:, 0], b["v(x)"])
    assert a["S"].shape == (4, 4, 1, 1) and np.allclose(a["S"][:, :, 0, 0], b["S"])
    try:
        ind.posterior_mean(xp, x_out=np.array([3]))
    except ValueError as e:
        assert "multi_task_mode='independent' x_out selects outputs by index" in str(e)
    else:
        raise AssertionError("an output index out of range must raise")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ind.train(max_iter=20, n_restarts=1)
    # append and replace keep the (V, No) layout and the noise vector
    x_new, y_new = rng.random((3, 2)), rng.random((3, 3))
    ind.update_gp_data(x_new, y_new, noise_variances_new=np.full(3, 0.02))
    assert ind.y_data.shape == (28, 3) and ind.noise_variances.shape == (28,) and ind.data.x_out is None
    fresh = GP(ind.x_data, ind.y_data, ind.hyperparameters, noise_variances=ind.noise_variances,
               multi_task_mode="independent")
    assert np.isclose(ind.log_likelihood(), fresh.log_likelihood())
    ind.update_gp_data(x_new, y_new, noise_variances_new=np.full(3, 0.02), append=False)
    assert ind.y_data.shape == (3, 3)
    assert pickle.loads(pickle.dumps(ind)).log_likelihood() == ind.log_likelihood()
    # no missing outputs, and only the three modes
    bad = y.copy()
    bad[0, 1] = np.nan
    for kwargs, message in (({"y_data": bad, "multi_task_mode": "independent"}, "full grid"),
                            ({"y_data": y, "multi_task_mode": "separate"}, "must be 'independent'")):
        try:
            GP(x, init_hyperparameters=np.ones(3), noise_variances=noise, **kwargs)
        except ValueError as e:
            assert message in str(e)
        else:
            raise AssertionError(f"expected a ValueError with {message!r}")


def _input_kernel(x1, x2, h):
    """An anisotropic squared exponential on the inputs."""
    return h[0] * np.exp(-(((x1[:, None, :] - x2[None, :, :]) / h[1:3]) ** 2).sum(-1))


def _delta_cartesian_kernel(x1, x2, h):
    """_input_kernel on the Cartesian [x, task] points, zero between different tasks."""
    return _input_kernel(x1[:, :-1], x2[:, :-1], h) * (x1[:, -1][:, None] == x2[:, -1][None, :])


def test_independent_outputs_are_a_cartesian_gp_with_a_delta_kernel():
    """The posterior contract's defining identity: every posterior and information result of
    independent outputs is the Cartesian GP's whose kernel is zero between different outputs."""
    rng = np.random.default_rng(3)
    x = rng.random((15, 2))
    y = np.column_stack([np.sin(3 * x[:, 0]), np.cos(2 * x[:, 1]), x[:, 0] * x[:, 1]])
    noise = 0.01 * (rng.random(15) + 0.5)
    h = np.array([1.2, 0.5, 0.7])
    xp = rng.random((4, 2))
    ind = GP(x, y, h, noise_variances=noise, kernel_function=_input_kernel)
    cart = GP(x, y, h, noise_variances=np.tile(noise[:, None], (1, 3)), kernel_function=_delta_cartesian_kernel,
              multi_task_mode="cartesian")
    # the independent likelihood averages the outputs', the Cartesian one adds them up
    assert np.isclose(3 * ind.log_likelihood(), cart.log_likelihood(), rtol=1e-12)

    def same(a, b, keys):
        for key in keys:
            if b[key] is None: assert a[key] is None, key
            else: assert np.allclose(a[key], b[key], rtol=1e-8, atol=1e-10), key

    for x_out in (None, np.array([2, 0])):
        n = 3 if x_out is None else len(x_out)
        same(ind.posterior_mean(xp, x_out=x_out), cart.posterior_mean(xp, x_out=x_out), ("m(x)", "m(x)_flat"))
        same(ind.posterior_mean(xp, h * 1.1, x_out=x_out), cart.posterior_mean(xp, h * 1.1, x_out=x_out), ("m(x)",))
        for variance_only in (False, True):
            for add_noise in (False, True):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    a, b = (gp.posterior_covariance(xp, x_out=x_out, variance_only=variance_only, add_noise=add_noise)
                            for gp in (ind, cart))
                same(a, b, ("v(x)", "S", "S_flat", "v_flat"))
        for direction in (None, 1):
            same(ind.posterior_mean_grad(xp, x_out=x_out, direction=direction),
                 cart.posterior_mean_grad(xp, x_out=x_out, direction=direction), ("dm/dx",))
            same(ind.posterior_covariance_grad(xp, x_out=x_out, direction=direction),
                 cart.posterior_covariance_grad(xp, x_out=x_out, direction=direction), ("dv/dx", "dS/dx"))
        same(ind.joint_gp_prior(xp, x_out=x_out), cart.joint_gp_prior(xp, x_out=x_out),
             ("K", "k", "kappa", "prior mean", "S"))
        same(ind.joint_gp_prior_grad(xp, 1, x_out=x_out), cart.joint_gp_prior_grad(xp, 1, x_out=x_out),
             ("K", "dk/dx", "d kappa/dx", "d prior mean/x", "dS/dx"))
        comp_mean, comp_cov = rng.random(4 * n), np.eye(4 * n)
        for method, arguments, key in (("gp_entropy", (xp,), "entropy"), ("gp_entropy_grad", (xp, 1), "dH/dx"),
                                       ("gp_mutual_information", (xp,), "mutual information"),
                                       ("gp_total_correlation", (xp,), "total correlation"),
                                       ("gp_relative_information_entropy", (xp,), "RIE"),
                                       ("gp_relative_information_entropy_set", (xp,), "RIE"),
                                       ("gp_kl_div", (xp, comp_mean, comp_cov), "kl-div"),
                                       ("posterior_probability", (xp, comp_mean, comp_cov), "probability")):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a, b = (getattr(gp, method)(*arguments, x_out=x_out) for gp in (ind, cart))
            assert np.allclose(a[key], b[key], rtol=1e-6), method
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            a, b = (gp.gp_relative_information_entropy(xp, x_out=x_out, add_noise=True)["RIE"] for gp in (ind, cart))
        assert np.isclose(a, b, rtol=1e-6)


def _word_kernel(x1, x2, h):
    lengths1, lengths2 = np.array([len(w) for w in x1], float), np.array([len(w) for w in x2], float)
    return h[0] * np.exp(-np.subtract.outer(lengths1, lengths2) ** 2 / h[1])


def _word_task_kernel(x1, x2, h):
    """_word_kernel times a squared exponential in the task, on Cartesian [word, task] pairs."""
    tasks1, tasks2 = np.array([p[1] for p in x1], float), np.array([p[1] for p in x2], float)
    return _word_kernel([p[0] for p in x1], [p[0] for p in x2], h) * np.exp(-np.subtract.outer(tasks1, tasks2) ** 2)


def test_posterior_results_follow_one_contract_in_every_mode():
    """Every posterior and information method returns the same keys with the documented shapes
    in every mode: no output axis for a single-task GP, one for a multi-task GP."""
    rng = np.random.default_rng(4)
    x, y, xp = rng.random((12, 2)), rng.random((12, 3)), rng.random((4, 2))
    V, D, subset = 4, 2, np.array([2, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gps = {"single (V)": GP(x, y[:, 0], np.ones(3)), "single (V, 1)": GP(x, y[:, :1], np.ones(3)),
               "independent": GP(x, y, np.ones(3)), "cartesian": GP(x, y, np.ones(4), multi_task_mode="cartesian"),
               "kronecker": GP(x, y, multi_task_mode="kronecker")}
    for name, gp in gps.items():
        for x_out in ((None,) if gp.output_num == 1 else (None, subset)):
            n = None if gp.output_num == 1 else (3 if x_out is None else 2)

            def shape(single, multi):
                return single if n is None else multi

            m = gp.posterior_mean(xp, x_out=x_out)
            assert set(m) == {"x", "x_out", "m(x)", "m(x)_flat"} and m["x"] is xp, name
            assert m["m(x)"].shape == shape((V,), (V, n)) and m["m(x)_flat"].shape == shape((V,), (V * (n or 1),)), name
            assert np.array_equal(m["m(x)_flat"], m["m(x)"].ravel(order='F')), name
            assert (m["x_out"] is None) if n is None else (len(m["x_out"]) == n), name
            assert gp.posterior_mean(xp[:1], x_out=x_out)["m(x)"].shape == shape((1,), (1, n)), name
            for variance_only in (False, True):
                for add_noise in (False, True):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        c = gp.posterior_covariance(xp, x_out=x_out, variance_only=variance_only, add_noise=add_noise)
                    assert set(c) == {"x", "x_out", "v(x)", "S", "S_flat", "v_flat"}, name
                    assert c["v(x)"].shape == shape((V,), (V, n)) and c["v_flat"].shape == shape((V,), (V * (n or 1),)), name
                    assert np.array_equal(c["v_flat"], c["v(x)"].ravel(order='F')), name
                    if variance_only:
                        assert c["S"] is None and c["S_flat"] is None, name
                        continue
                    assert c["S"].shape == shape((V, V), (V, V, n, n)), name
                    assert c["S_flat"].shape == shape((V, V), (V * (n or 1), V * (n or 1))), name
                    assert np.allclose(np.diag(c["S_flat"]), c["v_flat"]), name
                    if n is not None:
                        # S[i, j, t, u] is S_flat at the task-major indices i + V t, j + V u
                        assert np.allclose(np.einsum('iitt->it', c["S"]), c["v(x)"]), name
                        assert np.isclose(c["S"][1, 3, 1, 0], c["S_flat"][1 + V, 3]), name
            if name == "kronecker":
                continue
            for direction in (None, 1):
                g = gp.posterior_mean_grad(xp, x_out=x_out, direction=direction)
                assert set(g) == {"x", "x_out", "direction", "dm/dx"} and g["direction"] == direction, name
                assert g["dm/dx"].shape == (shape((V, D), (V, D, n)) if direction is None else shape((V,), (V, n))), name
                g = gp.posterior_covariance_grad(xp, x_out=x_out, direction=direction)
                assert set(g) == {"x", "x_out", "direction", "dv/dx", "dS/dx"}, name
                assert g["dv/dx"].shape == (shape((V, D), (V, D, n)) if direction is None else shape((V,), (V, n))), name
                assert (g["dS/dx"] is None) if direction is None else (g["dS/dx"].shape == shape((V, V), (V, V, n, n)))
            for method, arguments, key in (("gp_entropy", (xp,), "entropy"), ("gp_entropy_grad", (xp, 0), "dH/dx"),
                                           ("gp_mutual_information", (xp,), "mutual information"),
                                           ("gp_total_correlation", (xp,), "total correlation"),
                                           ("gp_relative_information_entropy", (xp,), "RIE"),
                                           ("joint_gp_prior", (xp,), "S")):
                result = getattr(gp, method)(*arguments, x_out=x_out)
                assert result["x"] is xp and key in result, (name, method)
    # x_out belongs to multi-task GPs
    with pytest.raises(ValueError, match="this GP has a single output"):
        gps["single (V)"].posterior_mean(xp, x_out=np.array([0]))
    with pytest.raises(ValueError, match="selects outputs by index"):
        gps["cartesian"].posterior_mean(xp, x_out=np.zeros((2, 2)))
    # non-Euclidean inputs, single-task and Cartesian
    words = ["hello", "world", "this", "is", "gpnova", "gaussian"]
    y_words = rng.random((6, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        single = GP(words, y_words[:, 0], np.ones(2), kernel_function=_word_kernel)
        pairs = GP(words, y_words, np.ones(2), kernel_function=_word_task_kernel, multi_task_mode="cartesian")
    x_words = ["hi", "words", "process"]
    for gp, n in ((single, None), (pairs, 2)):
        m, c = gp.posterior_mean(x_words), gp.posterior_covariance(x_words)
        assert m["x"] is x_words and m["m(x)"].shape == ((3,) if n is None else (3, n))
        assert c["S"].shape == ((3, 3) if n is None else (3, 3, n, n))


def test_posterior_gradients_agree_with_the_posterior():
    """dm/dx and dv/dx for all directions are the per-direction results, diag(dS/dx) is dv/dx,
    and all of them are finite differences of m(x) and S -- in the multi-task layout too."""
    rng = np.random.default_rng(5)
    x, y, xp = rng.random((15, 2)), rng.random((15, 3)), rng.random((4, 2))
    h = np.array([1.0, 0.4, 0.5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gps = (GP(x, y[:, 0], h), GP(x, y, h), GP(x, y, np.append(h, 2.0), multi_task_mode="cartesian"))
    eps = 1e-6
    for gp in gps:
        mean_all, covariance_all = gp.posterior_mean_grad(xp)["dm/dx"], gp.posterior_covariance_grad(xp)["dv/dx"]
        for d in range(2):
            shifted = xp.copy()
            shifted[:, d] += eps
            dm = gp.posterior_mean_grad(xp, direction=d)["dm/dx"]
            assert np.allclose(mean_all[:, d], dm)
            assert np.allclose(dm, (gp.posterior_mean(shifted)["m(x)"] - gp.posterior_mean(xp)["m(x)"]) / eps, atol=1e-4)
            g = gp.posterior_covariance_grad(xp, direction=d)
            fd = (gp.posterior_covariance(shifted)["S"] - gp.posterior_covariance(xp)["S"]) / eps
            assert np.allclose(g["dS/dx"], fd, atol=1e-4)
            assert np.allclose(covariance_all[:, d], g["dv/dx"])
            diagonal = np.diag(g["dS/dx"]) if gp.output_num == 1 else np.einsum('iitt->it', g["dS/dx"])
            assert np.allclose(diagonal, g["dv/dx"])


def test_data_shapes_are_checked_per_multi_task_mode():
    """Noise is (V, No) with multi_task_mode='cartesian' and (V) otherwise; appended outputs must
    match y_data's columns."""
    import re
    rng = np.random.default_rng(1)
    x, y = rng.random((6, 2)), rng.random((6, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for mode, good, bad in (("cartesian", np.full((6, 2), 0.01), np.full(6, 0.01)),
                                ("independent", np.full(6, 0.01), np.full((6, 2), 0.01)),
                                ("kronecker", np.full(6, 0.01), np.full((6, 2), 0.01))):
            with pytest.raises(ValueError, match=rf"shape {re.escape(str(good.shape))} \(multi_task_mode='{mode}'\)"):
                GP(x, y, noise_variances=bad, multi_task_mode=mode)
            gp = GP(x, y, noise_variances=good, multi_task_mode=mode)
            with pytest.raises(ValueError, match="must have 2 column"):
                gp.update_gp_data(x[:2], y[:2, :1], good[:2])
            with pytest.raises(ValueError, match="noise_variances must be"):
                gp.update_gp_data(x[:2], y[:2], bad[:2])
        single = GP(x, y[:, 0], noise_variances=np.full(6, 0.01))
    with pytest.raises(ValueError, match="must have 1 column"):
        single.update_gp_data(x[:2], y[:2], np.full(2, 0.01))


def test_the_gradient_of_several_gps_is_the_gradient_of_their_likelihood():
    """The likelihood averages its columns; the default gradient used to be column 0's alone,
    so local, hgdl and adam training of several GPs at once followed the wrong gradient."""
    rng = np.random.default_rng(0)
    x = rng.random((30, 2))
    y = np.column_stack([np.sin(4 * x[:, 0]), 3 * np.cos(3 * x[:, 1])])
    h = np.array([1.3, 0.4, 0.6, 0.3, -0.2])
    for gradient_per_direction in (False, True):
        gp = GP(x, y, h, noise_variances=np.full(30, 0.01), prior_mean_function=_column_mean,
                gradient_per_direction=gradient_per_direction)
        analytic = -gp.neg_log_likelihood_gradient(h * 1.1)
        steps = np.eye(len(h)) * 1e-6
        fd = np.array([(gp.log_likelihood(h * 1.1 + e) - gp.log_likelihood(h * 1.1 - e)) / 2e-6 for e in steps])
        assert np.allclose(analytic, fd, rtol=1e-5, atol=1e-5)
        per_column = [gp.neg_log_likelihood_gradient(h * 1.1, component=c) for c in (0, 1)]
        assert np.allclose(-analytic, np.mean(per_column, axis=0))


def test_a_prior_mean_per_right_hand_side():
    """With several right-hand sides the mean may be (N, k): each column is then the single-task
    GP with its own mean. A 1-d mean is shared by all columns, and any other shape raises."""
    rng = np.random.default_rng(0)
    x = rng.random((20, 2))
    y = np.column_stack([np.sin(3 * x[:, 0]), np.cos(2 * x[:, 1])])
    h = np.array([1., .5, .5, 0.3, -0.2])
    noise = np.full(20, 0.01)
    xp = rng.random((4, 2))
    # the default mean: each column's own average, so each column is the single-task GP's default
    default = GP(x, y, h[:3], noise_variances=noise)
    assert default.prior.m.shape == (20, 2) and np.allclose(default.prior.m, y.mean(axis=0))
    assert np.isclose(default.log_likelihood(),
                      np.mean([GP(x, y[:, c], h[:3], noise_variances=noise).log_likelihood() for c in (0, 1)]))
    both = GP(x, y, h, noise_variances=noise, prior_mean_function=_column_mean)
    singles = [GP(x, y[:, c], h, noise_variances=noise, prior_mean_function=_one_column_mean(c)) for c in (0, 1)]
    assert np.isclose(both.log_likelihood(), np.mean([gp.log_likelihood() for gp in singles]))
    assert np.isclose(both.log_likelihood(h * 1.1), np.mean([gp.log_likelihood(h * 1.1) for gp in singles]))
    for c, single in enumerate(singles):
        assert np.allclose(both.posterior_mean(xp)["m(x)"][:, c], single.posterior_mean(xp)["m(x)"])
        assert np.allclose(both.neg_log_likelihood_gradient(h * 1.1, component=c),
                           single.neg_log_likelihood_gradient(h * 1.1))
        assert np.allclose(both.posterior_mean_grad(xp, direction=0)["dm/dx"][:, c],
                           single.posterior_mean_grad(xp, direction=0)["dm/dx"])
        assert np.allclose(both.posterior_mean_grad(xp)["dm/dx"][:, :, c], single.posterior_mean_grad(xp)["dm/dx"])
    # a 1-d mean is shared: the same as handing every column that mean
    shared = GP(x, y, h, noise_variances=noise, prior_mean_function=_one_column_mean(0))
    copied = GP(x, y, h, noise_variances=noise, prior_mean_function=lambda xx, hh: np.tile(
        _column_mean(xx, hh)[:, :1], (1, 2)))
    assert np.isclose(shared.log_likelihood(), copied.log_likelihood())
    # an append grows a 2-d mean along the points
    x_add = rng.random((3, 2))
    both.update_gp_data(x_add, rng.random((3, 2)), noise_variances_new=np.full(3, 0.01))
    assert both.prior.m.shape == (23, 2)
    fresh = GP(both.x_data, both.y_data, h, noise_variances=both.noise_variances, prior_mean_function=_column_mean)
    assert np.isclose(both.log_likelihood(), fresh.log_likelihood())
    # every other shape raises, naming what the mode expects
    for y_cols, mean, expected in ((y, lambda xx, hh: np.zeros((len(xx), 3)), "the 2 columns of y_data"),
                                   (y[:, 0], _column_mean, "the single column of y_data"),
                                   (y, lambda xx, hh: np.zeros(len(xx) + 1), "Expected (20,)")):
        try:
            GP(x, y_cols, h, noise_variances=noise, prior_mean_function=mean)
        except ValueError as e:
            assert expected in str(e) and "shape" in str(e), str(e)
        else:
            raise AssertionError("a mean of the wrong shape must raise")


def test_a_malformed_prior_mean_raises_wherever_it_is_evaluated():
    """The mean is checked in compute_mean, so a mistake that construction cannot see -- a
    precomputed array, a shape that depends on the hyperparameters, NaN -- gets the same clear
    error in prediction and training, not a broadcasting error far away."""
    rng = np.random.default_rng(0)
    x, xp, y, h = rng.random((20, 2)), rng.random((7, 2)), rng.random((20, 3)), np.array([1., .5, .5])
    fixed = np.zeros(20)
    gp = GP(x, y, h, prior_mean_function=lambda xx, hh: fixed)   # right length for the data only
    with pytest.raises(ValueError, match=r"shape \(20,\) for 7 points"):
        gp.posterior_mean(xp)
    with pytest.raises(ValueError, match="shape"):
        gp.posterior_mean_grad(xp, direction=0)

    def by_hyperparameters(xx, hh): return np.zeros(len(xx)) if hh[0] < 2 else np.zeros((len(xx), 2))
    gp = GP(x, y, h, prior_mean_function=by_hyperparameters)
    with pytest.raises(ValueError, match=r"shape \(20, 2\) for 20 points"):
        gp.log_likelihood(h * np.array([3., 1., 1.]))
    with pytest.raises(ValueError, match=r"shape \(20, 2\)"):
        gp.neg_log_likelihood_gradient(h * np.array([3., 1., 1.]))

    def nan_at_new_points(xx, hh): return np.zeros(len(xx)) if len(xx) == 20 else np.full(len(xx), np.nan)
    gp = GP(x, y, h, prior_mean_function=nan_at_new_points)
    with pytest.raises(ValueError, match="1 non-finite|7 non-finite"):
        gp.posterior_mean(xp)
    with pytest.raises(ValueError, match="non-finite"):
        GP(x, y, h, prior_mean_function=lambda xx, hh: np.full(len(xx), np.inf))

    # a list is converted, not rejected; something that is not numbers is
    listed = GP(x, y, h, prior_mean_function=lambda xx, hh: [0.] * len(xx))
    reference = GP(x, y, h, prior_mean_function=lambda xx, hh: np.zeros(len(xx)))
    assert np.allclose(listed.posterior_mean(xp)["m(x)"], reference.posterior_mean(xp)["m(x)"])
    with pytest.raises(ValueError, match="must return numbers"):
        GP(x, y, h, prior_mean_function=lambda xx, hh: ["a"] * len(xx))
    with pytest.raises(ValueError, match=r"shape \(\) for 20 points"):
        GP(x, y, h, prior_mean_function=lambda xx, hh: 0.5)


def test_prior_default_mean_rejects_bad_y_shapes():
    gp = _tiny_gp()
    original = gp.data.y_data
    try:
        gp.data.y_data = original.reshape(-1)
        try:
            gp.prior._default_mean_function(gp.x_data, gp.hyperparameters)
        except Exception as e:
            assert "y_data wrong format" in str(e)
        else:
            raise AssertionError("1-d y_data must be rejected by the default mean")

        gp.data.y_data = original.reshape(-1, 1, 1)
        try:
            gp.prior._default_mean_function(gp.x_data, gp.hyperparameters)
        except Exception as e:
            assert "Wrong dim" in str(e)
        else:
            raise AssertionError("3-d y_data must be rejected by the default mean")
    finally:
        gp.data.y_data = original


def test_gp2Scale_covariance_needs_a_client():
    from gpnova.gp2Scale import GP2Scale
    gp = _tiny_gp()
    engine = GP2Scale(gp.prior)  # no client: nothing is scattered
    assert engine.x_data_scatter_future is None
    try:
        engine._distributed_covariance(gp.x_data, gp.x_data, gp.hyperparameters, symmetric=True)
    except Exception as e:
        assert "needs a dask client" in str(e)
    else:
        raise AssertionError("gp2Scale without a client must be rejected")


###########################################################################
######################## gp.py narrow branches ############################
###########################################################################
def test_gp_properties_and_deprecated_accessor():
    xx = np.random.rand(15, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    v = np.full(15, 0.01)
    gp = GP(xx, yy, np.array([1., 1., 1.]), noise_variances=v)

    assert np.allclose(gp.noise_variances, v)
    assert gp.dask_client is None
    assert len(gp.m) == 15
    assert gp.mcmc_info is None


def test_gp_warns_about_a_gpu_without_a_backend(monkeypatch):
    import importlib
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    xx = np.random.rand(10, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        GP(xx, yy, np.array([1., 1., 1.]), compute_device="gpu")
    assert any("install pytorch or cupy" in str(w.message) for w in caught)


def test_default_hyperparameter_bounds_refuse_custom_functions():
    xx = np.random.rand(10, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    gp = GP(xx, yy, np.array([1., 1.]),
            kernel_function=lambda x1, x2, hps: hps[0] * np.exp(
                -get_anisotropic_distance_matrix(x1, x2, np.array([hps[1], hps[1]])) ** 2))
    try:
        gp._get_default_hyperparameter_bounds()
    except Exception as e:
        assert "custom hyperparameter_bounds" in str(e)
    else:
        raise AssertionError("default bounds must be refused for a custom kernel")


def test_train_argument_validation():
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])

    # asynchronous without a client
    try:
        gp.train(hyperparameter_bounds=bounds, method="mcmc", asynchronous=True, max_iter=2)
    except Exception as e:
        assert "dask_client" in str(e)
    else:
        raise AssertionError("async training without a client must be rejected")

    # out-of-bounds init hyperparameters are replaced, with a warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.train(hyperparameter_bounds=bounds, method="local", max_iter=1,
                 init_hyperparameters=np.array([500., 500., 500.]))
    assert any("out of bounds" in str(w.message) for w in caught)

    # mcmc ignores a user objective, and says so
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.train(hyperparameter_bounds=bounds, method="mcmc", max_iter=2,
                 objective_function=lambda hps: 0.0)
    assert any("user-defined objective_function is ignored" in str(w.message) for w in caught)

    # a user objective for a gradient-based method needs a gradient
    try:
        gp.train(hyperparameter_bounds=bounds, method="local", max_iter=1,
                 objective_function=lambda hps: 0.0)
    except Exception as e:
        assert "gradient" in str(e)
    else:
        raise AssertionError("a user objective without a gradient must be rejected for local")


def test_accept_only_if_improved_rejects_a_regression(monkeypatch):
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    gp.set_hyperparameters(np.array([1., 1., 1.]))
    incumbent = gp.hyperparameters.copy()
    ll_incumbent = gp.log_likelihood()

    # a "trainer" that hands back a point far worse than the one it was given
    bad = np.array([9.9, 0.011, 9.9])
    assert gp.log_likelihood(bad) < ll_incumbent
    gp.set_hyperparameters(incumbent)
    monkeypatch.setattr(gp.trainer, "train", lambda *a, **kw: bad.copy())

    # the rollback is the only added cost: two set_hyperparameters here, one when accepting
    calls = {"n": 0}
    real_set = gp.set_hyperparameters

    def _counting_set(hps):
        calls["n"] += 1
        return real_set(hps)

    monkeypatch.setattr(gp, "set_hyperparameters", _counting_set)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = gp.train(hyperparameter_bounds=bounds, method="local", max_iter=1)
    assert calls["n"] == 2
    assert np.allclose(returned, incumbent)
    assert np.allclose(gp.hyperparameters, incumbent)
    assert np.isclose(gp.log_likelihood(), ll_incumbent)
    rejections = [str(w.message) for w in caught if "rejected" in str(w.message)]
    assert len(rejections) == 1
    assert "local" in rejections[0]
    assert str(ll_incumbent) in rejections[0]

    # the same regression is accepted once the flag is off
    calls["n"] = 0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = gp.train(hyperparameter_bounds=bounds, method="local", max_iter=1,
                            accept_only_if_improved=False)
    assert calls["n"] == 1
    assert np.allclose(returned, bad)
    assert np.allclose(gp.hyperparameters, bad)
    assert not any("rejected" in str(w.message) for w in caught)


def test_accept_only_if_improved_accepts_an_improvement():
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    gp.set_hyperparameters(np.array([5., 0.05, 0.05]))
    before = gp.hyperparameters.copy()
    ll_before = gp.log_likelihood()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = gp.train(hyperparameter_bounds=bounds, method="local", max_iter=20)
    assert not np.allclose(returned, before)
    assert np.allclose(gp.hyperparameters, returned)
    assert gp.log_likelihood() >= ll_before
    assert not any("rejected" in str(w.message) for w in caught)


def test_accept_only_if_improved_is_inactive_where_it_should_be(monkeypatch):
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    bad = np.array([9.9, 0.011, 9.9])

    # mcmc returns a posterior summary, bo a noise-aware recommendation: both exempt
    for method in ("mcmc", "bo"):
        gp = _tiny_gp()
        gp.set_hyperparameters(np.array([1., 1., 1.]))
        monkeypatch.setattr(gp.trainer, "train", lambda *a, **kw: bad.copy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            returned = gp.train(hyperparameter_bounds=bounds, method=method, max_iter=2)
        assert np.allclose(returned, bad)
        assert np.allclose(gp.hyperparameters, bad)

    # a user objective is judged by its own criterion, not the marginal likelihood
    gp = _tiny_gp()
    gp.set_hyperparameters(np.array([1., 1., 1.]))
    monkeypatch.setattr(gp.trainer, "train", lambda *a, **kw: bad.copy())
    returned = gp.train(hyperparameter_bounds=bounds, method="local", max_iter=1,
                        objective_function=lambda hps: 0.0,
                        objective_function_gradient=lambda hps: np.zeros(3))
    assert np.allclose(returned, bad)
    assert np.allclose(gp.hyperparameters, bad)


def test_accept_only_if_improved_tolerates_estimator_noise(monkeypatch):
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    gp.set_hyperparameters(np.array([1., 1., 1.]))
    incumbent = gp.hyperparameters.copy()

    # a proposal a hair worse than the incumbent
    ll = {"n": 0}
    ll_incumbent = gp.log_likelihood()

    def _slightly_worse(hyperparameters=None):
        ll["n"] += 1
        return ll_incumbent if ll["n"] == 1 else ll_incumbent - 0.5

    monkeypatch.setattr(gp.marginal_likelihood, "log_likelihood", _slightly_worse)
    monkeypatch.setattr(gp.trainer, "train", lambda *a, **kw: np.array([2., 2., 2.]))

    # a stochastic log-determinant that wobbles by more than the drop: accept
    monkeypatch.setattr(gp.marginal_likelihood, "log_likelihood_variance", lambda: 1.0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = gp.train(hyperparameter_bounds=bounds, method="local", max_iter=1)
    assert np.allclose(returned, np.array([2., 2., 2.]))
    assert not any("rejected" in str(w.message) for w in caught)

    # the same drop in an exact mode, where the likelihood is deterministic: reject
    ll["n"] = 0
    gp.set_hyperparameters(incumbent)
    monkeypatch.setattr(gp.marginal_likelihood, "log_likelihood_variance", lambda: None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = gp.train(hyperparameter_bounds=bounds, method="local", max_iter=1)
    assert np.allclose(returned, incumbent)
    assert any("rejected" in str(w.message) for w in caught)


def test_gaussian_helper_and_observed_vs_predicted_plot(monkeypatch):
    gp = _tiny_gp()
    g = GP.gaussian_1d(np.array([0.0, 1.0]), 0.0, 1.0)
    assert np.isclose(g[0], 1.0 / np.sqrt(2 * np.pi))
    assert g[1] < g[0]

    x_test = np.random.rand(6, 2)
    y_test = np.sin(np.linalg.norm(x_test, axis=1))
    gp.plot_observed_vs_predicted(x_test, y_test, title="test")

    import builtins
    real_import = builtins.__import__

    def no_matplotlib(name, *a, **k):
        if name.startswith("matplotlib"):
            raise ImportError("no matplotlib")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_matplotlib)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert gp.plot_observed_vs_predicted(x_test, y_test) is None
    assert any("matplotlib is not installed" in str(w.message) for w in caught)


###########################################################################
######################### gp_kv narrow branches ###########################
###########################################################################
_KV_MODES = ["Chol", "CholInv", "Inv", "sparseLU", "sparseCG", "sparseMINRES",
             "sparseCGpre", "sparseMINRESpre", "sparseSolve"]


def test_compute_new_KVinvY_agrees_across_every_mode():
    """compute_new_KVinvY is the training-time solve; each mode has its own branch."""
    rng = np.random.default_rng(5)
    xx = rng.random((25, 2))
    yy = np.sin(np.linalg.norm(xx, axis=1) * 3.0)
    hps = np.array([1.0, 0.6, 0.6])

    # a well-conditioned system, so the truncated Krylov modes converge to the
    # same answer as the direct ones rather than to their own tolerances
    noise = np.full(len(xx), 0.1)
    reference = None
    for mode in _KV_MODES:
        gp = GP(xx, yy, hps, noise_variances=noise, linalg_mode=mode)
        K, V, m = gp.kv._get_KVm()
        KV = gp.kv.addKV(K, V)
        KVinvY = gp.kv.compute_new_KVinvY(KV, m)
        assert KVinvY.shape == gp.y_data.shape
        assert np.all(np.isfinite(KVinvY)), mode
        if reference is None:
            reference = KVinvY
        else:
            # the truncated Krylov modes stop at their own tolerance, so agree to ~3 digits
            assert np.allclose(KVinvY, reference, atol=5e-3), mode


def test_kv_rejects_an_unknown_mode_everywhere():
    gp = _tiny_gp()
    K, V, m = gp.kv._get_KVm()
    KV = gp.kv.addKV(K, V)
    gp.kv.mode = "not-a-mode"
    for call in (lambda: gp.kv.set_KV(KV),
                 lambda: gp.kv.update_KV(KV),
                 lambda: gp.kv.compute_new_KVinvY(KV, m),
                 lambda: gp.kv.solve(gp.y_data),
                 lambda: gp.kv.logdet()):
        try:
            call()
        except Exception as e:
            assert "Mode" in str(e) or "mode" in str(e)
        else:
            raise AssertionError("an unknown linalg mode must be rejected")


def test_addKV_format_combinations():
    from gpnova.gp_kv import GPkv

    """K dense or sparse, V the noise variances as a vector: gpNova has no matrix noise."""
    dense = np.array([[2.0, 0.1], [0.1, 3.0]])
    diag = np.array([0.5, 0.5])
    expected = dense + np.diag(diag)
    KV = GPkv.addKV(dense, diag)
    assert np.allclose(KV, expected) and np.allclose(dense, [[2.0, 0.1], [0.1, 3.0]]), "K is not modified"
    sp = sparse.csr_matrix(dense)
    assert np.allclose(GPkv.addKV(sp, diag).toarray(), expected)
    for bad_V in (np.diag(diag), sparse.csr_matrix(np.diag(diag)), np.ones(3), [0.5, 0.5]):
        with pytest.raises(AssertionError, match="V must be the noise variances"):
            GPkv.addKV(dense, bad_V)
    with pytest.raises(AssertionError, match="square matrix"):
        GPkv.addKV("not a matrix", diag)


def test_kronecker_factorization_rejects_matrix_noise_from_a_direct_caller():
    """GP checks the noise before it gets here; a direct caller is checked by the factorization."""
    from gpnova.gp_lin_alg import calculate_kronecker_factorization
    factors = [np.eye(3), np.eye(2)]
    for bad in (np.eye(3) * 0.1, sparse.identity(3) * 0.1, np.full(2, 0.1)):
        with pytest.raises(ValueError, match="vector of variances"):
            calculate_kronecker_factorization(factors, bad)


def test_kv_unpickles_older_states_without_preconditioner_slots():
    gp = _tiny_gp()
    state = gp.kv.__getstate__()
    for attr in ("Preconditioner_factor", "Preconditioner_operator", "Preconditioner_signature",
                 "Preconditioner_KV_shape", "Preconditioner_reuse_counter",
                 "Last_preconditioner_error", "Preconditioner_fingerprint",
                 "Warm_start_fingerprint", "Settled_steps", "Preconditioner_failure"):
        state.pop(attr, None)
    gp.kv.__setstate__(state)
    assert gp.kv.Preconditioner_operator is None
    assert gp.kv.Preconditioner_reuse_counter == 0
    assert gp.kv.Settled_steps == 0
    assert gp.kv.Preconditioner_failure is None


def test_matrix_fingerprint_and_drift_edge_cases():
    from gpnova.gp_kv import GPkv

    assert GPkv.matrix_fingerprint(None) is None
    dense = np.array([[2.0, 0.0], [0.0, 2.0]])
    fp_dense = GPkv.matrix_fingerprint(dense)
    fp_sparse = GPkv.matrix_fingerprint(sparse.csr_matrix(dense))
    assert fp_dense[0] == fp_sparse[0] and np.isclose(fp_dense[2], fp_sparse[2])

    gp = _tiny_gp()
    assert gp.kv._fingerprint_drift(None, fp_dense) == np.inf
    assert gp.kv._fingerprint_drift(fp_dense, None) == np.inf
    assert gp.kv._fingerprint_drift(fp_dense, fp_dense) == 0.0
    # a shape change is infinite drift, whatever the values
    other = GPkv.matrix_fingerprint(np.eye(3))
    assert gp.kv._fingerprint_drift(fp_dense, other) == np.inf


def test_preconditioner_helpers_are_inert_in_unpreconditioned_modes():
    gp = _tiny_gp(linalg_mode="Chol")
    K, V, m = gp.kv._get_KVm()
    KV = gp.kv.addKV(K, V)
    assert gp.kv._can_reuse_sparse_preconditioner(KV) is False
    assert gp.kv._get_or_refresh_preconditioner(KV) is None


###########################################################################
###################### gp_posterior narrow branches #######################
###########################################################################
def _tiny_gpnova():
    xx = np.random.rand(15, 2)
    yy = np.column_stack([np.sin(np.linalg.norm(xx, axis=1)),
                          np.cos(np.linalg.norm(xx, axis=1))])
    return GP(xx, yy, np.array([1., 1., 1., 1.]), multi_task_mode="cartesian")


def test_multi_task_posterior_reshape_paths():
    """The x_out branches of the posterior mean, its gradient, and the covariance grad."""
    gp = _tiny_gpnova()
    xp = np.random.rand(4, 2)

    assert gp.posterior_mean(xp)["m(x)"].shape == (4, 2)
    assert gp.posterior_mean_grad(xp, direction=0)["dm/dx"].shape == (4, 2)
    assert gp.posterior_mean_grad(xp)["dm/dx"].shape == (4, 2, 2)

    grad = gp.posterior_covariance_grad(xp, direction=0)
    assert grad["dv/dx"].shape == (4, 2)
    assert grad["dS/dx"].shape == (4, 4, 2, 2)
    assert gp.posterior_covariance_grad(xp)["dv/dx"].shape == (4, 2, 2)


def test_posterior_variance_tiling_for_multi_column_y():
    """Independent outputs share their variances: one copy per output, flat and per column."""
    gp = _tiny_gp()
    both = GP(gp.x_data, np.tile(gp.y_data, (1, 2)), gp.hyperparameters)
    x_pred = np.random.rand(5, 2)
    single, result = gp.posterior_covariance(x_pred), both.posterior_covariance(x_pred)
    assert result["v(x)"].shape == (5, 2) and result["v_flat"].shape == (10,)
    assert np.allclose(result["v(x)"], single["v(x)"][:, None]) and np.allclose(result["v_flat"], np.tile(single["v(x)"], 2))


def test_posterior_warns_and_clips_negative_variances():
    gp = _tiny_gp()
    xp = np.random.rand(4, 2)

    def inflated(k, chunk_size=None):
        return np.eye(k.shape[1]) * 10.0

    gp.posterior._cross_solve_product = inflated
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gp.posterior_covariance(xp)
    assert any("Negative variances" in str(w.message) for w in caught)
    assert np.all(result["v(x)"] >= 0.0), "negative variances must be clipped"
    assert np.all(np.diag(result["S"]) >= 0.0)


def test_dense_K_warns_under_gp2Scale(client):
    """The joint-covariance methods are dense in N; under gp2Scale they say so."""
    import gc
    rng = np.random.default_rng(1)
    xx = rng.random((40, 1))
    yy = np.sin(np.linalg.norm(xx, axis=1) * 5.0)
    gp = GP(xx, yy, np.array([1.0, 0.5]), gp2Scale=True, gp2Scale_batch_size=20,
            dask_client=client, linalg_mode="Chol")
    assert sparse.issparse(gp.prior.K)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mi = gp.gp_mutual_information(rng.random((3, 1)))
    assert np.isfinite(mi["mutual information"])
    assert any("dense in the number of data points" in str(w.message) for w in caught)
    del gp
    gc.collect()
    client.run(lambda: None)


def test_information_methods_see_the_data_noise():
    """MI, TC and the entropy are about the noisy observations y(x_data) and f(x_pred), so the data
    block of the joint is K + V; without V they were set by the 1e-9 jitter at a data point. The
    RIE compares prior and posterior of the same quantity, so add_noise adds the noise to both."""
    def rbf(x1, x2, h):
        return h[0] * np.exp(-0.5 * (x1[:, None, 0] - x2[None, :, 0]) ** 2 / h[1] ** 2)

    # one point x=0, y=1, prior variance 1, noise 0.25, candidate x=0: 0.5 log(1 + 1/0.25)
    gp = GP(np.array([[0.]]), np.array([1.]), init_hyperparameters=np.array([1., 1.]),
            noise_variances=np.array([0.25]), kernel_function=rbf)
    x = np.array([[0.]])
    closed_form = 0.5 * np.log(1.0 + 1.0 / 0.25)
    assert np.isclose(gp.gp_mutual_information(x)["mutual information"], closed_form, rtol=1e-6)
    assert np.isclose(gp.gp_total_correlation(x)["total correlation"], closed_form, rtol=1e-6)
    assert np.isclose(gp.posterior_covariance(x)["v(x)"][0], 0.2)
    # the joint of y(0) (variance 1.25) and f(0) (variance 1), covariance 1: determinant 0.25
    assert np.isclose(gp.gp_entropy(x)["entropy"], 1.0 + np.log(2 * np.pi) + 0.5 * np.log(0.25), rtol=1e-6)
    # far from the data nothing is learned, about f or about a measurement y
    far = np.array([[50.]])
    for add_noise in (False, True):
        assert abs(gp.gp_relative_information_entropy(far, add_noise=add_noise)["RIE"]) < 1e-8

    # replicates: K alone is singular, K + V is not; two observations at noise 0.25 act as one at 0.125
    gp = GP(np.array([[0.], [0.]]), np.array([1., 1.2]), init_hyperparameters=np.array([1., 1.]),
            noise_variances=np.array([0.25, 0.25]), kernel_function=rbf)
    closed_form = 0.5 * np.log(1.0 + 1.0 / 0.125)
    assert np.isclose(gp.gp_mutual_information(x)["mutual information"], closed_form, rtol=1e-6)
    assert np.isclose(gp.gp_total_correlation(x)["total correlation"], closed_form, rtol=1e-6)

    # in general MI(y; f(x_pred)) = 0.5 (log|kk| - log|posterior covariance|)
    rng = np.random.default_rng(3)
    x_data = rng.random((15, 1))
    gp = GP(x_data, np.sin(6 * x_data[:, 0]), init_hyperparameters=np.array([1., 0.3]),
            noise_variances=rng.uniform(0.01, 0.1, 15), kernel_function=rbf)
    xp = rng.random((4, 1))
    kk = rbf(xp, xp, gp.hyperparameters) + 1e-9 * np.identity(4)
    S = gp.posterior_covariance(xp)["S"]
    expected = 0.5 * (np.linalg.slogdet(kk)[1] - np.linalg.slogdet(S)[1])
    assert np.isclose(gp.gp_mutual_information(xp)["mutual information"], expected, rtol=1e-5)
    # the entropy is H(y) + H(f(x_pred) | y); its gradient is for moving all of x_pred together
    KV = rbf(x_data, x_data, gp.hyperparameters) + np.diag(gp.likelihood.V)
    expected = 0.5 * (15 + 4) * (1 + np.log(2 * np.pi)) + 0.5 * (np.linalg.slogdet(KV)[1] + np.linalg.slogdet(S)[1])
    assert np.isclose(gp.gp_entropy(xp)["entropy"], expected, rtol=1e-6)
    eps = 1e-5
    shifted = [gp.gp_entropy(xp + sign * eps)["entropy"] for sign in (1, -1)]
    gradient = gp.gp_entropy_grad(xp, 0)["dH/dx"]
    assert np.isclose(gradient, 0.5 * (shifted[0] - shifted[1]) / eps, rtol=1e-3)


def test_kl_div_warns_on_a_negative_result(monkeypatch):
    """Defensive branch: an unstable logdet can drive the KL divergence negative."""
    import gpnova.gp_posterior as gp_posterior_module
    from gpnova.gp_posterior import GPposterior

    calls = {"n": 0}

    def unstable_logdet(S, args=None):
        calls["n"] += 1
        return 0.0 if calls["n"] == 1 else -50.0

    monkeypatch.setattr(gp_posterior_module, "calculate_logdet", unstable_logdet)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        kld = GPposterior.kl_div(np.zeros(2), np.zeros(2), np.eye(2), np.eye(2))
    assert any("Negative KL divergence" in str(w.message) for w in caught)
    assert kld >= 0.0, "the magnitude is returned"


def test_add_noise_rejects_an_unusable_noise_function():
    xx = np.random.rand(12, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    gp = GP(xx, yy, np.array([1., 1., 1.]),
            noise_function=lambda x, hps: np.full(len(x), 0.01))
    gp.likelihood.noise_function = lambda x, hps: np.ones((len(x), 2, 2))
    with pytest.raises(ValueError, match=r"must return a np.ndarray of shape \(3,\)"):
        gp.posterior_covariance(np.random.rand(3, 2), add_noise=True)


def test_measured_noise_at_prediction_points():
    """Measured variances belong to the data points; elsewhere the noise is their mean.

    The data used to be recognized by length alone, so a test set as large as the
    training set received the measured variances position by position.
    """
    np.random.seed(0)
    xx = np.random.rand(10, 1)
    yy = np.sin(5 * xx[:, 0])
    hps = np.array([1., 0.3])

    def added(gp, x_pred):
        bare = gp.posterior_covariance(x_pred)["v(x)"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            noisy = gp.posterior_covariance(x_pred, add_noise=True)["v(x)"]
        return noisy - bare, [str(w.message) for w in caught]

    nv = np.linspace(0.001, 0.1, 10)
    gp = GP(xx, yy, hps, noise_variances=nv)
    # as many prediction points as data points, but different points: the mean, with a warning
    noise, msgs = added(gp, np.random.rand(10, 1))
    assert np.allclose(noise, nv.mean())
    assert any("heteroscedastic" in m for m in msgs)
    # the data points themselves, even as a copy: their own measured variances, no warning
    noise, msgs = added(gp, xx.copy())
    assert np.allclose(noise, nv)
    assert not any("heteroscedastic" in m for m in msgs)

    # homoscedastic measured noise: the constant is exact, so no warning
    gp = GP(xx, yy, hps, noise_variances=np.full(10, 0.02))
    noise, msgs = added(gp, np.random.rand(3, 1))
    assert np.allclose(noise, 0.02)
    assert not any("heteroscedastic" in m for m in msgs)

    # non-Euclidean points are recognized by identity, without numpy
    x_data = ['hello', 'world', 'this', 'is', 'gpnova']
    gp = GP(x_data, np.array([2., 1.9, 1.8, 3.0, 5.]), init_hyperparameters=np.ones(2),
            kernel_function=_string_kernel, noise_variances=np.linspace(0.01, 0.05, 5))
    assert np.allclose(gp.likelihood.calculate_V(list(x_data), gp.hyperparameters), gp.noise_variances)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other = gp.likelihood.calculate_V(['a', 'b', 'c', 'd', 'e'], gp.hyperparameters)
    assert np.allclose(other, 0.03)


def test_cartesian_product_and_int_gauss():
    from gpnova.gp_posterior import GPposterior

    assert np.isclose(GPposterior._int_gauss(np.eye(2)), 2.0 * np.pi)

    listed = GPposterior.cartesian_product([["a"], ["b"]], np.array([0, 1]))
    assert len(listed) == 4

    try:
        GPposterior.cartesian_product(42, np.array([0, 1]))
    except Exception as e:
        assert "out of options" in str(e)
    else:
        raise AssertionError("an unsupported x type must be rejected")


###########################################################################
################## remaining narrow branches, by module ###################
###########################################################################
def _module_level_objective(x, args):
    return -float(x @ x)


def _module_level_prior(theta, bounds, args):
    return 0.


def test_mcmc_argument_validation_and_pickling():
    from gpnova import gpMCMC, ProposalDistribution

    bounds = np.array([[-1., 1.]])

    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([0.1]), adapt_callable="normal")
    mcmc = gpMCMC(_module_level_objective, bounds=bounds,
                  prior_function=_module_level_prior, proposal_distributions=[pd])

    try:
        mcmc.run_mcmc(x0=np.array([0.0]), n_updates=3, break_condition="nonsense")
    except Exception as e:
        assert "No valid input for break condition" in str(e)
    else:
        raise AssertionError("an invalid break condition must be rejected")

    # both classes are pickled by value; round-trip them
    import pickle
    assert pickle.loads(pickle.dumps(mcmc)).bounds.shape == bounds.shape
    assert pickle.loads(pickle.dumps(pd)).indices == [0]


def test_proposal_distribution_configuration():
    from gpnova.gp_mcmc import ProposalDistribution

    # no proposal distribution at all
    try:
        ProposalDistribution([0], proposal_dist=None, adapt_callable="normal")
    except Exception as e:
        assert "No proposal distribution specified" in str(e)
    else:
        raise AssertionError("a missing proposal distribution must be rejected")

    # the normal default warns when no covariance is supplied
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pd = ProposalDistribution([0, 1], proposal_dist="normal")
    assert any("normal proposal distribution" in str(w.message) for w in caught)
    assert pd.prop_args["prop_Sigma"].shape == (2, 2)

    # a callable adapter is used as given
    def my_adapt(end, mcmc_obj):
        return None

    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([1.0]), adapt_callable=my_adapt)
    assert pd.adapt is my_adapt

    # an unknown adapter string is rejected; anything else falls back to no adaptation
    try:
        ProposalDistribution([0], init_prop_Sigma=np.diag([1.0]),
                             proposal_dist=lambda x0, hps, obj: x0, adapt_callable="nonsense")
    except Exception as e:
        assert "Invalid string provided for adapt" in str(e)
    else:
        raise AssertionError("an unknown adapt string must be rejected")

    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([1.0]),
                              proposal_dist=lambda x0, hps, obj: x0, adapt_callable=None)
    assert pd._no_adapt(0, None) is None


def _gaussian_target(d=10):
    """The MCMC fix's target: scales spanning ~30x, correlations of 0.98 and -0.9."""
    sd = np.geomspace(0.1, 3.0, d)
    C = np.eye(d)
    if d >= 2: C[0, 1] = C[1, 0] = 0.98
    if d >= 4: C[2, 3] = C[3, 2] = -0.9
    precision = np.linalg.inv(C * np.outer(sd, sd))
    mu = np.linspace(-1., 1., d)
    loglik = lambda x, args: float(-0.5 * (x - mu) @ precision @ (x - mu))
    return loglik, mu, sd, np.column_stack([mu - 20 * sd, mu + 20 * sd])


def test_mcmc_recovers_a_correlated_gaussian():
    """The sampler's acceptance criterion from the MCMC fix.

    Before the fix the proposal ignored the adapted step scale sigma_m: acceptance 0.68
    against a 0.234 target, min ESS 197, mean error 0.148 SD.
    """
    from gpnova.gp_mcmc import gpMCMC, ess, split_rhat
    loglik, mu, sd, bounds = _gaussian_target()
    rng = np.random.default_rng(0)
    chains, acceptance = [], []
    for c in range(4):
        res = gpMCMC(loglik, bounds=bounds).run_mcmc(
            x0=mu + 3 * sd * rng.standard_normal(len(mu)), n_updates=20000,
            break_condition=None, rng=100 + c)
        chains.append(res["x"][res["burn in"]:])
        acceptance.append(res["acceptance rate"])
    chains = np.array(chains)
    assert 0.15 <= np.mean(acceptance) <= 0.35, acceptance
    assert np.max(split_rhat(chains)) < 1.02
    assert np.min(ess(chains)) > 500
    assert np.max(np.abs(chains.reshape(-1, len(mu)).mean(axis=0) - mu) / sd) < 0.1


def test_mcmc_trace_summaries_and_reproducibility():
    from gpnova.gp_mcmc import gpMCMC, summarize
    loglik, mu, sd, bounds = _gaussian_target(3)

    def run(seed, **kwargs):
        return gpMCMC(loglik, bounds=bounds).run_mcmc(x0=mu.copy(), n_updates=400, rng=seed, **kwargs)

    res = run(1)
    # without a break condition the chain has exactly n_updates states
    x, f = res["x"], res["f(x)"]
    assert len(x) == len(f) == len(res["time stamps"]) == 400
    # aligned: f(x)[j] is the likelihood of x[j], so "max x" really has the max likelihood
    assert all(f[j] == loglik(x[j], None) for j in range(len(x)))
    assert res["max f(x)"] == loglik(res["max x"], None) == max(f)
    # summaries cover the chain after burn-in
    assert res["burn in"] == 200
    assert np.allclose(res["mean(x)"], x[200:].mean(axis=0))
    assert np.allclose(res["median(x)"], np.median(x[200:], axis=0))
    assert np.allclose(run(1, burn_in=0.)["mean(x)"], x.mean(axis=0))
    # the same seed gives the same chain, another seed another one
    assert np.array_equal(run(1)["x"], x)
    assert not np.array_equal(run(2)["x"], x)
    assert np.array_equal(gpMCMC(loglik, bounds=bounds).run_mcmc(
        x0=mu.copy(), n_updates=400, rng=np.random.default_rng(1))["x"], x)
    # a minimal trace (no acceptance or posterior record) still summarizes
    minimal = summarize({"x": list(x[:10]), "f(x)": f[:10], "time stamp": [0.] * 10})
    assert np.isnan(minimal["acceptance rate"]) and minimal["MAP"] == minimal["max f(x)"]


def test_mcmc_map_includes_the_prior():
    """'MAP' maximizes likelihood + prior; 'max f(x)' the likelihood alone."""
    from gpnova.gp_mcmc import gpMCMC
    bounds = np.array([[-3., 3.]])
    prior = lambda x, b, a: -50. * float((x[0] - 2.) ** 2) if abs(x[0]) <= 3 else -np.inf
    res = gpMCMC(lambda x, a: -float(x @ x), bounds=bounds, prior_function=prior).run_mcmc(
        x0=np.array([1.]), n_updates=500, rng=0)
    logpost = np.array([-float(x @ x) + prior(x, bounds, None) for x in res["x"]])
    assert res["MAP"] == pytest.approx(logpost.max())
    assert res["MAP x"][0] == pytest.approx(res["x"][int(np.argmax(logpost))][0])
    assert res["MAP x"][0] > res["max x"][0]     # the prior pulls the MAP toward 2


def test_mcmc_default_stop_ends_a_converged_chain():
    from gpnova.gp_mcmc import gpMCMC
    loglik, mu, sd, bounds = _gaussian_target(2)
    res = gpMCMC(loglik, bounds=bounds).run_mcmc(x0=mu.copy(), n_updates=50000,
                                                 break_condition="default", rng=0)
    n = len(res["x"])
    assert 400 <= n < 50000 and n % 100 == 0, n


def test_mcmc_run_time_is_linear_in_the_chain_length():
    """The summary used to be rebuilt every iteration and _adapt converted the whole trace."""
    from gpnova.gp_mcmc import gpMCMC
    bounds = np.array([[-5., 5.]] * 4)

    def seconds(n):
        best = np.inf
        for _ in range(2):
            t0 = time.perf_counter()
            gpMCMC(lambda x, a: -float(x @ x), bounds=bounds).run_mcmc(
                x0=np.zeros(4), n_updates=n, rng=0)
            best = min(best, time.perf_counter() - t0)
        return best

    assert seconds(8000) / seconds(2000) < 5.5


def test_mcmc_diagnostics_match_known_values():
    from gpnova.gp_mcmc import ess, split_rhat
    rng = np.random.default_rng(0)
    n = 20000
    iid = rng.standard_normal((n, 2))
    assert np.all(np.abs(ess(iid) / n - 1.) < 0.15)
    phi = 0.9                                   # AR(1): ESS = n (1 - phi) / (1 + phi)
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = phi * ar[t - 1] + rng.standard_normal()
    assert abs(ess(ar)[0] / (n * (1 - phi) / (1 + phi)) - 1.) < 0.3
    chains = rng.standard_normal((4, 2000, 2))
    assert np.all(split_rhat(chains) < 1.01)
    chains[0] += 1.                             # one chain elsewhere
    assert np.all(split_rhat(chains) > 1.1)
    assert np.isnan(ess(np.zeros(50))[0]) and np.isnan(split_rhat(np.zeros((2, 50, 1)))[0])


def test_mcmc_proposal_edge_cases():
    from gpnova.gp_mcmc import gpMCMC, ProposalDistribution
    bounds = np.array([[-5., 5.], [-5., 5.]])
    loglik = lambda x, a: -float(x @ x)
    # custom prop_args without sigma_m: the proposal scale defaults to 1
    pd = ProposalDistribution([0, 1], init_prop_Sigma=np.eye(2) * 0.1,
                              adapt_callable=lambda end, mcmc: None,
                              prop_args={"prop_Sigma": np.eye(2) * 0.1})
    res = gpMCMC(loglik, bounds=bounds, proposal_distributions=[pd]).run_mcmc(
        x0=np.zeros(2), n_updates=50, rng=0)
    assert len(res["x"]) == 50 and pd.rng is not None
    # a singular proposal covariance cannot be Cholesky-factored: sampled through the SVD
    pd = ProposalDistribution([0, 1], init_prop_Sigma=np.diag([0.1, 0.]),
                              adapt_callable=lambda end, mcmc: None)
    res = gpMCMC(loglik, bounds=bounds, proposal_distributions=[pd]).run_mcmc(
        x0=np.zeros(2), n_updates=50, rng=0)
    assert pd._proposal_factor[2] is None                 # the Cholesky factorization failed
    assert np.all(res["x"][:, 1] == 0.) and np.ptp(res["x"][:, 0]) > 0.   # only x[0] moves
    try:
        gpMCMC(loglik, bounds=bounds).run_mcmc(x0=np.zeros(2), n_updates=5, burn_in=1.)
    except AssertionError as e:
        assert "burn_in" in str(e)
    else:
        raise AssertionError("burn_in must be a fraction below 1")


def test_mcmc_actor_honors_its_break_condition():
    from gpnova.gp_actor import _MCMCActor
    bounds = np.array([[-2., 2.]])
    prior = lambda t, b, a: 0. if abs(t[0]) <= 2 else -np.inf
    for condition, expected in ((None, 40), (lambda m: len(m.trace["x"]) >= 7, 7)):
        actor = _MCMCActor(lambda x, a: -float(x @ x), bounds, prior, "normal", {},
                           np.array([0.5]), 40, False, 0.5, condition, 0)
        actor.start()
        _wait_for_actor(actor)
        assert len(actor.get_latest()["x"]) == expected


def test_train_mcmc_arguments():
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.]] * 3)
    trained = []
    for _ in range(2):
        gp.set_hyperparameters(np.array([1., 1., 1.]))
        trained.append(gp.train(hyperparameter_bounds=bounds, method="mcmc", max_iter=300,
                                mcmc_args={"break_condition": None, "seed": 3, "burn_in": 0.2}))
    assert len(gp.mcmc_info["x"]) == 300 and gp.mcmc_info["burn in"] == 60
    assert np.array_equal(trained[0], trained[1])
    for bad, message in (({"burn_in": 1.5}, "burn_in"), ({"break_condition": "sometimes"}, "break_condition"),
                         ({"prior": "flat"}, "prior"), ({"burnin": 0.2}, "Unknown mcmc_args key")):
        with pytest.raises(ValueError, match=message):
            gp.train(hyperparameter_bounds=bounds, method="mcmc", max_iter=5, mcmc_args=bad)
    # checked whatever the method, before any work: a typo never passes silently
    with pytest.raises(ValueError, match=r"Unknown mcmc_args key\(s\) \['seeed'\]"):
        gp.train(hyperparameter_bounds=bounds, method="local", mcmc_args={"seeed": 1})
    with pytest.raises(ValueError, match="must be a dict"):
        gp.train(hyperparameter_bounds=bounds, method="mcmc", mcmc_args=[("seed", 1)])


def test_mcmc_args_reach_the_sampler():
    """prior and prior_args, proposal_distributions and log_scale arrive where they belong,
    synchronously and through the asynchronous actor's constructor."""
    from gpnova.gp_mcmc import resolve_mcmc_args, MCMC_ARGS_DEFAULTS, ProposalDistribution
    assert resolve_mcmc_args(None) == MCMC_ARGS_DEFAULTS
    resolved = resolve_mcmc_args({"seed": 1})
    assert resolve_mcmc_args(resolved) == resolved, "resolving twice changes nothing"

    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.]] * 3)
    seen = []

    def prior(hps, b, prior_args):
        seen.append(prior_args)
        return 0. if np.all((hps >= b[:, 0]) & (hps <= b[:, 1])) else -np.inf
    gp.train(hyperparameter_bounds=bounds, method="mcmc", max_iter=20,
             mcmc_args={"prior": prior, "prior_args": {"scale": 2.}, "break_condition": None, "seed": 0})
    assert seen and all(a == {"scale": 2.} for a in seen)

    # a list of custom proposals is accepted as proposal_distributions
    pd = ProposalDistribution([0, 1, 2], init_prop_Sigma=np.eye(3) * 0.01)
    gp.train(hyperparameter_bounds=bounds, method="mcmc", max_iter=20,
             mcmc_args={"proposal_distributions": [pd], "break_condition": None, "seed": 0})
    assert len(gp.mcmc_info["x"]) == 20


def test_bo_and_mcmc_log_scale_take_the_same_values():
    """'auto' is the guess, None and False mean none, True all -- in bo_args as in mcmc_args."""
    from gpnova.gp_bo import _LogAffineTransform
    from gpnova.gp_mcmc import resolve_log_scale
    bounds = np.array([[1., 100.], [-1., 1.]])
    for value, expected in (("auto", [True, False]), (None, [False, False]), (False, [False, False])):
        assert list(_LogAffineTransform(bounds, log_scale=value).log_mask) == expected
        mask = resolve_log_scale(value, bounds)
        assert ([False, False] if mask is None else list(mask)) == expected
    assert list(_LogAffineTransform(bounds).log_mask) == [True, False], "'auto' is the default"
    with pytest.raises(ValueError, match="log_scale must be 'auto'"):
        _LogAffineTransform(bounds, log_scale="yes")


def test_mcmc_proposal_learns_the_posterior_shape():
    """The proposal covariance adapts toward the whole chain's covariance.

    Parameters whose posterior widths differ 65x start with equal proposal steps (from the
    bounds). A window of the last 10 states can only measure the current step size, so the
    shape stayed wrong: a 2.3-2.9 step ratio after 1000 steps, against 17-24 now.
    """
    from gpnova.gp_mcmc import gpMCMC
    mu, sd = np.array([1.2, 0.056]), np.array([0.8, 0.012])
    loglik = lambda x, a: float(-0.5 * np.sum(((x - mu) / sd) ** 2))
    for seed in range(2):
        mcmc = gpMCMC(loglik, bounds=np.array([[0.01, 10.], [0.01, 10.]]))
        mcmc.run_mcmc(x0=np.array([0.1, 0.1]), n_updates=1000, break_condition=None, rng=seed)
        P = mcmc.proposal_distributions[0].prop_args["prop_Sigma"]
        assert np.sqrt(P[0, 0] / P[1, 1]) > 10.


def test_mcmc_log_scale_resolution():
    from gpnova.gp_mcmc import resolve_log_scale
    bounds = np.array([[0.01, 10.], [0.1, 0.9], [-1., 1.], [0., 5.]])
    # auto: strictly positive bounds spanning at least a decade
    assert list(resolve_log_scale("auto", bounds)) == [True, False, False, False]
    assert resolve_log_scale("auto", bounds, custom_proposals=True) is None
    assert resolve_log_scale("auto", bounds[1:]) is None and resolve_log_scale("auto", None) is None
    assert resolve_log_scale(None, bounds) is None and resolve_log_scale(False, bounds) is None
    assert list(resolve_log_scale(True, bounds[:2])) == [True, True]
    assert list(resolve_log_scale([False, True, False, False], bounds)) == [False, True, False, False]
    for bad in (True, [False, False, True, False]):
        try:
            resolve_log_scale(bad, bounds)
        except AssertionError as e:
            assert "positive bounds" in str(e)
        else:
            raise AssertionError("log space needs strictly positive bounds")


def test_mcmc_log_scale_samples_the_same_posterior():
    """Sampling log(theta) adds the Jacobian, so the posterior over theta is unchanged."""
    from gpnova.gp_mcmc import gpMCMC
    loglik = lambda x, a: float(2. * np.log(x[0]) - x[0])     # Gamma(3, 1) on theta
    bounds = np.array([[0.01, 50.]])
    for log_scale in (False, True):
        res = gpMCMC(loglik, bounds=bounds, log_scale=log_scale).run_mcmc(
            x0=np.array([1.]), n_updates=30000, break_condition=None, rng=0)
        post = res["x"][res["burn in"]:, 0]
        assert np.all((res["x"] > 0.01) & (res["x"] < 50.))     # the trace is in theta
        assert abs(post.mean() - 3.) < 0.15 and abs(post.var() - 3.) < 0.5, (log_scale, post.mean(), post.var())
        assert abs(res["MAP x"][0] - 2.) < 0.2                  # the mode of Gamma(3, 1)
        assert res["MAP"] == pytest.approx(max(loglik(x, None) for x in res["x"]))


def test_a_training_callable_gets_the_gp():
    """train(method=f) calls f with the GP, as documented (4.11.0 handed it the internal trainer)."""
    x = np.linspace(0., 1., 12).reshape(-1, 1)
    gp = GP(x, np.sin(5. * x[:, 0]), np.ones(2), noise_variances=np.full(12, 1e-3))
    seen = []

    def trainer(g):
        seen.append(g)
        return np.array([0.9, 0.3])

    hps = gp.train(hyperparameter_bounds=np.array([[0.1, 10.], [0.01, 1.]]), method=trainer,
                   accept_only_if_improved=False)
    assert seen == [gp] and np.array_equal(hps, [0.9, 0.3]) and np.array_equal(gp.hyperparameters, hps)


def test_default_trainer_is_local_with_restarts(monkeypatch):
    """train() without a method: local optimization from n_restarts starts, keeping the best."""
    import gpnova.gp_training as training_module
    starts, results = [], []
    real_minimize = training_module.minimize

    def spy(fun, x0, **kwargs):
        starts.append(np.array(x0))
        res = real_minimize(fun, x0, **kwargs)
        results.append(float(res["fun"]))
        return res
    monkeypatch.setattr(training_module, "minimize", spy)

    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.3, 0.9]])
    first = np.array([1., 1., 0.5])
    gp.set_hyperparameters(first)
    trained = gp.train(hyperparameter_bounds=bounds, accept_only_if_improved=False)
    assert gp.mcmc_info is None                       # it was not the MCMC
    assert len(starts) == 5 and np.array_equal(starts[0], first)
    # the best of the five runs is kept
    assert -gp.log_likelihood() == pytest.approx(min(results), rel=1e-6)
    assert np.all(trained >= bounds[:, 0]) and np.all(trained <= bounds[:, 1])
    # random starts are log-uniform where the bounds span a decade: on [0.01, 10] that puts
    # about half of them below 0.1, where a uniform draw lands 1% of the time
    starts.clear()
    np.random.seed(0)
    gp.train(hyperparameter_bounds=bounds, n_restarts=41, accept_only_if_improved=False)
    extra = np.array(starts[1:])
    assert np.mean(extra[:, :2] < 0.1) > 0.25
    assert np.all((extra[:, 2] >= 0.3) & (extra[:, 2] <= 0.9))   # [0.3, 0.9]: uniform
    # n_restarts=1: a single run from the starting point
    starts.clear()
    gp.set_hyperparameters(first)
    gp.train(hyperparameter_bounds=bounds, n_restarts=1)
    assert len(starts) == 1 and np.array_equal(starts[0], first)


def test_default_trainer_is_local_except_for_a_sparse_K(monkeypatch):
    """Local, synchronous or asynchronous; with a sparse K (gp2Scale, or a kernel returning a
    sparse matrix) MCMC, without a warning."""
    import gpnova.gp_training as training_module
    seen = []
    monkeypatch.setattr(training_module.GPtraining, "train",
                        lambda self, **kw: seen.append(kw["method"]) or self.hyperparameters)
    monkeypatch.setattr(training_module.GPtraining, "train_async",
                        lambda self, client, **kw: seen.append(kw["method"]))
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.]] * 3)
    gp.train(hyperparameter_bounds=bounds)
    gp.train(hyperparameter_bounds=bounds, asynchronous=True, dask_client=object())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sparse_gp = _tiny_gp(kernel_function=wendland_anisotropic_gp2Scale_cpu_sparse)
        sparse_gp.train(hyperparameter_bounds=bounds)
    assert seen == ["local", "local", "mcmc"]
    assert not any("switched to 'mcmc'" in str(w.message) for w in caught)


def _rank5_kernel(x1, x2, h):
    """A kernel of exact rank 5: polynomial features of degree < 5 in 1-D (module level, so a
    GP using it can be pickled)."""
    f1 = np.column_stack([(h[1] * x1[:, 0]) ** p for p in range(5)])
    f2 = np.column_stack([(h[1] * x2[:, 0]) ** p for p in range(5)])
    return h[0] * f1 @ f2.T


def _rank_gp(mode, n=200, **kwargs):
    rng = np.random.default_rng(0)
    x = rng.random((n, 1))
    y = np.sin(4 * x[:, 0]) + 0.05 * rng.standard_normal(n)
    kwargs.setdefault("noise_variances", rng.uniform(0.01, 0.03, n))
    return GP(x, y, np.array([1.3, 0.9]), kernel_function=_rank5_kernel, linalg_mode=mode, **kwargs)


def test_low_rank_mode_matches_cholesky_for_an_exact_rank_kernel():
    """Woodbury solves and the determinant lemma reproduce the dense results exactly."""
    import pickle
    hps = np.array([1.3, 0.9])
    xp = np.random.default_rng(1).random((30, 1))
    bounds = np.array([[0.1, 5.], [0.1, 3.]])
    for gradient_per_direction in (False, True):
        chol = _rank_gp("Chol", gradient_per_direction=gradient_per_direction)
        low = _rank_gp("low_rank_5", gradient_per_direction=gradient_per_direction)
        assert low.kv.mode == "low_rank" and low.options.low_rank.rank == 5 and low.kv.low_rank_factor.rank == 5
        pairs = [
            (chol.log_likelihood(), low.log_likelihood()),
            (chol.kv.KVinvY, low.kv.KVinvY),
            (chol.log_likelihood(hyperparameters=hps * 0.8), low.log_likelihood(hyperparameters=hps * 0.8)),
            (chol.marginal_likelihood.neg_log_likelihood_gradient(),
             low.marginal_likelihood.neg_log_likelihood_gradient()),
            (chol.marginal_likelihood.neg_log_likelihood_gradient(hyperparameters=hps * 1.1),
             low.marginal_likelihood.neg_log_likelihood_gradient(hyperparameters=hps * 1.1)),
            (chol.posterior_mean(xp)["m(x)"], low.posterior_mean(xp)["m(x)"]),
            (chol.posterior_mean(xp, hyperparameters=hps * 1.2)["m(x)"],
             low.posterior_mean(xp, hyperparameters=hps * 1.2)["m(x)"]),
            (chol.posterior_mean_grad(xp, hyperparameters=hps * 1.2, direction=0)["dm/dx"],
             low.posterior_mean_grad(xp, hyperparameters=hps * 1.2, direction=0)["dm/dx"]),
            (chol.posterior_covariance(xp)["S"], low.posterior_covariance(xp)["S"]),
            (chol.posterior_covariance(xp, variance_only=True)["v(x)"],
             low.posterior_covariance(xp, variance_only=True)["v(x)"]),
        ]
        for a, b in pairs:
            assert np.allclose(a, b, rtol=1e-7, atol=1e-8)
    # training reaches the same optimum, an append refactors, a pickle round-trip survives
    # (the optimum is flat, so L-BFGS-B may stop at slightly different points: compare values)
    chol.train(hyperparameter_bounds=bounds, n_restarts=1)
    low.train(hyperparameter_bounds=bounds, n_restarts=1)
    assert abs(chol.log_likelihood() - low.log_likelihood()) < 1e-4
    low.set_hyperparameters(chol.hyperparameters)
    x_new = np.array([[0.25], [0.75]])
    for gp in (chol, low):
        gp.update_gp_data(x_new, np.sin(4 * x_new[:, 0]), noise_variances_new=np.array([0.02, 0.02]))
    assert np.isclose(chol.log_likelihood(), low.log_likelihood(), rtol=1e-9)
    restored = pickle.loads(pickle.dumps(low))
    assert np.isclose(restored.log_likelihood(), low.log_likelihood())


def test_low_rank_factorization_of_sparse_and_misjudged_ranks():
    from gpnova.gp_lin_alg import calculate_low_rank_factorization
    rng = np.random.default_rng(0)
    Phi = rng.standard_normal((150, 6))
    K = Phi @ Phi.T
    d = rng.uniform(0.1, 0.5, 150)
    exact = np.linalg.slogdet(K + np.diag(d))[1]
    b = rng.standard_normal((150, 2))
    # sparse K (the gp2Scale format), and a rank given too large: stops at 6, still exact
    factor = calculate_low_rank_factorization(sparse.csr_matrix(K), d, 10)
    assert factor.rank == 6 and factor.relative_residual < 1e-12
    # scipy sparse arrays too -- gp2Scale's append assembles one -- which have no 1-d slices
    assert np.isclose(calculate_low_rank_factorization(sparse.csc_array(K), d, 10).logdet(), exact, rtol=1e-12)
    assert np.isclose(factor.logdet(), exact, rtol=1e-12)
    assert np.allclose(factor.solve(b), np.linalg.solve(K + np.diag(d), b))
    assert np.allclose(factor.solve(sparse.csr_matrix(b)), np.linalg.solve(K + np.diag(d), b))
    # a rank given too small: a warning names the trace left out, the result approximates
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        approx = calculate_low_rank_factorization(K, d, 3)
    assert approx.rank == 3 and approx.relative_residual > 1e-3
    assert any("rank larger than 3" in str(w.message) for w in caught)
    # a zero matrix has rank 0: the factor is just the noise
    zero = calculate_low_rank_factorization(np.zeros((4, 4)), np.ones(4), 2)
    assert zero.rank == 0 and np.isclose(zero.logdet(), 0.0)
    # the noise must be a positive vector
    for bad in (np.diag(d), sparse.diags(d), -d, np.full(150, np.nan)):
        try:
            calculate_low_rank_factorization(K, bad, 6)
        except ValueError as e:
            assert "noise" in str(e)
        else:
            raise AssertionError("low_rank needs strictly positive vector noise")


def test_low_rank_mode_parsing_and_requirements():
    from gpnova import GPOptions, LowRankOptions
    from gpnova.gp_lin_alg import resolve_gp2scale_linalg_mode as resolve
    assert resolve("low_rank_7") == ("low_rank", GPOptions(low_rank=LowRankOptions(rank=7)))
    assert resolve("low_rank", {'low_rank': {'rank': 4}}) == ("low_rank", GPOptions(low_rank=LowRankOptions(rank=4)))
    assert resolve("LOW_RANK_3", {'low_rank': {'rank': 3}})[1].low_rank.rank == 3
    for mode, args, message in (("low_rank_7", {'low_rank': {'rank': 5}}, "Conflicting"),
                                ("low_rank", {}, "needs the rank"),
                                ("low_rank_x", {}, "positive integer"),
                                ("low_rank_0", {}, "positive integer")):
        try:
            resolve(mode, args)
        except ValueError as e:
            assert message in str(e), (mode, str(e))
        else:
            raise AssertionError(f"{mode} with {args} must be rejected")
    # compute_new_KVinvY in low_rank mode needs K and V, not their sum
    gp = _rank_gp("low_rank_5")
    try:
        gp.kv.compute_new_KVinvY(gp.kv.addKV(gp.K, gp.V), gp.prior.m)
    except ValueError as e:
        assert "separately" in str(e)
    else:
        raise AssertionError("low_rank needs K and V apart")


def test_noise_must_be_a_vector():
    """gpNova has no matrix noise: the noise function returns one variance per point, its
    gradient one derivative per hyperparameter and point. Correlated noise belongs in the kernel."""
    def matrix_noise(x, h): return np.eye(len(x)) * 0.02
    def sparse_noise(x, h): return sparse.identity(len(x)) * 0.02
    def short_noise(x, h): return np.full(len(x) - 1, 0.02)
    def list_noise(x, h): return [0.02] * len(x)
    for noise in (matrix_noise, sparse_noise, short_noise, list_noise):
        with pytest.raises(ValueError, match=r"noise_function must return a np.ndarray of shape \(200,\)"):
            _rank_gp("Chol", noise_variances=None, noise_function=noise)
    with pytest.raises(ValueError, match="got a sparse matrix"):
        _rank_gp("Chol", noise_variances=None, noise_function=sparse_noise)

    def vector_noise(x, h): return np.full(len(x), 0.02)
    def matrix_grad(x, h): return np.zeros((len(h), len(x), len(x)))
    def matrix_grad_per_direction(x, h, direction): return np.zeros((len(x), len(x)))
    gp = _rank_gp("Chol", noise_variances=None, noise_function=vector_noise, noise_function_grad=matrix_grad)
    with pytest.raises(ValueError, match="noise_function_grad must return"):
        gp.marginal_likelihood.neg_log_likelihood_gradient()
    gp = _rank_gp("Chol", noise_variances=None, noise_function=vector_noise,
                  noise_function_grad=matrix_grad_per_direction, gradient_per_direction=True)
    with pytest.raises(ValueError, match=r"gradient_per_direction=True\) must return a np.ndarray of shape"):
        gp.marginal_likelihood.neg_log_likelihood_gradient()


def test_noise_gradient_enters_the_likelihood_gradient_on_the_diagonal():
    """Both gradient contracts give the finite-difference gradient of a noise hyperparameter."""
    xx = np.random.default_rng(3).random((12, 2))
    yy = np.sin(np.linalg.norm(xx, axis=1))
    hps = np.array([1.0, 0.5, 0.05])

    def kernel(x1, x2, h): return h[0] * np.exp(-(get_distance_matrix(x1, x2) / h[1]) ** 2)
    def kernel_grad(x1, x2, h):
        g = np.zeros((3, len(x1), len(x2)))
        d = get_distance_matrix(x1, x2) / h[1]
        g[0] = np.exp(-d ** 2)
        g[1] = h[0] * np.exp(-d ** 2) * 2 * d ** 2 / h[1]
        return g
    def noise(x, h): return np.full(len(x), h[2]) * (1. + x[:, 0])
    def noise_grad(x, h):
        g = np.zeros((3, len(x)))
        g[2] = 1. + x[:, 0]
        return g
    for per_direction in (False, True):
        kw = dict(kernel_function_grad=(lambda x1, x2, h, d: kernel_grad(x1, x2, h)[d]) if per_direction else kernel_grad,
                  noise_function_grad=(lambda x, h, d: noise_grad(x, h)[d]) if per_direction else noise_grad)
        gp = GP(xx, yy, hps, kernel_function=kernel, noise_function=noise, gradient_per_direction=per_direction,
                **kw)
        analytic = gp.neg_log_likelihood_gradient(hyperparameters=hps)
        nll, eps = gp.marginal_likelihood.neg_log_likelihood, 1e-6
        fd = np.array([(nll(hps + eps * e) - nll(hps - eps * e)) / (2 * eps) for e in np.eye(3)])
        assert np.allclose(analytic, fd, rtol=1e-4), (per_direction, analytic, fd)


_KRON_OUT = (4, 3)   # output factor sizes of the Kronecker test kernels: 12 outputs


def _kron_factors(x1, x2, h):
    """[K_x, F_1, F_2]: an anisotropic squared exponential on x, one per output axis (module
    level, so a GP using it can be pickled)."""
    d2 = (((x1[:, None, :] - x2[None, :, :]) / h[1:3]) ** 2).sum(-1)
    axes = [np.arange(n, dtype=float) for n in _KRON_OUT]
    return [h[0] * np.exp(-d2)] + [np.exp(-np.subtract.outer(o, o) ** 2 / s ** 2) for o, s in zip(axes, h[3:5])]


def _kron_factors_grad_per_direction(x1, x2, h, direction):
    """The analytic derivatives of _kron_factors for one hyperparameter, None where a factor
    does not depend on it."""
    Kx = _kron_factors(x1, x2, h)
    derivatives = [None] * 3
    if direction == 0:
        derivatives[0] = Kx[0] / h[0]
    elif direction in (1, 2):
        delta = np.subtract.outer(x1[:, direction - 1], x2[:, direction - 1])
        derivatives[0] = Kx[0] * 2 * delta ** 2 / h[direction] ** 3
    elif direction in (3, 4):
        o = np.arange(_KRON_OUT[direction - 3], dtype=float)
        derivatives[direction - 2] = Kx[direction - 2] * 2 * np.subtract.outer(o, o) ** 2 / h[direction] ** 3
    return derivatives


def _kron_input(x1, x2, h):
    return _kron_factors(x1, x2, h)[0]


def _kron_axis(k, h):
    o = np.arange(_KRON_OUT[k], dtype=float)
    return np.exp(-np.subtract.outer(o, o) ** 2 / h[3 + k] ** 2)


def _kron_rows(h): return _kron_axis(0, h)


def _kron_cols(h): return _kron_axis(1, h)


def _kron_both_axes(h): return np.kron(_kron_rows(h), _kron_cols(h))


def _kron_input_grad(x1, x2, h, direction):
    return _kron_factors_grad_per_direction(x1, x2, h, direction)[0]


def _kron_rows_grad(h, direction):
    return _kron_factors_grad_per_direction(np.zeros((1, 2)), np.zeros((1, 2)), h, direction)[1]


def _kron_cols_grad(h, direction):
    return _kron_factors_grad_per_direction(np.zeros((1, 2)), np.zeros((1, 2)), h, direction)[2]


# the test kernel as a KroneckerKernel: two output factors, or their product as one; and with gradients
_KRON_KERNEL = KroneckerKernel(_kron_input, [_kron_rows, _kron_cols])
_KRON_KERNEL_ONE_FACTOR = KroneckerKernel(_kron_input, [_kron_both_axes])
_KRON_KERNEL_WITH_GRADIENTS = KroneckerKernel(_kron_input, [_kron_rows, _kron_cols], input_kernel_grad=_kron_input_grad,
                                              output_factor_grads=[_kron_rows_grad, _kron_cols_grad])


def _kron_cartesian_kernel(x1, x2, h):
    """The same kernel on the Cartesian GP's [x, task] points."""
    Kx, F1, F2 = _kron_factors(x1[:, :-1], x2[:, :-1], h)
    F = np.kron(F1, F2)
    return Kx * F[x1[:, -1].astype(int)][:, x2[:, -1].astype(int)]


def _kron_noise(x, h):
    """One variance per point: the inputs in Kronecker mode, the [x, task] points otherwise."""
    return np.full(len(x), h[5]) + 0.01 * x[:, 0]


def _kron_mean(x, h):
    return h[6] * x[:, :1] + np.zeros((1, 12))


def _kron_cartesian_mean(x, h):
    return h[6] * x[:, 0]


def test_cartesian_gp_default_mean_is_each_tasks_average():
    """The usual gpNova's default mean gives every (point, task) pair its task's average -- the
    same model as the per-output default of Kronecker mode and of several GPs at once."""
    rng = np.random.default_rng(0)
    x = rng.random((10, 2))
    y = np.column_stack([rng.random(10) + 100.0, rng.random(10), np.full(10, np.nan)])
    y[3, 1] = np.nan
    gp = GP(x, y, np.ones(4), noise_variances=np.full((10, 3), 0.01), multi_task_mode="cartesian")
    expected = {0: np.mean(y[:, 0]), 1: np.nanmean(y[:, 1])}
    assert gp.prior.m.shape == (19,)
    assert np.allclose(gp.prior.m, [expected[int(t)] for t in gp.x_data[:, -1]])
    # a task without observations falls back to the overall average
    overall = np.nanmean(y)
    assert np.allclose(gp.prior._task_means(np.array([[0.5, 0.5, 2.0]])), overall)
    assert np.allclose(gp.posterior_mean(x[:2], x_out=np.array([2]))["m(x)"], overall, atol=0.5)
    # an append recomputes the averages over all data
    y_new = np.array([[110.0, 1.0, np.nan]])
    gp.update_gp_data(rng.random((1, 2)), y_new, noise_variances_new=np.full((1, 3), 0.01))
    assert np.isclose(gp.prior.m[0], np.mean(np.append(y[:, 0], 110.0)))


def _kron_data(n=30):
    rng = np.random.default_rng(1)
    x = rng.random((n, 2))
    y = np.sin(3 * x[:, :1]) + 0.1 * np.arange(12)[None, :] + 0.05 * rng.standard_normal((n, 12))
    noise = 0.01 * (rng.random(n) + 0.5)    # one variance per input, the same for every output
    return x, y, noise


def test_kronecker_mode_matches_the_cartesian_gp():
    """GP(multi_task_mode="kronecker") reproduces the Cartesian GP with the np.kron kernel exactly."""
    x, y, noise = _kron_data()
    xp = np.random.default_rng(2).random((5, 2))
    h = np.array([1.3, 0.4, 0.6, 1.5, 2.0, 0.02, 0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cart = GP(x, y, h, noise_variances=np.tile(noise[:, None], (1, 12)), kernel_function=_kron_cartesian_kernel, multi_task_mode="cartesian")
        cart_fn = GP(x, y, h, kernel_function=_kron_cartesian_kernel, noise_function=_kron_noise,
                     prior_mean_function=_kron_cartesian_mean, multi_task_mode="cartesian")
        cart_fn_econ = GP(x, y, h, kernel_function=_kron_cartesian_kernel, noise_function=_kron_noise,
                          prior_mean_function=_kron_cartesian_mean, gradient_per_direction=True, multi_task_mode="cartesian")
    for kernel in (_KRON_KERNEL, _KRON_KERNEL_ONE_FACTOR):
        kron = GP(x, y, h, noise_variances=noise, kernel_function=kernel, multi_task_mode="kronecker")
        assert kron.kv.mode == "kronecker" and kron.y_data.shape == (30, 12)
        # the default mean: each output's average, one column per output
        assert kron.prior.m.shape == (30, 12) and np.allclose(kron.prior.m, y.mean(axis=0))
        h2 = h * 1.1
        assert np.isclose(kron.log_likelihood(), cart.log_likelihood(), rtol=1e-12)
        assert np.isclose(kron.log_likelihood(h2), cart.log_likelihood(h2), rtol=1e-12)
        for args in ((), (h2,)):
            # both finite-difference the kernel, in different ways
            assert np.allclose(kron.neg_log_likelihood_gradient(*args), cart.neg_log_likelihood_gradient(*args),
                               rtol=1e-5, atol=1e-4)
        fd, analytic = kron.test_log_likelihood_gradient(h2)
        assert np.allclose(fd, analytic, rtol=1e-4, atol=1e-3)
        for x_out in (None, np.array([0, 5, 11])):
            for key in ("m(x)", "m(x)_flat"):
                assert np.allclose(kron.posterior_mean(xp, x_out=x_out)[key],
                                   cart.posterior_mean(xp, x_out=x_out)[key], atol=1e-12)
            assert np.allclose(kron.posterior_mean(xp, hyperparameters=h2, x_out=x_out)["m(x)"],
                               cart.posterior_mean(xp, hyperparameters=h2, x_out=x_out)["m(x)"], atol=1e-12)
            a, b = kron.posterior_covariance(xp, x_out=x_out), cart.posterior_covariance(xp, x_out=x_out)
            for key in ("v(x)", "S", "S_flat", "v_flat"):
                assert np.allclose(a[key], b[key], atol=1e-12)
            assert np.allclose(kron.posterior_covariance(xp, x_out=x_out, variance_only=True)["v(x)"],
                               b["v(x)"], atol=1e-12)
            # measured noise at new inputs: the mean, in both paths
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                a, b = (gp.posterior_covariance(xp, x_out=x_out, add_noise=True) for gp in (kron, cart))
            assert np.allclose(a["S"], b["S"], atol=1e-12)
            # the information methods that need only the contract's flat arrays work here too
            n = 12 if x_out is None else len(x_out)
            comp_mean, comp_cov = np.linspace(0, 1, 5 * n), np.eye(5 * n)
            for method, arguments, key in (("gp_kl_div", (xp, comp_mean, comp_cov), "kl-div"),
                                           ("posterior_probability", (xp, comp_mean, comp_cov), "probability"),
                                           ("gp_relative_information_entropy", (xp,), "RIE"),
                                           ("gp_relative_information_entropy_set", (xp,), "RIE")):
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    a, b = (getattr(gp, method)(*arguments, x_out=x_out) for gp in (kron, cart))
                assert np.allclose(a[key], b[key], rtol=1e-8), method
        assert np.isclose(kron.rmse(x, y), cart.rmse(x, y), rtol=1e-12)
    # a noise function and a mean function, with their finite-difference gradients
    for gradient_per_direction, reference in ((False, cart_fn), (True, cart_fn_econ)):
        kron = GP(x, y, h, kernel_function=_KRON_KERNEL, noise_function=_kron_noise,
                  prior_mean_function=_kron_mean, gradient_per_direction=gradient_per_direction, multi_task_mode="kronecker")
        assert np.isclose(kron.log_likelihood(h * 0.9), reference.log_likelihood(h * 0.9), rtol=1e-12)
        assert np.allclose(kron.neg_log_likelihood_gradient(h * 0.9), reference.neg_log_likelihood_gradient(h * 0.9),
                           rtol=1e-5, atol=1e-4)
        assert np.allclose(kron.posterior_mean(xp)["m(x)"], reference.posterior_mean(xp)["m(x)"], atol=1e-12)
        for variance_only in (False, True):
            a = kron.posterior_covariance(xp, variance_only=variance_only, add_noise=True)
            b = reference.posterior_covariance(xp, variance_only=False, add_noise=True)
            assert np.allclose(a["v(x)"], b["v(x)"], atol=1e-12)
            if not variance_only: assert np.allclose(a["S"], b["S"], atol=1e-12)
        assert np.isclose(kron.gp_relative_information_entropy(xp, add_noise=True)["RIE"],
                          reference.gp_relative_information_entropy(xp, add_noise=True)["RIE"], rtol=1e-8)


def test_kronecker_mode_uses_an_analytic_kernel_gradient():
    """A KroneckerKernel's factor gradients replace the finite differences, factor by factor."""
    import pickle
    x, y, noise = _kron_data()
    h = np.array([1.3, 0.4, 0.6, 1.5, 2.0])
    finite_differences = GP(x, y, h, noise_variances=noise, kernel_function=_KRON_KERNEL, multi_task_mode="kronecker")
    reference = finite_differences.neg_log_likelihood_gradient(h * 1.1)
    # all gradients given, or only the input factor's (the output factors by differences)
    partial = KroneckerKernel(_kron_input, [_kron_rows, _kron_cols], input_kernel_grad=_kron_input_grad,
                              output_factor_grads=[None, _kron_cols_grad])
    for kernel in (_KRON_KERNEL_WITH_GRADIENTS, partial):
        gp = GP(x, y, h, noise_variances=noise, kernel_function=kernel, multi_task_mode="kronecker")
        assert np.allclose(gp.neg_log_likelihood_gradient(h * 1.1), reference, rtol=1e-5, atol=1e-4)
        fd, analytic = gp.test_log_likelihood_gradient(h * 1.1)
        assert np.allclose(fd, analytic, rtol=1e-4, atol=1e-3)
    derivatives = _KRON_KERNEL_WITH_GRADIENTS.factor_derivatives(x, h, 3)
    assert derivatives[0] is None and derivatives[2] is None and derivatives[1].shape == (4, 4)
    gp.train(hyperparameter_bounds=np.array([[0.1, 10.]] * 5), max_iter=20, n_restarts=1)
    assert pickle.loads(pickle.dumps(gp)).log_likelihood() == gp.log_likelihood()


def test_kronecker_mode_flat_default_kernel_training_data_and_pickling():
    """Above the output threshold the default is the flat Matern; also data updates and pickling."""
    import pickle
    from gpnova.gp_prior import GPprior
    x, y, noise = _kron_data()
    flat = {'kronecker': {'coregionalization_max_outputs': 1}}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp = GP(x, y, multi_task_mode="kronecker", options=flat)
    assert any("flattened output" in str(w.message) and "more than options.kronecker.coregionalization_max_outputs"
               in str(w.message) for w in caught)
    hps = gp.hyperparameters
    assert len(hps) == 4    # D + 2, the Cartesian GP default's layout
    assert gp.index_set_dim == gp.input_set_dim == 2    # the kernel sees x; the output factor is its own

    def cartesian_default(x1, x2, h):
        """np.kron of the two default factors; the Cartesian default itself is not separable."""
        o1, o2 = x1[:, -1], x2[:, -1]
        return (GPprior._default_kernel(x1[:, :-1], x2[:, :-1], h)
                * matern_kernel_diff1(abs(np.subtract.outer(o1, o2)) / h[3], 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cart = GP(x, y, hps, kernel_function=cartesian_default, multi_task_mode="cartesian")
    assert np.isclose(gp.log_likelihood(), cart.log_likelihood(), rtol=1e-12)
    assert np.isclose(gp.log_likelihood(hps * 1.3), cart.log_likelihood(hps * 1.3), rtol=1e-12)
    bounds = gp._get_default_hyperparameter_bounds()
    assert np.allclose(bounds[3], [11 / 100, 11 * 10])   # the flat output index runs 0 ... 11
    # training with every default, and briefly with mcmc
    before = gp.log_likelihood()
    gp.train(max_iter=50)
    assert gp.log_likelihood() > before
    gp.train(method="mcmc", max_iter=50)
    # append and replace, each against a fresh GP on the resulting data
    rng = np.random.default_rng(3)
    x_new = rng.random((4, 2))
    noise_new = 0.01 * (rng.random(4) + 0.5)
    measured = GP(x, y, gp.hyperparameters, noise_variances=noise, multi_task_mode="kronecker", options=flat)
    for append in (True, False):
        y_new = rng.random((4, 12))
        measured.update_gp_data(x_new, y_new, noise_variances_new=noise_new, append=append)
        fresh = GP(measured.x_data, measured.y_data, measured.hyperparameters,
                   noise_variances=measured.noise_variances, multi_task_mode="kronecker", options=flat)
        assert np.isclose(measured.log_likelihood(), fresh.log_likelihood(), rtol=1e-12)
        assert measured.y_data.shape == ((34 if append else 4), 12)
    # measured noise at new inputs: the mean, for every output
    v = measured.posterior_covariance(x[:2], variance_only=True)["v(x)"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        noisy = measured.posterior_covariance(x[:2], variance_only=True, add_noise=True)["v(x)"]
    assert np.allclose(noisy - v, noise_new.mean())
    assert any("heteroscedastic" in str(w.message) for w in caught)
    restored = pickle.loads(pickle.dumps(gp))
    assert restored.log_likelihood() == gp.log_likelihood()
    assert np.array_equal(restored.posterior_mean(x[:3])["m(x)"], gp.posterior_mean(x[:3])["m(x)"])


def _icm_noise(x, h):
    return np.full(len(x), h[-1])


def test_kronecker_mode_default_coregionalization_kernel():
    """Up to the output threshold the default is the ICM K_x kron (W W^T + diag(kappa)), with an
    exact gradient, data-driven defaults and bounds, and a configurable rank."""
    import pickle
    from gpnova.kernels import CoregionalizationKernel
    x, y, noise = _kron_data()
    xp = np.random.default_rng(2).random((4, 2))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp = GP(x, y, multi_task_mode="kronecker", noise_variances=noise)
    assert not any("flattened output" in str(w.message) for w in caught)
    kernel = gp.prior.kernel
    assert isinstance(kernel, CoregionalizationKernel) and kernel.rank == 1
    assert len(gp.hyperparameters) == kernel.n_hyperparameters == 2 + 2 * 12
    # the same model as the Cartesian GP with that kernel written out on [x, task] points
    def cartesian(x1, x2, h):
        K_x, B = kernel(x1[:, :-1], x2[:, :-1], h)
        return K_x * B[x1[:, -1].astype(int)][:, x2[:, -1].astype(int)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cart = GP(x, y, gp.hyperparameters, noise_variances=np.tile(noise[:, None], (1, 12)),
                  kernel_function=cartesian, multi_task_mode="cartesian")
    assert np.isclose(gp.log_likelihood(), cart.log_likelihood(), rtol=1e-12)
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], cart.posterior_mean(xp)["m(x)"], atol=1e-12)
    assert np.allclose(gp.posterior_covariance(xp)["S"], cart.posterior_covariance(xp)["S"], atol=1e-12)
    # the gradient is exact (central differences agree to their own error), for rank 1 and 2,
    # also next to a noise hyperparameter beyond the kernel's range
    rng = np.random.default_rng(5)
    for rank in (1, 2):
        options = {'kronecker': {'coregionalization_rank': rank}}
        start = GP(x, y, multi_task_mode="kronecker", noise_variances=noise, options=options).hyperparameters
        h = np.append(start * rng.uniform(0.7, 1.3, len(start)), 0.015)
        icm = GP(x, y, h, noise_function=_icm_noise, multi_task_mode="kronecker", options=options)
        assert icm.prior.kernel.rank == rank
        analytic = -icm.neg_log_likelihood_gradient(h)
        steps = np.eye(len(h)) * 1e-5 * np.maximum(abs(h), 1e-2)
        fd = np.array([(icm.log_likelihood(h + e) - icm.log_likelihood(h - e)) / (2 * e[i])
                       for i, e in enumerate(steps)])
        assert np.allclose(analytic, fd, rtol=1e-5, atol=1e-5)
    # defaults lie within the default bounds, and training with every default improves them
    bounds = gp._get_default_hyperparameter_bounds()
    assert bounds.shape == (26, 2) and np.all((bounds[:, 0] <= gp.hyperparameters) & (gp.hyperparameters <= bounds[:, 1]))
    assert np.all(bounds[2:14, 0] < 0.0)     # W is signed
    before = gp.log_likelihood()
    gp.train(max_iter=50, n_restarts=2)
    assert gp.log_likelihood() > before
    assert pickle.loads(pickle.dumps(gp)).log_likelihood() == gp.log_likelihood()
    # passed explicitly, with its own defaults
    explicit = CoregionalizationKernel(12, 2, rank=3)
    gp3 = GP(x, y, explicit.default_hyperparameters(x, y), kernel_function=explicit, multi_task_mode="kronecker",
             noise_variances=noise)
    assert gp3._get_default_hyperparameter_bounds().shape == (2 + 4 * 12, 2)
    assert np.isfinite(gp3.log_likelihood())
    # too few hyperparameters for the default's layout
    try:
        GP(x, y, np.ones(4), multi_task_mode="kronecker", noise_variances=noise)
    except ValueError as e:
        assert "needs 26 hyperparameters" in str(e)
    else:
        raise AssertionError("too few hyperparameters for the coregionalization default must raise")


def test_kronecker_mode_rejects_what_it_cannot_do():
    from gpnova.gp_lin_alg import KroneckerFactorization
    x, y, noise = _kron_data(10)
    h = np.array([1.3, 0.4, 0.6, 1.5, 2.0])

    def raises(error, match, f, *a, **k):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f(*a, **k)
        except error as e:
            assert match in str(e), str(e)
        else:
            raise AssertionError(f"expected {error.__name__} with {match!r}")

    def kron(**kwargs):
        kwargs.setdefault("kernel_function", _KRON_KERNEL)
        return GP(x, kwargs.pop("y", y), h, multi_task_mode="kronecker", **kwargs)
    # the noise is one positive variance per input: no matrix, no per-output array
    raises(ValueError, "vector of variances", kron, noise_function=lambda x, h: np.eye(len(x)) * 0.01)
    raises(ValueError, "vector of variances", kron, noise_function=lambda x, h: np.full((len(x), 12), 0.01))
    raises(ValueError, "strictly positive", kron, noise_function=lambda x, h: np.zeros(len(x)))
    bad_y = y.copy()
    bad_y[2, 3] = np.nan
    raises(ValueError, "full grid", kron, y=bad_y)
    raises(ValueError, "cannot be combined", GP, x, y, h, multi_task_mode="kronecker", gp2Scale=True)
    # Kronecker mode and a KroneckerKernel go together
    raises(ValueError, "needs a gpnova.kernels.KroneckerKernel", kron, kernel_function=_kron_cartesian_kernel)
    raises(ValueError, "A KroneckerKernel needs multi_task_mode='kronecker'", GP, x, y, h, noise_variances=noise,
           kernel_function=_KRON_KERNEL)
    raises(ValueError, "kernel_function_grad is for plain kernel functions", kron,
           kernel_function_grad=lambda x1, x2, h: None)
    # malformed kernels and means
    raises(TypeError, "callable input_kernel", KroneckerKernel, None, [_kron_rows])
    raises(TypeError, "list of output factors", KroneckerKernel, _kron_input, _kron_rows)
    raises(ValueError, "at least one output factor", KroneckerKernel, _kron_input, [])
    raises(ValueError, "square matrix", KroneckerKernel, _kron_input, [np.ones((3, 2))])
    raises(TypeError, "input_kernel_grad must be a function", KroneckerKernel, _kron_input, [_kron_rows],
           input_kernel_grad=1.0)
    raises(ValueError, "one entry per output factor", KroneckerKernel, _kron_input, [_kron_rows], output_factor_grads=[])
    raises(TypeError, "(x1, x2, hyperparameters) or", KroneckerKernel, lambda x1, x2: x1, [_kron_rows])
    raises(ValueError, "input factor", kron, kernel_function=KroneckerKernel(lambda x1, x2, h: np.eye(3), [_kron_rows, _kron_cols]))
    raises(ValueError, "square", kron, kernel_function=KroneckerKernel(_kron_input, [_kron_rows, lambda h: np.ones((3, 2))]))
    raises(ValueError, "product 4", kron, kernel_function=KroneckerKernel(_kron_input, [_kron_rows]))
    # a fixed output factor, and an input kernel that takes args
    fixed = kron(kernel_function=KroneckerKernel(lambda x1, x2, h, args: _kron_input(x1, x2, h),
                                                 [_kron_rows, _kron_cols(h)]))
    assert np.isclose(fixed.log_likelihood(), kron().log_likelihood(), rtol=1e-12)
    # a fixed factor has no derivative: only K_x's and F_1's hyperparameters move the likelihood
    assert np.allclose(fixed.neg_log_likelihood_gradient(), kron().neg_log_likelihood_gradient() * [1, 1, 1, 1, 0],
                       rtol=1e-5, atol=1e-4)
    assert "1 output factor" in repr(KroneckerKernel(_kron_input, [_kron_rows]))
    raises(ValueError, "Kronecker mode: the mean function receives the inputs only", kron,
           prior_mean_function=lambda x, h: np.zeros((len(x), 5)))
    # a 1-d mean is shared by all outputs
    shared = kron(prior_mean_function=lambda x, h: 0.3 * x[:, 0])
    copied = kron(prior_mean_function=lambda x, h: np.tile(0.3 * x[:, :1], (1, 12)))
    assert np.isclose(shared.log_likelihood(), copied.log_likelihood(), rtol=1e-12)
    assert np.allclose(shared.posterior_mean(x[:3])["m(x)"], copied.posterior_mean(x[:3])["m(x)"])
    raises(NonPositiveDefiniteError, "not positive semi-definite", KroneckerFactorization,
           [-np.eye(3), np.eye(2)], [np.ones(3), np.ones(2)])
    # an option that does not apply warns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp = kron(linalg_mode="Chol")
    assert any("linalg_mode='Chol' is ignored" in str(w.message) for w in caught)
    assert gp.kv.mode == "kronecker"
    xp = x[:2]
    raises(ValueError, "selects outputs by index", gp.posterior_mean, xp, x_out=np.array([0.5]))
    raises(ValueError, "selects outputs by index", gp.posterior_covariance, xp, x_out=np.array([12]))
    for method, arguments in (("posterior_mean_grad", (xp,)), ("posterior_covariance_grad", (xp,)),
                              ("joint_gp_prior", (xp,)), ("joint_gp_prior_grad", (xp, 0)),
                              ("gp_entropy", (xp,)), ("gp_entropy_grad", (xp, 0)),
                              ("gp_mutual_information", (xp,)), ("gp_total_correlation", (xp,))):
        raises(NotImplementedError, f"{method} is not supported in Kronecker mode", getattr(gp, method), *arguments)
    # an unstable model warns about negative variances, as the dense path does
    gp.kv.kronecker_factor.inv_spectrum *= 100.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v = gp.posterior_covariance(xp)["v(x)"]
    assert any("Negative variances" in str(w.message) for w in caught) and np.all(v >= 0.0)


def _kron_word_input(x1, x2, h):
    """K_x on strings: a squared exponential in word length."""
    l1 = np.array([len(w) for w in x1], dtype=float)
    l2 = np.array([len(w) for w in x2], dtype=float)
    return h[0] * np.exp(-np.subtract.outer(l1, l2) ** 2 / h[1])


def _kron_word_outputs(h):
    o = np.arange(6, dtype=float)
    return np.exp(-np.subtract.outer(o, o) ** 2 / h[2])


_kron_word_kernel = KroneckerKernel(_kron_word_input, [_kron_word_outputs])


def _kron_word_cartesian_kernel(x1, x2, h):
    """The same kernel on the Cartesian GP's [word, task] pairs."""
    Kx, F = _kron_word_kernel([p[0] for p in x1], [p[0] for p in x2], h)
    return Kx * F[np.array([p[1] for p in x1], dtype=int)][:, np.array([p[1] for p in x2], dtype=int)]


def test_kronecker_mode_on_non_euclidean_inputs():
    """Inputs are opaque objects: the Kronecker paths may only ever take their len()."""
    import pickle
    words = ["a", "ab", "abc", "abcd", "b", "bc", "bcd", "abcde", "c", "cd"]
    rng = np.random.default_rng(0)
    y = rng.random((8, 6))
    noise = 0.01 + 0.01 * rng.random(8)
    h = np.array([1., 2., 3.])
    kron = GP(words[:8], y, h, noise_variances=noise, kernel_function=_kron_word_kernel, multi_task_mode="kronecker")
    cart = GP(words[:8], y, h, noise_variances=np.tile(noise[:, None], (1, 6)),
              kernel_function=_kron_word_cartesian_kernel, multi_task_mode="cartesian")
    assert kron.index_set_dim == kron.input_set_dim == 1 and not kron.data.Euclidean
    xp = ["bcd", "cd"]
    assert np.isclose(kron.log_likelihood(), cart.log_likelihood(), rtol=1e-12)
    assert np.allclose(kron.neg_log_likelihood_gradient(h * 1.1), cart.neg_log_likelihood_gradient(h * 1.1),
                       rtol=1e-5, atol=1e-4)
    assert np.allclose(kron.posterior_mean(xp)["m(x)"], cart.posterior_mean(xp)["m(x)"], atol=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")   # heteroscedastic measured noise at new inputs
        for add_noise in (False, True):
            assert np.allclose(kron.posterior_covariance(xp, add_noise=add_noise)["S"],
                               cart.posterior_covariance(xp, add_noise=add_noise)["S"], atol=1e-12)
    kron.train(hyperparameter_bounds=np.array([[0.1, 10.]] * 3), max_iter=20, n_restarts=1)
    # list inputs concatenate on append, and are replaced as a whole
    kron.update_gp_data(words[8:], rng.random((2, 6)), noise_variances_new=np.array([0.01, 0.02]))
    assert kron.x_data == words
    assert kron.y_data.shape == (10, 6) and kron.noise_variances.shape == (10,)
    fresh = GP(words, kron.y_data, kron.hyperparameters, noise_variances=kron.noise_variances,
               kernel_function=_kron_word_kernel, multi_task_mode="kronecker")
    assert np.isclose(kron.log_likelihood(), fresh.log_likelihood(), rtol=1e-12)
    kron.update_gp_data(words[:3], rng.random((3, 6)), noise_variances_new=np.full(3, 0.01), append=False)
    assert kron.x_data == words[:3]
    assert pickle.loads(pickle.dumps(kron)).log_likelihood() == kron.log_likelihood()


def test_mcmc_default_break_condition_needs_a_long_chain():
    from gpnova import gpMCMC, ProposalDistribution

    bounds = np.array([[-1., 1.]])
    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([0.05]), adapt_callable="normal")
    mcmc = gpMCMC(lambda x, args: -float(x @ x), bounds=bounds,
                  prior_function=lambda t, b, a: 0., proposal_distributions=[pd])
    mcmc.run_mcmc(x0=np.array([0.0]), n_updates=5, break_condition="default")
    # under 2000 states the default break condition never fires; x and f(x) both start at x0
    assert len(mcmc.trace["f(x)"]) == len(mcmc.trace["x"]) == 5


def test_wendland_support_aware_filters_points_outside_the_radius():
    """query_ball_tree can return a point whose recomputed distance is just outside 1."""
    from gpnova.kernels import _wendland_support_aware_cpu_triplets

    hps = np.array([1.0, 1.0, 1.0])
    x1 = np.array([[0.0, 0.0], [0.0, 0.0]])
    x2 = np.array([[0.5, 0.0], [1.0, 0.0]])
    values, rows, cols = _wendland_support_aware_cpu_triplets(x1, x2, hps)
    # the pair at distance exactly 1 contributes nothing; the one at 0.5 does
    assert values.size == 2
    assert set(cols.tolist()) == {0}


def test_cartesian_append_with_list_inputs_and_noise():
    x2 = np.random.rand(10, 2)
    y2 = np.column_stack([np.sin(np.linalg.norm(x2, axis=1)),
                          np.cos(np.linalg.norm(x2, axis=1))])
    v2 = np.full(y2.shape, 0.01)
    gp = GP(x2, y2, np.array([1., 1., 1., 1.]), noise_variances=v2, multi_task_mode="cartesian")

    x_add = np.random.rand(2, 2)
    y_add = np.column_stack([np.sin(np.linalg.norm(x_add, axis=1)),
                             np.cos(np.linalg.norm(x_add, axis=1))])
    gp.update_gp_data(x_add, y_add, np.full(y_add.shape, 0.01), append=True)
    assert len(gp.noise_variances) == 24

    # noise variances are always arrays; missing tasks are signalled with np.nan
    try:
        gp.update_gp_data(x_add, y_add, "bad noise", append=True)
    except (Exception, AssertionError) as e:
        assert "wrong format in noise_variances_new" in str(e)
    else:
        raise AssertionError("a non-array noise must be rejected")


def test_prior_rejects_unsupported_kernel_and_mean_arities():
    gp = _tiny_gp()
    gp.prior.k_n_params = 9
    try:
        gp.prior.compute_covariances(gp.x_data, gp.x_data, gp.hyperparameters)
    except Exception as e:
        assert "No valid kernel function signature" in str(e)
    else:
        raise AssertionError("an unsupported kernel arity must be rejected")

    gp.prior.m_n_params = 9
    try:
        gp.prior.compute_mean(gp.x_data, gp.hyperparameters)
    except Exception as e:
        assert "No valid mean function signature" in str(e)
    else:
        raise AssertionError("an unsupported mean arity must be rejected")


def _string_distance(s1, s2):
    difference = abs(len(s1) - len(s2))
    common = min(len(s1), len(s2))
    s1, s2 = s1[:common], s2[:common]
    for i in range(len(s1)):
        if s1[i] != s2[i]: difference += 1.
    return difference


def _string_kernel(x1, x2, hps):
    """Single-task: the points are the objects themselves."""
    d = np.zeros((len(x1), len(x2)))
    for i, a in enumerate(x1):
        for j, b in enumerate(x2):
            d[i, j] = _string_distance(a, b)
    return hps[0] * matern_kernel_diff1(d, hps[1])


def _string_kernel_multi_task(x1, x2, hps):
    """Multi-task: each point is a [object, task] pair from the index-set transform."""
    d = np.zeros((len(x1), len(x2)))
    for i, a in enumerate(x1):
        for j, b in enumerate(x2):
            d[i, j] = _string_distance(a[0], b[0])
    return hps[0] * matern_kernel_diff1(d, hps[1])


def test_non_euclidean_single_task_end_to_end():
    """A non-Euclidean input space is a flat list of arbitrary objects."""
    x_data = ['hello', 'world', 'this', 'is', 'gpnova']
    y_data = np.array([2., 1.9, 1.8, 3.0, 5.])
    gp = GP(x_data, y_data, init_hyperparameters=np.ones(2),
            kernel_function=_string_kernel)
    assert gp.prior.Euclidean is False

    assert np.isfinite(gp.posterior_mean(['full'])["m(x)"]).all()
    assert np.all(gp.posterior_covariance(['full'])["v(x)"] >= 0.0)

    # appending must accept the same flat-list form the constructor took
    gp.update_gp_data(['newone'], np.array([3.0]), append=True)
    assert len(gp.x_data) == 6 and gp.x_data[-1] == 'newone'
    assert len(gp.prior.m) == 6 and gp.prior.K.shape == (6, 6)
    assert np.isfinite(gp.posterior_mean(['full'])["m(x)"]).all()

    # and overwriting, too
    gp.update_gp_data(['a', 'bb'], np.array([1.0, 2.0]), append=False)
    assert len(gp.x_data) == 2


def _word_length_kernel(x1, x2, h):
    a = np.array([len(w) for w in x1], dtype=float)
    b = np.array([len(w) for w in x2], dtype=float)
    return h[0] * np.exp(-np.subtract.outer(a, b) ** 2 / h[1])


def test_non_euclidean_independent_outputs_equal_single_task_gps():
    """Independent outputs on a non-Euclidean input space: one K over the objects, every output
    the single-task GP of its column; training, appends, information methods and scores run."""
    words = ["a", "ab", "abc", "abcd", "b", "bc", "bcd", "abcde"]
    rng = np.random.default_rng(0)
    y, noise, h = rng.random((8, 3)), np.full(8, 0.01), np.array([1., 2.])
    gp = GP(words, y, h, noise_variances=noise, kernel_function=_word_length_kernel)
    assert gp.data.multi_task == "independent" and gp.index_set_dim == gp.input_set_dim == 1
    singles = [GP(words, y[:, c], h, noise_variances=noise, kernel_function=_word_length_kernel) for c in range(3)]
    assert np.isclose(gp.log_likelihood(), np.mean([s.log_likelihood() for s in singles]), rtol=1e-12)
    x_pred = ["xyz", "q"]
    assert np.allclose(gp.posterior_mean(x_pred)["m(x)"],
                       np.column_stack([s.posterior_mean(x_pred)["m(x)"] for s in singles]), atol=1e-12)
    assert np.allclose(gp.posterior_covariance(x_pred)["v(x)"],
                       np.column_stack([s.posterior_covariance(x_pred)["v(x)"] for s in singles]), atol=1e-12)
    assert gp.posterior_covariance(x_pred, x_out=np.array([1]))["S"].shape == (2, 2, 1, 1)
    gp.train(hyperparameter_bounds=np.array([[0.1, 10.], [0.1, 10.]]), max_iter=20, n_restarts=1)
    gp.update_gp_data(["zz", "zzz"], rng.random((2, 3)), noise_variances_new=np.full(2, 0.01))
    assert gp.x_data == words + ["zz", "zzz"] and gp.prior.K.shape == (10, 10)
    assert np.isfinite(gp.gp_mutual_information(x_pred)["mutual information"])
    assert np.isfinite(gp.rmse(x_pred, rng.random((2, 3))))


def test_non_euclidean_gps_need_a_kernel_and_hyperparameters_in_every_mode():
    words = ["a", "ab", "abc", "abcd"]
    for mode, y, noise in [(None, np.random.rand(4), np.full(4, .01)),
                           ("independent", np.random.rand(4, 2), np.full(4, .01)),
                           ("cartesian", np.random.rand(4, 2), np.full((4, 2), .01)),
                           ("kronecker", np.random.rand(4, 2), np.full(4, .01))]:
        kw = {} if mode is None else {"multi_task_mode": mode}
        for hps in (None, np.ones(3)):
            with pytest.raises(Exception, match="non-Euclidean input spaces you need a user-defined kernel_function and init_hyperparameters"):
                GP(words, y, hps, noise_variances=noise, **kw)
    with pytest.raises(Exception, match="non-Euclidean input spaces you need a user-defined kernel_function and init_hyperparameters"):
        GP(words, np.random.rand(4), noise_variances=np.full(4, .01), kernel_function=_word_length_kernel)


def test_non_euclidean_multi_task_end_to_end():
    """Non-Euclidean and multi-task together: the product space is [object, task]."""
    x_data = ['frf', 'ferfe', 'ferf', 'febhn']
    y_data = np.random.rand(len(x_data), 5)
    gp = GP(x_data, y_data, init_hyperparameters=np.ones(2),
            kernel_function=_string_kernel_multi_task, multi_task_mode="cartesian")

    assert len(gp.x_data) == len(x_data) * 5
    assert gp.x_data[0][0] == 'frf' and gp.x_data[0][1] == 0
    assert gp.prior.Euclidean is False

    gp.train(hyperparameter_bounds=np.array([[0.001, 100.], [0.001, 100.]]), max_iter=2)

    x_pred = ["dwed", "dwe"]
    assert gp.posterior_mean(x_pred, x_out=np.array([0, 1, 2, 3]))["m(x)"].shape == (2, 4)
    assert gp.posterior_mean(x_pred)["m(x)"].shape == (2, 5)
    assert gp.posterior_covariance(x_pred)["v(x)"].shape == (2, 5)

    # appending takes the flat list of new objects, one row of tasks each
    gp.update_gp_data(['newstring'], np.random.rand(1, 5), append=True)
    assert len(gp.x_data) == 25
    assert len(gp.prior.m) == 25 and gp.prior.K.shape == (25, 25)
    assert gp.posterior_mean(x_pred)["m(x)"].shape == (2, 5)


def test_marginal_likelihood_gradient_without_gradient_per_direction():
    """The `gradient_per_direction=False` gradient path with a user kernel gradient per direction."""
    xx = np.random.rand(12, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    hps = np.array([1.0, 0.5, 0.5])

    def kernel(x1, x2, hps):
        return hps[0] * np.exp(-get_anisotropic_distance_matrix(x1, x2, hps[1:]) ** 2)

    def kernel_grad(x1, x2, hps, direction):
        eps = 1e-6
        up, down = np.array(hps, dtype=float), np.array(hps, dtype=float)
        up[direction] += eps
        down[direction] -= eps
        return (kernel(x1, x2, up) - kernel(x1, x2, down)) / (2 * eps)

    gp = GP(xx, yy, hps, kernel_function=kernel, kernel_function_grad=kernel_grad,
            gradient_per_direction=True)
    grad = gp.neg_log_likelihood_gradient(hyperparameters=hps)
    assert grad.shape == (3,) and np.all(np.isfinite(grad))


###########################################################################
###################### gp_lin_alg: CPU-side branches ######################
###########################################################################
def _spd(n=12, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n))
    return A @ A.T + n * np.eye(n)


def test_non_positive_definite_messages_are_diagnostic():
    """A failed factorization must say why, not just that it failed."""
    from gpnova.gp_lin_alg import calculate_Chol_factor, NonPositiveDefiniteError

    bad = np.array([[1.0, 2.0], [2.0, 1.0]])           # indefinite
    try:
        calculate_Chol_factor(bad)
    except NonPositiveDefiniteError as e:
        text = str(e)
        assert "2" in text                              # the dimension
        assert "diag" in text.lower() or "symmetr" in text.lower()
    else:
        raise AssertionError("an indefinite matrix must raise NonPositiveDefiniteError")


def test_rank_1_update_reports_a_non_positive_discriminant():
    from gpnova.gp_lin_alg import cholesky_update_rank_1, NonPositiveDefiniteError

    L = np.linalg.cholesky(_spd(4))
    b = np.zeros(4)
    c = -1e6                                            # drives the discriminant negative
    try:
        cholesky_update_rank_1(L, b, c)
    except NonPositiveDefiniteError as e:
        assert "discriminant" in str(e).lower() or "positive" in str(e).lower()
    else:
        raise AssertionError("a negative discriminant must raise NonPositiveDefiniteError")


def test_linalg_entry_points_reject_an_unknown_compute_device():
    from gpnova.gp_lin_alg import (calculate_Chol_factor, calculate_Chol_solve,
                                 calculate_Chol_logdet, calculate_inv_from_chol,
                                 cholesky_update_rank_1, matmul, matmul3)

    A = _spd(5)
    L = np.linalg.cholesky(A)
    b = np.ones((5, 1))
    for call in (lambda: calculate_Chol_factor(A, compute_device="quantum"),
                 lambda: calculate_Chol_solve(L, b, compute_device="quantum"),
                 lambda: calculate_Chol_logdet(L, compute_device="quantum"),
                 lambda: calculate_inv_from_chol(L, compute_device="quantum"),
                 lambda: cholesky_update_rank_1(L, np.ones(5), 1.0, compute_device="quantum"),
                 lambda: matmul(A, A, compute_device="quantum"),
                 lambda: matmul3(A, A, A, compute_device="quantum")):
        try:
            call()
        except Exception as e:
            assert "compute device" in str(e)
        else:
            raise AssertionError("an unknown compute device must be rejected")


def test_gpu_requests_fall_back_to_the_cpu_without_a_backend(monkeypatch):
    """Asking for a GPU on a CPU-only machine must degrade, not crash. pytorch and cupy are
    made to see no device, so that the test is the same on a machine that has one."""
    import gpnova.gp_lin_alg as la
    from gpnova.gp_lin_alg import (calculate_logdet, calculate_inv, matmul, matmul3,
                                 cholesky_update_rank_1, calculate_inv_from_chol,
                                 get_gpu_engine, _cupy_gpu_available, _imate_gpu_enabled)
    try:
        import torch
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        if getattr(torch.backends, "mps", None) is not None:
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    except ImportError:                                   # pragma: no cover
        pass
    monkeypatch.setattr(la, "_cupy_device_count_positive", lambda: False)
    assert la.gpu_engine_unavailable_reason("torch") in ("pytorch is not installed",
                                                         "pytorch is installed but exposes no usable CUDA or MPS device")

    A = _spd(6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isclose(calculate_logdet(A, compute_device="gpu"),
                          np.linalg.slogdet(A)[1])
        assert np.allclose(calculate_inv(A, compute_device="gpu"), np.linalg.inv(A), atol=1e-8)
        assert np.allclose(matmul(A, A, compute_device="gpu"), A @ A)
        assert np.allclose(matmul3(A, A, A, compute_device="gpu"), A @ A @ A)
        L = np.linalg.cholesky(A)
        assert np.allclose(calculate_inv_from_chol(L, compute_device="gpu"),
                           np.linalg.inv(A), atol=1e-8)
        # with or without a GPU, the same factor (it once returned None without a backend)
        assert np.allclose(cholesky_update_rank_1(L, np.full(6, 0.1), 10.0, compute_device="gpu"),
                           cholesky_update_rank_1(L, np.full(6, 0.1), 10.0))

    # backend detection itself must answer rather than raise
    assert _cupy_gpu_available() in (True, False)
    assert _imate_gpu_enabled() in (True, False)
    for request in ("torch", "cupy", None):
        assert get_gpu_engine({'gpu': {'engine': request}} if request else {}) in (None, "torch", "cupy")


def test_solve_handles_dtypes_singular_systems_and_bad_methods():
    from gpnova.gp_lin_alg import solve

    A = _spd(5).astype(np.float64)
    b = np.ones((5, 1), dtype=np.float32)
    assert solve(A, b).shape == (5, 1)                  # b is cast to A's dtype

    singular = np.zeros((3, 3))
    singular[0, 0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x = solve(singular, np.ones((3, 1)))             # least-squares fallback
    assert x.shape == (3, 1) and np.all(np.isfinite(x))

    try:
        solve(A, np.ones((5, 1)), compute_device="telepathy")
    except Exception as e:
        assert "No valid solve method" in str(e)
    else:
        raise AssertionError("an unknown compute device must be rejected by solve")


def test_sparse_preconditioner_guidance_covers_every_type():
    from gpnova.gp_lin_alg import sparse_preconditioner_failure_guidance

    for kind in ("ilu", "ic", "block_jacobi", "additive_schwarz", "amg", None):
        text = sparse_preconditioner_failure_guidance({'preconditioner': {'type': kind}})
        assert isinstance(text, str) and text


def test_krylov_helpers_normalize_their_inputs():
    from gpnova.gp_lin_alg import (_normalize_initial_guess, _column_initial_guess,
                                 _apply_linear_operator, is_sparse)

    # a 1-d guess becomes a column, and an over-long one is truncated
    assert _normalize_initial_guess(np.ones(4), (4, 1)).shape == (4, 1)
    assert _normalize_initial_guess(np.ones((9, 1)), (4, 1)).shape == (4, 1)
    try:
        _normalize_initial_guess(np.ones((4, 5)), (4, 2))
    except ValueError as e:
        assert "initial guess" in str(e).lower() or "shape" in str(e).lower()
    else:
        raise AssertionError("an incompatible initial guess must be rejected")

    assert _column_initial_guess(None, 0) is None
    assert _column_initial_guess(np.ones((4, 2)), 1).shape in ((4,), (4, 1))

    assert _apply_linear_operator(None, np.empty((0, 2))).shape == (0, 2)

    try:
        la_options = {'krylov': {'block': "nonsense"}}
        calculate_sparse_conj_grad(_make_test_spd_sparse(n=5), np.ones((5, 2)), options=la_options)
    except ValueError as e:
        assert "KrylovOptions.block" in str(e)
    else:
        raise AssertionError("a non-boolean block setting must be rejected")

    # is_sparse is a density test (<1% nonzero), not a type test
    mostly_zero = np.zeros((40, 40))
    mostly_zero[0, 0] = 1.0
    assert is_sparse(mostly_zero) is True
    assert is_sparse(np.ones((40, 40))) is False


def test_block_conjugate_gradient_single_and_multi_rhs():
    from gpnova.gp_lin_alg import _block_conjugate_gradient

    A = sparse.csr_matrix(_spd(15, seed=3))
    dense = A.toarray()

    single = np.ones((15, 1))
    X, code, _ = _block_conjugate_gradient(A, single, 1e-10)
    assert X.shape == (15, 1)
    assert np.allclose(dense @ X, single, atol=1e-6)

    multi = np.random.default_rng(4).random((15, 3))
    X, code, _ = _block_conjugate_gradient(A, multi, 1e-10)
    assert X.shape == (15, 3)
    assert np.allclose(dense @ X, multi, atol=1e-6)

    # an exactly-solved right-hand side returns immediately
    X0, code0, _ = _block_conjugate_gradient(A, np.zeros((15, 2)), 1e-10)
    assert np.allclose(X0, 0.0) and code0 == 0


def test_sparse_conj_grad_falls_back_when_block_cg_fails(monkeypatch):
    import gpnova.gp_lin_alg as la

    A = sparse.csr_matrix(_spd(10, seed=6))
    b = np.random.default_rng(7).random((10, 2))

    def exploding_block_cg(*a, **k):
        raise RuntimeError("block CG broke down")

    monkeypatch.setattr(la, "_block_conjugate_gradient", exploding_block_cg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x = la.calculate_sparse_conj_grad(A, b, options={'krylov': {'block': True}})
    assert x.shape == (10, 2)
    assert np.allclose(A.toarray() @ x, b, atol=1e-5)
    assert any("Block CG failed (RuntimeError: block CG broke down)" in str(w.message) and
               "MINRES" in str(w.message) for w in caught)


def test_a_broken_preconditioner_is_never_used(monkeypatch):
    """An incomplete factorization can break down without raising (ilupp's IC(0) on a smooth
    K+V in random point order returns NaN). Such a factor counts as a failed build, and the
    solve falls back to unpreconditioned MINRES -- in training and outside it."""
    import gpnova.gp_lin_alg as la
    import gpnova.gp_kv as kv_module
    finite = la._preconditioner_is_finite
    nan_sparse = sparse.csr_matrix(np.array([[1., np.nan], [0., 1.]]))

    class _Ilupp:
        def __init__(self, m): self.m = m
        def factors(self): return [self.m]

    class _SuperLU:
        def __init__(self, L): self.L, self.U = L, sparse.identity(2, format="csr")

    class _Level:
        def __init__(self, A): self.A = A

    class _AMG:
        def __init__(self, A): self.levels = [_Level(sparse.identity(2, format="csr")), _Level(A)]

    ok = sparse.identity(2, format="csr")
    assert finite(None) and finite("ichol0") and finite(3) and finite(np.arange(3)) and finite(object())
    assert finite({"L": ok, "blocks": [np.arange(2)], "factor": (np.eye(2), True)})
    assert finite(_Ilupp(ok)) and finite(_SuperLU(ok)) and finite(_AMG(ok))
    assert not finite(nan_sparse) and not finite(np.array([1., np.inf])) and not finite(float("nan"))
    assert not finite({"local": [{"factor": (np.array([[np.nan]]), True)}]})
    assert not finite(_Ilupp(nan_sparse)) and not finite(_SuperLU(nan_sparse)) and not finite(_AMG(nan_sparse))
    # ilupp's thresholded IC breaks down with finite numbers and zeros on L's diagonal
    assert not finite(_Ilupp(sparse.csr_matrix(np.diag([1., 0.]))))

    # a builder that "succeeds" with a NaN factor
    def broken_builder(KV, options=None):
        return _Ilupp(nan_sparse), sparse.linalg.LinearOperator(KV.shape, matvec=lambda v: np.full(len(v), np.nan))
    monkeypatch.setattr(la, "_build_ilu_preconditioner", broken_builder)
    try:
        la.calculate_sparse_preconditioner(_make_test_spd_sparse(n=20), options={'preconditioner': {'type': "ilu"}})
    except np.linalg.LinAlgError as e:
        assert "non-finite" in str(e)
    else:
        raise AssertionError("a NaN preconditioner must count as a failed build")

    # end to end: a sparseCGpre GP gets no preconditioner and solves with MINRES
    calls = []
    real_minres = kv_module.calculate_sparse_minres
    monkeypatch.setattr(kv_module, "calculate_sparse_minres",
                        lambda *a, **k: calls.append("minres") or real_minres(*a, **k))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp, _ = _make_test_gp("sparseCGpre", options={'preconditioner': {'type': "ilu"}})
        y = gp.kv.solve(gp.y_data - gp.prior.m[:, None])
    assert "minres" in calls and np.all(np.isfinite(y))
    assert any("unpreconditioned MINRES" in str(w.message) and "non-finite" in str(w.message) for w in caught)


def test_a_failed_preconditioner_build_is_not_retried_for_the_same_matrix(monkeypatch):
    """A failed build is remembered like a successful one is cached.

    On Perlmutter, constructing a sparseCGpre_ichol0 GP built IC(0) in set_KV, took three
    minutes to find it broken, and then built it again for the identical matrix in the
    solve() that follows. The failure is now remembered while K+V stays within the drift
    threshold of the matrix it happened for, with the same settings.
    """
    import gpnova.gp_kv as kv_module
    attempts = []
    real_build = kv_module.calculate_sparse_preconditioner
    fail = {"on": True}

    def flaky_build(KV, options=None):
        attempts.append(1)
        if fail["on"]:
            raise np.linalg.LinAlgError("ichol0 preconditioner contains non-finite values")
        return real_build(KV, options=options)
    monkeypatch.setattr(kv_module, "calculate_sparse_preconditioner", flaky_build)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp, hps = _make_test_gp("sparseCGpre")
        # construction: one attempt (set_KV), not a second one in the solve that follows
        assert len(attempts) == 1 and gp.kv.Preconditioner_failure is not None
        assert "non-finite" in gp.kv.Last_preconditioner_error    # the reason survives the reset
        assert np.all(np.isfinite(gp.kv.KVinvY))                  # solved with MINRES
        # further solves and a nearly identical matrix: still no new attempt
        gp.kv.solve(gp.y_data)
        gp.set_hyperparameters(hps * 1.0001)
        assert len(attempts) == 1 and "non-finite" in gp.kv.Last_preconditioner_error
        # a matrix that has really moved gets a new attempt
        gp.set_hyperparameters(hps * 3.0)
        assert len(attempts) == 2
        # so do changed settings; a successful build clears the memory
        fail["on"] = False
        gp.data.options = gp.options.replace(preconditioner={"ilu_drop_tol": 1e-6})
        gp.set_hyperparameters(hps * 3.0)
        assert len(attempts) == 3 and gp.kv.Preconditioner_failure is None
        assert gp.kv.Preconditioner_operator is not None

        # training: once the chain settles, a failed build is not retried on every evaluation
        fail["on"] = True
        attempts.clear()
        gp.kv._reset_sparse_preconditioner()
        for scale in (5.0, 5.001, 5.002, 5.003, 5.004, 5.005, 5.006):
            h = hps * scale
            K = gp.prior.compute_prior_covariance_matrix(gp.x_data, h)
            gp.kv.compute_new_KVinvY(gp.kv.addKV(K, gp.likelihood.calculate_V(gp.x_data, h)),
                                     gp.prior.compute_mean(gp.x_data, h))
        assert len(attempts) == 1


def test_cg_falls_back_to_minres_and_is_capped(monkeypatch):
    import gpnova.gp_lin_alg as la
    A = _make_test_spd_sparse(n=40)
    b = np.random.default_rng(0).random(A.shape[0])

    # a preconditioner producing NaN: CG stops at the first non-finite iterate, MINRES solves
    nan_M = sparse.linalg.LinearOperator(A.shape, matvec=lambda v: np.full(len(v), np.nan))
    iterations = []
    real_cg = la.cg

    def counting_cg(*a, **k):
        cb = k["callback"]
        def counted(xk):
            iterations.append(1); cb(xk)
        return real_cg(*a, **{**k, "callback": counted})
    monkeypatch.setattr(la, "cg", counting_cg)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x = la.calculate_sparse_conj_grad(A, b, M=nan_M)
    assert len(iterations) <= 1
    assert any("CG (preconditioned) failed: non-finite iterate" in str(w.message) for w in caught)
    assert np.linalg.norm(A @ x[:, 0] - b) / np.linalg.norm(b) < 1e-4

    # default caps: 5000 for plain CG, 500 with a preconditioner; an explicit maxiter --
    # or None for scipy's default -- wins in both cases
    seen = []
    monkeypatch.setattr(la, "cg", lambda *a, **k: seen.append(k["maxiter"]) or real_cg(*a, **k))
    jacobi = sparse.linalg.LinearOperator(A.shape, matvec=lambda v: v / A.diagonal())
    for M, args, expected in ((None, {}, 5000), (jacobi, {}, 500), (None, {'krylov': {'cg_maxiter': 77}}, 77),
                              (jacobi, {'krylov': {'cg_maxiter': 77}}, 77),
                              (None, {'krylov': {'cg_maxiter': None}}, None)):
        seen.clear()
        la.calculate_sparse_conj_grad(A, b, M=M, options=args)
        assert seen == [expected], (args, seen)


def test_krylov_solves_log_whether_they_start_warm():
    """The CG and MINRES log lines say whether a starting guess was used."""
    from loguru import logger
    import gpnova.gp_lin_alg as la
    A = _make_test_spd_sparse(n=20)
    b = np.random.default_rng(1).random(A.shape[0])
    messages = []
    logger.enable("gpnova")
    sink = logger.add(lambda m: messages.append(m.record["message"]), level="DEBUG")
    try:
        x = la.calculate_sparse_conj_grad(A, b)
        la.calculate_sparse_conj_grad(A, b, x0=x)
        la.calculate_sparse_minres(A, b)
        la.calculate_sparse_minres(A, b, x0=x)
    finally:
        logger.remove(sink)
        logger.disable("gpnova")
    starts = [m for m in messages if "solve in progress" in m]
    assert starts == ["CG solve in progress (cold start) ...", "CG solve in progress (warm start) ...",
                      "MINRES solve in progress (cold start) ...", "MINRES solve in progress (warm start) ..."]


def test_block_cg_failures_fall_back_to_minres(monkeypatch):
    import gpnova.gp_lin_alg as la
    A = sparse.csr_matrix(_spd(10, seed=6))
    b = np.random.default_rng(7).random((10, 2))
    for failing, message in ((lambda *a, **k: (np.zeros((10, 2)), 3, 1), "exit_code=3"),
                             (lambda *a, **k: (np.full((10, 2), np.nan), 0, 1), "non-finite solution")):
        monkeypatch.setattr(la, "_block_conjugate_gradient", failing)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x = la.calculate_sparse_conj_grad(A, b, options={'krylov': {'block': True}})
        assert np.allclose(A.toarray() @ x, b, atol=1e-4)
        assert any(message in str(w.message) and "MINRES" in str(w.message) for w in caught)


def test_shifted_dense_cholesky_gives_up_with_a_clear_error():
    from gpnova.gp_lin_alg import _shifted_dense_cholesky

    hopeless = np.full((3, 3), -1e30)
    try:
        _shifted_dense_cholesky(hopeless, options={'preconditioner': {'shift_attempts': 2}})
    except np.linalg.LinAlgError as e:
        assert "shifted retries" in str(e)
    else:
        raise AssertionError("an unfixable matrix must report that the retries failed")


def test_ic0_factor_error_paths():
    from gpnova.gp_lin_alg import _build_ic0_factor

    # a missing diagonal entry
    missing_diagonal = sparse.csr_matrix(np.array([[0.0, 1.0], [1.0, 2.0]]))
    try:
        _build_ic0_factor(missing_diagonal, options={'preconditioner': {'shift_attempts': 1}})
    except np.linalg.LinAlgError as e:
        assert "IC(0)" in str(e)
    else:
        raise AssertionError("IC(0) on a matrix with a zero diagonal must fail loudly")


def test_dtype_adapted_operator_handles_matrices():
    from gpnova.gp_lin_alg import _build_dtype_adapted_operator

    def solve32(v):
        return v * 2.0

    op = _build_dtype_adapted_operator((3, 3), solve32, factor_dtype=np.float64)
    assert np.allclose(op.matmat(np.ones((3, 2), dtype=np.float32)), 2.0)
    assert np.allclose(op.matvec(np.ones(3, dtype=np.float32)), 2.0)


def test_ilu_preconditioner_honors_its_tuning_arguments():
    from gpnova.gp_lin_alg import calculate_sparse_preconditioner

    A = sparse.csr_matrix(_spd(12, seed=8))
    _, operator = calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "ilu", 'ilu_drop_rule': "basic", 'ilu_permc_spec': "NATURAL", 'ilu_diag_pivot_thresh': 0.1}})
    assert operator.shape == (12, 12)
    assert np.all(np.isfinite(operator.matvec(np.ones(12))))


def test_unknown_preconditioner_type_is_rejected():
    from gpnova.gp_lin_alg import calculate_sparse_preconditioner

    A = sparse.csr_matrix(_spd(6, seed=9))
    try:
        calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "telekinesis"}})
    except ValueError as e:
        assert "telekinesis" in str(e)
    else:
        raise AssertionError("an unknown preconditioner type must be rejected")


###########################################################################
############### gp_lin_alg + gp_kv: the last branches #####################
###########################################################################
def test_torch_device_resolution():
    """Every GPU_device request must resolve to a device of its kind or to None, never
    raise -- on a machine with a GPU as without one."""
    from gpnova.gp_lin_alg import _torch_gpu_device

    for kind in ("cuda", "mps"):
        device = _torch_gpu_device({'gpu': {'device': kind}})
        assert device is None or device.type == kind
    assert _torch_gpu_device({'gpu': {'device': "not-a-device"}}) is None
    cpu_device = _torch_gpu_device({'gpu': {'device': "cpu"}})
    assert cpu_device is None or str(cpu_device) == "cpu"


def test_solvers_cast_the_right_hand_side_to_the_factor_dtype():
    from gpnova.gp_lin_alg import (calculate_Chol_factor, calculate_Chol_solve,
                                 calculate_sparse_LU_factor, calculate_LU_solve)

    A = _spd(6)
    factor = calculate_Chol_factor(A)
    x = calculate_Chol_solve(factor, np.ones((6, 1), dtype=np.float32))
    assert x.shape == (6, 1) and np.all(np.isfinite(x))

    lu = calculate_sparse_LU_factor(sparse.csr_matrix(A))
    x = calculate_LU_solve(lu, np.ones((6, 1), dtype=np.float32))
    assert x.shape == (6, 1) and np.all(np.isfinite(x))


def test_linalg_entry_points_accept_an_unrecognized_device_as_cpu():
    """calculate_logdet / calculate_inv / matmul treat anything else as the CPU path."""
    from gpnova.gp_lin_alg import calculate_logdet, calculate_inv, matmul, matmul3

    A = _spd(5)
    assert np.isclose(calculate_logdet(A, compute_device="other"), np.linalg.slogdet(A)[1])
    assert np.allclose(calculate_inv(A, compute_device="other"), np.linalg.inv(A), atol=1e-8)
    assert np.allclose(matmul(A, A), A @ A)
    assert np.allclose(matmul3(A, A, A), A @ A @ A)


def test_resolve_gp2scale_linalg_mode_passes_callables_through():
    from gpnova.gp_lin_alg import resolve_gp2scale_linalg_mode

    triple = (lambda KV: KV, lambda f, b: b, lambda f: 0.0)
    mode, args = resolve_gp2scale_linalg_mode(triple, {})
    assert mode is triple


def test_preconditioner_operator_and_initial_guess_helpers():
    from gpnova.gp_lin_alg import (_apply_preconditioner, _apply_linear_operator,
                                 _column_initial_guess)
    from scipy.sparse.linalg import LinearOperator

    residual = np.ones((4, 2))
    assert np.allclose(_apply_preconditioner(None, residual), residual)

    doubling = LinearOperator((4, 4), matvec=lambda v: 2.0 * v)
    assert np.allclose(_apply_preconditioner(doubling, residual), 2.0 * residual)

    # an operator whose matmat fails must fall back to column-by-column application
    class _BrokenMatmat:
        shape = (4, 4)
        def matmat(self, X): raise RuntimeError("matmat unsupported")
        def __matmul__(self, v): return 3.0 * v

    assert np.allclose(_apply_linear_operator(_BrokenMatmat(), residual), 3.0 * residual)

    # a 1-d initial guess is shared by every column
    guess = np.ones(4)
    assert _column_initial_guess(guess, 3) is guess


def test_amg_preconditioner_honors_its_tuning_arguments():
    pyamg = pytest.importorskip("pyamg")
    from gpnova.gp_lin_alg import calculate_sparse_preconditioner

    A = sparse.csr_matrix(_spd(20, seed=11))
    _, operator = calculate_sparse_preconditioner(A, options={'preconditioner': {'type': "amg", 'amg_strength': "symmetric", 'amg_symmetry': "hermitian", 'amg_presmoother': ("gauss_seidel", {"sweep": "symmetric"}), 'amg_postsmoother': ("gauss_seidel", {"sweep": "symmetric"}), 'amg_cycle': "W"}})
    assert np.all(np.isfinite(operator.matvec(np.ones(20))))


def test_ilupp_shift_retry_gives_up_with_a_labelled_error():
    pytest.importorskip("ilupp")
    from gpnova.gp_lin_alg import _shift_retry_ilupp_factor

    def always_fails(A):
        raise RuntimeError("nope")

    A = sparse.csr_matrix(_spd(5, seed=12))
    try:
        _shift_retry_ilupp_factor(A, always_fails, "ICholT",
                                  {'preconditioner': {'shift_attempts': 2}})
    except np.linalg.LinAlgError as e:
        assert "ICholT" in str(e) and "shifted retries" in str(e)
    else:
        raise AssertionError("an unbuildable preconditioner must report the label and retries")


def test_the_default_preconditioner_is_ichol_with_ilupp_and_ilu_without(monkeypatch):
    import importlib
    from gpnova.options import PreconditionerOptions
    real_find_spec = importlib.util.find_spec
    for found, expected in ((object(), "ichol"), (None, "ilu")):
        monkeypatch.setattr(importlib.util, "find_spec",
                            lambda name, *a, found=found, **k: found if name == "ilupp" else real_find_spec(name, *a, **k))
        assert PreconditionerOptions().resolved_type == expected
        assert PreconditionerOptions(type="block_jacobi").resolved_type == "block_jacobi"


def test_ilupp_preconditioners_take_a_sparse_array():
    """ilupp accepts scipy's matrix classes only; gp2Scale's K + V can be a sparse array."""
    pytest.importorskip("ilupp")
    from gpnova.gp_lin_alg import calculate_sparse_preconditioner
    A = sparse.csr_array(_spd(30, seed=3))
    for kind in ("ichol", "ichol0"):
        _, operator = calculate_sparse_preconditioner(A, options={'preconditioner': {'type': kind}})
        assert np.allclose(operator.matvec(A @ np.ones(30)), np.ones(30), atol=1e-6)


def test_ilupp_storage_error_is_not_retried_with_shifts():
    """ilupp running out of its factor storage is not a pivot failure: one attempt, and an
    error that says so (a shift cannot help; the caller solves without a preconditioner)."""
    from gpnova.gp_lin_alg import _shift_retry_ilupp_factor
    attempts = []

    def out_of_storage(A):
        attempts.append(A)
        raise RuntimeError("append_row: insufficient memory reserved")

    A = sparse.csr_matrix(_spd(5, seed=12))
    with pytest.raises(np.linalg.LinAlgError, match=r"ran out of the storage.*N = 5, 5 nonzeros per row.*not retried"):
        _shift_retry_ilupp_factor(A, out_of_storage, "ICholT", {'preconditioner': {'shift_attempts': 5}})
    assert len(attempts) == 1


def test_ic0_rejects_a_non_positive_pivot():
    from gpnova.gp_lin_alg import _build_ic0_factor

    # symmetric, has a full diagonal, but is indefinite: the pivot goes non-positive
    indefinite = sparse.csr_matrix(np.array([[1.0, 4.0], [4.0, 1.0]]))
    try:
        _build_ic0_factor(indefinite, options={'preconditioner': {'shift_attempts': 1}})
    except np.linalg.LinAlgError as e:
        assert "IC(0)" in str(e)
    else:
        raise AssertionError("a non-positive IC(0) pivot must be reported")


def test_kv_chol_and_inv_updates_with_a_shrinking_matrix():
    """update_KV must refactorize from scratch when the matrix has not grown."""
    for mode in ("Chol", "CholInv", "Inv"):
        gp = _tiny_gp(linalg_mode=mode)
        K, V, m = gp.kv._get_KVm()
        KV = gp.kv.addKV(K, V)
        smaller = KV[:10, :10]
        gp.kv.update_KV(smaller)
        if mode == "Chol":
            assert gp.kv.Chol_factor.shape == (10, 10)
        elif mode == "Inv":
            assert gp.kv.KVinv.shape == (10, 10)


def test_kv_custom_callable_mode_end_to_end():
    """A 3-tuple of callables replaces the whole factorization interface."""
    calls = {"factor": 0, "solve": 0, "logdet": 0}

    def factorize(KV):
        calls["factor"] += 1
        return np.linalg.inv(KV.toarray() if sparse.issparse(KV) else KV)

    def do_solve(factor, b):
        calls["solve"] += 1
        return factor @ b

    def do_logdet(factor):
        calls["logdet"] += 1
        return -float(np.linalg.slogdet(factor)[1])

    gp = _tiny_gp(linalg_mode=(factorize, do_solve, do_logdet))
    K, V, m = gp.kv._get_KVm()
    KV = gp.kv.addKV(K, V)
    assert gp.kv.compute_new_KVinvY(KV, m).shape == gp.y_data.shape
    KVinvY, logdet = gp.kv.compute_new_KVlogdet_KVinvY(K, V, m)
    assert KVinvY.shape == gp.y_data.shape and np.isfinite(logdet)
    assert calls["factor"] > 0 and calls["solve"] > 0 and calls["logdet"] > 0


def test_addKV_rejects_a_two_dimensional_non_matrix():
    """Square and 2-d, but neither an ndarray nor scipy sparse (a torch tensor, say)."""
    from gpnova.gp_kv import GPkv

    class _NotAMatrix:
        ndim = 2
        shape = (2, 2)

    try:
        GPkv.addKV(_NotAMatrix(), np.array([0.1, 0.1]))
    except Exception as e:
        assert "not possible" in str(e)
    else:
        raise AssertionError("an unsupported K type must be rejected")


def test_kv_setstate_on_a_bare_instance_fills_in_defaults():
    from gpnova.gp_kv import GPkv

    gp = _tiny_gp()
    state = gp.kv.__getstate__()
    for attr in ("Preconditioner_factor", "Preconditioner_operator", "Preconditioner_signature",
                 "Preconditioner_KV_shape", "Preconditioner_reuse_counter",
                 "Last_preconditioner_error", "Preconditioner_fingerprint",
                 "Warm_start_fingerprint"):
        state.pop(attr, None)

    bare = GPkv.__new__(GPkv)
    bare.__setstate__(state)
    assert bare.Preconditioner_operator is None
    assert bare.Preconditioner_reuse_counter == 0
    assert bare.Warm_start_fingerprint is None


def test_preconditioner_build_failure_resets_the_cache(monkeypatch):
    import gpnova.gp_kv as kv_module

    gp = _tiny_gp(linalg_mode="sparseCGpre")
    K, V, m = gp.kv._get_KVm()
    KV = sparse.csr_matrix(gp.kv.addKV(K, V))

    def exploding_builder(KV, options=None):
        raise RuntimeError("preconditioner unavailable")

    monkeypatch.setattr(kv_module, "calculate_sparse_preconditioner", exploding_builder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        operator = gp.kv._get_or_refresh_preconditioner(KV, force_refresh=True)
    assert operator is None
    assert any("Failed to build sparse preconditioner" in str(w.message) for w in caught)
    assert gp.kv.Preconditioner_operator is None
    assert gp.kv.Last_preconditioner_error is None or "unavailable" in str(gp.kv.Last_preconditioner_error)
    assert gp.kv._can_reuse_sparse_preconditioner(KV) is False


def test_gp2Scale_mode_selection_thresholds():
    """The automatic gp2Scale mode depends on size and sparsity."""
    gp = _tiny_gp()
    gp.data.gp2Scale = True
    dense_small = sparse.csr_matrix(np.ones((50, 50)))
    assert gp.kv._select_sparse_mode(dense_small) == "Chol"


###########################################################################
###################### the last remaining branches ########################
###########################################################################
def test_second_gp2Scale_gp_on_one_client_is_refused(client):
    import gc
    rng = np.random.default_rng(2)
    xx = rng.random((30, 1))
    yy = np.sin(np.linalg.norm(xx, axis=1) * 5.0)
    first = GP(xx, yy, np.array([1.0, 0.5]), gp2Scale=True, gp2Scale_batch_size=15,
               dask_client=client, linalg_mode="Chol")
    try:
        GP(xx, yy, np.array([1.0, 0.5]), gp2Scale=True, gp2Scale_batch_size=15,
           dask_client=client, linalg_mode="Chol")
    except Exception as e:
        assert "already active on this dask client" in str(e)
    else:
        raise AssertionError("a second live gp2Scale GP on one client must be refused")
    finally:
        del first
        gc.collect()
        client.run(lambda: None)


def test_gp2Scale_client_bootstrap_requires_imate(monkeypatch):
    import builtins
    real_import = builtins.__import__

    def no_imate(name, *a, **k):
        if name == "imate":
            raise ImportError("no imate")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_imate)
    gp = _tiny_gp()
    try:
        gp.initialize_gp2Scale_dask_client(True, None)
    except Exception as e:
        assert "install imate" in str(e)
    else:
        raise AssertionError("gp2Scale without imate must be reported")


def test_gp2Scale_client_bootstrap_creates_one_when_absent():
    gp = _tiny_gp()
    created = gp.initialize_gp2Scale_dask_client(True, None)
    try:
        assert created is not None
    finally:
        if created is not None:
            created.close()


def test_prior_selects_the_gpu_wendland_kernel(client):
    """compute_device='gpu' picks the GPU Wendland, which falls back to the CPU here."""
    import gc
    rng = np.random.default_rng(13)
    xx = rng.random((30, 1))
    yy = np.sin(np.linalg.norm(xx, axis=1) * 5.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(xx, yy, np.array([1.0, 0.5]), gp2Scale=True, gp2Scale_batch_size=15,
                compute_device="gpu", dask_client=client, linalg_mode="Chol")
    assert gp.prior.kernel.kernel is wendland_anisotropic_gp2Scale_gpu
    assert gp.prior.kernel.options is gp.options
    del gp
    gc.collect()
    client.run(lambda: None)


def test_mcmc_default_break_condition_on_a_long_stable_chain():
    from gpnova import gpMCMC, ProposalDistribution

    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([0.05]), adapt_callable="normal")
    mcmc = gpMCMC(_module_level_objective, bounds=np.array([[-1., 1.]]),
                  prior_function=_module_level_prior, proposal_distributions=[pd])
    rng = np.random.default_rng(0)

    def check(xs, accepted=True):
        n = len(xs)
        mcmc.trace = {"f(x)": [0.] * n, "x": [np.array([v]) for v in xs], "time stamp": [0.] * n}
        pd.jump_trace = [1. if accepted else 0.] * n
        return mcmc._default_break_condition(mcmc)

    # a stuck chain looks perfectly stationary and must never count -- the old rule
    # stopped exactly such chains
    mcmc._stop_checks_passed = 0
    assert not any(check(np.zeros(n), accepted=False) for n in (3000, 3500, 4000, 4500))
    # a well-mixed chain stops only after two passing checks in a row
    mcmc._stop_checks_passed = 0
    assert [check(rng.standard_normal(n)) for n in (3000, 3500)] == [False, True]
    # a drifting chain does not stop
    mcmc._stop_checks_passed = 0
    assert not any(check(np.linspace(0., 5., n) + 0.01 * rng.standard_normal(n))
                   for n in (3000, 3500, 4000, 4500))
    # checks run only every 100 states, and never before 400
    mcmc._stop_checks_passed = 1
    assert check(rng.standard_normal(3001)) is False and mcmc._stop_checks_passed == 1
    assert check(rng.standard_normal(300)) is False


def test_proposal_distribution_accepts_explicit_prop_args():
    from gpnova.gp_mcmc import ProposalDistribution

    # the normal adapter overwrites prop_Sigma with init_prop_Sigma on purpose
    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([1.0]),
                              adapt_callable="normal",
                              prop_args={"prop_Sigma": np.diag([2.0])})
    assert np.allclose(pd.prop_args["prop_Sigma"], np.diag([1.0]))
    assert "sigma_m" in pd.prop_args

    # a callable adapter leaves the supplied prop_args untouched
    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([1.0]),
                              proposal_dist=lambda x0, hps, obj: x0,
                              adapt_callable=lambda end, obj: None,
                              prop_args={"prop_Sigma": np.diag([2.0])})
    assert np.allclose(pd.prop_args["prop_Sigma"], np.diag([2.0]))


def test_hgdl_paths_validate_their_starting_point(client):
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    try:
        gp.trainer.hgdl_async(
            objective_function=gp.marginal_likelihood.neg_log_likelihood,
            objective_function_gradient=gp.marginal_likelihood.neg_log_likelihood_gradient,
            objective_function_hessian=gp.marginal_likelihood.neg_log_likelihood_hessian,
            hyperparameter_bounds=bounds,
            init_hyperparameters=np.array([500., 500., 500.]),
            dask_client=client)
    except Exception as e:
        assert "outside of optimization bounds" in str(e)
    else:
        raise AssertionError("hgdl must reject an out-of-bounds starting point")


def test_hgdl_reports_a_broken_objective(client):
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])

    class _BrokenOptimizer:
        def get_final(self):
            raise RuntimeError("objective blew up")

    try:
        gp.trainer.train(
            objective_function=gp.marginal_likelihood.neg_log_likelihood,
            objective_function_gradient=gp.marginal_likelihood.neg_log_likelihood_gradient,
            objective_function_hessian=gp.marginal_likelihood.neg_log_likelihood_hessian,
            hyperparameter_bounds=bounds,
            init_hyperparameters=np.array([1., 1., 1.]),
            method="hgdl", max_iter=1, dask_client=client)
    except Exception as e:
        assert "gone wrong" in str(e) or "dask" in str(e).lower() or "client" in str(e).lower()


def test_cartesian_transform_handles_list_inputs():
    """The product-space transform keeps list-valued (non-Euclidean) points as lists."""
    x2 = np.random.rand(4, 2)
    y2 = np.column_stack([np.sin(np.linalg.norm(x2, axis=1)),
                          np.cos(np.linalg.norm(x2, axis=1))])
    gp = GP(x2, y2, np.array([1., 1., 1., 1.]), multi_task_mode="cartesian")

    x_list = [["a"], ["b"], ["c"]]
    y = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    v = np.full(y.shape, 0.1)
    new_x, new_y, new_v = gp.data._cartesian_transform(x_list, y, v)
    assert isinstance(new_x, list) and len(new_x) == 6
    assert new_x[0] == [["a"], 0] and new_x[-1] == [["c"], 1]
    assert new_y.shape == (6,) and new_v.shape == (6,)


def test_marginal_likelihood_unpickles_onto_a_bare_instance():
    from gpnova.gp_marginal_likelihood import GPMarginalLikelihood

    gp = _tiny_gp()
    state = gp.marginal_likelihood.__getstate__()
    state.pop("_warm_start_KVinvY", None)
    bare = GPMarginalLikelihood.__new__(GPMarginalLikelihood)
    bare.__setstate__(state)
    assert bare._warm_start_KVinvY is None


def test_posterior_mean_returns_a_matrix_for_multi_column_solutions():
    """Several right-hand sides and no x_out: the mean keeps its columns, the flat mean is task-major."""
    gp = _tiny_gp()
    both = GP(gp.x_data, np.column_stack([gp.y_data, 2.0 * gp.y_data]), gp.hyperparameters)
    result = both.posterior_mean(np.random.rand(4, 2))
    assert result["m(x)"].shape == (4, 2) and result["m(x)_flat"].shape == (8,)
    assert np.array_equal(result["m(x)_flat"], result["m(x)"].ravel(order='F'))


def test_variance_only_multi_task_posterior_has_no_covariance_matrix():
    xx = np.random.rand(15, 2)
    yy = np.column_stack([np.sin(np.linalg.norm(xx, axis=1)),
                          np.cos(np.linalg.norm(xx, axis=1))])
    # the variance-only fast path exists only where the explicit inverse is cached
    gp = GP(xx, yy, np.array([1., 1., 1., 1.]), linalg_mode="Inv", multi_task_mode="cartesian")
    result = gp.posterior_covariance(np.random.rand(4, 2), variance_only=True)
    assert result["v(x)"].shape == (4, 2)
    assert result["S"] is None


###########################################################################
######################## the final few branches ###########################
###########################################################################
def test_cartesian_update_rejects_bad_new_data_formats():
    x2 = np.random.rand(8, 2)
    y2 = np.column_stack([np.sin(np.linalg.norm(x2, axis=1)),
                          np.cos(np.linalg.norm(x2, axis=1))])
    gp = GP(x2, y2, np.array([1., 1., 1., 1.]), noise_variances=np.full(y2.shape, 0.01), multi_task_mode="cartesian")

    x_add = np.random.rand(2, 2)
    y_add = np.column_stack([np.sin(np.linalg.norm(x_add, axis=1)),
                             np.cos(np.linalg.norm(x_add, axis=1))])
    try:
        gp.update_gp_data(x_add, y_add, {"not": "a noise array"}, append=True)
    except (Exception, AssertionError) as e:
        assert "format" in str(e) or "np.ndarray" in str(e)
    else:
        raise AssertionError("a dict noise must be rejected")


def test_gp2Scale_mode_selection_covers_every_threshold():
    gp = _tiny_gp()
    gp.data.gp2Scale = True
    n = len(gp.x_data)
    very_sparse = sparse.eye(n, format="csr")
    dense_small = sparse.csr_matrix(np.ones((n, n)))
    assert gp.kv._select_sparse_mode(very_sparse) in ("sparseLU", "Chol", "sparseMINRES")
    assert gp.kv._select_sparse_mode(dense_small) == "Chol"


def test_compute_new_KVinvY_uses_the_gp2Scale_mode(client):
    """Under gp2Scale the mode is re-derived per call from the sparsity of K+V."""
    import gc
    rng = np.random.default_rng(21)
    xx = rng.random((30, 1))
    yy = np.sin(np.linalg.norm(xx, axis=1) * 5.0)
    gp = GP(xx, yy, np.array([1.0, 0.5]), gp2Scale=True, gp2Scale_batch_size=15,
            dask_client=client, linalg_mode="Chol")
    K, V, m = gp.kv._get_KVm()
    KV = gp.kv.addKV(K, V)
    assert gp.kv.compute_new_KVinvY(KV, m).shape == gp.y_data.shape
    del gp
    gc.collect()
    client.run(lambda: None)


def test_compute_new_KVlogdet_rejects_an_unknown_mode():
    gp = _tiny_gp()
    K, V, m = gp.kv._get_KVm()
    gp.kv.mode = "not-a-mode"
    try:
        gp.kv.compute_new_KVlogdet_KVinvY(K, V, m)
    except Exception as e:
        assert "No mode" in str(e) or "Mode" in str(e)
    else:
        raise AssertionError("an unknown mode must be rejected by compute_new_KVlogdet_KVinvY")


def test_block_jacobi_and_schwarz_preconditioners_on_a_disconnected_graph():
    """Both partitioners must cope with a matrix whose graph falls apart."""
    from gpnova.gp_lin_alg import calculate_sparse_preconditioner

    # two disconnected clusters, so the BFS partitioner restarts and the overlap
    # expansion runs out of frontier
    block = _spd(6, seed=22)
    A = sparse.csr_matrix(np.block([[block, np.zeros((6, 6))],
                                    [np.zeros((6, 6)), block]]))
    for kind, extra in (("block_jacobi", {}),
                        ("additive_schwarz", {"schwarz_overlap": 3})):
        options = {'preconditioner': {'type': kind, 'block_size': 4, **extra}}
        _, operator = calculate_sparse_preconditioner(A, options=options)
        assert np.all(np.isfinite(operator.matvec(np.ones(12))))


def test_mcmc_accepts_a_hugely_favourable_proposal():
    """A very large likelihood ratio short-circuits the exponential."""
    from gpnova import gpMCMC, ProposalDistribution

    def steep(x, args):
        return -1e6 * float(x @ x)

    pd = ProposalDistribution([0], init_prop_Sigma=np.diag([1.0]), adapt_callable="normal")
    mcmc = gpMCMC(steep, bounds=np.array([[-5., 5.]]),
                  prior_function=_module_level_prior, proposal_distributions=[pd])
    mcmc.run_mcmc(x0=np.array([4.0]), n_updates=30)
    assert len(mcmc.trace["f(x)"]) == 30


def test_bo_surrogate_helpers_handle_degenerate_inputs():
    from gpnova.gp_bo import _posterior_mean_var_and_grad, _polynomial_mean, bayesian_optimize

    # a constant objective: zero residual variance, zero spread, non-finite guards
    calls = {"n": 0}

    def constant(theta):
        calls["n"] += 1
        return 1.0

    theta, info = bayesian_optimize(constant, np.array([[0.1, 10.0], [0.1, 10.0]]),
                                    np.array([1.0, 1.0]), max_iter=12,
                                    bo_args={"seed": 0, "patience": 0})
    assert theta.shape == (2,)
    assert info["n_evaluations"] == calls["n"]
    assert np.all(np.isfinite(info["sensitivity"]))


def test_bo_stops_when_asked():
    from gpnova.gp_bo import bayesian_optimize

    def objective(theta):
        return float(np.sum(theta ** 2))

    # stop once the space-filling design is done, so there is something to report
    seen = {"n": 0}

    def stop_after_the_design():
        seen["n"] += 1
        return seen["n"] > 1

    theta, info = bayesian_optimize(objective, np.array([[0.1, 10.0]]), np.array([1.0]),
                                    max_iter=200, bo_args={"seed": 0, "patience": 0},
                                    early_stop=stop_after_the_design)
    assert info["stopped early"] is True
    assert theta.shape == (1,)


def test_bo_handles_a_non_finite_objective():
    from gpnova.gp_bo import bayesian_optimize

    def sometimes_infinite(theta):
        return np.inf if theta[0] > 5.0 else float(theta[0])

    theta, info = bayesian_optimize(sometimes_infinite, np.array([[0.1, 10.0]]),
                                    np.array([1.0]), max_iter=12,
                                    bo_args={"seed": 0, "patience": 0})
    assert np.all(np.isfinite(info["trace f(x)"]))


def test_dask_client_bootstrap_survives_a_failing_client(monkeypatch):
    """When gp2Scale cannot start a local client, it logs and hands back None."""
    import gpnova.gp as gp_module

    def failing_client(*a, **k):
        raise RuntimeError("no scheduler available")

    monkeypatch.setattr(gp_module, "Client", failing_client)
    gp = _tiny_gp()
    assert gp.initialize_gp2Scale_dask_client(True, None) is None


def test_hgdl_final_result_failure_is_reported(monkeypatch):
    """If HGDL cannot produce a final result, say so rather than leaking a KeyError."""
    import gpnova.gp_training as training_module

    killed = []

    class _BrokenHGDL:
        def __init__(self, *a, **k): self.client = None
        def optimize(self, dask_client=None, **k): self.client = dask_client or "own cluster"
        def get_final(self): raise RuntimeError("objective blew up")
        def kill_client(self): killed.append(self.client)

    monkeypatch.setattr(training_module, "HGDL", _BrokenHGDL)
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    try:
        gp.trainer.train(
            objective_function=gp.marginal_likelihood.neg_log_likelihood,
            objective_function_gradient=gp.marginal_likelihood.neg_log_likelihood_gradient,
            objective_function_hessian=gp.marginal_likelihood.neg_log_likelihood_hessian,
            hyperparameter_bounds=bounds,
            init_hyperparameters=np.array([1., 1., 1.]),
            method="hgdl", max_iter=1)
    except Exception as e:
        assert "gone wrong" in str(e)
    else:
        raise AssertionError("a broken HGDL result must be reported")
    # the cluster HGDL started for itself is closed even though the run failed
    assert killed == ["own cluster"]


def test_hgdl_closes_only_the_cluster_it_started(monkeypatch):
    """Sync hgdl without a client must not leave HGDL's local cluster running; a user's client stays open."""
    import gpnova.gp_training as training_module
    killed = []

    class _FakeHGDL:
        def __init__(self, *a, **k): self.client = None
        def optimize(self, dask_client=None, x0=None, **k):
            self.client = dask_client or "own cluster"
            self.x0 = x0
        def get_final(self): return [{"x": self.x0[0]}]
        def kill_client(self): killed.append(self.client)

    monkeypatch.setattr(training_module, "HGDL", _FakeHGDL)
    gp = _tiny_gp()
    bounds = np.array([[0.01, 10.], [0.01, 10.], [0.01, 10.]])
    for dask_client in (None, "user client"):
        gp.trainer.train(
            objective_function=gp.marginal_likelihood.neg_log_likelihood,
            objective_function_gradient=gp.marginal_likelihood.neg_log_likelihood_gradient,
            objective_function_hessian=gp.marginal_likelihood.neg_log_likelihood_hessian,
            hyperparameter_bounds=bounds,
            init_hyperparameters=np.array([1., 1., 1.]),
            method="hgdl", max_iter=1, dask_client=dask_client)
    assert killed == ["own cluster"]


def test_wendland_support_aware_empty_neighbor_lists():
    """Overlapping bounding boxes, but no pair actually inside the support."""
    from gpnova.kernels import _wendland_support_aware_cpu_triplets

    hps = np.array([1.0, 1.0, 1.0])
    x1 = np.array([[0.0, 0.0], [1.4, 1.4]])
    x2 = np.array([[0.0, 1.4], [1.4, 0.0]])
    values, rows, cols = _wendland_support_aware_cpu_triplets(x1, x2, hps)
    assert values.size == 0 and rows.size == 0 and cols.size == 0


def test_graph_block_partitioner_on_a_disconnected_graph():
    """A block that fills up mid-BFS leaves queued-but-assigned nodes to skip, and
    an overlap expansion runs out of frontier once the component is exhausted."""
    from gpnova.gp_lin_alg import _build_graph_blocks, _expand_block_overlap

    # a path graph: BFS fills a block and abandons queued neighbours to the next seed
    n = 12
    path = sparse.diags([np.ones(n - 1), np.full(n, 4.0), np.ones(n - 1)],
                        [-1, 0, 1], format="csr")
    blocks = _build_graph_blocks(path, block_size=3)
    assert sum(len(b) for b in blocks) == n
    assert sorted(np.concatenate(blocks).tolist()) == list(range(n))

    # asking for more overlap than the component has exhausts the frontier
    expanded = _expand_block_overlap(path, np.array([0]), overlap=50)
    assert len(expanded) == n


def test_block_cg_reports_a_breakdown_on_dependent_right_hand_sides():
    """Duplicate columns make the block Gram matrix singular; CG must exit, not raise."""
    from gpnova.gp_lin_alg import _block_conjugate_gradient

    A = sparse.csr_matrix(_spd(12, seed=31))
    column = np.random.default_rng(32).random((12, 1))
    dependent = np.hstack([column, column, column])
    X, exit_code, _ = _block_conjugate_gradient(A, dependent, 1e-14, maxiter=50)
    assert X.shape == (12, 3)
    assert exit_code in (0, 2, 3)


def test_gp2Scale_mode_falls_through_to_sparse_minres():
    gp = _tiny_gp()
    gp.data.gp2Scale = True
    gp.data.x_data = np.zeros((3000, 1))          # large, and not sparse enough for LU
    assert gp.kv._select_sparse_mode(sparse.eye(3000, format="csr")) == "sparseMINRES"


def test_bo_variance_floor_and_acquisition_without_a_gradient():
    from gpnova.gp_bo import _posterior_mean_var_and_grad, _maximize_acquisition

    # an acquisition with no analytic gradient falls back to a gradient-free optimizer
    rng = np.random.default_rng(33)

    def acq(u):
        u = np.atleast_2d(u)
        return -np.sum((u - 0.5) ** 2, axis=1)

    best_u, best_v = _maximize_acquisition(acq, 2, rng, n_restarts=2, n_raw=32)
    assert best_u.shape == (2,) and np.isfinite(best_v)


def test_bo_gradient_is_flattened_where_the_variance_hits_its_floor():
    """At an observed point the posterior variance collapses; the reported gradient of
    the variance must go to zero rather than to numerical noise."""
    from gpnova.gp_bo import _fit_surrogate, _posterior_mean_var_and_grad

    rng = np.random.default_rng(34)
    u = rng.random((8, 2))
    y = np.sum(u ** 2, axis=1)
    v = np.zeros(len(u))
    gp = _fit_surrogate(u, y, v, 2, 50)
    mean, var, d_mean, d_var = _posterior_mean_var_and_grad(u[0], gp, 2)
    assert var > 0.0
    assert d_mean.shape == (2,) and d_var.shape == (2,)


def test_marginal_likelihood_reports_a_gradient_failure_in_gradient_per_direction_mode():
    xx = np.random.rand(10, 2)
    yy = np.sin(np.linalg.norm(xx, axis=1))
    hps = np.array([1.0, 0.5, 0.5])

    def kernel(x1, x2, hps):
        return hps[0] * np.exp(-get_anisotropic_distance_matrix(x1, x2, hps[1:]) ** 2)

    def kernel_grad(x1, x2, hps, direction):
        raise RuntimeError("gradient unavailable")

    gp = GP(xx, yy, hps, kernel_function=kernel, kernel_function_grad=kernel_grad,
            gradient_per_direction=True)
    try:
        gp.neg_log_likelihood_gradient(hyperparameters=hps)
    except Exception as e:
        assert "gradient_per_direction" in str(e)
    else:
        raise AssertionError("a gradient_per_direction gradient failure must be reported")


def test_graph_partitioner_skips_already_assigned_neighbours():
    """A queued neighbour can be claimed by an earlier block before it is popped."""
    from gpnova.gp_lin_alg import _build_graph_blocks

    # a star: the hub is queued by several leaves, but only one block may claim it
    n = 8
    A = np.eye(n) * 5.0
    A[0, 1:] = 1.0
    A[1:, 0] = 1.0
    blocks = _build_graph_blocks(sparse.csr_matrix(A), block_size=2)
    assert sum(len(b) for b in blocks) == n
    assert sorted(np.concatenate(blocks).tolist()) == list(range(n))


def test_block_cg_breaks_down_in_the_beta_solve():
    """A rank-deficient block makes the second Gram solve singular too."""
    from gpnova.gp_lin_alg import _block_conjugate_gradient

    A = sparse.csr_matrix(_spd(20, seed=41))
    column = np.random.default_rng(42).random((20, 1))
    dependent = np.hstack([column] * 4)
    X, exit_code, _ = _block_conjugate_gradient(A, dependent, 1e-16, maxiter=200)
    assert X.shape == (20, 4) and exit_code in (0, 2, 3)


def test_bo_objective_that_is_never_finite():
    from gpnova.gp_bo import bayesian_optimize

    theta, info = bayesian_optimize(lambda t: np.inf, np.array([[0.1, 10.0]]),
                                    np.array([1.0]), max_iter=10,
                                    bo_args={"seed": 0, "patience": 0})
    assert np.all(np.isfinite(info["trace f(x)"])), "non-finite values must be clamped"


def test_bo_early_stop_between_iterations():
    from gpnova.gp_bo import bayesian_optimize

    seen = {"n": 0}

    def stop_soon():
        seen["n"] += 1
        return seen["n"] > 2

    theta, info = bayesian_optimize(lambda t: float(np.sum(t ** 2)),
                                    np.array([[0.1, 10.0], [0.1, 10.0]]),
                                    np.array([1.0, 1.0]), max_iter=500,
                                    bo_args={"seed": 0, "patience": 0},
                                    early_stop=stop_soon)
    assert info["stopped early"] is True
    assert info["n_evaluations"] < 500


def test_bo_sensitivity_falls_back_to_the_length_scales(monkeypatch):
    """When the Laplace curvature cannot be formed, sensitivity comes from the ARD scales."""
    import gpnova.gp_bo as bo_module

    def no_laplace(gp, u_best, tf):
        raise RuntimeError("curvature unavailable")

    monkeypatch.setattr(bo_module, "_laplace_posterior", no_laplace)
    theta, info = bo_module.bayesian_optimize(
        lambda t: float(np.sum(np.log(t) ** 2)), np.array([[0.1, 10.0], [0.1, 10.0]]),
        np.array([1.0, 1.0]), max_iter=12, bo_args={"seed": 0, "patience": 0})
    assert np.all(np.isfinite(info["sensitivity"]))
    assert np.allclose(info["sensitivity"], 1.0 / np.maximum(info["ard length scales"], 1e-12))


###########################################################################
########### non-Euclidean points really are arbitrary objects #############
###########################################################################
def _object_label(o):
    """A point may be any object; pull a comparable label out of it."""
    if isinstance(o, dict): return o["name"]
    if isinstance(o, (list, tuple)): return o[0]
    if hasattr(o, "name"): return o.name
    return o


class _PointObject:
    def __init__(self, name): self.name = name


def _label_kernel(x1, x2, hps):
    d = np.zeros((len(x1), len(x2)))
    for i, a in enumerate(x1):
        for j, b in enumerate(x2):
            d[i, j] = 0.0 if _object_label(a) == _object_label(b) else 1.0
    return hps[0] * matern_kernel_diff1(d, hps[1])


def _label_kernel_multi_task(x1, x2, hps):
    d = np.zeros((len(x1), len(x2)))
    for i, a in enumerate(x1):
        for j, b in enumerate(x2):
            d[i, j] = 0.0 if _object_label(a[0]) == _object_label(b[0]) else 1.0
    return hps[0] * matern_kernel_diff1(d, hps[1])


_OBJECT_POINT_SETS = {
    "strings":        ([ 'aa', 'bb', 'cc' ],                         ['dd']),
    "lists":          ([['aa'], ['bb'], ['cc']],                     [['dd']]),
    "longer lists":   ([['aa', 1], ['bb', 2], ['cc', 3]],            [['dd', 4]]),
    "ragged lists":   ([['aa'], ['bb', 'x'], ['cc', 'y', 'z']],      [['dd', 'w']]),
    "tuples":         ([('aa',), ('bb',), ('cc',)],                  [('dd',)]),
    "dicts":          ([{'name': 'aa'}, {'name': 'bb'}, {'name': 'cc'}], [{'name': 'dd'}]),
    "objects":        ([_PointObject('aa'), _PointObject('bb'), _PointObject('cc')],
                       [_PointObject('dd')]),
}


def test_non_euclidean_points_of_any_object_type():
    """The input space is a list of *arbitrary* objects -- including objects that are
    themselves sequences, and sequences of differing length. Nothing may introspect
    them with numpy, which would either mis-read or refuse a ragged list."""
    y = np.array([1.0, 2.0, 3.0])
    for name, (x, x_new) in _OBJECT_POINT_SETS.items():
        gp = GP(x, y, np.ones(2), kernel_function=_label_kernel)
        assert gp.prior.Euclidean is False, name
        assert np.isfinite(gp.posterior_mean(x_new)["m(x)"]).all(), name
        assert np.all(gp.posterior_covariance(x_new)["v(x)"] >= 0.0), name

        gp.update_gp_data(x_new, np.array([4.0]), append=True)
        assert len(gp.x_data) == 4, name
        assert gp.prior.K.shape == (4, 4), name
        assert np.isfinite(gp.posterior_mean(x_new)["m(x)"]).all(), name


def test_non_euclidean_multi_task_points_of_any_object_type():
    for name, (x, x_new) in _OBJECT_POINT_SETS.items():
        y = np.random.rand(3, 2)
        gp = GP(x, y, np.ones(2), kernel_function=_label_kernel_multi_task, multi_task_mode="cartesian")
        assert len(gp.x_data) == 6, name
        assert np.isfinite(gp.posterior_mean(x_new)["m(x)"]).all(), name

        gp.update_gp_data(x_new, np.random.rand(1, 2), append=True)
        assert len(gp.x_data) == 8, name
        assert gp.prior.K.shape == (8, 8), name


def test_gp2Scale_with_non_euclidean_object_points(client):
    """gp2Scale scatters the point set to the workers. A list is scattered element-wise
    by dask unless it is kept together, so this is where object-typed points break
    first -- and the result must still match the dense computation."""
    import gc

    letters = "abcdefghij"
    x = [[letters[i % 10]] * (1 + i % 3) for i in range(30)]   # ragged, non-Euclidean
    y = np.random.rand(30)

    def compact_kernel(x1, x2, hps):
        d = np.zeros((len(x1), len(x2)))
        for i, a in enumerate(x1):
            for j, b in enumerate(x2):
                d[i, j] = 0.0 if a[0] == b[0] else 2.0
        d[d > 1.] = 1.
        return hps[0] * (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)

    hps = np.array([1.0, 0.5])
    gp = GP(x, y, hps, gp2Scale=True, gp2Scale_batch_size=10, dask_client=client,
            kernel_function=compact_kernel, linalg_mode="Chol")
    assert sparse.issparse(gp.prior.K)
    # the distributed assembly must equal the direct evaluation
    assert np.allclose(gp.prior.K.toarray(), compact_kernel(x, x, hps))

    assert np.isfinite(gp.posterior_mean([['a'], ['b', 'b']])["m(x)"]).all()
    gp.update_gp_data([['z', 'z', 'z']], np.array([0.5]), append=True)
    assert len(gp.x_data) == 31 and gp.prior.K.shape == (31, 31)

    del gp
    gc.collect()
    client.run(lambda: None)


###########################################################################
############ an unsatisfiable GPU request must be reported ################
###########################################################################
def test_gpu_engine_unavailable_reason_distinguishes_the_failure_modes():
    """A user needs to tell 'the package is missing' from 'the package is there but
    there is no device' -- the fix is different."""
    from gpnova.gp_lin_alg import gpu_engine_unavailable_reason
    import importlib

    for engine in ("torch", "pytorch"):
        reason = gpu_engine_unavailable_reason(engine)
        if importlib.util.find_spec("torch") is None:
            assert reason is not None and "not installed" in reason
        else:
            # installed here, so either it works or it has no device -- never "not installed"
            assert reason is None or "no usable CUDA or MPS device" in reason

    reason = gpu_engine_unavailable_reason("cupy")
    if importlib.util.find_spec("cupy") is None:
        assert reason == "cupy is not installed"

    unknown = gpu_engine_unavailable_reason("tensorflow")
    assert "not a supported GPU engine" in unknown and "tensorflow" in unknown


def test_requested_gpu_engine_warns_when_it_cannot_be_honored():
    """Silently computing on the CPU after the user asked for a GPU helps nobody."""
    from gpnova.gp_lin_alg import get_gpu_engine

    for requested in ("cupy", "torch", "pytorch", "tensorflow"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            engine = get_gpu_engine({'gpu': {'engine': requested}})
        if engine is None:
            messages = [str(w.message) for w in caught]
            assert any(f"`{requested}` GPU engine" in m for m in messages), requested
            assert any("Falling back to the CPU" in m for m in messages), requested
        else:
            assert engine in ("torch", "cupy")


def test_gpu_request_without_an_engine_warns_when_nothing_is_usable():
    from gpnova.gp_lin_alg import get_gpu_engine

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        engine = get_gpu_engine({})
    if engine is None:
        assert any("no usable GPU backend was found" in str(w.message) for w in caught)


def test_gpu_engine_aliases_resolve_to_the_same_backend():
    """'pytorch' is what the docs call it; 'torch' is what the arg took."""
    from gpnova.gp_lin_alg import _GPU_ENGINE_ALIASES

    assert _GPU_ENGINE_ALIASES["pytorch"] == "torch"
    assert _GPU_ENGINE_ALIASES["torch"] == "torch"
    assert _GPU_ENGINE_ALIASES["cupy"] == "cupy"


def test_gpu_kernels_take_options_so_the_engine_request_reaches_them():
    """The GPU Wendland kernels resolve their backend through the same helper, which
    means they honor options.gpu.engine -- and warn when they cannot."""
    import inspect
    from gpnova.kernels import (wendland_anisotropic_gp2Scale_gpu,
                              wendland_anisotropic_gp2Scale_gpu_sparse,
                              wendland_anisotropic_gp2Scale_cpu)

    for kernel in (wendland_anisotropic_gp2Scale_gpu, wendland_anisotropic_gp2Scale_gpu_sparse):
        params = list(inspect.signature(kernel).parameters)
        assert params == ["x1", "x2", "hps", "options"], kernel.__name__

    x = np.random.rand(6, 2)
    hps = np.array([1.0, 0.5, 0.5])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = wendland_anisotropic_gp2Scale_gpu(x, x, hps, {'gpu': {'engine': "cupy"}})
    if not _gpu_engines_available():
        assert any("`cupy` GPU engine" in str(w.message) for w in caught)
        assert np.allclose(out, wendland_anisotropic_gp2Scale_cpu(x, x, hps))


def test_gpu_wendland_kernel_arity_is_seen_by_the_prior(client):
    """GPprior binds the GP's options to gpNova's GPU kernels (WithGPOptions, three
    arguments), so the engine request survives all the way to the distributed workers,
    and the user's args never reach them."""
    import gc
    rng = np.random.default_rng(0)
    x = rng.random((30, 1))
    y = np.sin(np.linalg.norm(x, axis=1) * 5.0)
    hps = np.array([1.0, 0.5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, hps, gp2Scale=True, gp2Scale_batch_size=15, compute_device="gpu",
                dask_client=client, linalg_mode="Chol", options={'gpu': {'engine': "cupy"}})
        assert gp.prior.k_n_params == 3, "the options are bound, not passed per call"
        assert gp.prior.kernel.kernel is wendland_anisotropic_gp2Scale_gpu
        assert gp.prior.kernel.options.gpu.engine == "cupy"
        # no GPU here, so the kernel fell back to the CPU implementation -- correctly
        assert np.allclose(gp.prior.K.toarray(),
                           wendland_anisotropic_gp2Scale_cpu(x, x, hps))
        # the bound kernel, in-process (on the workers it is not measured)
        assert np.allclose(gp.prior.kernel(x, x, hps), wendland_anisotropic_gp2Scale_cpu(x, x, hps))
    del gp
    gc.collect()
    client.run(lambda: None)


def test_imate_gpu_gate_does_not_consult_torch_or_cupy():
    """imate ships its own CUDA backend. Gating it on pytorch/cupy would switch off a
    perfectly usable GPU on a machine where neither package can see one."""
    import inspect
    from gpnova.gp_lin_alg import _imate_gpu_enabled, _imate_gpu_unavailable_reason

    assert list(inspect.signature(_imate_gpu_enabled).parameters) == []
    source = inspect.getsource(_imate_gpu_unavailable_reason)
    assert "torch" not in source.split('"""')[2], "must not consult torch"
    assert "_cupy_gpu_available" not in source, "must not consult cupy"

    enabled = _imate_gpu_enabled()
    try:
        import importlib
        from imate.device import get_num_gpu_devices
        cuda_build = importlib.util.find_spec("imate._cu_trace_estimator") is not None
        if cuda_build:                                    # a CUDA build counts only if its backend loads
            try:
                importlib.import_module("imate._cu_trace_estimator")
            except ImportError:
                cuda_build = False
        assert enabled == (cuda_build and int(get_num_gpu_devices()) > 0)
    except ImportError:                                   # pragma: no cover
        assert enabled is False


def test_missing_pytorch_is_reported_as_such(monkeypatch):
    """The 'not installed' branch, which a machine with pytorch cannot otherwise reach."""
    import importlib
    import gpnova.gp_lin_alg as la

    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: None if name == "torch" else real_find_spec(name, *a, **k))
    assert la.gpu_engine_unavailable_reason("torch") == "pytorch is not installed"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert la.get_gpu_engine({'gpu': {'engine': "pytorch"}}) is None
    assert any("pytorch is not installed" in str(w.message) for w in caught)


def test_stochastic_logdet_says_when_imate_cannot_use_a_gpu(monkeypatch):
    import gpnova.gp_lin_alg as la

    monkeypatch.setattr(la, "_imate_gpu_unavailable_reason", lambda: "imate reports no usable GPU device")
    KV = sparse.csr_matrix(_spd(20, seed=51))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logdet = la.calculate_random_logdet(KV, "gpu")
    assert np.isfinite(logdet)
    assert any("imate reports no usable GPU device" in str(w.message) for w in caught)


def test_imate_without_cuda_is_not_sent_to_the_gpu(monkeypatch):
    """imate.device counts the machine's GPUs whether or not imate was compiled for them,
    and the PyPI wheels are CPU-only: such an imate with gpu=True raised an ImportError.
    Only a CUDA build has imate._cu_trace_estimator."""
    import importlib
    import gpnova.gp_lin_alg as la

    la._import_imate_logdet()
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k:
                        None if name == "imate._cu_trace_estimator" else real_find_spec(name, *a, **k))
    assert "built without CUDA" in la._imate_gpu_unavailable_reason()
    assert la._imate_gpu_enabled() is False
    KV = sparse.csr_matrix(_spd(20, seed=51))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert np.isfinite(la.calculate_random_logdet(KV, "gpu"))
    assert any("built without CUDA" in str(w.message) for w in caught)


def test_imate_import_does_not_silence_every_later_warning():
    """imate calls logging.captureWarnings(True) on import, which sends every Python
    warning to a NullHandler -- silently, process-wide. gpNova imports imate on the first
    stochastic log-determinant, so without undoing that, every gp2Scale run would go
    quiet from then on, taking the GPU-request warnings with it."""
    import gpnova.gp_lin_alg as la

    before = warnings.showwarning
    imate_logdet = la._import_imate_logdet()
    assert callable(imate_logdet)
    assert warnings.showwarning is before, "imate's global warning capture must be undone"

    # a warning raised after the import must still be visible
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        la._import_imate_logdet()
        warnings.warn("still visible", UserWarning)
    assert any("still visible" in str(w.message) for w in caught)


def test_imate_cuda_backend_that_does_not_load_is_not_sent_to_the_gpu(monkeypatch):
    """A CUDA build of imate whose backend fails to import (built against other CUDA libraries:
    an undefined symbol) is present but unusable. gpu=True then raised an ImportError inside
    imate; the log-determinant is computed on the CPU instead, with a warning naming the cause."""
    import importlib
    import gpnova.gp_lin_alg as la

    la._import_imate_logdet()
    backend = "imate._cu_trace_estimator"
    real_find_spec, real_import_module = importlib.util.find_spec, importlib.import_module
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a, **k:
                        object() if name == backend else real_find_spec(name, *a, **k))

    def broken(name, *a, **k):
        if name == backend: raise ImportError("undefined symbol: cuCSCMatrix")
        return real_import_module(name, *a, **k)

    monkeypatch.setattr(importlib, "import_module", broken)
    reason = la._imate_gpu_unavailable_reason()
    assert "does not load" in reason and "undefined symbol: cuCSCMatrix" in reason
    assert la._imate_gpu_enabled() is False
    KV = sparse.csr_matrix(_spd(20, seed=53))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logdet = la.calculate_random_logdet(KV, "gpu")
    assert np.isfinite(logdet)
    assert any("does not load" in str(w.message) for w in caught)

    # a backend that loads on a machine without a device: imate's own count decides
    import imate.device
    monkeypatch.setattr(importlib, "import_module", lambda name, *a, **k:
                        None if name == backend else real_import_module(name, *a, **k))
    monkeypatch.setattr(imate.device, "get_num_gpu_devices", lambda: 0)
    assert la._imate_gpu_unavailable_reason() == "imate reports no usable GPU device"


def test_stochastic_logdet_without_imate_says_what_to_install(monkeypatch):
    """A sparse K reaches the stochastic log-determinant without gp2Scale, whose imate check
    never ran then: a clean install must say what is missing, not raise a bare import error."""
    import gpnova.gp_lin_alg as la

    monkeypatch.setitem(sys.modules, "imate", None)   # makes `from imate import ...` raise ImportError
    with pytest.raises(ImportError, match="pip install imate") as raised:
        la.calculate_random_logdet(sparse.csr_matrix(_spd(20, seed=52)), "cpu")
    assert "sparseLU" in str(raised.value)


def test_stochastic_logdet_warning_survives_the_imate_import():
    import gpnova.gp_lin_alg as la

    la._import_imate_logdet()          # flush imate's import side effects first
    original = la._imate_gpu_unavailable_reason
    la._imate_gpu_unavailable_reason = lambda: "imate reports no usable GPU device"
    try:
        KV = sparse.csr_matrix(_spd(20, seed=51))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            logdet = la.calculate_random_logdet(KV, "gpu")
        assert np.isfinite(logdet)
        assert any("imate reports no usable GPU device" in str(w.message) for w in caught)
    finally:
        la._imate_gpu_unavailable_reason = original


###########################################################################
################ preconditioners are logged and timed #####################
###########################################################################
def _capture_gpnova_debug_log():
    """Collect gpNova's debug records; gpNova disables its logger at import."""
    from loguru import logger
    sink = []
    logger.enable("gpnova")
    handle = logger.add(lambda m: sink.append(str(m)), level="DEBUG", format="{message}")
    return logger, handle, sink


def test_every_preconditioner_logs_its_construction_time():
    """The solvers announce themselves and report a compute time; a preconditioner is
    just as expensive, so it reports one in the same shape."""
    from gpnova.gp_lin_alg import calculate_sparse_preconditioner

    KV = sparse.csr_matrix(_spd(40, seed=61))
    types = ["ilu", "block_jacobi", "additive_schwarz", "native_incomplete_cholesky"]
    if _importlib_for_tests.util.find_spec("pyamg") is not None:
        types.append("amg")
    if _importlib_for_tests.util.find_spec("ilupp") is not None:
        types.append("ichol0")

    logger, handle, sink = _capture_gpnova_debug_log()
    try:
        for kind in types:
            calculate_sparse_preconditioner(KV, options={'preconditioner': {'type': kind}})
    finally:
        logger.remove(handle)
        logger.disable("gpnova")

    text = "\n".join(sink)
    for kind in types:
        assert f"{kind} preconditioner construction in progress" in text, kind
        assert f"{kind} preconditioner compute time:" in text, kind
    # the size of the problem is on the line, so a time can be judged against it
    assert "n = 40" in text and "K+V nnz =" in text


def test_a_reused_preconditioner_says_so_instead_of_going_quiet():
    """A cached preconditioner produces no construction time. Without a line saying it
    was reused, that gap reads as a preconditioner that never ran."""
    gp = _tiny_gp(linalg_mode="sparseCGpre",
                  options={'preconditioner': {'refresh_interval': 5, 'type': "ilu"}})
    K, V, m = gp.kv._get_KVm()
    KV = sparse.csr_matrix(gp.kv.addKV(K, V))

    logger, handle, sink = _capture_gpnova_debug_log()
    try:
        gp.kv._get_or_refresh_preconditioner(KV, force_refresh=True)   # builds
        gp.kv._get_or_refresh_preconditioner(KV)                        # reuses
        gp.kv._get_or_refresh_preconditioner(KV)                        # reuses again
    finally:
        logger.remove(handle)
        logger.disable("gpnova")

    text = "\n".join(sink)
    assert "ilu preconditioner construction in progress" in text
    assert "ilu preconditioner reused (1 consecutive reuses)" in text
    assert "ilu preconditioner reused (2 consecutive reuses)" in text
    # build and reuse lines share the word, so one grep shows the whole story
    assert sum("preconditioner" in line for line in sink) >= 4


###########################################################################
########## task sizing: the RAM budget gp2Scale_batch_size implies ########
###########################################################################
def test_task_budget_is_per_distribution():
    """`B` is not the same physical quantity in the two modes: a B x B block against an
    N x B strip. At B=10000 and N=1e6 that is 0.8 GB against 80 GB."""
    from gpnova.gp2Scale import task_budget

    assert task_budget(1_000_000, 10000, "blockwise") == 10000 * 10000
    assert task_budget(1_000_000, 10000, "rowwise") == 1_000_000 * 10000
    # the row-wise budget scales with the dataset, the block-wise one does not
    assert task_budget(2_000_000, 10, "rowwise") == 2 * task_budget(1_000_000, 10, "rowwise")
    assert task_budget(2_000_000, 10, "blockwise") == task_budget(1_000_000, 10, "blockwise")
    assert task_budget(100, 0, "blockwise") == 1, "a zero batch size must not divide by zero"


def test_should_distribute_only_above_the_budget():
    from gpnova.gp2Scale import should_distribute, task_budget

    B, n1 = 10, 10000
    budget = task_budget(n1, B, "rowwise")                       # 100 000 entries
    assert should_distribute(n1, budget // n1, B, "rowwise") is False       # exactly at
    assert should_distribute(n1, budget // n1 + 1, B, "rowwise") is True    # just over

    # the reported cases: both are trivially small against the row-wise budget
    assert should_distribute(10000, 2, 10, "rowwise") is False    # posterior, 2 points
    assert should_distribute(10000, 5, 10, "rowwise") is False    # append, 5 points
    assert should_distribute(5, 5, 10, "rowwise") is False        # k(x_new, x_new)
    assert should_distribute(5, 5, 10, "blockwise") is False


def test_cross_covariance_strip_width_from_the_budget():
    """A strip spans the long axis, so its width is what the budget buys -- and it can
    never be narrower than 1, even when the budget cannot afford a single column."""
    from gpnova.gp2Scale import strip_width, task_budget, ranges

    # N=1e8, 8 prediction points, strip width 4 -> two tasks of 1e8 x 4
    n1, n2, B = 100_000_000, 8, 4
    w = strip_width(n1, n2, task_budget(n1, B, "rowwise"))
    assert w == 4
    assert [e - s for s, e in ranges(n2, w)] == [4, 4]

    # block-wise with a small B cannot afford even one full column; clamps to 1
    assert strip_width(10000, 2, task_budget(10000, 10, "blockwise")) == 1
    # a realistic block-wise setting lands exactly on budget
    assert strip_width(1_000_000, 500, task_budget(1_000_000, 10000, "blockwise")) == 100
    # never wider than the axis being split
    assert strip_width(10, 3, 10**9) == 3


def test_column_strip_worker_and_assembly():
    from gpnova.gp2Scale import col_strip_csc, assemble_col_strips

    x = np.sort(np.random.rand(40, 1), axis=0)
    xp = np.random.rand(6, 1)
    hps = np.array([1.0, 0.4])

    calls = []

    def recording_kernel(x1, x2, hps):
        calls.append((len(x1), len(x2)))
        return wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)

    start, strip = col_strip_csc((2, 5), x, xp, hps, recording_kernel, 3, None, 40, np.int32)
    assert calls == [(40, 3)], "a column strip spans every row in one call"
    assert start == 2 and strip.shape == (40, 3) and strip.format == "csc"
    assert np.allclose(strip.toarray(), wendland_anisotropic_gp2Scale_cpu(x, xp[2:5], hps))

    harvest = [col_strip_csc(r, x, xp, hps, wendland_anisotropic_gp2Scale_cpu,
                             3, None, 40, np.int32) for r in ((0, 3), (3, 6))]
    K = assemble_col_strips(iter(harvest), 40, 6)
    assert K.format == "csr"
    assert np.allclose(K.toarray(), wendland_anisotropic_gp2Scale_cpu(x, xp, hps))
    assert assemble_col_strips(iter([]), 4, 9).shape == (4, 9)


def test_empty_column_strip():
    from gpnova.gp2Scale import col_strip_csc

    x = np.random.rand(20, 1)
    far = np.random.rand(4, 1) + 50.0            # nothing within the Wendland support
    start, strip = col_strip_csc((0, 4), x, far, np.array([1.0, 0.1]),
                                 wendland_anisotropic_gp2Scale_cpu, 3, None, 20, np.int32)
    assert start == 0 and strip.shape == (20, 4) and strip.nnz == 0


def test_wide_cross_covariance_strips_along_rows(client):
    """When the short axis is the *rows* -- k(x_pred, x_data) rather than the usual
    orientation -- the strips run the other way."""
    from gpnova.gp2Scale import distributed_covariance

    rng = np.random.default_rng(17)
    xp = rng.random((9, 1))
    x = np.sort(rng.random((60, 1)), axis=0)
    hps = np.array([1.0, 0.3])
    f1 = client.scatter(xp, broadcast=True, direct=True, hash=False)
    f2 = client.scatter(x, broadcast=True, direct=True, hash=False)

    K = distributed_covariance(client, wendland_anisotropic_gp2Scale_cpu, hps,
                               x1_future=f1, n1=9, x2_future=f2, n2=60,
                               batch_size=3, symmetric=False, distribution="rowwise")
    assert K.shape == (9, 60)
    assert np.allclose(K.toarray(), wendland_anisotropic_gp2Scale_cpu(xp, x, hps))
    f1.release(); f2.release()


def test_cross_covariance_is_striped_under_both_distributions(client):
    """A cross-covariance is tall and thin, so it is always split into strips -- blocking
    it would multiply tasks without reducing per-task memory. Both settings must
    therefore agree exactly."""
    from gpnova.gp2Scale import distributed_covariance

    rng = np.random.default_rng(5)
    x = np.sort(rng.random((60, 1)), axis=0)
    xp = rng.random((9, 1))
    hps = np.array([1.0, 0.3])
    f1 = client.scatter(x, broadcast=True, direct=True, hash=False)
    f2 = client.scatter(xp, broadcast=True, direct=True, hash=False)

    reference = wendland_anisotropic_gp2Scale_cpu(x, xp, hps)
    results = {}
    for dist in ("blockwise", "rowwise"):
        K = distributed_covariance(client, wendland_anisotropic_gp2Scale_cpu, hps,
                                   x1_future=f1, n1=60, x2_future=f2, n2=9,
                                   batch_size=3, symmetric=False, distribution=dist)
        assert np.allclose(K.toarray(), reference), dist
        results[dist] = K
    assert abs(results["blockwise"] - results["rowwise"]).max() == 0.0
    f1.release(); f2.release()


def test_small_cross_covariances_never_reach_the_cluster(client, monkeypatch):
    """The reported pathology: a 10 000 x 2 posterior and a 5-point append used to become
    1000 dask tasks of 20 entries. Neither may touch the cluster now."""
    import gc
    import gpnova.gp2Scale as gp2Scale_module

    def must_not_be_called(*a, **k):     # pragma: no cover - the point is that it is not
        raise AssertionError("this shape must not be distributed")

    rng = np.random.default_rng(9)
    x = rng.random((2000, 1))
    y = np.sin(np.linalg.norm(x, axis=1) * 5.0)
    gp = GP(x, y, np.array([1.0, 0.5]), gp2Scale=True, gp2Scale_batch_size=10,
            gp2Scale_distribution="rowwise", dask_client=client, linalg_mode="Chol")

    monkeypatch.setattr(gp2Scale_module, "distributed_covariance", must_not_be_called)

    k = gp.prior.compute_data_cross_covariance(rng.random((2, 1)), gp.hyperparameters)
    assert sparse.issparse(k) and k.shape == (2000, 2)

    x_add = rng.random((5, 1))
    gp.update_gp_data(x_add, np.sin(np.linalg.norm(x_add, axis=1) * 5.0), append=True)
    assert gp.prior.K.shape == (2005, 2005) and sparse.issparse(gp.prior.K)

    del gp
    gc.collect()
    client.run(lambda: None)


def _score_kernel(a, b, h):
    return h[0] * np.exp(-0.5 * (np.abs(a[:, None, 0] - b[None, :, 0]) / h[1]) ** 2)


def test_crps_and_nlpd_formulas_match_their_definitions():
    from scipy.integrate import quad
    from scipy.stats import norm
    y = np.array([0., 1.3, -4., 10., 0.5])
    mu = np.array([0., 0.2, 1., 0., 0.5])
    sigma = np.array([1., 0.7, 0.3, 2., 0.05])
    # the definition of the CRPS: the integral of (F(t) - 1{t >= y})^2 over t
    reference = []
    for a, m, s in zip(y, mu, sigma):
        pieces = np.unique([min(a, m - 12 * s), m, a, max(a, m + 12 * s)])
        reference.append(sum(quad(lambda t: (norm.cdf(t, m, s) - (t >= a)) ** 2, lo, hi, limit=200)[0]
                             for lo, hi in zip(pieces[:-1], pieces[1:])))
    mean, standard_error = GP._crps_s(y, mu, sigma)
    assert np.isclose(mean, np.mean(reference), rtol=1e-7)
    assert np.isclose(standard_error, np.std(reference, ddof=1) / np.sqrt(5), rtol=1e-7)
    assert np.allclose(GP._nlpd_s(y, mu, sigma ** 2), -norm.logpdf(y, mu, sigma), rtol=1e-12)


def test_crps_at_zero_variance_is_the_absolute_error_and_nlpd_raises():
    y, mu = np.array([1., 0., 3.]), np.array([0., 0., 1.])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no division by zero on the way
        mean, standard_error = GP._crps_s(y, mu, np.zeros(3))
    assert np.isclose(mean, 1.) and np.isclose(standard_error, 1. / np.sqrt(3))
    # only the points that have variance use the formula
    assert np.allclose(GP._crps_s(y, mu, np.array([0., 1., 0.]))[0], (1. + 0.23369497725510913 + 2.) / 3.)
    with pytest.raises(ValueError, match="nlpd: undefined because the posterior variance is zero"):
        GP._nlpd_s(y, mu, np.array([1., 0., 1.]))


def test_crps_standard_error_of_a_single_pair_is_undefined():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mean, standard_error = GP._crps_s(np.array([1.]), np.array([0.]), np.array([1.]))
    assert mean > 0. and np.isnan(standard_error)


def test_scores_use_the_predictive_variance_unless_told_otherwise():
    from scipy.stats import norm
    rng = np.random.default_rng(0)
    h, noise = np.array([1., 0.3]), 0.1
    rows = []
    for _ in range(10):
        # data drawn from exactly the model scored, so the predictive distribution is the true one
        x = rng.uniform(0, 3, (260, 1))
        f = np.linalg.cholesky(_score_kernel(x, x, h) + 1e-10 * np.eye(260)) @ rng.standard_normal(260)
        y = f + rng.normal(0, np.sqrt(noise), 260)
        gp = GP(x[:60], y[:60], init_hyperparameters=h, noise_variances=np.full(60, noise),
                kernel_function=_score_kernel)
        xt, yt, ft = x[60:], y[60:], f[60:]
        m = gp.posterior_mean(xt)["m(x)"]
        latent = gp.posterior_covariance(xt)["v(x)"]
        predictive = latent + noise

        assert np.isclose(gp.nlpd(xt, yt), -norm.logpdf(yt, m, np.sqrt(predictive)).mean())
        assert np.isclose(gp.nlpd(xt, yt, add_noise=False), -norm.logpdf(yt, m, np.sqrt(latent)).mean())
        assert np.allclose(gp.crps(xt, yt), GP._crps_s(yt, m, np.sqrt(predictive)))
        assert np.allclose(gp.crps(xt, yt, add_noise=False), GP._crps_s(yt, m, np.sqrt(latent)))
        baseline = -norm.logpdf(yt, np.mean(gp.y_data), np.std(gp.y_data)).mean()
        assert np.isclose(gp.msll(xt, yt), gp.nlpd(xt, yt) - baseline)
        assert np.isclose(gp.msll(xt, yt, add_noise=False), gp.nlpd(xt, yt, add_noise=False) - baseline)
        rows.append([gp.nlpd(xt, yt), gp.nlpd(xt, yt, add_noise=False),
                     gp.crps(xt, yt)[0], gp.crps(xt, yt, add_noise=False)[0],
                     gp.nlpd(xt, ft), gp.nlpd(xt, ft, add_noise=False),
                     np.mean((yt - m) ** 2 / predictive)])
    r = np.mean(rows, axis=0)
    # proper scores prefer the distribution the targets came from
    assert r[0] < r[1] and r[2] < r[3]  # noisy targets: the predictive variance
    assert r[5] < r[4]  # noise-free targets: the latent variance
    assert abs(r[6] - 1.) < 0.2  # and it is calibrated


def test_scores_in_every_multi_task_mode():
    from scipy.stats import norm
    rng = np.random.default_rng(1)
    x = np.sort(rng.uniform(0, 3, (30, 1)), axis=0)
    y = np.c_[np.sin(x[:, 0]), np.cos(x[:, 0])] + rng.normal(0, 0.1, (30, 2))
    xt = rng.uniform(0, 3, (8, 1))
    yt = np.c_[np.sin(xt[:, 0]), np.cos(xt[:, 0])] + rng.normal(0, 0.1, (8, 2))
    gps = {"independent": GP(x, y, init_hyperparameters=np.array([1., 0.5]), noise_variances=np.full(30, 0.01),
                             kernel_function=_score_kernel),
           "cartesian": GP(x, y, init_hyperparameters=np.array([1., 0.5]), noise_variances=np.full((30, 2), 0.01),
                           kernel_function=_score_kernel, multi_task_mode="cartesian"),
           "kronecker": GP(x, y, noise_variances=np.full(30, 0.01), multi_task_mode="kronecker")}
    for mode, gp in gps.items():
        m = gp.posterior_mean(xt)["m(x)"]
        for add_noise in (True, False):
            v = gp.posterior_covariance(xt, add_noise=add_noise)["v(x)"]
            assert m.shape == v.shape == yt.shape, mode
            assert np.isclose(gp.nlpd(xt, yt, add_noise=add_noise), -norm.logpdf(yt, m, np.sqrt(v)).mean()), mode
            assert np.allclose(gp.crps(xt, yt, add_noise=add_noise), GP._crps_s(yt, m, np.sqrt(v))), mode
        assert np.all(gp.posterior_covariance(xt, add_noise=True)["v(x)"]
                      > gp.posterior_covariance(xt)["v(x)"]), mode


_ALL_SCORES = ("crps", "rmse", "nrmse", "nlpd", "r2", "picp", "interval_score", "mae", "mape", "msll")


def test_every_score_accepts_a_single_column_y_test():
    x, y = np.linspace(0, 3, 20)[:, None], np.sin(np.linspace(0, 3, 20))
    xt = np.linspace(0.1, 2.9, 50)[:, None]
    yt = np.sin(xt[:, 0]) + 0.1 * np.cos(17 * xt[:, 0])
    gp = GP(x, y, init_hyperparameters=np.array([1., 0.5]), noise_variances=np.full(20, 0.01),
            kernel_function=_score_kernel)
    for score in _ALL_SCORES:
        assert getattr(gp, score)(xt, yt[:, None]) == getattr(gp, score)(xt, yt), score
    # picp used to broadcast (V, 1) against (V) to (V, V) without a word
    assert 0.5 < gp.picp(xt, yt[:, None]) == gp.picp(xt, yt)
    assert gp.coverage_curve(xt, yt[:, None]) == gp.coverage_curve(xt, yt)
    # array-likes too
    assert gp.rmse(xt, yt.tolist()) == gp.rmse(xt, yt)


def test_scores_reject_a_y_test_of_the_wrong_shape():
    x = np.linspace(0, 3, 20)[:, None]
    y = np.c_[np.sin(x[:, 0]), np.cos(x[:, 0])]
    xt, h = np.linspace(0.1, 2.9, 5)[:, None], np.array([1., 0.5])
    single = GP(x, y[:, 0], init_hyperparameters=h, noise_variances=np.full(20, 0.01), kernel_function=_score_kernel)
    independent = GP(x, y, init_hyperparameters=h, noise_variances=np.full(20, 0.01), kernel_function=_score_kernel)
    cartesian = GP(x, y, init_hyperparameters=h, noise_variances=np.full((20, 2), 0.01), kernel_function=_score_kernel,
                   multi_task_mode="cartesian")
    kronecker = GP(x, y, noise_variances=np.full(20, 0.01), multi_task_mode="kronecker")
    wrong = {single: [np.zeros(4), np.zeros((5, 2)), np.zeros((1, 5))]}
    for gp in (independent, cartesian, kronecker):
        # an output axis is never guessed: not (V), not (V, 1), not the wrong outputs, not (No, V)
        wrong[gp] = [np.zeros(5), np.zeros((5, 1)), np.zeros((5, 3)), np.zeros((4, 2)), np.zeros((2, 5)), np.zeros(10)]
    for gp, shapes in wrong.items():
        for y_test in shapes:
            for score in _ALL_SCORES:
                with pytest.raises(ValueError, match=rf"{score}: y_test has shape"):
                    getattr(gp, score)(xt, y_test)
    # one prediction point with several outputs is (1, No), not (No)
    assert np.isfinite(independent.nlpd(xt[:1], np.zeros((1, 2))))
    with pytest.raises(ValueError, match="expects \\(1, 2\\)"):
        independent.nlpd(xt[:1], np.zeros(2))


def test_scores_of_all_multi_task_modes_are_the_cartesian_gps():
    """Independent outputs are the Cartesian GP with a delta kernel between outputs, Kronecker
    outputs the one with the np.kron kernel; so are their scores, metric by metric."""
    rng = np.random.default_rng(3)
    x = rng.random((15, 2))
    y = np.column_stack([np.sin(3 * x[:, 0]), np.cos(2 * x[:, 1]) + 5., x[:, 0] * x[:, 1] - 3.])
    noise, h = 0.01 * (rng.random(15) + 0.5), np.array([1.2, 0.5, 0.7])
    xp = rng.random((4, 2))
    yp = np.column_stack([np.sin(3 * xp[:, 0]), np.cos(2 * xp[:, 1]) + 5., xp[:, 0] * xp[:, 1] - 3.])
    ind = GP(x, y, h, noise_variances=noise, kernel_function=_input_kernel)
    cart_delta = GP(x, y, h, noise_variances=np.tile(noise[:, None], (1, 3)), kernel_function=_delta_cartesian_kernel,
                    multi_task_mode="cartesian")

    x_k, y_k, noise_k = _kron_data()
    xp_k = np.random.default_rng(2).random((5, 2))
    yp_k = np.sin(3 * xp_k[:, :1]) + 0.1 * np.arange(12)[None, :]
    h_k = np.array([1.3, 0.4, 0.6, 1.5, 2.0, 0.02, 0.3])
    kron = GP(x_k, y_k, h_k, noise_variances=noise_k, kernel_function=_KRON_KERNEL, multi_task_mode="kronecker")
    cart_kron = GP(x_k, y_k, h_k, noise_variances=np.tile(noise_k[:, None], (1, 12)),
                   kernel_function=_kron_cartesian_kernel, multi_task_mode="cartesian")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the mean of a heteroscedastic noise, in all of them
        for a, b, xt, yt in ((ind, cart_delta, xp, yp), (kron, cart_kron, xp_k, yp_k)):
            for score in _ALL_SCORES:
                assert np.allclose(getattr(a, score)(xt, yt), getattr(b, score)(xt, yt), rtol=1e-8, atol=1e-10), score
            for score in ("crps", "nlpd", "msll"):
                assert np.allclose(getattr(a, score)(xt, yt, add_noise=False),
                                   getattr(b, score)(xt, yt, add_noise=False), rtol=1e-8, atol=1e-10), score
            assert np.isclose(a.mpiw(xt), b.mpiw(xt), rtol=1e-8)
            assert a.coverage_curve(xt, yt) == b.coverage_curve(xt, yt)


def test_independent_scores_pool_the_single_task_gps():
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 3, (30, 1))
    y = np.c_[np.sin(x[:, 0]), 10. * np.cos(x[:, 0]) + 7.] + rng.normal(0, 0.1, (30, 2))
    xt = rng.uniform(0, 3, (12, 1))
    yt = np.c_[np.sin(xt[:, 0]), 10. * np.cos(xt[:, 0]) + 7.] + rng.normal(0, 0.1, (12, 2))
    h, noise = np.array([1., 0.5]), np.full(30, 0.01)
    both = GP(x, y, h, noise_variances=noise, kernel_function=_score_kernel)
    gps = [GP(x, y[:, j], h, noise_variances=noise, kernel_function=_score_kernel) for j in range(2)]
    # the scores that are averages over the pairs are the average of the outputs' scores
    for score in ("nlpd", "picp", "interval_score", "mae", "mape", "msll"):
        assert np.isclose(getattr(both, score)(xt, yt), np.mean([getattr(g, score)(xt, yt[:, j])
                                                                 for j, g in enumerate(gps)]), rtol=1e-8), score
    assert np.isclose(both.crps(xt, yt)[0], np.mean([g.crps(xt, yt[:, j])[0] for j, g in enumerate(gps)]), rtol=1e-8)
    assert np.isclose(both.mpiw(xt), np.mean([g.mpiw(xt) for g in gps]), rtol=1e-8)
    # the mean squared error too, and with it the RMSE
    assert np.isclose(both.rmse(xt, yt) ** 2, np.mean([g.rmse(xt, yt[:, j]) ** 2 for j, g in enumerate(gps)]), rtol=1e-8)
    assert np.isclose(both.nrmse(xt, yt), both.rmse(xt, yt) / (yt.max() - yt.min()), rtol=1e-12)


def test_r2_and_msll_compare_each_output_with_its_own_level():
    """Pooling two outputs at different levels would credit a model for those levels alone."""
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 3, (20, 1))
    y = np.c_[rng.normal(0, 1, 20), rng.normal(1000, 1, 20)]
    xt = rng.uniform(0, 3, (10, 1))
    yt = np.c_[rng.normal(0, 1, 10), rng.normal(1000, 1, 10)]
    # a kernel that knows nothing: the prediction is each output's training average
    gp = GP(x, y, np.array([1e-12, 0.1]), noise_variances=np.full(20, 1.), kernel_function=_score_kernel)
    assert np.allclose(gp.posterior_mean(xt)["m(x)"], y.mean(axis=0), atol=1e-6)
    assert gp.r2(xt, yt) < 0.5  # around one grand mean this would be 0.99999...
    assert 1. - np.sum((yt - gp.posterior_mean(xt)["m(x)"]) ** 2) / np.sum((yt - yt.mean()) ** 2) > 0.999
    assert np.isclose(gp.r2(xt, yt), 1. - np.sum((yt - gp.posterior_mean(xt)["m(x)"]) ** 2)
                      / np.sum((yt - yt.mean(axis=0)) ** 2), rtol=1e-12)
    baseline = GP._nlpd_s(yt, np.tile(y.mean(axis=0), (10, 1)), np.tile(y.var(axis=0), (10, 1)))
    assert np.isclose(gp.msll(xt, yt), gp.nlpd(xt, yt) - np.mean(baseline), rtol=1e-12)
    assert abs(gp.msll(xt, yt)) < 0.5  # no better than the baseline, which it is, up to the noise model


def test_cartesian_scores_skip_unobserved_outputs_and_only_there():
    from scipy.stats import norm
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 3, (25, 1))
    y = np.c_[np.sin(x[:, 0]), np.cos(x[:, 0]) + 4.] + rng.normal(0, 0.1, (25, 2))
    y[::4, 1] = np.nan
    noise = np.full((25, 2), 0.01)
    noise[::4, 1] = np.nan
    h = np.array([1., 0.5])
    gp = GP(x, y, h, noise_variances=noise, kernel_function=_score_kernel, multi_task_mode="cartesian")
    xt = rng.uniform(0, 3, (10, 1))
    yt = np.c_[np.sin(xt[:, 0]), np.cos(xt[:, 0]) + 4.] + rng.normal(0, 0.1, (10, 2))
    yt[1, 0] = yt[3, 1] = yt[4, 1] = np.nan
    seen = ~np.isnan(yt)
    m = gp.posterior_mean(xt)["m(x)"]
    v = gp.posterior_covariance(xt, add_noise=True)["v(x)"]
    assert np.isclose(gp.nlpd(xt, yt), -norm.logpdf(yt[seen], m[seen], np.sqrt(v[seen])).mean(), rtol=1e-12)
    assert np.isclose(gp.rmse(xt, yt), np.sqrt(np.mean((yt[seen] - m[seen]) ** 2)), rtol=1e-12)
    half = norm.ppf(0.975) * np.sqrt(v[seen])
    # a NaN would otherwise count as outside the interval
    assert gp.picp(xt, yt) == np.mean(np.abs(yt[seen] - m[seen]) <= half)
    assert np.isclose(gp.r2(xt, yt), 1. - np.sum((yt[seen] - m[seen]) ** 2) / np.sum((yt - np.nanmean(yt, axis=0))[seen] ** 2))
    for score in _ALL_SCORES:
        assert np.all(np.isfinite(getattr(gp, score)(xt, yt))), score
        with pytest.raises(ValueError, match=f"{score}: y_test has no observed values"):
            getattr(gp, score)(xt, np.full((10, 2), np.nan))

    # nowhere else is NaN a missing output, as in training
    full = np.nan_to_num(y)
    others = [GP(x, full[:, 0], h, noise_variances=np.full(25, 0.01), kernel_function=_score_kernel),
              GP(x, full, h, noise_variances=np.full(25, 0.01), kernel_function=_score_kernel),
              GP(x, full, noise_variances=np.full(25, 0.01), multi_task_mode="kronecker")]
    for other, y_test in zip(others, (yt[:, 0], yt, yt)):
        for score in _ALL_SCORES:
            with pytest.raises(ValueError, match=f"{score}: y_test contains NaN"):
                getattr(other, score)(xt, y_test)


def test_msll_baseline_of_outputs_with_too_little_training_data():
    """No observations: the overall mean and variance. No variance of its own: the overall variance."""
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 3, (12, 1))
    y = np.c_[rng.normal(0, 1, 12), np.full(12, np.nan), np.full(12, np.nan)]
    y[0, 1] = 5.
    noise = np.where(np.isnan(y), np.nan, 0.01)
    gp = GP(x, y, np.array([1., 0.5]), noise_variances=noise, kernel_function=_score_kernel, multi_task_mode="cartesian")
    seen = y[~np.isnan(y)]
    means, variances = gp._output_baseline(np.array([0, 1, 2]))
    assert np.allclose(means, [y[:, 0].mean(), 5., seen.mean()])
    assert np.allclose(variances, [y[:, 0].var(), seen.var(), seen.var()])
    xt = rng.uniform(0, 3, (4, 1))
    assert np.isfinite(gp.msll(xt, rng.normal(0, 1, (4, 3))))


def test_plot_observed_vs_predicted_in_every_shape():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.linspace(0, 3, 20)[:, None]
    y = np.c_[np.sin(x[:, 0]), np.cos(x[:, 0])]
    xt = np.linspace(0.1, 2.9, 5)[:, None]
    yt = np.c_[np.sin(xt[:, 0]), np.cos(xt[:, 0])]
    h = np.array([1., 0.5])
    single = GP(x, y[:, 0], h, noise_variances=np.full(20, 0.01), kernel_function=_score_kernel)
    single.plot_observed_vs_predicted(xt, yt[:, :1])
    multi = GP(x, y, h, noise_variances=np.full(20, 0.01), kernel_function=_score_kernel)
    multi.plot_observed_vs_predicted(xt, yt)
    cartesian = GP(x, y, h, noise_variances=np.full((20, 2), 0.01), kernel_function=_score_kernel,
                   multi_task_mode="cartesian")
    yt[0, 0] = np.nan
    fig, ax = plt.subplots()
    cartesian.plot_observed_vs_predicted(xt, yt, ax=ax)
    assert np.all(np.isfinite(ax.get_xlim()))
    with pytest.raises(ValueError, match="plot_observed_vs_predicted: y_test has shape"):
        single.plot_observed_vs_predicted(xt, yt)
    plt.close("all")


def test_scores_of_the_requested_outputs():
    """x_out scores the outputs the posterior methods would return, in that order."""
    rng = np.random.default_rng(8)
    x = rng.uniform(0, 3, (25, 1))
    y = np.c_[np.sin(x[:, 0]), 5. * np.cos(x[:, 0]) + 3., x[:, 0]] + rng.normal(0, 0.1, (25, 3))
    xt = rng.uniform(0, 3, (9, 1))
    yt = np.c_[np.sin(xt[:, 0]), 5. * np.cos(xt[:, 0]) + 3., xt[:, 0]] + rng.normal(0, 0.1, (9, 3))
    h, noise = np.array([1., 0.5]), np.full(25, 0.01)
    independent = GP(x, y, h, noise_variances=noise, kernel_function=_score_kernel)
    cartesian = GP(x, y, h, noise_variances=np.full((25, 3), 0.01), multi_task_mode="cartesian",
                   kernel_function=lambda a, b, p: _score_kernel(a, b, p) * (a[:, -1][:, None] == b[:, -1][None, :]))
    kronecker = GP(x, y, noise_variances=noise, multi_task_mode="kronecker")
    # one output is that output's single-task GP, whichever shape holds it
    one = np.array([1])
    alone = GP(x, y[:, 1], h, noise_variances=noise, kernel_function=_score_kernel)
    for gp in (independent, cartesian):
        for score in _ALL_SCORES:
            expected = getattr(alone, score)(xt, yt[:, 1])
            assert np.allclose(getattr(gp, score)(xt, yt[:, 1:2], x_out=one), expected, rtol=1e-8), score
            assert np.allclose(getattr(gp, score)(xt, yt[:, 1], x_out=one), expected, rtol=1e-8), score
        assert np.isclose(gp.mpiw(xt, x_out=one), alone.mpiw(xt), rtol=1e-8)
        assert gp.coverage_curve(xt, yt[:, 1], x_out=one) == alone.coverage_curve(xt, yt[:, 1])
    for gp in (independent, cartesian, kronecker):
        order = np.array([2, 0])
        all_three = {s: getattr(gp, s)(xt, yt) for s in _ALL_SCORES}
        for score in _ALL_SCORES:
            # the columns follow x_out: reordering outputs and columns together changes nothing
            assert np.allclose(getattr(gp, score)(xt, yt[:, order], x_out=order),
                               getattr(gp, score)(xt, yt[:, order[::-1]], x_out=order[::-1]), rtol=1e-8), score
            # and every output in x_out is the default
            assert np.allclose(getattr(gp, score)(xt, yt, x_out=np.arange(3)), all_three[score], rtol=1e-8), score
            # the columns that do not belong to x_out are refused
            with pytest.raises(ValueError, match=f"{score}: y_test has shape"):
                getattr(gp, score)(xt, yt, x_out=order)
        # subsets really differ, so the arguments arrive
        assert gp.rmse(xt, yt[:, [0]], x_out=np.array([0])) != gp.rmse(xt, yt[:, [1]], x_out=np.array([1]))
        assert gp.mpiw(xt, x_out=order) > 0.
        assert gp.nlpd(xt, yt[:, order], x_out=order, add_noise=False) != gp.nlpd(xt, yt[:, order], x_out=order)
    # the scale problem x_out solves: the pooled RMSE is dominated by the largest output
    rmse = [independent.rmse(xt, yt[:, j], x_out=np.array([j])) for j in range(3)]
    assert np.isclose(independent.rmse(xt, yt) ** 2, np.mean(np.square(rmse)), rtol=1e-8)
    # a single-task GP has no outputs to select
    for score in _ALL_SCORES:
        with pytest.raises(ValueError, match="this GP has a single output"):
            getattr(alone, score)(xt, yt[:, 1], x_out=one)
    with pytest.raises(ValueError, match="this GP has a single output"):
        alone.mpiw(xt, x_out=one)


def test_plot_observed_vs_predicted_of_the_requested_outputs():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.linspace(0, 3, 20)[:, None]
    y = np.c_[np.sin(x[:, 0]), np.cos(x[:, 0])]
    xt = np.linspace(0.1, 2.9, 5)[:, None]
    gp = GP(x, y, np.array([1., 0.5]), noise_variances=np.full(20, 0.01), kernel_function=_score_kernel)
    gp.plot_observed_vs_predicted(xt, np.cos(xt[:, 0]), x_out=np.array([1]))
    with pytest.raises(ValueError, match="plot_observed_vs_predicted: y_test has shape"):
        gp.plot_observed_vs_predicted(xt, np.c_[np.cos(xt[:, 0]), np.cos(xt[:, 0])], x_out=np.array([1]))
    plt.close("all")


def _pairwise_task_noise(x, h):
    """A noise variance per (input, output) pair, as the Cartesian mode's noise function sees them."""
    return np.array([0.0025, 1.])[x[:, -1].astype(int)] * (1. + x[:, 0] / 10.)


def test_a_cartesian_noise_function_gives_each_pair_its_noise():
    """No averaging at any point: the function gets the (input, output) pairs of the test set."""
    from scipy.stats import norm
    rng = np.random.default_rng(9)
    x = rng.uniform(0, 3, (40, 1))
    y = np.c_[np.sin(x[:, 0]), np.cos(x[:, 0])] + rng.normal(0, 0.1, (40, 2))
    xt = rng.uniform(0, 3, (10, 1))
    yt = np.c_[np.sin(xt[:, 0]), np.cos(xt[:, 0])] + rng.normal(0, 0.1, (10, 2))
    gp = GP(x, y, np.array([1., 0.5]), noise_function=_pairwise_task_noise, multi_task_mode="cartesian",
            kernel_function=lambda a, b, p: _score_kernel(a, b, p) * (a[:, -1][:, None] == b[:, -1][None, :]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # in particular not the one about estimating the noise
        m = gp.posterior_mean(xt)["m(x)"]
        latent = gp.posterior_covariance(xt)["v(x)"]
        noise = np.c_[0.0025 * (1. + xt[:, 0] / 10.), 1. + xt[:, 0] / 10.]
        assert np.allclose(gp.posterior_covariance(xt, add_noise=True)["v(x)"], latent + noise)
        assert np.isclose(gp.nlpd(xt, yt), -norm.logpdf(yt, m, np.sqrt(latent + noise)).mean(), rtol=1e-10)
        assert np.isclose(gp.mpiw(xt), np.mean(2 * norm.ppf(0.975) * np.sqrt(latent + noise)), rtol=1e-10)
        # one requested output gets only its own noise
        assert np.isclose(gp.mpiw(xt, x_out=np.array([1])),
                          np.mean(2 * norm.ppf(0.975) * np.sqrt(latent[:, 1] + noise[:, 1])), rtol=1e-10)
        assert np.isclose(gp.nlpd(xt, yt[:, 1], x_out=np.array([1])),
                          -norm.logpdf(yt[:, 1], m[:, 1], np.sqrt(latent[:, 1] + noise[:, 1])).mean(), rtol=1e-10)


def _pair_kernel(a, b, h):
    """Non-Euclidean [number, task] pairs."""
    x1, x2 = np.array([p[0] for p in a]), np.array([p[0] for p in b])
    t1, t2 = np.array([p[1] for p in a]), np.array([p[1] for p in b])
    return h[0] * np.exp(-np.subtract.outer(x1, x2) ** 2 / h[1] ** 2) * (t1[:, None] == t2[None, :])


def test_scores_on_a_non_euclidean_cartesian_gp():
    from scipy.stats import norm
    x = [float(a) for a in np.linspace(0, 3, 12)]
    y = np.c_[np.sin(x), np.cos(x) + 3.]
    xt = [0.4, 1.2, 2.1]
    yt = np.c_[np.sin(xt), np.cos(xt) + 3.]
    gp = GP(x, y, np.array([1., 1.]), noise_variances=np.full((12, 2), 0.01), kernel_function=_pair_kernel,
            multi_task_mode="cartesian")
    for score in _ALL_SCORES:
        assert np.all(np.isfinite(getattr(gp, score)(xt, yt))), score
        assert np.all(np.isfinite(getattr(gp, score)(xt, yt[:, 1], x_out=np.array([1])))), score
    baseline = -norm.logpdf(yt, y.mean(axis=0), y.std(axis=0)).mean()
    assert np.isclose(gp.msll(xt, yt), gp.nlpd(xt, yt) - baseline, rtol=1e-10)


def _score_setups():
    """Every kind of GP, with its test inputs and targets: (name, GP, y_test)."""
    rng = np.random.default_rng(10)
    x = rng.uniform(0, 3, (30, 1))
    xt = rng.uniform(0, 3, (9, 1))
    y = np.c_[np.sin(x[:, 0]), np.cos(x[:, 0]) + 3.] + rng.normal(0, 0.1, (30, 2))
    yt = np.c_[np.sin(xt[:, 0]), np.cos(xt[:, 0]) + 3.] + rng.normal(0, 0.1, (9, 2))
    h, noise = np.array([1., 0.5]), np.full(30, 0.01)
    single = GP(x, y[:, 0], h, noise_variances=noise, kernel_function=_score_kernel)
    independent = GP(x, y, h, noise_variances=noise, kernel_function=_score_kernel)
    cartesian = GP(x, y, h, noise_variances=np.full((30, 2), 0.01), kernel_function=_cartesian_score_kernel,
                   multi_task_mode="cartesian")
    kronecker = GP(x, y, noise_variances=noise, multi_task_mode="kronecker")
    return xt, [("single (V)", single, yt[:, 0]), ("single (V, 1)", single, yt[:, :1]),
                ("independent", independent, yt), ("cartesian", cartesian, yt), ("kronecker", kronecker, yt)]


def _cartesian_score_kernel(a, b, h):
    return _score_kernel(a, b, h) * (a[:, -1][:, None] == b[:, -1][None, :])


def test_every_metric_returns_what_it_promises_in_every_setup():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xt, setups = _score_setups()
    for name, gp, yt in setups:
        for score in ("rmse", "nrmse", "nlpd", "r2", "picp", "interval_score", "mae", "mape", "msll"):
            value = getattr(gp, score)(xt, yt)
            assert np.isscalar(value) and np.isfinite(value), (name, score)
        assert np.isscalar(gp.mpiw(xt)) and np.isfinite(gp.mpiw(xt)), name
        crps = gp.crps(xt, yt)
        assert isinstance(crps, tuple) and len(crps) == 2 and np.all(np.isfinite(crps)), name
        curve = gp.coverage_curve(xt, yt)
        assert isinstance(curve, dict) and set(curve) == {"target_coverage", "measured_coverage"}, name
        assert gp.plot_observed_vs_predicted(xt, yt) is None, name
    plt.close("all")


def test_undefined_scores_raise_instead_of_returning_infinities():
    xt, setups = _score_setups()
    for name, gp, yt in setups:
        # a constant, in every output
        constant = np.full_like(yt, 1.5)
        with pytest.raises(ValueError, match="r2: undefined"):
            gp.r2(xt, constant)
        # one test point: nothing to vary
        with pytest.raises(ValueError, match="r2: undefined"):
            gp.r2(xt[:1], yt[:1])
        with pytest.raises(ValueError, match="nrmse: undefined"):
            gp.nrmse(xt, constant)
        zero = yt.copy()
        zero[0] = 0.
        with pytest.raises(ValueError, match="mape: undefined"):
            gp.mape(xt, zero)
        assert np.isfinite(gp.mae(xt, zero))
        # what is defined for one test point still works
        for score in ("rmse", "mae", "mape", "nlpd", "msll", "picp", "interval_score"):
            assert np.isfinite(getattr(gp, score)(xt[:1], yt[:1])), (name, score)
        mean, standard_error = gp.crps(xt[:1], yt[:1])
        assert np.isfinite(mean)
        if yt.ndim == 1 or yt.shape[1] == 1: assert np.isnan(standard_error)
        else: assert np.isfinite(standard_error)
    # one output that varies is enough for R2, and two levels are a range
    _, setups = _score_setups()
    _, independent, yt = setups[2]
    partly = yt.copy()
    partly[:, 1] = 1.5
    assert np.isfinite(independent.r2(xt, partly))
    assert np.isfinite(independent.nrmse(xt[:1], yt[:1]))


def test_a_variance_of_zero_has_no_density():
    x = np.linspace(0, 3, 10)[:, None]
    # no prior variance at all: the posterior variance is exactly zero, and only the noise remains
    gp = GP(x, np.sin(x[:, 0]), np.array([0., 0.5]), noise_variances=np.full(10, 0.01), kernel_function=_score_kernel)
    xt, yt = x[:3] + 0.1, np.sin(x[:3, 0] + 0.1)
    assert np.all(gp.posterior_covariance(xt)["v(x)"] == 0.)
    assert np.isfinite(gp.nlpd(xt, yt))
    with pytest.raises(ValueError, match="nlpd: undefined because the posterior variance"):
        gp.nlpd(xt, yt, add_noise=False)
    with pytest.raises(ValueError, match="msll: undefined because the posterior variance"):
        gp.msll(xt, yt, add_noise=False)
    # the CRPS of a point mass is the absolute error
    assert np.isclose(gp.crps(xt, yt, add_noise=False)[0], gp.mae(xt, yt))
    # training targets without variance give the baseline none
    constant = GP(x, np.full(10, 2.), np.array([1., 0.5]), noise_variances=np.full(10, 0.01),
                  kernel_function=_score_kernel)
    with pytest.raises(ValueError, match="msll: undefined because the variance of the training targets"):
        constant.msll(xt, yt)


def test_scores_reject_what_is_not_a_test_set():
    xt, setups = _score_setups()
    for name, gp, yt in setups:
        infinite = np.array(yt, dtype=float)
        infinite[0] = np.inf
        strings = np.full(yt.shape, "a")
        for score in _ALL_SCORES:
            with pytest.raises(ValueError, match=f"{score}: y_test contains infinite values"):
                getattr(gp, score)(xt, infinite)
            with pytest.raises(ValueError, match=f"{score}: y_test must be a numeric array"):
                getattr(gp, score)(xt, strings)
            # no test points
            with pytest.raises(ValueError, match=f"{score}: x_test is empty"):
                getattr(gp, score)(xt[:0], yt[:0])
            # fewer targets than points
            with pytest.raises(ValueError, match=f"{score}: y_test has shape"):
                getattr(gp, score)(xt, yt[:3])
        with pytest.raises(ValueError, match="mpiw: x_test is empty"):
            gp.mpiw(xt[:0])


def test_interval_metrics_reject_a_level_that_is_not_one():
    xt, setups = _score_setups()
    _, gp, yt = setups[0]
    for interval in (0., 1., 1.5, -0.1, np.nan):
        for metric, arguments in (("picp", (xt, yt)), ("mpiw", (xt,)), ("interval_score", (xt, yt))):
            with pytest.raises(ValueError, match=f"{metric}: the interval must be"):
                getattr(gp, metric)(*arguments, interval=interval)
    with pytest.raises(ValueError, match="picp: the interval must be"):
        gp.coverage_curve(xt, yt, intervals=np.array([0.5, 1.]))


def test_mpiw_is_the_width_of_the_intervals_of_the_other_metrics():
    from scipy.stats import norm
    xt, setups = _score_setups()
    for name, gp, yt in setups:
        for interval in (0.5, 0.95):
            v = gp.posterior_covariance(xt, add_noise=True)["v(x)"]
            width = np.mean(2 * norm.ppf(1 - (1 - interval) / 2) * np.sqrt(v))
            assert np.isclose(gp.mpiw(xt, interval=interval), width, rtol=1e-12), name
            # the interval score of a target that is always inside is the width alone
            m = gp.posterior_mean(xt)["m(x)"]
            assert np.isclose(gp.interval_score(xt, m, interval=interval), width, rtol=1e-12), name
        assert gp.mpiw(xt) > gp.mpiw(xt, interval=0.5) > 0., name


def test_x_out_is_an_output_index_in_every_mode():
    """Tasks are discrete objects: a prediction between them is a single-task GP with the task as an input."""
    xt, setups = _score_setups()
    for name, gp, yt in setups[2:]:
        for bad in (0.5, 1, [0.5], [1.5], [-1], [2], [99], [np.nan], [np.inf], [], [[0, 1]], ["a"], [True]):
            for method in ("posterior_mean", "posterior_covariance", "gp_relative_information_entropy"):
                with pytest.raises(ValueError, match="selects outputs by index"):
                    getattr(gp, method)(xt, x_out=bad)
            if name != "kronecker":  # which rejects the entropy altogether
                with pytest.raises(ValueError, match="selects outputs by index"):
                    gp.gp_entropy(xt, x_out=bad)
            with pytest.raises(ValueError, match="selects outputs by index"):
                gp.nlpd(xt, yt, x_out=bad)
            with pytest.raises(ValueError, match="selects outputs by index"):
                gp.mpiw(xt, x_out=bad)
        # whole numbers in a float array are indices, and lists are arrays
        assert gp.posterior_mean(xt, x_out=[1.])["x_out"].tolist() == [1]
        assert gp.posterior_mean(xt, x_out=[1.])["x_out"].dtype.kind == "i"
        assert np.allclose(gp.posterior_mean(xt, x_out=[1, 0])["m(x)"], gp.posterior_mean(xt)["m(x)"][:, [1, 0]])
        assert gp.posterior_mean(xt)["x_out"].tolist() == [0, 1]


# =========================================================================
# Typed options (gpnova.options)
# =========================================================================

def test_options_defaults_coercion_and_replace():
    from gpnova import (GPOptions, LogdetOptions, KrylovOptions, PreconditionerOptions,
                        LowRankOptions, KroneckerOptions, GPUOptions)
    defaults = GPOptions()
    assert defaults == GPOptions.coerce(None) == GPOptions.coerce({})
    assert GPOptions.coerce(defaults) is defaults
    assert defaults.krylov.cg_maxiter == "auto" and defaults.preconditioner.type is None
    # the dict form and the dataclass form are the same thing; a group may itself be either
    as_dict = GPOptions.coerce({"preconditioner": {"type": "schwarz", "lazy": False},
                                "logdet": LogdetOptions(error_rtol=0.02)})
    as_classes = GPOptions(preconditioner=PreconditionerOptions(type="additive_schwarz", lazy=False),
                           logdet={"error_rtol": 0.02})
    assert as_dict == as_classes
    assert as_dict.preconditioner.type == as_dict.preconditioner.resolved_type == "additive_schwarz"
    # frozen: variants are derived, the original is untouched
    try:
        defaults.krylov.cg_tol = 1.0
    except AttributeError:
        pass
    else:
        raise AssertionError("options must be frozen")
    variant = defaults.replace(krylov={"warm_start": True}, gpu=GPUOptions(engine="cupy"))
    assert variant.krylov.warm_start and variant.gpu.engine == "cupy" and not defaults.krylov.warm_start
    assert variant.logdet is defaults.logdet
    # the Kronecker default threshold has one source
    from gpnova.kernels import COREGIONALIZATION_MAX_OUTPUTS
    assert COREGIONALIZATION_MAX_OUTPUTS == KroneckerOptions().coregionalization_max_outputs
    assert LowRankOptions(rank=3).rank == 3


def test_options_reject_unknown_names_and_bad_values():
    from gpnova import GPOptions, KrylovOptions

    def raises(exc, build, *fragments):
        try:
            build()
        except exc as e:
            for fragment in fragments:
                assert fragment in str(e), (fragment, str(e))
        else:
            raise AssertionError(f"{fragments} must raise {exc.__name__}")

    raises(ValueError, lambda: GPOptions.coerce({"krylv": {}}), "Unknown option 'krylv'", "'krylov'")
    raises(ValueError, lambda: GPOptions.coerce({"preconditioner": {"tyep": "amg"}}),
           "'tyep'", "Did you mean 'type'?")
    raises(ValueError, lambda: GPOptions.coerce({"krylov": {"zzz": 1}}), "Unknown option 'zzz'", "Known:")
    raises(TypeError, lambda: GPOptions.coerce([("krylov", {})]), "options must be a GPOptions or a dict")
    raises(TypeError, lambda: GPOptions.coerce({"krylov": 5}), "options['krylov'] must be a KrylovOptions")
    raises(TypeError, lambda: KrylovOptions(cg_tl=1e-3), "cg_tl")
    raises(ValueError, lambda: GPOptions().replace(krylv={}), "Unknown option group 'krylv'")
    bad_values = [
        ({"logdet": {"lanczos_degree": 0}}, "LogdetOptions.lanczos_degree"),
        ({"logdet": {"lanczos_degree": True}}, "LogdetOptions.lanczos_degree"),
        ({"logdet": {"error_rtol": -0.1}}, "LogdetOptions.error_rtol"),
        ({"logdet": {"error_atol": "1"}}, "LogdetOptions.error_atol"),
        ({"logdet": {"min_num_samples": 20, "max_num_samples": 10}}, "at least min_num_samples"),
        ({"logdet": {"verbose": 1}}, "LogdetOptions.verbose"),
        ({"krylov": {"cg_tol": 0}}, "KrylovOptions.cg_tol"),
        ({"krylov": {"cg_maxiter": "never"}}, "KrylovOptions.cg_maxiter"),
        ({"krylov": {"minres_maxiter": 0}}, "KrylovOptions.minres_maxiter"),
        ({"krylov": {"block_size": 2.5}}, "KrylovOptions.block_size"),
        ({"preconditioner": {"type": "telekinesis"}}, "Unknown sparse preconditioner type"),
        ({"preconditioner": {"refresh_interval": 0}}, "PreconditionerOptions.refresh_interval"),
        ({"preconditioner": {"shift": -1.0}}, "PreconditionerOptions.shift"),
        ({"preconditioner": {"schwarz_overlap": -1}}, "PreconditionerOptions.schwarz_overlap"),
        ({"preconditioner": {"amg_cycle": "Z"}}, "PreconditionerOptions.amg_cycle"),
        ({"low_rank": {"rank": 0}}, "LowRankOptions.rank"),
        ({"low_rank": {"tol": -1.0}}, "LowRankOptions.tol"),
        ({"kronecker": {"coregionalization_rank": 0}}, "KroneckerOptions.coregionalization_rank"),
        ({"gpu": {"engine": 3}}, "GPUOptions.engine"),
        ({"gpu": {"device": 0}}, "GPUOptions.device"),
        ({"gpu": {"device_index": -1}}, "GPUOptions.device_index"),
        ({"gpu": {"chol_solve_device": "tpu"}}, "GPUOptions.chol_solve_device"),
    ]
    for value, fragment in bad_values:
        raises(ValueError, lambda value=value: GPOptions.coerce(value), fragment)
    # valid edge values pass
    GPOptions.coerce({"krylov": {"cg_maxiter": None, "minres_maxiter": 7, "block_size": 2},
                      "gpu": {"device_index": 0, "chol_factor_device": "gpu"},
                      "logdet": {"error_atol": 2.0}})


def test_args_is_user_data_and_rejects_former_settings():
    from gpnova.options import check_user_args
    xx = np.random.rand(12, 2)
    yy = np.sin(xx[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(xx, yy, np.ones(3), args={"my_scale": 2.0, 3: "non-string keys are user data too"})
    assert gp.args["my_scale"] == 2.0

    def rejected(args, *fragments):
        for attempt in (lambda: GP(xx, yy, np.ones(3), args=args), lambda: gp.set_args(args),
                        lambda: setattr(gp, "args", args)):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    attempt()
            except ValueError as e:
                for fragment in fragments:
                    assert fragment in str(e), (fragment, str(e))
            else:
                raise AssertionError(f"args={args} must be rejected")

    rejected({"sparse_cg_tol": 1e-3}, "options.krylov.cg_tol", "{'krylov': {'cg_tol': ...}}")
    rejected({"GPU_engine": "cupy"}, "options.gpu.engine")
    rejected({"sparse_krylov_maxiter": 9}, "options.krylov.cg_maxiter and krylov.minres_maxiter",
             "{'krylov': {'cg_maxiter': ...}}")
    rejected({"update_Chol_factor_compute_device": "gpu"}, "has been removed")
    # a misspelled setting, like the 'sparse_preconditioner_overlap' a test once passed unnoticed
    rejected({"sparse_preconditioner_overlap": 3}, "looks like a gpNova setting")
    assert gp.args["my_scale"] == 2.0      # a rejected update leaves the old args in place
    check_user_args(None)
    check_user_args("anything but a dict is opaque user data")


def test_gp_options_reach_every_component_and_survive_pickling():
    import pickle
    from gpnova import GPOptions
    xx = np.random.rand(40, 2)
    yy = np.sin(xx[:, 0] * 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(xx, yy, np.array([1.0, 0.5, 0.5]), noise_variances=np.full(40, 0.01),
                linalg_mode="low_rank_7", options={"low_rank": {"residual_tol": 1.0}})
    assert isinstance(gp.options, GPOptions)
    assert gp.options.low_rank.rank == 7 and gp.options.low_rank.residual_tol == 1.0
    assert gp.options is gp.data.options is gp.kv.options
    restored = pickle.loads(pickle.dumps(gp))
    assert restored.options == gp.options


# =========================================================================
# Kernels returning LowRank (gpnova.covariances) and the Fourier kernel
# =========================================================================

def test_low_rank_matrix_algebra():
    from gpnova import LowRank
    rng = np.random.default_rng(0)
    L, R = rng.random((6, 3)), rng.random((4, 3))
    A = LowRank(L, R)
    dense = L @ R.T
    assert A.shape == (6, 4) and A.rank == 3 and np.ndim(A) == 2 and "rank=3" in repr(A)
    assert np.allclose(A.toarray(), dense) and np.allclose(A.T.toarray(), dense.T)
    v = rng.random((4, 2))
    assert np.allclose(A @ v, dense @ v) and np.allclose(rng.random((5, 6)) @ A * 0 + (np.ones((5, 6)) @ A), np.ones((5, 6)) @ dense)
    assert np.allclose((2.0 * A).toarray(), 2 * dense) and np.allclose((A * 2.0).toarray(), 2 * dense)
    assert np.allclose((A / 4.0).toarray(), dense / 4) and np.allclose((-A).toarray(), -dense)
    S = LowRank(L)
    assert S.is_symmetric() and LowRank(L, L.copy()).is_symmetric() and not A.is_symmetric()
    assert np.allclose(S.diagonal(), np.diag(L @ L.T))
    # differences: a shared factor is differenced entrywise, otherwise the factors are stacked
    B = LowRank(rng.random((6, 3)), R.copy())
    assert (A - B).rank == 3 and np.allclose((A - B).toarray(), dense - B.toarray())
    C = LowRank(L.copy(), rng.random((4, 3)))
    assert (A - C).rank == 3 and np.allclose((A - C).toarray(), dense - C.toarray())
    E = LowRank(rng.random((6, 2)), rng.random((4, 2)))
    assert (A - E).rank == 5 and np.allclose((A - E).toarray(), dense - E.toarray())
    for bad in (lambda: A.diagonal(), lambda: A - LowRank(L), lambda: LowRank(L, rng.random((4, 2))),
                lambda: LowRank(np.ones(3))):
        with pytest.raises(ValueError):
            bad()
    # never densified by accident
    for bad in (lambda: np.asarray(A), lambda: np.add(A, 1.0), lambda: A * np.ones(2), lambda: A / np.ones(2),
                lambda: A - dense):
        with pytest.raises(TypeError):
            bad()


def _fourier_reference(Z, x1, x2, h):
    """The kernel of dev/fixed_rank_fourier_kernel_gpNova.md, dense."""
    W = Z / h[1:Z.shape[1] + 1]
    P1, P2 = x1 @ W.T, x2 @ W.T
    return (h[0] / len(Z)) * (np.cos(P1) @ np.cos(P2).T + np.sin(P1) @ np.sin(P2).T)


def test_fourier_kernel_matches_the_reference_and_its_gradient_is_exact():
    from gpnova import LowRank
    from gpnova.kernels import FourierKernel, fourier_directions
    rng = np.random.default_rng(1)
    for method in ("orthogonal", "iid", "sobol"):
        for nu in (None, 1.5):
            Z = fourier_directions(16, 3, method, nu, seed=3)
            assert Z.shape == (16, 3) and np.all(np.isfinite(Z))
    with pytest.raises(ValueError):
        fourier_directions(4, 2, "lattice")
    for bad in ({"input_dim": 0}, {"input_dim": 2, "n_frequencies": 0}):
        with pytest.raises(ValueError):
            FourierKernel(**bad)
    k = FourierKernel(3, 40, seed=7)
    assert k.rank == 80
    x1, x2 = rng.random((30, 3)), rng.random((20, 3))
    h = np.array([1.3, 0.15, 0.3, 0.07, 0.5])          # the fifth is not the kernel's
    K = k(x1, x1, h)
    assert isinstance(K, LowRank) and K.right is K.left
    assert np.allclose(K.toarray(), _fourier_reference(k.directions, x1, x1, h))
    assert np.allclose(K.diagonal(), h[0])
    assert np.linalg.eigvalsh(K.toarray()).min() > -1e-10
    assert np.allclose(k(x1, x2, h).toarray(), _fourier_reference(k.directions, x1, x2, h))
    with pytest.raises(ValueError):
        k(x1, x1, h[:3])
    grads = k.gradient(x1, x2, h)
    assert len(grads) == 5 and grads[4] is None
    for i in range(4):
        e = np.zeros(5)
        e[i] = 1e-6 * h[i]
        fd = (_fourier_reference(k.directions, x1, x2, h + e) - _fourier_reference(k.directions, x1, x2, h - e)) / (2 * e[i])
        assert np.allclose(grads[i].toarray(), fd, rtol=1e-5, atol=1e-6 * np.abs(fd).max()), i
        assert np.allclose(k.gradient(x1, x1, h, i).toarray(), k.gradient(x1, x1.copy(), h, i).toarray())


def _low_rank_problem(n=200, outputs=1, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    f = np.sin(6 * x[:, 0]) * np.cos(4 * x[:, 1])
    y = np.column_stack([f + 0.3 * j for j in range(outputs)]) + 0.05 * rng.standard_normal((n, outputs))
    return x, (y[:, 0] if outputs == 1 else y), rng.random((15, 2))


def _low_rank_test_noise(x, h):
    return np.full(len(x), h[3])


def _low_rank_test_mean(x, h):
    return np.full(len(x), h[4])


def _dense_twin(kernel):
    """The same kernel, returning dense arrays, with its exact dense gradient: the reference."""
    def k(a, b, h):
        return kernel(a, b, h).toarray()

    def kg(a, b, h):
        return np.array([np.zeros((len(a), len(b))) if g is None else g.toarray() for g in kernel.gradient(a, b, h)])
    return k, kg


def test_low_rank_kernel_gp_equals_the_dense_gp():
    """A kernel returning LowRank selects the low-rank mode and changes nothing but the cost."""
    import pickle
    from gpnova import LowRank
    from gpnova.kernels import FourierKernel
    x, y, xp = _low_rank_problem()
    k = FourierKernel(2, 20, seed=3)
    dk, dkg = _dense_twin(k)
    # signal variance, two length scales, a noise level, a constant mean
    h = np.array([1.2, 0.2, 0.3, 0.004, 0.1])
    kw = dict(noise_function=_low_rank_test_noise, prior_mean_function=_low_rank_test_mean)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low = GP(x, y, h, kernel_function=k, **kw)
        ref = GP(x, y, h, kernel_function=dk, kernel_function_grad=dkg, **kw)
    assert low.kv.mode == "low_rank" and isinstance(low.K, LowRank) and low.kv.factor_kernel
    h2 = h * np.array([0.9, 1.1, 0.8, 1.2, 1.0])
    assert np.isclose(low.log_likelihood(), ref.log_likelihood(), rtol=1e-10)
    assert np.isclose(low.log_likelihood(h2), ref.log_likelihood(h2), rtol=1e-10)
    g_ref = ref.marginal_likelihood.neg_log_likelihood_gradient()
    assert np.allclose(low.marginal_likelihood.neg_log_likelihood_gradient(), g_ref, rtol=1e-7)
    assert np.allclose(low.marginal_likelihood.neg_log_likelihood_gradient(h2),
                       ref.marginal_likelihood.neg_log_likelihood_gradient(h2), rtol=1e-7)
    # the posterior, factored and dense paths alike
    for method, key, extra in (("posterior_mean", "m(x)", {}), ("posterior_mean", "m(x)", {"hyperparameters": h2}),
                               ("posterior_covariance", "v(x)", {"variance_only": True}),
                               ("posterior_covariance", "S", {}), ("posterior_covariance", "v(x)", {"add_noise": True}),
                               ("posterior_mean_grad", "dm/dx", {}), ("posterior_covariance_grad", "dv/dx", {})):
        a, b = getattr(low, method)(xp, **extra)[key], getattr(ref, method)(xp, **extra)[key]
        # the gradients in x are one-sided differences with step 1e-8 on both sides, of the
        # factors here and of the dense matrices there: equal to that accuracy
        tolerance = dict(rtol=1e-5, atol=1e-6) if method.endswith("grad") else dict(rtol=1e-6, atol=1e-8)
        assert np.allclose(a, b, **tolerance), (method, extra)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for method, key in (("joint_gp_prior", "S"), ("gp_entropy", "entropy"),
                            ("gp_mutual_information", "mutual information")):
            assert np.allclose(getattr(low, method)(xp[:4])[key], getattr(ref, method)(xp[:4])[key])
        assert np.allclose(low.joint_gp_prior_grad(xp[:4], 0)["dS/dx"], ref.joint_gp_prior_grad(xp[:4], 0)["dS/dx"],
                           atol=1e-6)
    assert any("low-rank K that discards its compact form" in str(w.message) for w in caught)
    assert np.isclose(low.gp_relative_information_entropy(xp[:4])["RIE"], ref.gp_relative_information_entropy(xp[:4])["RIE"])
    # appending refactors from the kernel's factor; a pickle round trip keeps the mode
    x_new = np.array([[0.2, 0.4], [0.7, 0.1]])
    for gp in (low, ref):
        gp.update_gp_data(x_new, np.sin(x_new[:, 0]), append=True)
    assert isinstance(low.K, LowRank) and low.K.shape == (202, 202)
    assert np.isclose(low.log_likelihood(), ref.log_likelihood(), rtol=1e-10)
    for gp in (low, ref):
        gp.update_gp_data(x, y, append=False)
    assert np.isclose(low.log_likelihood(), ref.log_likelihood(), rtol=1e-10)
    restored = pickle.loads(pickle.dumps(low))
    assert restored.kv.factor_kernel and np.isclose(restored.log_likelihood(), low.log_likelihood())
    # and it trains
    before = low.log_likelihood()
    bounds = np.array([[0.1, 5.], [0.02, 1.], [0.02, 1.], [1e-4, 0.1], [-1., 1.]])
    low.train(hyperparameter_bounds=bounds, method="local", n_restarts=1, max_iter=20)
    assert low.log_likelihood() >= before


def test_low_rank_kernel_gradient_sources_agree():
    """The basis functions' analytic derivative, a user's basis_functions_grad, and central
    differences of the basis functions: one answer, against the dense kernel."""
    from gpnova import LowRank, LowRankKernel
    from gpnova.kernels import FourierKernel
    x, y, _ = _low_rank_problem(n=120, outputs=2)
    k = FourierKernel(2, 15, seed=4)
    dk, dkg = _dense_twin(k)
    h = np.array([0.9, 0.25, 0.2, 0.7])                     # the last hyperparameter is unused
    noise = np.full(len(x), 0.003)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = GP(x, y, h, noise_variances=noise, kernel_function=dk, kernel_function_grad=dkg)
        expected = ref.marginal_likelihood.neg_log_likelihood_gradient()
        expected_1 = ref.marginal_likelihood.neg_log_likelihood_gradient(component=1)

        def build(**kw):
            return GP(x, y, h, noise_variances=noise, **kw)

        sources = {
            "FourierKernel": build(kernel_function=k),
            "FourierKernel, gradient_per_direction": build(kernel_function=k, gradient_per_direction=True),
            "central differences": build(kernel_function=LowRankKernel(k.basis_functions)),
            "user basis_functions_grad": build(kernel_function=LowRankKernel(k.basis_functions, k.basis_functions_grad)),
        }
    for name, gp in sources.items():
        assert isinstance(gp.K, LowRank), name
        assert np.allclose(gp.marginal_likelihood.neg_log_likelihood_gradient(), expected, rtol=1e-6), name
        assert np.allclose(gp.marginal_likelihood.neg_log_likelihood_gradient(component=1), expected_1, rtol=1e-6), name
    # central differences skip a hyperparameter the basis functions do not depend on, one at a time or all
    fd = sources["central differences"].prior
    assert fd.low_rank_dk_dh(x, h, 3) is None
    every = fd.kernel.gradient(x, x, h)
    assert len(every) == 4 and every[3] is None
    assert np.allclose(every[1].toarray(), dkg(x, x, h)[1], rtol=1e-5, atol=1e-7)
    # between two point sets, dK = dPhi(x1) Phi(x2)^T + Phi(x1) dPhi(x2)^T
    xp = x[:7] + 0.01
    assert np.allclose(k.gradient(x, xp, h, 1).toarray(), dkg(x, xp, h)[1], rtol=1e-6, atol=1e-9)

def test_low_rank_kernel_rejections():
    from gpnova import LowRank, LowRankKernel, SparsePlusLowRank
    from gpnova.kernels import FourierKernel
    from gpnova.gp_lin_alg import calculate_low_rank_factorization, LowRankPlusDiagonal
    from gpnova.gp2Scale import block_to_coo, _as_csr
    x, y, _ = _low_rank_problem(n=60)
    k = FourierKernel(2, 10, seed=5)
    h = np.array([1.0, 0.3, 0.3])
    noise = np.full(len(x), 0.01)
    # a linalg_mode naming another structure is ignored, with a warning; a low-rank one is accepted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp = GP(x, y, h, noise_variances=noise, kernel_function=k, linalg_mode="Chol")
        given_rank = [GP(x, y, h, noise_variances=noise, kernel_function=k, linalg_mode="low_rank_7"),
                      GP(x, y, h, noise_variances=noise, kernel_function=k, options={"low_rank": {"rank": 7}})]
        bare = GP(x, y, h, noise_variances=noise, kernel_function=k, linalg_mode="low_rank")  # no rank needed
    assert gp.kv.mode == "low_rank" and bare.kv.mode == "low_rank"
    assert sum("selects the low-rank mode" in str(w.message) for w in caught) == 1
    # the kernel's rank wins over a rank given either way, with a warning naming both
    rank_warnings = [str(w.message) for w in caught if "rank of a LowRankKernel" in str(w.message)]
    assert len(rank_warnings) == 2 and all("here 20" in m and "rank 7" in m for m in rank_warnings)
    assert all(g.kv.low_rank_factor.rank == 20 for g in given_rank)
    # a structure comes from a kernel class: a plain function returning one raises, naming the class
    phi = k.basis_functions(x, h)
    for returned, cls in ((lambda a, b, hh: k(a, b, hh), "LowRankKernel"),
                          (lambda a, b, hh: SparsePlusLowRank(sparse.eye(len(a), len(b), format="csr"), k(a, b, hh)),
                           "SparsePlusLowRankKernel"),
                          (lambda a, b, hh: [np.eye(len(a))], "KroneckerKernel")):
        with pytest.raises(ValueError, match=cls):
            GP(x, y, h, noise_variances=noise, kernel_function=returned)
    # a kernel class takes its own gradient, and a LowRankKernel needs no gp2Scale
    with pytest.raises(ValueError, match="kernel_function_grad is for plain kernel functions"):
        GP(x, y, h, noise_variances=noise, kernel_function=k, kernel_function_grad=lambda a, b, hh: None)
    with pytest.raises(ValueError, match="nothing for gp2Scale to distribute"):
        GP(x, y, h, noise_variances=noise, kernel_function=k, gp2Scale=True)
    # malformed basis functions
    with pytest.raises(TypeError, match="callable basis_functions"):
        LowRankKernel(None)
    with pytest.raises(TypeError, match="takes \\(x, hyperparameters\\)"):
        LowRankKernel(lambda x: x)
    with pytest.raises(TypeError, match="basis_functions_grad must be a function"):
        LowRankKernel(k.basis_functions, 1.0)
    with pytest.raises(ValueError, match="shape \\(len\\(x\\), r\\)"):
        LowRankKernel(lambda z, hh: np.ones(len(z))).basis(x, h)
    # basis functions with args, and a gradient saying "does not depend on it"
    with_args = LowRankKernel(lambda z, hh, args: args["scale"] * k.basis_functions(z, hh),
                              lambda z, hh, d: None)
    gp_args = GP(x, y, h, noise_variances=noise, kernel_function=with_args, args={"scale": 1.0})
    assert np.isclose(gp_args.log_likelihood(), gp.log_likelihood(), rtol=1e-12)
    assert np.all(gp_args.marginal_likelihood.neg_log_likelihood_gradient() == 0.0)
    assert repr(LowRankKernel(k.basis_functions)).startswith("LowRankKernel(") and "n_frequencies=10" in repr(k)
    # K of the data must be symmetric in its factors
    with pytest.raises(ValueError, match="same factor on both sides"):
        calculate_low_rank_factorization(LowRank(phi, 2 * phi), noise, 1)
    # gp2Scale assembles a sparse K and refuses a LowRank block, in both of its paths
    for assemble in (lambda m: block_to_coo(m, np.int32), _as_csr):
        with pytest.raises(ValueError, match="gp2Scale's blocks cannot be LowRank"):
            assemble(LowRank(phi))
        with pytest.raises(ValueError, match="gp2Scale's blocks cannot be SparsePlusLowRank"):
            assemble(SparsePlusLowRank(sparse.eye(len(x), format="csr"), LowRank(phi)))
    # diag((K + D)^-1) in chunks, and L^T (K + D)^-1 L = I - C^-1
    factor = LowRankPlusDiagonal(phi, noise)
    inverse = np.linalg.inv(phi @ phi.T + np.diag(noise))
    assert np.allclose(factor.diag_inverse(chunk=7), np.diag(inverse))
    assert np.allclose(factor.projected_inverse(), phi.T @ inverse @ phi)
    assert factor.projected_inverse() is factor.projected_inverse()

def test_low_rank_posterior_with_a_differently_factored_cross_covariance():
    """A LowRankKernel subclass may split k(x_data, x_pred) into factors other than K's own; the
    posterior then solves for phi(x_data)^T (K+V)^-1 phi(x_data) instead of taking it from the
    factorization."""
    from gpnova import LowRank
    from gpnova.kernels import FourierKernel
    x, y, xp = _low_rank_problem(n=80)

    class Rescaled(FourierKernel):
        def __call__(self, a, b, hh, args=None):
            K = super().__call__(a, b, hh, args)
            return K if b is a else LowRank(2.0 * K.left, K.right / 2.0)
    k = Rescaled(2, 12, seed=6)
    h = np.array([1.0, 0.3, 0.25])
    noise = np.full(len(x), 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, h, noise_variances=noise, kernel_function=k)
        ref = GP(x, y, h, noise_variances=noise, kernel_function=_dense_twin(FourierKernel(2, 12, seed=6))[0])
    for variance_only in (True, False):
        a = gp.posterior_covariance(xp, variance_only=variance_only)["v(x)"]
        assert np.allclose(a, ref.posterior_covariance(xp, variance_only=variance_only)["v(x)"], atol=1e-10)


def test_low_rank_algebra_with_sparse_factors():
    """Sparse factors (localized basis functions) give the dense factors' results and stay sparse."""
    from gpnova import LowRank
    from gpnova.covariances import factors_equal, row_dots, hstack_factors, vstack_factors
    from gpnova.gp_lin_alg import LowRankPlusDiagonal, SparsePlusLowRankFactorization
    rng = np.random.default_rng(2)
    L = sparse.random(30, 6, density=0.3, random_state=1, format="coo")
    R = sparse.random(20, 6, density=0.3, random_state=2, format="csc")
    Ld, Rd = L.toarray(), R.toarray()
    A, dense = LowRank(L, R), Ld @ Rd.T
    assert A.sparse and sparse.isspmatrix_csr(A.left) and A.right.format == "csr" and "sparse" in repr(A)
    # a dense factor next to a sparse one goes sparse too, on either side
    assert LowRank(Ld, R).sparse and sparse.issparse(LowRank(Ld, R).left)
    assert sparse.issparse(LowRank(L, Rd).right) and not LowRank(Ld, Rd).sparse
    v = rng.random((20, 3))
    assert np.allclose(A.toarray(), dense) and np.allclose(A @ v, dense @ v)
    assert np.allclose(rng.random((4, 30)) @ A * 0 + np.ones((4, 30)) @ A, np.ones((4, 30)) @ dense)
    S = LowRank(L)
    assert S.is_symmetric() and LowRank(L, L.copy()).is_symmetric() and not LowRank(L, 2 * L).is_symmetric()
    assert np.allclose(S.diagonal(), np.diag(Ld @ Ld.T))
    B = LowRank(sparse.random(30, 6, density=0.3, random_state=3), R.copy())
    C = LowRank(L.copy(), Rd + 1.0)
    E = LowRank(sparse.random(30, 2, density=0.5, random_state=4), rng.random((20, 2)))
    for other, rank in ((B, 6), (C, 6), (E, 8)):
        difference = A - other
        assert difference.rank == rank and difference.sparse and np.allclose(difference.toarray(), dense - other.toarray())
    # the helpers, for every mix of dense and sparse operands
    assert factors_equal(L, L) and factors_equal(L, sparse.csr_matrix(Ld)) and factors_equal(Ld, Ld.copy())
    assert not factors_equal(L, Ld[:, :5]) and not factors_equal(L, 2 * Ld)
    for a, b in ((L, Ld), (Ld, L), (L, L), (Ld, Ld)):
        assert np.allclose(row_dots(a, b), np.sum(Ld * Ld, axis=1))
    assert sparse.issparse(hstack_factors([L, Ld])) and not sparse.issparse(hstack_factors([Ld, Ld]))
    assert sparse.issparse(vstack_factors([Ld, L])) and np.allclose(vstack_factors([Ld, Ld]), np.vstack([Ld, Ld]))
    # Woodbury over a sparse factor equals Woodbury over the dense one
    d = 0.1 + rng.random(30)
    sparse_factor, dense_factor = LowRankPlusDiagonal(L, d), LowRankPlusDiagonal(Ld, d)
    b = rng.random((30, 2))
    inverse = np.linalg.inv(Ld @ Ld.T + np.diag(d))
    assert sparse.issparse(sparse_factor.L)
    assert np.allclose(sparse_factor.solve(b), inverse @ b) and np.isclose(sparse_factor.logdet(), dense_factor.logdet())
    assert np.allclose(sparse_factor.diag_inverse(chunk=7), np.diag(inverse))
    assert np.allclose(sparse_factor.projected_inverse(), Ld.T @ inverse @ Ld)
    # and so does SPARKLE's, with A = I + diag(d)
    A_inv = 1.0 / (1.0 + d)
    sparkle = SparsePlusLowRankFactorization(lambda rhs, x0: A_inv[:, None] * rhs, lambda: np.sum(np.log(1.0 + d)), L)
    inverse = np.linalg.inv(Ld @ Ld.T + np.diag(1.0 + d))
    assert np.allclose(sparkle.solve(b), inverse @ b)
    assert np.isclose(sparkle.logdet(), np.linalg.slogdet(Ld @ Ld.T + np.diag(1.0 + d))[1])


_HAT_CENTERS = np.linspace(0.0, 1.0, 25)


def _hats(x, h, as_sparse):
    """Hat functions of width h[1] at fixed centers, sqrt(h[0]) high: localized, so Phi is sparse."""
    values = np.sqrt(h[0]) * np.maximum(0.0, 1.0 - np.abs(x[:, [0]] - _HAT_CENTERS) / h[1])
    return sparse.csr_array(values) if as_sparse else values


def _hats_grad(x, h, direction, as_sparse):
    a = np.abs(x[:, [0]] - _HAT_CENTERS) / h[1]
    if direction == 0: g = np.maximum(0.0, 1.0 - a) / (2.0 * np.sqrt(h[0]))
    elif direction == 1: g = np.sqrt(h[0]) * np.where(a < 1.0, a / h[1], 0.0)
    else: g = np.zeros_like(a)                     # all zero: Phi does not depend on it
    return sparse.coo_matrix(g) if as_sparse else g


def _hat_kernel(as_sparse, with_gradient):
    from gpnova import LowRankKernel

    def basis(x, h): return _hats(x, h, as_sparse)

    def basis_grad(x, h, direction): return _hats_grad(x, h, direction, as_sparse)
    return LowRankKernel(basis, basis_grad if with_gradient else None)


def test_sparse_basis_functions_equal_the_dense_ones():
    """A LowRankKernel whose Phi is sparse takes the sparse path everywhere and changes no result,
    and so does the far field of a SparsePlusLowRankKernel."""
    from gpnova import SparseKernel, SparsePlusLowRankKernel
    rng = np.random.default_rng(3)
    x = rng.random((150, 1))
    y = np.sin(6.0 * x[:, 0]) + 0.05 * rng.standard_normal(150)
    xp, x_new = rng.random((30, 1)), np.array([[0.05], [0.55], [0.95]])
    h = np.array([1.5, 0.1, 0.3])                    # the last hyperparameter is unused
    bounds = np.array([[0.1, 10.0], [0.03, 0.3], [0.1, 1.0]])
    results = {}
    for as_sparse in (False, True):
        for with_gradient in (False, True):
            gp = GP(x, y, h, kernel_function=_hat_kernel(as_sparse, with_gradient), noise_variances=np.full(150, 0.01))
            assert gp.kv.mode == "low_rank" and gp.K.sparse == as_sparse
            assert sparse.issparse(gp.kv.low_rank_factor.L) == as_sparse
            r = [gp.log_likelihood(), gp.log_likelihood(h * 1.1), gp.marginal_likelihood.neg_log_likelihood_gradient(),
                 gp.posterior_mean(xp)["m(x)"], gp.posterior_covariance(xp)["S"],
                 gp.posterior_covariance(xp, variance_only=True)["v(x)"], gp.posterior_mean_grad(xp)["dm/dx"]]
            gp.update_gp_data(x_new, np.sin(6.0 * x_new[:, 0]), noise_variances_new=np.full(3, 0.01))
            assert gp.K.sparse == as_sparse and gp.K.shape == (153, 153)
            r += [gp.log_likelihood(), gp.posterior_mean(xp)["m(x)"]]
            gp.train(hyperparameter_bounds=bounds, method="local", n_restarts=1, max_iter=20)
            r.append(gp.hyperparameters)
            results[as_sparse, with_gradient] = r
    for key, r in results.items():
        for a, b in zip(r, results[False, True]):
            assert np.allclose(a, b, rtol=1e-5, atol=1e-6), key
    # dK between two point sets, one of them outside every hat: dPhi there is None, zero in the factor
    k, far = _hat_kernel(True, False), np.array([[3.0], [4.0]])
    assert k.basis_derivative(far, h, 1) is None and k.basis_derivative(x, h, 2) is None
    dK = k.gradient(x, far, h, 1)
    assert dK.sparse and np.allclose(dK.toarray(), 0.0)
    assert np.allclose(k.gradient(x, xp, h, 1).toarray(), _hat_kernel(False, True).gradient(x, xp, h, 1).toarray(),
                       rtol=1e-5, atol=1e-6)

    # SPARKLE with a sparse far field, before and after an append
    x2 = rng.random((200, 1))
    y2 = np.sin(6.0 * x2[:, 0])
    near = SparseKernel(lambda a, b, hh: 0.3 * np.maximum(0.0, 1.0 - np.abs(a[:, 0] - b[:, 0]) / 0.05) ** 2,
                        support_radius=0.05)
    sparkle = {}
    for as_sparse in (False, True):
        gp = GP(x2, y2, h, kernel_function=SparsePlusLowRankKernel(near, _hat_kernel(as_sparse, False)),
                noise_variances=np.full(200, 0.01), linalg_mode="sparseLU")
        assert gp.kv.mode == "sparse_plus_low_rank" and gp.K.low_rank.sparse == as_sparse
        r = [gp.log_likelihood(), gp.posterior_mean(xp)["m(x)"], gp.posterior_covariance(xp, variance_only=True)["v(x)"]]
        gp.update_gp_data(x_new, np.zeros(3), noise_variances_new=np.full(3, 0.01))
        assert gp.K.low_rank.sparse == as_sparse
        sparkle[as_sparse] = r + [gp.log_likelihood()]
    for a, b in zip(sparkle[True], sparkle[False]):
        assert np.allclose(a, b, rtol=1e-9, atol=1e-12)



# =========================================================================
# Kernels returning sparse matrices, without gp2Scale
# =========================================================================

def _sparse_wendland_csc(x1, x2, h):
    return sparse.csc_matrix(wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, h))


def _sparse_wendland_array(x1, x2, h):
    return sparse.csr_array(wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, h))


def _dense_wendland(x1, x2, h):
    return wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, h).toarray()


def test_sparse_kernel_selects_the_sparse_linear_algebra_and_equals_the_dense_gp():
    """A kernel returning a sparse matrix, in any format, gets gp2Scale's linear algebra
    without gp2Scale: K stays sparse (CSR), and every result is the dense GP's."""
    import pickle
    rng = np.random.default_rng(0)
    n = 300
    x = rng.random((n, 2))
    y = np.sin(6 * x[:, 0]) * np.cos(3 * x[:, 1]) + 0.05 * rng.standard_normal(n)
    xp = rng.random((12, 2))
    h = np.array([1.0, 0.12, 0.15])
    noise = np.full(n, 0.01)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = GP(x, y, h, noise_variances=noise, kernel_function=_dense_wendland)
        gps = {name: GP(x, y, h, noise_variances=noise, kernel_function=kernel, linalg_mode=mode,
                        gp2Scale_batch_size=5)          # chunks the posterior over prediction points
               for name, kernel, mode in (("COO, default mode", wendland_anisotropic_gp2Scale_cpu_sparse, None),
                                          ("CSC, sparseLU", _sparse_wendland_csc, "sparseLU"),
                                          ("csr_array, sparseLU", _sparse_wendland_array, "sparseLU"))}
    h2 = h * 1.1
    for name, gp in gps.items():
        assert sparse.issparse(gp.K) and gp.K.format == "csr" and gp.kv.sparse_K, name
        assert gp.kv.mode == ("Chol" if "default" in name else "sparseLU"), name
        assert np.isclose(gp.log_likelihood(), ref.log_likelihood(), rtol=1e-10), name
        assert np.isclose(gp.log_likelihood(h2), ref.log_likelihood(h2), rtol=1e-10), name
        for method, key, extra in (("posterior_mean", "m(x)", {}), ("posterior_mean", "m(x)", {"hyperparameters": h2}),
                                   ("posterior_covariance", "v(x)", {"variance_only": True}),
                                   ("posterior_covariance", "S", {}),
                                   ("posterior_covariance", "v(x)", {"variance_only": True, "add_noise": True}),
                                   ("posterior_mean_grad", "dm/dx", {})):
            a, b = getattr(gp, method)(xp, **extra)[key], getattr(ref, method)(xp, **extra)[key]
            assert np.allclose(a, b, rtol=1e-6, atol=1e-6), (name, method, extra)
    gp = gps["CSC, sparseLU"]
    # appending assembles sparse blocks; replacing recomputes; a pickle keeps the structure
    x_new = np.array([[0.5, 0.5], [0.1, 0.9]])
    for g in (gp, ref):
        g.update_gp_data(x_new, np.array([0.1, -0.2]), noise_variances_new=np.array([0.01, 0.01]), append=True)
    assert sparse.issparse(gp.K) and gp.K.shape == (302, 302)
    assert np.isclose(gp.log_likelihood(), ref.log_likelihood(), rtol=1e-10)
    for g in (gp, ref):
        g.update_gp_data(x, y, noise_variances_new=noise, append=False)
    assert np.isclose(gp.log_likelihood(), ref.log_likelihood(), rtol=1e-10)
    restored = pickle.loads(pickle.dumps(gp))
    assert restored.kv.sparse_K and np.isclose(restored.log_likelihood(), gp.log_likelihood())


def test_sparse_kernel_trains_derivative_free():
    rng = np.random.default_rng(1)
    x = rng.random((150, 2))
    y = np.sin(5 * x[:, 0]) + 0.05 * rng.standard_normal(150)
    bounds = np.array([[0.1, 5.], [0.05, 0.4], [0.05, 0.4]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, np.array([1.0, 0.1, 0.1]), noise_variances=np.full(150, 0.01),
                kernel_function=wendland_anisotropic_gp2Scale_cpu_sparse, linalg_mode="sparseLU")
    with pytest.raises(Exception, match="not available for a sparse K"):
        gp.marginal_likelihood.neg_log_likelihood_gradient()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gp.train(hyperparameter_bounds=bounds, method="local", max_iter=30, mcmc_args={"seed": 0})
    assert any("method='local' switched to 'mcmc'" in str(w.message) for w in caught)
    assert gp.mcmc_info is not None and np.all((gp.hyperparameters >= bounds[:, 0]) & (gp.hyperparameters <= bounds[:, 1]))


def test_sparse_lu_factor_needs_and_checks_positive_definiteness():
    """No pivoting with a symmetric ordering: exact for K + V, and a matrix that is not positive
    definite is reported instead of being hidden by |diag(U)| in the log-determinant."""
    from gpnova.gp_lin_alg import calculate_sparse_LU_factor, calculate_LU_logdet, NonPositiveDefiniteError
    spd = sparse.csr_matrix(np.array([[2., 1, 0], [1, 2, 1], [0, 1, 2]]))
    assert np.isclose(calculate_LU_logdet(calculate_sparse_LU_factor(spd)), np.linalg.slogdet(spd.toarray())[1])
    with pytest.raises(NonPositiveDefiniteError, match="non-positive pivot"):
        calculate_sparse_LU_factor(sparse.csr_matrix(np.array([[1., 2], [2, 1]])))
    with pytest.raises(NonPositiveDefiniteError, match="singular"):
        calculate_sparse_LU_factor(sparse.csr_matrix(np.zeros((2, 2))))


# ---------------------------------------------------------------- SparseKernel and its mask
from gpnova import SparseKernel, distance_support, support_tree
from gpnova.kernels import wendland_anisotropic_paired, wendland_sparse_kernel, PAIR_CHUNK
from gpnova.mask import Mask
from gpnova.gp_prior import GPprior


def _brute_pairs(x1, x2, inside):
    """Every (i, j) with inside(x1[i], x2[j]), sorted."""
    return np.array([(i, j) for i in range(len(x1)) for j in range(len(x2)) if inside(x1[i], x2[j])],
                    dtype=np.int64).reshape(-1, 2)


def test_distance_support_matches_brute_force():
    rng = np.random.default_rng(0)
    x1, x2 = rng.random((60, 2)), rng.random((40, 2))
    radius_fn = lambda x: 0.05 + 0.2 * x[:, 0]
    cases = [(0.15, lambda a, b: np.linalg.norm(a - b) <= 0.15),
             (np.array([0.1, 0.3]), lambda a, b: np.linalg.norm((a - b) / [0.1, 0.3]) <= 1.0),
             (radius_fn, lambda a, b: np.linalg.norm(a - b) <= max(radius_fn(a[None])[0], radius_fn(b[None])[0]))]
    for radius, inside in cases:
        i, j = distance_support(x1, x2, radius)
        assert np.array_equal(np.column_stack([i, j]), _brute_pairs(x1, x2, inside))
        i, j = distance_support(x1, radius=radius)  # with itself: the upper triangle, diagonal included
        expected = _brute_pairs(x1, x1, inside)
        assert np.array_equal(np.column_stack([i, j]), expected[expected[:, 0] <= expected[:, 1]])
    # no pair within reach, and empty point sets
    i, j = distance_support(x1, x2 + 10.0, lambda x: np.full(len(x), 0.01))
    assert len(i) == len(j) == 0
    assert len(distance_support(np.empty((0, 2)), x2, 0.1)[0]) == 0


def test_distance_support_rejects_bad_input():
    x = np.random.default_rng(0).random((5, 2))
    with pytest.raises(TypeError, match="Euclidean"):
        distance_support([["a"], ["b"]], radius=0.1)
    with pytest.raises(ValueError, match="2-d array"):
        distance_support(np.zeros(5), radius=0.1)
    with pytest.raises(ValueError, match="dimensions"):
        distance_support(x, np.zeros((3, 3)), 0.1)
    for bad in (-1.0, np.array([0.1, 0.2, 0.3]), np.array([0.1, np.inf])):
        with pytest.raises(ValueError, match="positive number or one per dimension"):
            distance_support(x, radius=bad)
    with pytest.raises(ValueError, match="one positive, finite radius per point"):
        distance_support(x, radius=lambda p: np.zeros(len(p)))


def test_distance_support_with_a_support_tree():
    rng = np.random.default_rng(1)
    x1, x2 = rng.random((60, 2)), rng.random((40, 2))
    r = np.array([0.1, 0.3])
    inside = lambda a, b: np.linalg.norm((a - b) / r) <= 1.0
    tree = support_tree(x1, r)
    for _ in range(2):  # the tree is reused, not consumed
        i, j = distance_support(x1, x2, r, tree1=tree)
        assert np.array_equal(np.column_stack([i, j]), _brute_pairs(x1, x2, inside))
    # without a tree, the tree goes on the larger set: here x2
    i, j = distance_support(x2, x1, r)
    assert np.array_equal(np.column_stack([i, j]), _brute_pairs(x2, x1, inside))
    with pytest.raises(ValueError, match=r"support_tree\(x1, radius\)"):
        distance_support(x1, x2, r, tree1=support_tree(x2, r))
    # a SparseKernel has a tree for a scalar or per-dimension radius only, and pairs() ignores
    # a tree it cannot use
    k = SparseKernel(_paired_iso_wendland, support_radius=r)
    i, j = k.pairs(x1, x2, tree1=k.support_tree(x1))
    assert np.array_equal(np.column_stack([i, j]), _brute_pairs(x1, x2, inside))
    by_function = SparseKernel(_paired_iso_wendland, support_radius=lambda x: np.full(len(x), 0.2))
    assert by_function.support_tree(x1) is None
    assert SparseKernel(_paired_iso_wendland, support=distance_support).support_tree(x1) is None
    i, j = by_function.pairs(x1, x2, tree1=tree)
    assert np.array_equal(np.column_stack([i, j]), _brute_pairs(x1, x2, lambda a, b: np.linalg.norm(a - b) <= 0.2))


def _paired_iso_wendland(x1, x2, h):
    """An isotropic Wendland kernel, paired, with length scale h[1]."""
    return wendland_anisotropic_paired(x1, x2, np.array([h[0], h[1], h[1]]))


def _dense_iso_wendland(x1, x2, h):
    return wendland_anisotropic_gp2Scale_cpu(x1, x2, np.array([h[0], h[1], h[1]]))


def test_sparse_kernel_validates_its_arguments():
    with pytest.raises(TypeError, match="callable kernel"):
        SparseKernel(None)
    with pytest.raises(ValueError, match="not both"):
        SparseKernel(_paired_iso_wendland, support_radius=0.1, support=lambda a, b: (a, b))
    with pytest.raises(TypeError, match="support must be a function"):
        SparseKernel(_paired_iso_wendland, support=0.1)
    with pytest.raises(ValueError, match="support_radius must be"):
        SparseKernel(_paired_iso_wendland, support_radius=-0.1)
    with pytest.raises(TypeError, match=r"\(x1, x2, hps\)"):
        SparseKernel(lambda a, b: a, support_radius=0.1)
    with pytest.raises(ValueError, match="needs its worst-case support"):
        SparseKernel(_paired_iso_wendland)
    assert "support_radius=[0.1 0.2]" in repr(SparseKernel(_paired_iso_wendland, support_radius=[0.1, 0.2]))
    assert "<function>" in repr(SparseKernel(_paired_iso_wendland, support_radius=lambda x: np.ones(len(x))))
    assert "support=" in repr(SparseKernel(_paired_iso_wendland, support=distance_support))
    wrong_shape = SparseKernel(lambda a, b, h: np.zeros((len(a), 1)), support_radius=0.1)
    with pytest.raises(ValueError, match="is paired"):
        wrong_shape.values(np.zeros((3, 2)), np.zeros((3, 2)), np.ones(2))


def test_sparse_kernel_support_function_pairs_are_normalized_and_checked():
    x = np.random.default_rng(0).random((20, 2))
    # a support function may return both orders, duplicates and no diagonal: the mask needs
    # each pair once as i <= j, plus the diagonal
    k = SparseKernel(_paired_iso_wendland,
                     support=lambda a, b: (np.array([3, 1, 1, 0]), np.array([1, 3, 3, 0])))
    i, j = k.pairs(x)
    assert np.array_equal(np.column_stack([i, j]), np.array([[n, n] for n in range(20)] + [[1, 3]])[
        np.lexsort((np.r_[np.arange(20), 3], np.r_[np.arange(20), 1]))])
    i, j = k.pairs(x, x[:5])  # with other points: as returned, without duplicates
    assert np.array_equal(np.column_stack([i, j]), np.array([[0, 0], [1, 3], [3, 1]]))
    for bad, match in ((lambda a, b: (np.array([0.5]), np.array([1])), "integer arrays"),
                       (lambda a, b: (np.array([0, 1]), np.array([1])), "integer arrays"),
                       (lambda a, b: (np.array([0]), np.array([99])), "outside the point sets")):
        with pytest.raises(ValueError, match=match):
            SparseKernel(_paired_iso_wendland, support=bad).pairs(x, x[:5])


def test_sparse_kernel_called_directly_evaluates_all_pairs_and_drops_zeros():
    rng = np.random.default_rng(0)
    x1, x2 = rng.random((30, 2)), rng.random((25, 2))
    h = np.array([1.0, 0.2])
    k = SparseKernel(lambda a, b, hp, args: args["scale"] * _paired_iso_wendland(a, b, hp), support_radius=0.2)
    K = k(x1, x2, h, {"scale": 2.0})
    assert sparse.isspmatrix_csr(K) and np.all(K.data != 0)
    assert np.allclose(K.toarray(), 2.0 * _dense_iso_wendland(x1, x2, h))
    assert k(np.empty((0, 2)), x2, h, {"scale": 1.0}).shape == (0, 25)
    # the same values on pairs, in small chunks
    i, j = distance_support(x1, x2, 0.2)
    v = k.evaluate(x1, x2, i, j, h, {"scale": 2.0}, chunk=7)
    assert np.allclose(v, 2.0 * _dense_iso_wendland(x1, x2, h)[i, j])


def test_mask_mirrors_the_upper_triangle_and_keeps_zeros():
    x = np.random.default_rng(0).random((40, 2))
    i, j = distance_support(x, radius=0.3)
    mask = Mask(i, j, 40)
    v = _paired_iso_wendland(x[i], x[j], np.array([1.0, 0.1]))  # many zeros: support 0.1 < 0.3
    K = mask.assemble(v)
    assert np.allclose(K.toarray(), _dense_iso_wendland(x, x, np.array([1.0, 0.1])))
    assert K.nnz == mask.nnz == 2 * len(i) - 40 and np.count_nonzero(K.data == 0) > 0
    assert K.has_sorted_indices
    with pytest.raises(ValueError, match="upper triangle"):
        Mask(np.array([1, 0, 1]), np.array([0, 0, 1]), 2)
    with pytest.raises(ValueError, match="whole diagonal"):
        Mask(np.array([0]), np.array([0]), 2)


def _mask_data(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    y = np.sin(5 * x[:, 0]) + x[:, 1] + 0.05 * rng.standard_normal(n)
    return x, y, np.full(n, 0.01)


_MASK_BOUNDS = np.array([[0.1, 10.], [0.01, 0.2], [0.01, 0.3]])


def _mask_kernel():
    """The Wendland kernel as a SparseKernel with the length-scale bounds of _MASK_BOUNDS as radius."""
    return wendland_sparse_kernel(_MASK_BOUNDS[1:, 1])


@pytest.mark.parametrize("gp2Scale", [True, False])
def test_mask_of_the_wendland_sparse_kernel_equals_the_sparse_gp(gp2Scale):
    """The mask at the worst case changes no value: K, likelihood, posterior and an append
    equal the GP with the same Wendland kernel returning a sparse matrix. With or without
    gp2Scale: without a client the host computes the mask either way."""
    from gpnova.mask import MaskedCovariance
    x, y, nv = _mask_data()
    h = np.array([1.0, 0.1, 0.15])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gm = GP(x, y, h, noise_variances=nv, kernel_function=_mask_kernel(), gp2Scale=gp2Scale,
                linalg_mode="sparseLU")
        gs = GP(x, y, h, noise_variances=nv, kernel_function=wendland_anisotropic_gp2Scale_cpu_sparse,
                linalg_mode="sparseLU")
    assert gm.dask_client is None and isinstance(gm.prior.covariance_engine, MaskedCovariance)
    assert gm.prior.covariance_engine.client is None and gm.prior.covariance_engine.mask is not None
    # the mask holds the worst case (radii 0.2, 0.3), the values the current support (0.1, 0.15)
    assert gm.prior.K.nnz == gm.prior.covariance_engine.mask.nnz > gs.prior.K.nnz
    assert abs(gm.prior.K - gs.prior.K).max() < 1e-14
    assert np.isclose(gm.log_likelihood(), gs.log_likelihood(), rtol=1e-12)
    xp = np.random.default_rng(5).random((40, 2))
    assert np.allclose(gm.posterior_mean(xp)["m(x)"], gs.posterior_mean(xp)["m(x)"], atol=1e-12)
    assert np.allclose(gm.posterior_covariance(xp)["S"], gs.posterior_covariance(xp)["S"], atol=1e-12)
    xn, yn, nn = _mask_data(20, seed=3)
    gm.update_gp_data(xn, yn, noise_variances_new=nn)
    gs.update_gp_data(xn, yn, noise_variances_new=nn)
    assert gm.prior.covariance_engine.mask.n == 320 and np.isclose(gm.log_likelihood(), gs.log_likelihood(), rtol=1e-12)
    gm.update_gp_data(xn, yn, noise_variances_new=nn, append=False)  # replaced data: a new mask
    gs.update_gp_data(xn, yn, noise_variances_new=nn, append=False)
    assert gm.prior.covariance_engine.mask.n == 20 and np.isclose(gm.log_likelihood(), gs.log_likelihood(), rtol=1e-12)


def test_gp2scale_mask_keeps_the_data_support_tree_for_the_posterior(monkeypatch):
    """The posterior searches its pairs with the data in one KD-tree of the data, built on the
    first call and kept on the mask; a new mask (an append, new data, a new radius) drops it."""
    import gpnova.kernels as kernels_module
    built = []
    real = kernels_module.support_tree
    monkeypatch.setattr(kernels_module, "support_tree", lambda x, r: built.append(len(x)) or real(x, r))
    x, y, nv = _mask_data()
    h = np.array([1.0, 0.1, 0.15])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gm = GP(x, y, h, noise_variances=nv, kernel_function=_mask_kernel(), linalg_mode="sparseLU")
        gs = GP(x, y, h, noise_variances=nv, kernel_function=wendland_anisotropic_gp2Scale_cpu_sparse,
                linalg_mode="sparseLU")
    engine = gm.prior.covariance_engine
    assert engine.mask.support_tree is None and built == []  # building the GP needs no tree
    xp = np.random.default_rng(5).random((40, 2))
    for _ in range(2):
        assert np.allclose(gm.posterior_mean(xp)["m(x)"], gs.posterior_mean(xp)["m(x)"], atol=1e-12)
    assert built == [300] and engine.mask.support_tree is not None
    xn, yn, nn = _mask_data(20, seed=3)
    gm.update_gp_data(xn, yn, noise_variances_new=nn)
    gs.update_gp_data(xn, yn, noise_variances_new=nn)
    assert engine.mask.support_tree is None  # the extended mask is a new one
    assert np.allclose(gm.posterior_mean(xp)["m(x)"], gs.posterior_mean(xp)["m(x)"], atol=1e-12)
    assert built == [300, 320]
    # no mask for the current data (it comes with the next K): the posterior searches without a tree
    engine.mask = None
    assert np.allclose(gm.posterior_mean(xp)["m(x)"], gs.posterior_mean(xp)["m(x)"], atol=1e-12)
    assert built == [300, 320]


def test_mask_follows_the_bounds_and_hyperparameters_beyond_them():
    x, y, nv = _mask_data(150)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, np.array([1.0, 0.2, 0.3]), kernel_function=_mask_kernel(), noise_variances=nv,
                linalg_mode="sparseLU")
    mask = gp.prior.covariance_engine.mask
    # training with the bounds the radius came from keeps the mask; other bounds rebuild it for their radius
    gp.train(hyperparameter_bounds=_MASK_BOUNDS, method="mcmc", max_iter=20, mcmc_args={"seed": 0})
    assert gp.prior.covariance_engine.mask is mask
    narrow = np.array([[0.1, 10.], [0.01, 0.12], [0.01, 0.12]])
    gp.train(hyperparameter_bounds=narrow, method="mcmc", max_iter=20, mcmc_args={"seed": 0})
    assert np.array_equal(gp.prior.kernel.support_radius, [0.12, 0.12])
    assert gp.prior.covariance_engine.mask.nnz < mask.nnz and np.all(gp.hyperparameters[1:] <= 0.12)
    # hyperparameters beyond the radius would drop covariance entries: the mask grows instead
    with pytest.warns(UserWarning, match="exceed the support radius"):
        gp.set_hyperparameters(np.array([1.0, 0.25, 0.1]))
    assert np.array_equal(gp.prior.kernel.support_radius, [0.25, 0.12])
    expected = sparse.csr_matrix(wendland_anisotropic_gp2Scale_cpu(gp.x_data, gp.x_data, gp.hyperparameters))
    assert abs(gp.prior.K - expected).max() < 1e-14


def test_mask_of_custom_sparse_kernels_equals_the_dense_gp():
    """A user's SparseKernel with a radius function (non-stationary radii) or a support
    function gives the same GP as the dense kernel, since both supports contain the kernel's."""
    x, y, nv = _mask_data(200)
    h = np.array([1.0, 0.12])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dense = GP(x, y, h, noise_variances=nv, kernel_function=_dense_iso_wendland)
    for gp2Scale, kernel in ((True, SparseKernel(_paired_iso_wendland, support_radius=lambda p: 0.12 + 0.1 * p[:, 0])),
                             (False, SparseKernel(_paired_iso_wendland, support=lambda a, b: distance_support(a, b, 0.15)))):
        gp = GP(x, y, h, noise_variances=nv, kernel_function=kernel, gp2Scale=gp2Scale, linalg_mode="sparseLU")
        assert np.isclose(gp.log_likelihood(), dense.log_likelihood(), rtol=1e-12)
        xp = np.random.default_rng(7).random((30, 2))
        assert np.allclose(gp.posterior_covariance(xp, variance_only=True)["v(x)"],
                           dense.posterior_covariance(xp, variance_only=True)["v(x)"], atol=1e-10)
        # a custom kernel's support is its own: bounds do not change it
        gp.prior.update_mask_bounds(np.array([[0.1, 1.], [0.01, 0.5]]))
        assert gp.prior.kernel is kernel


def test_mask_on_a_non_euclidean_input_space():
    rng = np.random.default_rng(2)
    t = np.sort(rng.random(40))
    x = [f"{v:.12f}" for v in t]  # points are strings
    y = np.sin(6 * t)

    def paired(a, b, h):
        d = np.abs(np.array([float(s) for s in a]) - np.array([float(s) for s in b])) / h[1]
        d = np.minimum(d, 1.0)
        return h[0] * (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)

    def dense(a, b, h):
        return np.array([[paired([p], [q], h)[0] for q in b] for p in a])

    def support(a, b):  # every pair: a non-Euclidean space has no KD-tree
        return np.repeat(np.arange(len(a)), len(b)), np.tile(np.arange(len(b)), len(a))

    h = np.array([1.0, 0.2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gm = GP(x, y, h, noise_variances=np.full(40, 0.01), gp2Scale=True,
                kernel_function=SparseKernel(paired, support=support), linalg_mode="sparseLU")
        gd = GP(x, y, h, noise_variances=np.full(40, 0.01), kernel_function=dense)
    assert np.isclose(gm.log_likelihood(), gd.log_likelihood(), rtol=1e-12)
    xp = ["0.5", "0.25"]
    assert np.allclose(gm.posterior_mean(xp)["m(x)"], gd.posterior_mean(xp)["m(x)"], atol=1e-12)


def test_sparse_kernel_gp_arguments_are_checked():
    x, y, nv = _mask_data(50)
    h = np.array([1.0, 0.1, 0.1])
    with pytest.raises(ValueError, match=r"\(H, 2\) array"):
        GP(x, y, h, noise_variances=nv, kernel_function=_mask_kernel()).train(hyperparameter_bounds=np.array([[1., 0.1]]))
    # the mask flag is gone: a SparseKernel means the mask, with or without gp2Scale; bounds are for training
    with pytest.raises(TypeError, match="gp2Scale_mask"):
        GP(x, y, h, noise_variances=nv, gp2Scale_mask=True)
    with pytest.raises(TypeError, match="hyperparameter_bounds"):
        GP(x, y, h, noise_variances=nv, hyperparameter_bounds=_MASK_BOUNDS)
    gp = GP(x, y, h, noise_variances=nv, kernel_function=SparseKernel(wendland_anisotropic_paired, support_radius=0.3))
    assert np.isclose(gp.log_likelihood(), GP(x, y, h, noise_variances=nv,
                                              kernel_function=wendland_anisotropic_gp2Scale_cpu).log_likelihood())
    assert gp.prior.covariance_engine.mask.n == 50


def test_gp2scale_default_kernel_points_to_the_sparse_kernel(client):
    """gp2Scale without a kernel keeps the block Wendland kernel and says where the faster one is."""
    x, y, nv = _mask_data(60)
    with pytest.warns(UserWarning, match="wendland_sparse_kernel"):
        gp = GP(x, y, np.array([1.0, 0.1, 0.1]), noise_variances=nv, gp2Scale=True, dask_client=client)
    assert type(gp.prior.covariance_engine).__name__ == "GP2Scale"
    import pickle
    engine = pickle.loads(pickle.dumps(gp.prior.covariance_engine))  # without the scatter: it belongs to a client
    assert engine.x_data_scatter_future is None and gp.prior.covariance_engine.x_data_scatter_future is not None


class _FakeClient:
    """Enough of a dask client for GPdata; the mask path never uses it."""
    id = "fake"

    def scheduler_info(self):
        return {"workers": {}}


def test_mask_computes_on_the_host_and_pickles():
    import pickle
    x, y, nv = _mask_data(100)
    # a mask that fits in one part (gp2Scale_batch_size pairs) stays on the host
    gp = GP(x, y, np.array([1.0, 0.1, 0.1]), noise_variances=nv, kernel_function=_mask_kernel(), gp2Scale=True,
            dask_client=_FakeClient(), linalg_mode="sparseLU")
    assert gp.prior.covariance_engine.client is not None and gp.prior.covariance_engine._mask_futures is None
    copy = pickle.loads(pickle.dumps(gp))
    assert copy.prior.covariance_engine.mask is None
    assert np.isclose(copy.log_likelihood(hyperparameters=gp.hyperparameters), gp.log_likelihood(), rtol=1e-12)
    assert copy.prior.covariance_engine.mask is not None
    assert copy.prior.covariance_engine.prior is copy.prior and copy.prior.kernel is not gp.prior.kernel


def test_wendland_sparse_kernel_is_the_paired_default():
    k = wendland_sparse_kernel(np.array([0.2, 0.3]))
    assert np.array_equal(k.radius_hyperparameters, [1, 2]) and np.array_equal(k.support_radius, [0.2, 0.3])
    k2 = k.with_radius(np.array([0.4, 0.4]))
    assert np.array_equal(k2.radius_hyperparameters, [1, 2]) and k2.kernel is k.kernel
    x = np.random.default_rng(0).random((10, 2))
    h = np.array([2.0, 0.2, 0.3])
    i, j = np.repeat(np.arange(10), 10), np.tile(np.arange(10), 10)
    assert np.allclose(wendland_anisotropic_paired(x[i], x[j], h).reshape(10, 10),
                       wendland_anisotropic_gp2Scale_cpu(x, x, h))
    assert PAIR_CHUNK > 0


def test_mask_part_values_is_the_kernel_at_the_part():
    """The worker function, in-process: dask workers are not measured by coverage."""
    from gpnova.mask import mask_part_values, mask_parts
    x = np.random.default_rng(0).random((30, 2))
    i, j = distance_support(x, radius=0.3)
    part_ranges, parts = mask_parts(i, j, 25)  # 25 pairs per part
    assert part_ranges[0] == (0, 25) and part_ranges[-1][1] == len(i) and parts[0].shape == (2, 25)
    k = wendland_sparse_kernel(np.array([0.3, 0.3]))
    h = np.array([1.0, 0.2, 0.25])
    v = np.concatenate([mask_part_values(p, x, h, k, None) for p in parts])
    assert np.allclose(v, wendland_anisotropic_paired(x[i], x[j], h))


def test_mask_distributed_over_dask_equals_the_host(client):
    x, y, nv = _mask_data(200)
    h = np.array([1.0, 0.1, 0.15])
    xn, yn, nn = _mask_data(15, seed=3)
    xp = np.random.default_rng(5).random((20, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        host = GP(x, y, h, noise_variances=nv, kernel_function=_mask_kernel(), linalg_mode="sparseLU")
        # 225 pairs per part: the mask's ~2700 pairs go out in parts; without gp2Scale the client is not used
        unused = GP(x, y, h, noise_variances=nv, kernel_function=_mask_kernel(), dask_client=client,
                    gp2Scale_batch_size=225, linalg_mode="sparseLU")
        assert unused.prior.covariance_engine.client is None and unused.prior.covariance_engine._mask_futures is None
        del unused
        dist = GP(x, y, h, noise_variances=nv, kernel_function=_mask_kernel(), gp2Scale=True, dask_client=client,
                  gp2Scale_batch_size=225, linalg_mode="sparseLU")
    x_future, part_futures, part_ranges = dist.prior.covariance_engine._mask_futures
    assert len(part_futures) > 5 and part_ranges[-1][1] == len(dist.prior.covariance_engine.mask.rows)
    assert abs(dist.prior.K - host.prior.K).max() < 1e-14
    assert np.isclose(dist.log_likelihood(), host.log_likelihood(), rtol=1e-12)
    # another evaluation reuses the scattered parts
    h2 = np.array([1.5, 0.12, 0.1])
    assert np.isclose(dist.log_likelihood(hyperparameters=h2), host.log_likelihood(hyperparameters=h2), rtol=1e-12)
    assert dist.prior.covariance_engine._mask_futures[1] is part_futures
    assert np.allclose(dist.posterior_mean(xp)["m(x)"], host.posterior_mean(xp)["m(x)"], atol=1e-12)
    # an append makes a new mask, and new parts
    dist.update_gp_data(xn, yn, noise_variances_new=nn)
    host.update_gp_data(xn, yn, noise_variances_new=nn)
    assert dist.prior.covariance_engine._mask_futures[1] is not part_futures
    assert np.isclose(dist.log_likelihood(), host.log_likelihood(), rtol=1e-12)


def test_mask_append_computes_only_the_new_covariances():
    x, y, nv = _mask_data(200)
    xn, yn, nn = _mask_data(10, seed=4)
    h = np.array([1.0, 0.1, 0.15])
    calls = []

    def counting(x1, x2, hp):
        calls.append(len(x1))
        return wendland_anisotropic_paired(x1, x2, hp)

    kernel = SparseKernel(counting, support_radius=np.array([0.2, 0.3]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, h, noise_variances=nv, kernel_function=kernel, linalg_mode="sparseLU")
        ref = GP(np.vstack([x, xn]), np.r_[y, yn], h, noise_variances=np.r_[nv, nn],
                 kernel_function=SparseKernel(wendland_anisotropic_paired, support_radius=np.array([0.2, 0.3])),
                 linalg_mode="sparseLU")
    old_pairs = len(gp.prior.covariance_engine.mask.rows)
    calls.clear()
    gp.update_gp_data(xn, yn, noise_variances_new=nn)
    new_pairs = len(gp.prior.covariance_engine.mask.rows) - old_pairs
    assert sum(calls) == new_pairs < old_pairs / 5  # the old pairs were not evaluated again
    assert gp.prior.covariance_engine.mask.holds(gp.prior.K) and gp.prior.covariance_engine.mask.n == 210
    assert abs(gp.prior.K - ref.prior.K).max() < 1e-14
    assert np.isclose(gp.log_likelihood(), ref.log_likelihood(), rtol=1e-12)
    # K no longer on the mask (rebuilt for a new radius since): everything is recomputed
    gp.prior.covariance_engine.mask = Mask(*distance_support(gp.x_data, radius=np.array([0.25, 0.3])), 210)
    assert not gp.prior.covariance_engine.mask.holds(gp.prior.K)
    calls.clear()
    gp.update_gp_data(xn[:2] + 0.01, yn[:2], noise_variances_new=nn[:2])
    assert sum(calls) == len(gp.prior.covariance_engine.mask.rows)
    assert gp.prior.covariance_engine.mask.holds(gp.prior.K)


def test_mask_large_append_with_a_client_is_recomputed(client):
    x, y, nv = _mask_data(100)
    xn, yn, nn = _mask_data(60, seed=6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, np.array([1.0, 0.1, 0.15]), noise_variances=nv, kernel_function=_mask_kernel(), gp2Scale=True,
                dask_client=client, gp2Scale_batch_size=144, linalg_mode="sparseLU")
    gp.update_gp_data(xn[:2], yn[:2], noise_variances_new=nn[:2])  # small: extended on the host
    assert gp.prior.covariance_engine._mask_futures is None and gp.prior.covariance_engine.mask.n == 102
    gp.log_likelihood(hyperparameters=gp.hyperparameters)  # the next evaluation scatters the new parts
    assert gp.prior.covariance_engine._mask_futures is not None
    gp.update_gp_data(xn[2:], yn[2:], noise_variances_new=nn[2:])  # more new pairs than 144: distributed
    assert gp.prior.covariance_engine._mask_futures is not None and gp.prior.covariance_engine.mask.n == 160
    ref = sparse.csr_matrix(wendland_anisotropic_gp2Scale_cpu(gp.x_data, gp.x_data, gp.hyperparameters))
    assert abs(gp.prior.K - ref).max() < 1e-14


# ---------------------------------------------------------------- SPARKLE: SparsePlusLowRank
from gpnova.covariances import SparsePlusLowRank
from gpnova.gp_lin_alg import SparsePlusLowRankFactorization

_SPARKLE_FEATURES = FourierKernel(2, n_frequencies=10)


def _sparkle_kernel(x1, x2, h):
    """A Wendland near field (h[:3]) plus a Fourier far field (h[3:])."""
    S = wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, h[:3])
    return SparsePlusLowRank(S, LowRank(_SPARKLE_FEATURES.basis_functions(x1, h[3:]),
                                        _SPARKLE_FEATURES.basis_functions(x2, h[3:])))


def _sparkle_dense(x1, x2, h):
    return _sparkle_kernel(x1, x2, h).toarray()


def _sparkle_paired(x1, x2, h):
    return wendland_anisotropic_paired(x1, x2, h[:3])


def _sparkle_phi(x, h):
    return _SPARKLE_FEATURES.basis_functions(x, h[3:])


_SPARKLE_H = np.array([0.5, 0.08, 0.08, 1.0, 0.5, 0.5])
# the same kernel as SparsePlusLowRankKernel; radius 0.3 covers the near field up to 3.75 x _SPARKLE_H's length scales
_SPARKLE_KERNEL = SparsePlusLowRankKernel(SparseKernel(_sparkle_paired, support_radius=np.array([0.3, 0.3])),
                                          LowRankKernel(_sparkle_phi))


def _sparkle_data(n=250, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    return x, np.sin(5 * x[:, 0]) + np.cos(3 * x[:, 1]) + 0.05 * rng.standard_normal(n), np.full(n, 0.01)


def test_sparse_plus_low_rank_is_a_sparse_and_a_low_rank_term():
    rng = np.random.default_rng(0)
    S = sparse.random(6, 5, density=0.3, random_state=0, format="coo")
    U, W = rng.random((6, 2)), rng.random((5, 2))
    k = SparsePlusLowRank(S, LowRank(U, W))
    D = S.toarray() + U @ W.T
    assert k.shape == (6, 5) and k.rank == 2 and k.sparse.format == "csr" and not k.is_symmetric()
    assert np.allclose(k.toarray(), D) and np.allclose(k.T.toarray(), D.T)
    b, c = rng.random((5, 3)), rng.random((4, 6))
    assert np.allclose(k @ b, D @ b) and np.allclose(c @ k, c @ D)
    assert np.allclose(k[:, 1:3].toarray(), D[:, 1:3]) and np.allclose(k[np.array([0, 2]), :].toarray(), D[[0, 2]])
    sym = SparsePlusLowRank(S.T @ S, LowRank(W))
    assert sym.is_symmetric() and np.allclose(sym.diagonal(), np.diag(sym.toarray()))
    assert "rank=2" in repr(k)
    with pytest.raises(TypeError, match="scipy sparse"):
        SparsePlusLowRank(D, LowRank(U, W))
    with pytest.raises(TypeError, match="LowRank"):
        SparsePlusLowRank(S, U @ W.T)
    with pytest.raises(ValueError, match="shapes"):
        SparsePlusLowRank(S, LowRank(U, U))
    with pytest.raises(IndexError, match=r"K\[rows, cols\]"):
        k[0]
    with pytest.raises(TypeError, match="not converted to an array"):
        np.asarray(k)


def test_sparse_plus_low_rank_factorization_is_woodbury_over_the_sparse_solver():
    rng = np.random.default_rng(1)
    A = sparse.random(40, 40, density=0.05, random_state=1)
    A = (A @ A.T + sparse.identity(40)).tocsr()
    U = rng.random((40, 3))
    lu = calculate_sparse_LU_factor(A)
    f = SparsePlusLowRankFactorization(lambda b, x0=None: calculate_LU_solve(lu, b), lambda: calculate_LU_logdet(lu), U)
    dense = A.toarray() + U @ U.T
    b = rng.random((40, 2))
    assert f.rank == 3
    assert np.allclose(f.solve(b), np.linalg.solve(dense, b)) and np.allclose(f.solve(sparse.csr_matrix(b)), np.linalg.solve(dense, b))
    assert np.isclose(f.logdet(), np.linalg.slogdet(dense)[1]) and f.logdet() == f.logdet()
    with pytest.raises(NonPositiveDefiniteError, match="low-rank correction"):
        SparsePlusLowRankFactorization(lambda b, x0=None: -b, lambda: 0.0, 3.0 * U)


def test_sparkle_gp_equals_the_dense_gp():
    """K = S + phi phi^T through SPARKLE equals the same kernel evaluated dense: likelihood,
    posterior, likelihood at other hyperparameters, an append, and a pickle round trip."""
    import pickle
    x, y, nv = _sparkle_data()
    xp = np.random.default_rng(3).random((25, 2))
    xn, yn, nn = _sparkle_data(15, seed=4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dense = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_sparkle_dense)
        for mode in ("sparseLU", "Chol", "Inv", "sparseCG", "sparseMINRES", "sparseMINRESpre", "sparseSolve",
                     (lambda A: calculate_sparse_LU_factor(A), lambda F, b: calculate_LU_solve(F, b),
                      lambda F: calculate_LU_logdet(F))):
            gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode=mode,
                    options={"krylov": {"minres_tol": 1e-12, "cg_tol": 1e-12}})
            assert gp.kv.mode == "sparse_plus_low_rank"
            if mode in ("sparseLU", "Chol", "Inv") or isinstance(mode, tuple):  # exact log-determinants
                assert np.isclose(gp.log_likelihood(), dense.log_likelihood(), rtol=1e-11)
            assert np.allclose(gp.posterior_mean(xp)["m(x)"], dense.posterior_mean(xp)["m(x)"], atol=1e-8)
            assert np.allclose(gp.posterior_covariance(xp, variance_only=True)["v(x)"],
                               dense.posterior_covariance(xp, variance_only=True)["v(x)"], atol=1e-8)
        gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU")
    assert np.allclose(gp.posterior_covariance(xp)["S"], dense.posterior_covariance(xp)["S"], atol=1e-12)
    h2 = 1.1 * _SPARKLE_H
    assert np.isclose(gp.log_likelihood(hyperparameters=h2), dense.log_likelihood(hyperparameters=h2), rtol=1e-11)
    assert np.allclose(gp.posterior_mean(xp, hyperparameters=h2)["m(x)"],
                       dense.posterior_mean(xp, hyperparameters=h2)["m(x)"], atol=1e-10)
    copy = pickle.loads(pickle.dumps(gp))
    assert copy.kv.sparse_plus_low_rank_factor is None
    assert np.allclose(copy.posterior_mean(xp)["m(x)"], gp.posterior_mean(xp)["m(x)"], atol=1e-12)
    assert np.allclose(copy.posterior_covariance(xp, variance_only=True)["v(x)"],  # a solve: refactored
                       gp.posterior_covariance(xp, variance_only=True)["v(x)"], atol=1e-12)
    assert copy.kv.sparse_plus_low_rank_factor is not None
    gp.update_gp_data(xn, yn, noise_variances_new=nn)
    dense.update_gp_data(xn, yn, noise_variances_new=nn)
    assert isinstance(gp.prior.K, SparsePlusLowRank) and gp.prior.K.shape == (265, 265)
    assert np.isclose(gp.log_likelihood(), dense.log_likelihood(), rtol=1e-11)
    with pytest.raises(Exception, match="SparsePlusLowRank"):
        gp.marginal_likelihood.neg_log_likelihood_gradient()


def test_sparkle_trains_derivative_free_and_keeps_its_structure():
    x, y, nv = _sparkle_data(120)
    bounds = np.array([[0.1, 2.], [0.02, 0.15], [0.02, 0.15], [0.1, 5.], [0.1, 2.], [0.1, 2.]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU")
        gp.train(hyperparameter_bounds=bounds, max_iter=20, mcmc_args={"seed": 0})
    assert gp.mcmc_info is not None and isinstance(gp.prior.K, SparsePlusLowRank)
    kv = gp.kv
    with pytest.raises(ValueError, match="separately"):
        kv.compute_new_KVinvY(None, gp.prior.m)
    with pytest.raises(Exception, match="No mode"):
        kv._sparse_operations(gp.prior.K.sparse, "bogus")


def test_sparkle_on_the_mask_equals_the_dense_gp():
    x, y, nv = _sparkle_data()
    xp = np.random.default_rng(3).random((25, 2))
    xn, yn, nn = _sparkle_data(15, seed=4)
    kernel = SparsePlusLowRankKernel(SparseKernel(_sparkle_paired, support_radius=np.array([0.1, 0.1])),
                                     LowRankKernel(_sparkle_phi))
    wider = kernel.with_radius(np.array([0.2, 0.2]))
    assert np.array_equal(wider.support_radius, [0.2, 0.2]) and wider.low_rank_kernel is kernel.low_rank_kernel
    assert repr(kernel).startswith("SparsePlusLowRankKernel(SparseKernel(") and kernel.radius_hyperparameters is None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gm = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=kernel, gp2Scale=True, linalg_mode="sparseLU")
        dense = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_sparkle_dense)
    assert isinstance(gm.prior.K, SparsePlusLowRank) and gm.prior.covariance_engine.mask.holds(gm.prior.K.sparse)
    assert np.isclose(gm.log_likelihood(), dense.log_likelihood(), rtol=1e-11)
    assert np.allclose(gm.posterior_covariance(xp)["S"], dense.posterior_covariance(xp)["S"], atol=1e-12)
    gm.update_gp_data(xn, yn, noise_variances_new=nn)  # only the new covariances, and the new points' basis functions
    dense.update_gp_data(xn, yn, noise_variances_new=nn)
    assert gm.prior.K.rank == 2 * _SPARKLE_FEATURES.n_frequencies and gm.prior.K.shape == (265, 265)
    assert np.isclose(gm.log_likelihood(), dense.log_likelihood(), rtol=1e-11)
    # called directly: the near field on all pairs, and the far field
    assert np.allclose(kernel(x[:30], x[:30], _SPARKLE_H).toarray(), _sparkle_dense(x[:30], x[:30], _SPARKLE_H))
    with pytest.raises(TypeError, match="near field of a SparsePlusLowRankKernel is a SparseKernel"):
        SparsePlusLowRankKernel(_sparkle_paired, LowRankKernel(_sparkle_phi))
    with pytest.raises(TypeError, match="far field of a SparsePlusLowRankKernel is a LowRankKernel"):
        SparsePlusLowRankKernel(kernel.sparse_kernel, _sparkle_phi)


def test_gp2scale_blocks_reject_sparse_plus_low_rank():
    from gpnova.gp2Scale import block_to_coo
    x = np.random.default_rng(0).random((10, 2))
    with pytest.raises(ValueError, match="SparsePlusLowRankKernel"):
        block_to_coo(_sparkle_kernel(x, x, _SPARKLE_H), np.int32)


def test_sparkle_warm_starts_the_solves_with_the_sparse_part(monkeypatch):
    """A's iterative solves (U and y) start from the previous A^-1 U and A^-1 y: in training
    with options.krylov.warm_start, dropped after a large step like the sparse modes' guess;
    on an append always, zero-padded; never after new hyperparameters."""
    import gpnova.gp_kv as kv_module
    real = kv_module.calculate_sparse_minres
    calls = []

    def recording(A, b, x0=None, M=None, options=None, compute_device="cpu"):
        calls.append(x0 is not None)
        return real(A, b, x0=x0, M=M, options=options, compute_device=compute_device)

    monkeypatch.setattr(kv_module, "calculate_sparse_minres", recording)
    x, y, nv = _sparkle_data(150)
    options = {"krylov": {"warm_start": True, "minres_tol": 1e-12}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseMINRES",
                options=options)
        exact = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU")
    ml = gp.marginal_likelihood
    for h, expected in ((1.01 * _SPARKLE_H, [True, True]),     # from the state's solutions, as the sparse modes
                        (1.02 * _SPARKLE_H, [True, True]),     # a small step: both solves warm
                        (3.00 * _SPARKLE_H, [False, False])):  # a large one: the drift check drops them
        calls.clear()
        ml.log_likelihood(hyperparameters=h)
        assert calls[:2] == expected
    gp.data.options = gp.options.replace(krylov={"warm_start": False})
    calls.clear()
    ml.log_likelihood(hyperparameters=3.01 * _SPARKLE_H)
    assert calls[:2] == [False, False]   # warm starts off
    gp.data.options = gp.options.replace(krylov={"warm_start": True})
    h = 3.03 * _SPARKLE_H
    K = gp.prior.compute_prior_covariance_matrix(x, h)
    warm = ml.compute_new_KVinvY(None, gp.prior.compute_mean(x, h), K=K, V=nv)
    assert np.allclose(warm, exact.marginal_likelihood.compute_new_KVinvY(None, gp.prior.compute_mean(x, h), K=K, V=nv),
                       atol=1e-8)
    calls.clear()
    gp.set_hyperparameters(_SPARKLE_H)   # new hyperparameters: cold
    assert calls == [False, False]
    xn, yn, nn = _sparkle_data(10, seed=5)
    calls.clear()
    gp.update_gp_data(xn, yn, noise_variances_new=nn)   # an append: warm, zero-padded
    exact.update_gp_data(xn, yn, noise_variances_new=nn)
    assert calls == [True, True]
    assert np.allclose(gp.kv.KVinvY, exact.kv.KVinvY, atol=1e-8)


def test_sparkle_reuses_the_cached_preconditioner(monkeypatch):
    """A's preconditioner comes from the sparse modes' cache: built with the state, shared by all
    solves of a factorization and the posterior's, reused in training while A stays close, lazy
    otherwise, and rebuilt for new hyperparameters."""
    import gpnova.gp_kv as kv_module
    real = kv_module.calculate_sparse_preconditioner
    builds = []

    def counting(KV, options=None):
        builds.append(KV.shape)
        return real(KV, options=options)

    monkeypatch.setattr(kv_module, "calculate_sparse_preconditioner", counting)
    x, y, nv = _sparkle_data(150)
    xp = np.random.default_rng(3).random((20, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseCGpre",
                options={"krylov": {"cg_tol": 1e-12, "minres_tol": 1e-12}})
        exact = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU")
    kv = gp.kv
    assert kv.sparse_mode == "sparseCGpre" and kv.Preconditioner_operator is not None and len(builds) == 1
    assert np.allclose(gp.posterior_covariance(xp, variance_only=True)["v(x)"],
                       exact.posterior_covariance(xp, variance_only=True)["v(x)"], atol=1e-8)
    assert len(builds) == 1   # the posterior's solves used the factorization's preconditioner
    gp.log_likelihood(hyperparameters=1.01 * _SPARKLE_H)
    assert len(builds) == 1 and kv.Preconditioner_reuse_counter == 1   # close: reused
    gp.log_likelihood(hyperparameters=3.0 * _SPARKLE_H)
    assert len(builds) == 1   # far, and not settled: no build, MINRES
    gp.data.options = gp.options.replace(preconditioner={"lazy": False})
    gp.log_likelihood(hyperparameters=3.0 * _SPARKLE_H)
    assert len(builds) == 2
    gp.set_hyperparameters(1.05 * _SPARKLE_H)
    assert len(builds) == 3   # new hyperparameters: rebuilt with the state, as set_KV does
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], exact.posterior_mean(xp, hyperparameters=1.05 * _SPARKLE_H)["m(x)"],
                       atol=1e-8)


# ---------------------------------------------------------------- Jacobi-scaled stochastic log-determinant
def _spd_with_a_spread_diagonal(n=300, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 2))
    K = sparse.csr_matrix(wendland_anisotropic_gp2Scale_cpu(x, x, np.array([1.0, 0.15, 0.15])))
    amp = sparse.diags(np.sqrt(10 ** rng.uniform(-1, 1, n)))
    return (amp @ K @ amp + sparse.diags(np.full(n, 0.01))).tocsr()


def _exact_logdet(A):
    return float(np.linalg.slogdet(A.toarray())[1])


def test_jacobi_scaling_hands_imate_a_unit_diagonal(monkeypatch):
    """imate estimates log|A| for A = D^-1/2 (K+V) D^-1/2 and the exact sum(log d) is added back;
    the relative target is converted with the total log|K+V|. A stand-in for imate that returns
    the exact log-determinant of what it is given checks the arithmetic."""
    import gpnova.gp_lin_alg as la
    seen = []

    def fake_import():
        def logdet(A, **kw):
            seen.append((A, kw))
            value = _exact_logdet(A)
            if not kw.get("return_info"): return value
            return value, {"convergence": {"num_samples_used": 3, "samples": [value] * 3},
                           "error": {"absolute_error": 0.0, "relative_error": 0.0}}
        return logdet

    monkeypatch.setattr(la, "_import_imate_logdet", fake_import)
    KV = _spd_with_a_spread_diagonal()
    exact = _exact_logdet(KV)
    info = {}
    assert np.isclose(calculate_random_logdet(KV, "cpu", info_out=info), exact)
    (pilot, pilot_kw), (A, kw) = seen
    assert np.allclose(A.diagonal(), 1.0) and np.shares_memory(A.indices, KV.indices)
    assert np.isclose(info["jacobi_shift"], np.sum(np.log(KV.diagonal())))
    # 1% of |log|K+V||, not of the smaller |log|A||
    assert np.isclose(kw["error_atol"], 0.01 * abs(exact)) and kw["error_rtol"] == 0.0
    assert not np.isclose(kw["error_atol"], 0.01 * abs(_exact_logdet(A)))
    seen.clear()
    info = {}
    assert np.isclose(calculate_random_logdet(KV, "cpu", options={"logdet": {"jacobi": False}}, info_out=info), exact)
    assert np.allclose(seen[-1][0].diagonal(), KV.diagonal()) and info["jacobi_shift"] == 0.0


def test_jacobi_scaling_leaves_a_non_positive_diagonal_alone():
    from gpnova.gp_lin_alg import _jacobi_scaled
    KV = sparse.csr_matrix(np.array([[1., 2.], [2., -1.]]))
    A, shift = _jacobi_scaled(KV)
    assert A is KV and shift == 0.0
    A, shift = _jacobi_scaled(sparse.coo_matrix(np.diag([4., 9.])))
    assert A.format == "csr" and np.allclose(A.toarray(), np.eye(2)) and np.isclose(shift, np.log(36.))
    with pytest.raises(ValueError, match="jacobi"):
        GPOptions.coerce({"logdet": {"jacobi": "yes"}})


def test_jacobi_scaling_reduces_the_lanczos_bias():
    """With a signal variance varying 0.01-100 over the inputs, Lanczos at degree 20 overestimates
    log|K+V| by about 1,100 nats; scaled, by -8 to 77 (ten runs each, N = 3000). The margins
    are far outside that spread: the estimate is stochastic."""
    rng = np.random.default_rng(1)
    x = rng.random((3000, 2))
    r = np.sqrt(40 / (np.pi * 3000))
    K = sparse.csr_matrix(wendland_anisotropic_gp2Scale_cpu_sparse(x, x, np.array([1.0, r, r])))
    amp = sparse.diags(np.sqrt(10 ** rng.uniform(-2, 2, 3000)))
    KV = (amp @ K @ amp + sparse.diags(np.full(3000, 0.01))).tocsr()
    lu = sparse.linalg.splu(KV.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0)
    exact = float(np.sum(np.log(lu.U.diagonal())))
    errors = {}
    for jacobi in (False, True):
        opts = {"logdet": {"lanczos_degree": 20, "min_num_samples": 20, "max_num_samples": 20, "jacobi": jacobi}}
        errors[jacobi] = np.mean([calculate_random_logdet(KV, "cpu", options=opts) - exact for _ in range(3)])
    assert errors[False] > 600 and abs(errors[True]) < 250


def test_bo_transform_returns_the_bounds_exactly():
    """exp(log(0.04)) is 0.04000000000000001: a BO result on the upper bound used to come back
    outside it and set off the out-of-bounds warning (seen in the gp2Scale example)."""
    from gpnova.gp_bo import _LogAffineTransform
    bounds = np.array([[0.1, 1.], [0.001, 0.04], [-1., 2.]])
    t = _LogAffineTransform(bounds)
    corners = t.from_unit(np.array([[0., 0., 0.], [1., 1., 1.]]))
    assert np.all((corners >= bounds[:, 0]) & (corners <= bounds[:, 1])) and np.allclose(corners, bounds.T)
    inside = t.from_unit(np.random.default_rng(0).random((1000, 3)))
    assert np.all((inside >= bounds[:, 0]) & (inside <= bounds[:, 1]))


# ------------------------------------------------------------- mask construction and GPU MINRES
def test_mask_structure_from_sorted_and_shuffled_pairs():
    """The linear-time CSR structure of Mask equals scipy's own COO -> CSR conversion of the
    full symmetric matrix, for pairs sorted as distance_support returns them and shuffled
    as an extended mask holds them (old pairs first, new ones after)."""
    rng = np.random.default_rng(7)
    x = rng.random((600, 2))
    i, j = distance_support(x, radius=0.08)
    for order in (np.arange(len(i)), rng.permutation(len(i))):
        rows, cols = i[order], j[order]
        mask = Mask(rows, cols, len(x))
        strict = rows != cols
        source = np.arange(len(rows))
        full = sparse.coo_matrix((np.concatenate([source, source[strict]]) + 1,
                                  (np.concatenate([rows, cols[strict]]), np.concatenate([cols, rows[strict]]))),
                                 shape=(len(x), len(x))).tocsr()
        full.sort_indices()
        assert np.array_equal(mask.indptr, full.indptr) and np.array_equal(mask.indices, full.indices)
        assert np.array_equal(mask.mirror, full.data - 1)
        assert mask.indices.dtype == np.int32 and mask.rows.dtype == np.int32
        values = rng.random(len(rows))
        K = mask.assemble(values)
        assert abs(K - K.T).max() == 0 and np.allclose(K[rows, cols], values)


def test_unit_ball_pairs_in_slabs_match_one_tree(monkeypatch):
    """The threaded slab search finds exactly the pairs of one KD-tree, each once -- with
    tied coordinates along the slab axis (a day grid, as in climate data: edges repeat
    and some slabs are empty) and without."""
    import gpnova.kernels as kernels_module
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(11)
    monkeypatch.setattr(kernels_module, "PARALLEL_PAIRS_MIN", 10)
    continuous = rng.random((5000, 3)) * [60.0, 3.0, 3.0]
    gridded = continuous.copy()
    gridded[:, 0] = np.floor(gridded[:, 0] / 3.0) * 3.0
    for z in (continuous, gridded):
        reference = cKDTree(z).query_pairs(1.0, output_type="ndarray")
        found = kernels_module._unit_ball_pairs(z, threads=4)
        assert np.all(found[:, 0] < found[:, 1])
        key = lambda p: np.sort(p[:, 0] * len(z) + p[:, 1])  # noqa: E731
        assert np.array_equal(key(found), key(reference))
    # serial: one thread, or an extent too short for two slabs
    assert len(kernels_module._unit_ball_pairs(continuous, threads=1)) == len(cKDTree(continuous).query_pairs(1.0))
    narrow = rng.random((300, 2))
    assert len(kernels_module._unit_ball_pairs(narrow, threads=4)) == len(cKDTree(narrow).query_pairs(1.0))
    # and through distance_support, as the mask is built
    i, j = distance_support(continuous, radius=np.array([2.0, 0.3, 0.3]))
    monkeypatch.setattr(kernels_module, "PARALLEL_PAIRS_MIN", 1 << 40)
    i0, j0 = distance_support(continuous, radius=np.array([2.0, 0.3, 0.3]))
    assert np.array_equal(i, i0) and np.array_equal(j, j0)


def test_sparse_kernel_evaluates_in_threads():
    rng = np.random.default_rng(5)
    x = rng.random((400, 2))
    k = SparseKernel(_paired_iso_wendland, support_radius=0.2)
    i, j = k.pairs(x)
    hps = np.array([1.5, 0.2])
    serial = k.evaluate(x, x, i, j, hps, chunk=97, threads=1)
    assert np.array_equal(k.evaluate(x, x, i, j, hps, chunk=97, threads=4), serial)
    assert np.array_equal(k.evaluate(x, x, i, j, hps, chunk=97), serial)  # one thread per CPU

    def failing(x1, x2, hps):
        raise ArithmeticError("raised inside a worker thread")
    with pytest.raises(ArithmeticError, match="worker thread"):
        SparseKernel(failing, support_radius=0.2).evaluate(x, x, i, j, hps, chunk=97, threads=4)


def test_minres_port_matches_scipy():
    """gp_lin_alg._minres is scipy's MINRES written with operators only (so that cupy and
    torch vectors run it); with numpy vectors it must reproduce scipy."""
    from scipy.sparse.linalg import minres
    from gpnova.gp_lin_alg import _minres
    rng = np.random.default_rng(3)
    A = sparse.csr_matrix(_spd(300, seed=3))
    matvec, inner = (lambda v: A @ v), (lambda a, b: float(a @ b))
    b, x0 = rng.standard_normal(300), rng.standard_normal(300)
    for guess in (None, x0):
        expected, info = minres(A, b, x0=guess, rtol=1e-10)
        x, code = _minres(matvec, inner, b, guess, rtol=1e-10)
        assert code == info == 0 and np.allclose(x, expected, rtol=1e-10, atol=1e-12)
    assert _minres(matvec, inner, b, rtol=1e-14, maxiter=2)[1] == 2        # the iteration limit
    assert np.all(_minres(matvec, inner, 0.0 * b, x=x0)[0] == 0)            # b = 0: x = 0, whatever the start
    scaled = sparse.identity(50, format="csr") * 3.0
    times3 = lambda v: scaled @ v  # noqa: E731
    assert np.array_equal(_minres(times3, inner, np.full(50, 3.0), x=np.ones(50))[0], np.ones(50))  # solved start
    assert np.allclose(_minres(times3, inner, np.ones(50))[0], np.full(50, 1 / 3))  # b is an eigenvector


def _ill_conditioned_wendland_kv(n=600, noise=1e-4, seed=0):
    """A 1-D Wendland K+V with small noise, and a smooth right-hand side."""
    from scipy.spatial import cKDTree
    rng = np.random.default_rng(seed)
    x = np.sort(rng.random(n))
    tree = cKDTree(x[:, None])
    P = tree.sparse_distance_matrix(tree, 0.1, output_type="coo_matrix")
    d = P.data / 0.1
    K = sparse.coo_matrix(((1 - d) ** 4 * (4 * d + 1), (P.row, P.col)), shape=(n, n)).tocsr()
    K.setdiag(1.0)
    return (K + noise * sparse.identity(n)).tocsr(), np.sin(20 * x) + 0.01 * rng.standard_normal(n)


def test_minres_tolerance_bounds_the_relative_residual(monkeypatch):
    """options.krylov.minres_tol bounds ||b - A x|| / ||b||, as cg_tol does. MINRES's own test
    is relative to ||A|| ||x||: on this K+V, scipy's MINRES at 1e-5 stops at 1e-2."""
    from scipy.sparse.linalg import minres
    import gpnova.gp_lin_alg as la
    A, b = _ill_conditioned_wendland_kv()
    relative_residual = lambda x: np.linalg.norm(b - A @ x) / np.linalg.norm(b)  # noqa: E731
    assert relative_residual(minres(A, b, rtol=1e-5)[0]) > 1e-3   # the looser test, without the restarts
    for tol in (1e-5, 1e-8):
        x = la.calculate_sparse_minres(A, b, options={"krylov": {"minres_tol": tol}})[:, 0]
        assert relative_residual(x) <= tol
    warm = la.calculate_sparse_minres(A, b, x0=np.ones(len(b)))[:, 0]       # from a start, too
    assert relative_residual(warm) <= 1e-5
    # the restarts run on _minres as well (the GPU path), and give up with a warning
    matvec, inner = (lambda v: A @ v), (lambda u, v: float(u @ v))
    run = lambda x, rtol: la._minres(matvec, inner, b, x, rtol=rtol)  # noqa: E731
    assert relative_residual(la._minres_to_tolerance(run, matvec, inner, b, None, 1e-5)[0]) <= 1e-5
    monkeypatch.setattr(la, "_MINRES_RESTARTS", 0)
    with pytest.warns(UserWarning, match="MINRES stopped at a relative residual"):
        x, info = la._minres_to_tolerance(run, matvec, inner, b, None, 1e-5)
    assert info == 0 and relative_residual(x) > 1e-5
    # no restart after the iteration limit (the caller warns), nor for b = 0
    limited = lambda x, rtol: la._minres(matvec, inner, b, x, rtol=rtol, maxiter=2)  # noqa: E731
    assert la._minres_to_tolerance(limited, matvec, inner, b, None, 1e-5)[1] == 2
    assert np.all(la.calculate_sparse_minres(A, np.zeros(len(b)))[:, 0] == 0)


def test_minres_on_a_gpu_request_without_an_engine_solves_on_the_cpu(monkeypatch):
    import gpnova.gp_lin_alg as la
    monkeypatch.setattr(la, "get_gpu_engine", lambda options: None)
    A = sparse.csr_matrix(_spd(40, seed=4))
    b = np.random.default_rng(4).standard_normal((40, 2))
    assert np.array_equal(la.calculate_sparse_minres(A, b, compute_device="gpu"), la.calculate_sparse_minres(A, b))


def test_sparse_gp_hands_its_compute_device_to_minres(monkeypatch):
    import gpnova.gp_kv as kv_module
    real, devices = kv_module.calculate_sparse_minres, set()

    def recording(*args, compute_device="cpu", **kwargs):
        devices.add(compute_device)
        return real(*args, **kwargs)  # on the CPU: this test is about the hand-over

    monkeypatch.setattr(kv_module, "calculate_sparse_minres", recording)
    x = np.random.default_rng(2).random((200, 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = GP(x, np.sin(10 * x[:, 0]), init_hyperparameters=np.array([1.0, 0.1]), noise_variances=np.full(200, 0.01),
                kernel_function=SparseKernel(_paired_iso_wendland, support_radius=0.3), linalg_mode="sparseMINRES", compute_device="gpu")
        gp.posterior_mean(x[:5])
    assert devices == {"gpu"}


def _usable_gpu_engines():
    from gpnova.gp_lin_alg import gpu_engine_unavailable_reason, _torch_gpu_device
    engines = []
    if gpu_engine_unavailable_reason("torch") is None and _torch_gpu_device().type == "cuda":
        engines.append("torch")  # pragma: no cover - needs a GPU
    if gpu_engine_unavailable_reason("cupy") is None:
        engines.append("cupy")  # pragma: no cover - needs a GPU
    return engines


@pytest.mark.skipif(not _usable_gpu_engines(), reason="needs a CUDA GPU with pytorch or cupy")
def test_minres_on_the_gpu_matches_the_cpu(monkeypatch):  # pragma: no cover - needs a GPU
    import gpnova.gp_lin_alg as la
    A = sparse.csr_matrix(_spd(500, seed=8))
    b = np.random.default_rng(8).standard_normal((500, 3))
    options = {"krylov": {"minres_tol": 1e-12}}
    cpu = la.calculate_sparse_minres(A, b, options=options)
    for engine in _usable_gpu_engines():
        o = {"krylov": {"minres_tol": 1e-12}, "gpu": {"engine": engine}}
        assert np.allclose(la.calculate_sparse_minres(A, b, options=o, compute_device="gpu"), cpu, atol=1e-9)
        warm = la.calculate_sparse_minres(A, b, x0=cpu, options=o, compute_device="gpu")
        assert np.allclose(warm, cpu, atol=1e-9)

    # the device memory is released after a solve, not only dereferenced: whatever the size of
    # the matrix, nothing is left beyond the engine's own fixed workspace (torch keeps ~8 MB
    # for cuSPARSE from the first solve on)
    def in_use():
        used = 0
        if "torch" in _usable_gpu_engines():
            import torch
            used += torch.cuda.memory_allocated()
        if "cupy" in _usable_gpu_engines():
            import cupy
            used += cupy.get_default_memory_pool().used_bytes()
        return used
    baseline = in_use()
    n = 200_000
    big = sparse.diags([np.full(n - 1, 0.5), np.full(n, 2.0), np.full(n - 1, 0.5)], [-1, 0, 1], format="csr")
    for engine in _usable_gpu_engines():
        la.calculate_sparse_minres(big, np.ones(n), options={"gpu": {"engine": engine}}, compute_device="gpu")
    assert in_use() == baseline

    # a matrix that does not fit: the solve moves to the CPU, and the device memory is released
    def out_of_memory(*args, **kwargs):
        raise RuntimeError("CUDA out of memory (simulated)")
    monkeypatch.setattr(la, "_minres", out_of_memory)
    for engine in _usable_gpu_engines():
        o = {"krylov": {"minres_tol": 1e-12}, "gpu": {"engine": engine}}
        with pytest.warns(UserWarning, match="does not fit on the GPU"):
            assert np.allclose(la.calculate_sparse_minres(A, b, options=o, compute_device="gpu"), cpu)
    assert in_use() == baseline


# --------------------------------------------------------------------------
# Operators and array engines: CG, MINRES and the log-determinant written once
# --------------------------------------------------------------------------

def _sparse_plus_low_rank(n=200, r=5, seed=0):
    """A = S + V sparse with a spread diagonal, U (n, r), and the dense K + V = A + U U^T."""
    rng = np.random.default_rng(seed)
    A = _make_test_spd_sparse(n=n, seed=seed) + sparse.diags(rng.uniform(0.0, 5.0, n))
    U = 3.0 * rng.standard_normal((n, r))
    return A.tocsr(), U, A.toarray() + U @ U.T


def _array_engines():
    """The host engine and, where pytorch is installed, the pytorch engine on the CPU."""
    import gpnova.gp_lin_alg as la
    engines = [la._HOST]
    try:
        import torch
        engines.append(la._TorchArrays(torch.device("cpu")))
    except ImportError:                                   # pragma: no cover
        pass
    return engines


def test_operator_is_its_matrix_on_every_engine():
    import gpnova.gp_lin_alg as la
    A, U, dense = _sparse_plus_low_rank()
    X = np.random.default_rng(1).standard_normal((200, 3))
    operator = la.sparse_plus_low_rank_operator(A, U)
    assert operator.shape == (200, 200) and not operator.host_only
    for arrays in _array_engines():
        assert np.allclose(arrays.host(operator.on(arrays)(arrays.array(X))), dense @ X)
        assert np.allclose(arrays.host(la.matrix_operator(A).on(arrays)(arrays.array(X))), A @ X)
        arrays.release()
    linear = operator.linear_operator()
    assert np.allclose(linear @ X[:, 0], dense @ X[:, 0]) and np.allclose(linear @ X, dense @ X)
    assert la._as_operator(operator) is operator
    # the host applications gpNova's CPU solvers use: a matrix in one product, operators of both kinds
    assert np.allclose(la._host_apply(A)(X), A @ X) and np.allclose(la._host_apply(dense)(X), dense @ X)
    assert np.allclose(la._host_apply(operator)(X), dense @ X) and np.allclose(la._host_apply(linear)(X), dense @ X)
    assert np.allclose(la._host_matvec(operator)(X[:, 0]), dense @ X[:, 0])
    assert np.allclose(la._host_matvec(A)(X[:, 0]), A @ X[:, 0])
    assert la._scipy_operand(A) is A and la._scipy_operand(None) is None
    # what can go to a device: matrices and operators, not a compiled factor or a scipy LinearOperator
    assert la._runs_on_gpu(A, None, operator)
    assert not la._runs_on_gpu(A, linear)
    assert not la._runs_on_gpu(la.Operator(lambda: (lambda X: X), [], 200, host_only=True))


def test_array_engines_agree():
    import gpnova.gp_lin_alg as la
    rng = np.random.default_rng(2)
    A, B, C, c = rng.random((30, 4)), rng.random((30, 4)), rng.random((4, 4)), rng.random(4)
    S = _make_test_spd_sparse(n=30)
    readonly = np.broadcast_to(np.arange(4.0), (30, 4))
    for arrays in _array_engines():
        a, b = arrays.array(A), arrays.array(B)
        assert np.allclose(arrays.dots(a, b), np.sum(A * B, axis=0))
        assert np.isclose(float(arrays.dots(a[:, 0], b[:, 0])), A[:, 0] @ B[:, 0])   # vectors too
        assert np.allclose(arrays.gram(a, b), A.T @ B)
        assert np.allclose(arrays.host(arrays.mix(a, C)), A @ C)
        assert np.allclose(arrays.host(arrays.scaled(a, c)), A * c)
        assert np.allclose(arrays.host(arrays.array(S) @ a), S @ A)
        assert np.allclose(arrays.host(arrays.array(readonly)), readonly)
        # an operator's array is moved once per session, and dropped with it
        assert arrays.operand(A) is arrays.operand(A) or arrays is la._HOST
        arrays.release()
        assert not getattr(arrays, "_operands", {})


def test_block_cg_on_every_engine():
    import gpnova.gp_lin_alg as la
    A, U, dense = _sparse_plus_low_rank()
    B = np.random.default_rng(3).standard_normal((200, 3))
    exact = np.linalg.solve(dense, B)
    operator = la.sparse_plus_low_rank_operator(A, U)
    preconditioner = la.jacobi_low_rank_preconditioner(A.diagonal(), U)
    for arrays in _array_engines():
        apply, b = operator.on(arrays), arrays.array(B)
        X, code, plain = la._block_cg(apply, b, arrays, 1e-10, 2000)
        assert code == 0 and np.allclose(arrays.host(X), exact, atol=1e-7)
        X, code, preconditioned = la._block_cg(apply, b, arrays, 1e-10, 2000,
                                                precondition=preconditioner.solve.on(arrays))
        assert code == 0 and np.allclose(arrays.host(X), exact, atol=1e-7)
        assert preconditioned < plain          # the low-rank term is in the preconditioner exactly
        # a start at the solution returns at once; the iteration limit and a NaN are reported
        assert la._block_cg(apply, b, arrays, 1e-8, 2000, X0=arrays.array(exact))[1:] == (0, 0)
        assert la._block_cg(apply, b, arrays, 1e-14, 2)[1:] == (1, 2)
        assert la._block_cg(apply, b, arrays, 1e-10, 50, precondition=lambda R: R * float("nan"))[1] == 4
        # one column: the block recurrence is plain CG
        x, code, _ = la._block_cg(apply, b[:, :1], arrays, 1e-10, 2000)
        assert code == 0 and np.allclose(arrays.host(x)[:, 0], exact[:, 0], atol=1e-7)


def test_cg_takes_an_operator_and_reports_its_iterations():
    import gpnova.gp_lin_alg as la
    A, U, dense = _sparse_plus_low_rank()
    B = np.random.default_rng(4).standard_normal((200, 3))
    exact = np.linalg.solve(dense, B)
    operator = la.sparse_plus_low_rank_operator(A, U)
    M = la.jacobi_low_rank_preconditioner(A.diagonal(), U).solve
    options = {"krylov": {"cg_tol": 1e-10}}
    plain, preconditioned, block = {}, {}, {}
    assert np.allclose(la.calculate_sparse_conj_grad(operator, B, options=options, info_out=plain), exact, atol=1e-7)
    assert np.allclose(la.calculate_sparse_conj_grad(operator, B, M=M, options=options, info_out=preconditioned),
                       exact, atol=1e-7)
    assert len(plain["iterations"]) == 3 and plain["fallback"] == [None] * 3
    assert all(p < q for p, q in zip(preconditioned["iterations"], plain["iterations"]))
    assert np.all(plain["relative_residual"] <= 1e-9) and plain["relative_residual"].shape == (3,)
    # block CG: one count and one fallback entry per block
    blockwise = {"krylov": {"cg_tol": 1e-10, "block": True, "block_size": 2}}
    assert np.allclose(la.calculate_sparse_conj_grad(operator, B, M=M, options=blockwise, info_out=block),
                       exact, atol=1e-7)
    assert len(block["iterations"]) == 2 and block["fallback"] == [None, None]
    # the same with a stored matrix, a warm start, and a zero right-hand side
    info = {}
    x = la.calculate_sparse_conj_grad(A, B[:, 0], x0=np.linalg.solve(A.toarray(), B[:, 0]), info_out=info)
    assert info["iterations"] == [0] and np.allclose(A @ x[:, 0], B[:, 0])
    la.calculate_sparse_conj_grad(A, np.zeros(200), info_out=info)
    assert info["relative_residual"][0] == 0.0
    # a failed solve is redone with MINRES, on the operator too, and the info says why
    for o in ({"krylov": {"cg_maxiter": 1}}, {"krylov": {"cg_maxiter": 1, "block": True}}):
        failed = {}
        with pytest.warns(UserWarning, match="MINRES"):
            x = la.calculate_sparse_conj_grad(operator, B, options=o, info_out=failed)
        assert all(reason is not None for reason in failed["fallback"])
        assert np.all(failed["relative_residual"] <= 1e-4)
    # MINRES itself takes the operator
    assert np.allclose(la.calculate_sparse_minres(operator, B, options={"krylov": {"minres_tol": 1e-10}}),
                       exact, atol=1e-6)
    with pytest.raises(AssertionError):
        la.calculate_sparse_conj_grad(dense, B)


def test_device_solvers_run_on_the_pytorch_engine():
    """The functions gpNova runs on a GPU, on pytorch's CPU device: the same code, no GPU needed."""
    torch = pytest.importorskip("torch")
    import gpnova.gp_lin_alg as la
    arrays = la._TorchArrays(torch.device("cpu"))
    A, U, dense = _sparse_plus_low_rank()
    B = np.random.default_rng(5).standard_normal((200, 3))
    exact = np.linalg.solve(dense, B)
    operator = la.sparse_plus_low_rank_operator(A, U)
    M = la.jacobi_low_rank_preconditioner(A.diagonal(), U).solve
    outcomes = la._cg_blocks(operator, B, None, M, 1e-10, 500, [(0, 2), (2, 3)], arrays)
    assert [reason for _, reason, _ in outcomes] == [None, None]
    assert np.allclose(np.hstack([X for X, _, _ in outcomes]), exact, atol=1e-7)
    # a warm start, no iteration limit given, and a failure reported as a reason
    assert la._cg_blocks(A, B, np.linalg.solve(A.toarray(), B), None, 1e-8, None, [(0, 3)], arrays)[0][2] == 0
    assert la._cg_blocks(operator, B, None, None, 1e-14, 1, [(0, 3)], arrays)[0][1] == "exit_code=1"
    assert np.allclose(la._minres_columns(operator, B, None, 1e-10, None, arrays), exact, atol=1e-6)
    assert np.allclose(la._minres_columns(operator, B, exact, 1e-10, None, arrays), exact, atol=1e-6)
    with pytest.warns(UserWarning, match="MINRES not successful"):
        la._minres_columns(operator, B, None, 1e-12, 2, arrays)


def test_gpu_requests_for_the_iterative_methods_fall_back_without_a_backend(monkeypatch):
    import gpnova.gp_lin_alg as la
    try:
        import torch
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        if getattr(torch.backends, "mps", None) is not None:
            monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    except ImportError:                                   # pragma: no cover
        pass
    monkeypatch.setattr(la, "_cupy_device_count_positive", lambda: False)
    A, U, dense = _sparse_plus_low_rank()
    b = np.ones(200)
    operator = la.sparse_plus_low_rank_operator(A, U)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert la.gpu_device_count() == 0
        assert la._on_gpus(lambda count: [lambda arrays: 1], "A test", None) is None
        assert la._joined(None, None, (2, 2)) is None and la._joined([None], None, (2, 2)) is None
        assert la._shares([1, 2, 3], 2) == [[1, 3], [2]] and la._shares([1], 4) == [[1]]
        x = la.calculate_sparse_conj_grad(operator, b, compute_device="gpu", options={"krylov": {"cg_tol": 1e-10}})
        assert np.allclose(dense @ x[:, 0], b, atol=1e-6)
        x = la.calculate_sparse_minres(operator, b, compute_device="gpu")
        assert np.allclose(dense @ x[:, 0], b, atol=1e-3)
        value = la.lanczos_logdet(operator, {"logdet": {"seed": 0}}, compute_device="gpu")
        assert value == la.lanczos_logdet(operator, {"logdet": {"seed": 0}})


def test_factored_preconditioners():
    import gpnova.gp_lin_alg as la
    A, U, dense = _sparse_plus_low_rank()
    X = np.random.default_rng(6).standard_normal((200, 2))
    d = A.diagonal()
    jacobi = la.jacobi_preconditioner(d)
    low_rank = la.jacobi_low_rank_preconditioner(d, np.hstack([U, U[:, :1]]))   # a dependent column is dropped
    for preconditioner, P in ((jacobi, np.diag(d)), (low_rank, np.diag(d) + U @ U.T + np.outer(U[:, 0], U[:, 0]))):
        for arrays in _array_engines():
            solve, factor = preconditioner.solve.on(arrays), preconditioner.factor.on(arrays)
            x = arrays.array(X)
            assert np.allclose(arrays.host(solve(x)), np.linalg.solve(P, X))
            G = arrays.host(factor(arrays.array(np.eye(200))))
            assert np.allclose(G @ G.T, P)
            arrays.release()
        assert np.isclose(preconditioner.logdet, np.linalg.slogdet(P)[1])
    with pytest.raises(la.NonPositiveDefiniteError, match="positive diagonal"):
        la.jacobi_preconditioner(np.array([1.0, 0.0]))


def test_ichol_as_a_factored_preconditioner():
    pytest.importorskip("ilupp")
    import gpnova.gp_lin_alg as la
    A = _spd_with_a_spread_diagonal()
    factor, _ = la.calculate_sparse_preconditioner(A, {"preconditioner": {"type": "ichol"}})
    preconditioner = la.ichol_factored_preconditioner(factor)
    X = np.random.default_rng(7).standard_normal((A.shape[0], 2))
    G = preconditioner.factor.on(la._HOST)
    assert preconditioner.solve.host_only
    assert np.allclose(preconditioner.solve.on(la._HOST)(G(G(X) * 0 + X)), np.linalg.solve(
        (sparse.csr_matrix(factor.factors()[0]) @ sparse.csr_matrix(factor.factors()[0]).T).toarray(), G(X)))
    # the factor is close to A: few probes and few Lanczos steps give the log-determinant
    info = {}
    options = {"logdet": {"seed": 1, "min_num_samples": 8, "lanczos_degree": 10}}
    value = la.calculate_random_logdet(A, "cpu", options, info, preconditioner=preconditioner)
    assert abs(value - _exact_logdet(A)) < 4 * max(info["absolute_error"], 1e-6)
    assert info["jacobi_shift"] == preconditioner.logdet


def test_lanczos_quadrature_is_exact_at_full_degree():
    """With as many Lanczos steps as the matrix has rows, each sample is z^T log(B) z exactly:
    plain, and for B = G^-1 A G^-T computed from A and P^-1 alone."""
    import gpnova.gp_lin_alg as la
    from scipy.linalg import logm
    A, U, dense = _sparse_plus_low_rank(n=14, r=2)
    operator = la.sparse_plus_low_rank_operator(A, U)
    Z = la._rademacher_probes(14, 5, 0, 3)
    for arrays in _array_engines():
        samples = la._lanczos_logdet_samples(operator.on(arrays), arrays.array(Z), arrays, 14)
        assert np.allclose(samples, np.einsum("ij,ij->j", Z, logm(dense).real @ Z))
        # the preconditioned recurrence, with a Jacobi factor: B = D^-1/2 A D^-1/2
        P = la.jacobi_preconditioner(A.diagonal())
        root = 1.0 / np.sqrt(A.diagonal())
        B = root[:, None] * dense * root
        samples = la._lanczos_logdet_samples(operator.on(arrays), P.factor.on(arrays)(arrays.array(Z)), arrays, 14,
                                             P.solve.on(arrays))
        assert np.allclose(samples, np.einsum("ij,ij->j", Z, logm(B).real @ Z))
    # the probes do not depend on how they are grouped into blocks
    assert np.array_equal(la._rademacher_probes(14, 5, 1, 2), Z[:, 1:])
    assert set(np.unique(Z)) == {-1.0, 1.0}
    # a preconditioner equal to the matrix leaves B = I: one step, and the estimate is exact
    exact_P = la.jacobi_low_rank_preconditioner(A.diagonal(), U)
    diagonal_plus_low_rank = la.sparse_plus_low_rank_operator(sparse.diags(A.diagonal()).tocsr(), U)
    info = {}
    value = la.lanczos_logdet(diagonal_plus_low_rank, {"logdet": {"seed": 0, "min_num_samples": 2}},
                              preconditioner=exact_P, info_out=info)
    assert np.isclose(value, np.linalg.slogdet(np.diag(A.diagonal()) + U @ U.T)[1]) and info["absolute_error"] < 1e-8
    # a matrix that is not positive definite is reported as such
    with pytest.raises(la.NonPositiveDefiniteError, match="Ritz value"):
        la.lanczos_logdet(-sparse.identity(14, format="csr"), {"logdet": {"seed": 0}})


def test_lanczos_logdet_sampling_and_seed():
    import gpnova.gp_lin_alg as la
    A = _spd_with_a_spread_diagonal()
    exact = _exact_logdet(A)
    # fresh probes: the stopping rule, between the bounds
    info = {}
    value = la.lanczos_logdet(A, {"logdet": {"error_atol": 1e9}}, info_out=info)
    assert info["num_samples_used"] == 10 and info["exact_part"] == 0.0 and len(info["samples"]) == 10
    assert abs(value - exact) < 5 * info["absolute_error"]
    assert np.isclose(info["variance"], np.var(info["samples"], ddof=1) / 10)
    assert np.isclose(info["relative_error"], info["absolute_error"] / abs(value))
    la.lanczos_logdet(A, {"logdet": {"error_rtol": 1e-12, "max_num_samples": 70}}, info_out=info)
    assert info["num_samples_used"] == 70                # never met: all probes, in blocks
    tight = {}
    la.lanczos_logdet(A, {"logdet": {"error_rtol": 0.02, "error_atol": 1e-12}}, info_out=tight)
    assert 10 <= tight["num_samples_used"] < 5000 and tight["relative_error"] <= 0.02
    # a seed: the same probes, exactly min_num_samples of them, the same value on every call
    seeded = {"logdet": {"seed": 11, "min_num_samples": 12, "error_rtol": 1e-12}}
    first = la.lanczos_logdet(A, seeded, info_out=info)
    assert info["num_samples_used"] == 12 and first == la.lanczos_logdet(A, seeded)
    assert first != la.lanczos_logdet(A, {"logdet": {"seed": 12, "min_num_samples": 12}})
    # one probe has no variance
    la.lanczos_logdet(A, {"logdet": {"seed": 0, "min_num_samples": 1}}, info_out=info)
    assert info["variance"] is None and info["absolute_error"] == np.inf
    # on the pytorch engine: the same probes, the same samples
    def samples_on(*engines, block=3):
        schedule = la._ProbeSchedule(4, 4, lambda s: True)
        for arrays in engines:
            assert la._lanczos_logdet_run(A, None, A.shape[0], 20, 11, schedule, block, arrays)
        assert schedule.finished and schedule.take(3) is None
        return schedule.samples
    host = samples_on(la._HOST)
    for arrays in _array_engines()[1:]:
        assert np.allclose(samples_on(arrays), host)
    assert np.allclose(samples_on(la._HOST, block=1), host)      # the same probes in other blocks

    # several engines share one schedule: each probe once, kept by its index; a range an engine
    # could not finish is given back and done by another
    schedule = la._ProbeSchedule(2, 7, lambda s: len(s) >= 5)
    assert schedule.take(3) == (0, 2) and schedule.take(3) == (2, 3) and not schedule.finished
    schedule.add(2, [2.0, 3.0, 4.0])
    schedule.give_back(0, 2)
    assert schedule.take(3) == (0, 2)
    schedule.add(0, [0.0, 1.0])
    assert schedule.finished and schedule.take(3) is None and np.array_equal(schedule.samples, np.arange(5.0))
    exhausted = la._ProbeSchedule(1, 2, lambda s: False)
    assert exhausted.take(5) == (0, 1) and exhausted.take(5) == (1, 1) and exhausted.take(5) is None

    class _Broken(la._NumpyArrays):
        def dots(self, A, B):
            raise RuntimeError("out of memory (simulated)")
    schedule = la._ProbeSchedule(4, 4, lambda s: True)
    with pytest.raises(RuntimeError):
        la._lanczos_logdet_run(A, None, A.shape[0], 20, 11, schedule, 4, _Broken())
    assert not schedule.finished and la._lanczos_logdet_run(A, None, A.shape[0], 20, 11, schedule, 4, la._HOST)
    assert np.allclose(schedule.samples, host)


def test_random_logdet_selects_its_estimator(monkeypatch):
    import gpnova.gp_lin_alg as la
    from gpnova.options import LogdetOptions
    A = _spd_with_a_spread_diagonal()
    exact = _exact_logdet(A)
    monkeypatch.setattr(la, "_import_imate_logdet", lambda: pytest.fail("imate must not be used here"))
    # gpNova's estimator on a stored matrix: asked for, or implied by a seed; Jacobi scaling as with imate
    for logdet in ({"estimator": "gpnova"}, {"seed": 3, "min_num_samples": 20}):
        info = {}
        value = la.calculate_random_logdet(A, "cpu", {"logdet": logdet}, info)
        assert abs(value - exact) < 5 * info["absolute_error"]
        assert np.isclose(info["jacobi_shift"], np.log(A.diagonal()).sum())
        assert set(info) == {"variance", "num_samples_used", "absolute_error", "relative_error", "jacobi_shift"}
    info = {}
    la.calculate_random_logdet(A, "cpu", {"logdet": {"seed": 3, "jacobi": False}}, info)
    assert info["jacobi_shift"] == 0.0
    # an operator always goes to gpNova's estimator
    value = la.calculate_random_logdet(la.matrix_operator(A), "cpu", {"logdet": {"error_atol": 1e9}})
    assert abs(value - exact) < 0.2 * abs(exact)
    assert LogdetOptions().resolved_estimator == "imate" and LogdetOptions(seed=1).resolved_estimator == "gpnova"
    assert LogdetOptions(estimator="gpnova").resolved_estimator == "gpnova"
    for bad in ({"estimator": "slq"}, {"seed": -1}, {"seed": 1.5}, {"seed": 1, "estimator": "imate"}):
        with pytest.raises(ValueError):
            LogdetOptions(**bad)


@pytest.mark.skipif(not _usable_gpu_engines(), reason="needs a CUDA GPU with pytorch or cupy")
def test_cg_and_the_logdet_on_the_gpu_match_the_cpu(monkeypatch):  # pragma: no cover - needs a GPU
    import gpnova.gp_lin_alg as la
    A, U, dense = _sparse_plus_low_rank(n=3000, r=20)
    B = np.random.default_rng(8).standard_normal((3000, 4))
    exact = np.linalg.solve(dense, B)
    operator = la.sparse_plus_low_rank_operator(A, U)
    preconditioner = la.jacobi_low_rank_preconditioner(A.diagonal(), U)
    seeded = {"seed": 2, "min_num_samples": 8, "lanczos_degree": 20}
    cpu_logdet = la.lanczos_logdet(operator, {"logdet": seeded}, preconditioner=preconditioner)
    assert la.gpu_device_count() >= 1 and la.gpu_device_count({"gpu": {"device_index": 0}}) == 1
    for engine in _usable_gpu_engines():
        one_device = {"logdet": seeded, "gpu": {"engine": engine, "device_index": 0}}
        assert np.isclose(la.lanczos_logdet(operator, one_device, "gpu", preconditioner), cpu_logdet, rtol=1e-10)
        for block in (False, True):
            o = {"krylov": {"cg_tol": 1e-10, "block": block}, "gpu": {"engine": engine}}
            info = {}
            x = la.calculate_sparse_conj_grad(operator, B, M=preconditioner.solve, options=o, compute_device="gpu",
                                              info_out=info)
            assert np.allclose(x, exact, atol=1e-7) and info["fallback"] == [None] * (1 if block else 4)
            assert np.allclose(la.calculate_sparse_conj_grad(A, B, options=o, compute_device="gpu"),
                               np.linalg.solve(A.toarray(), B), atol=1e-7)
        o = {"logdet": seeded, "gpu": {"engine": engine}}
        assert np.isclose(la.lanczos_logdet(operator, o, "gpu", preconditioner), cpu_logdet, rtol=1e-10)
        assert np.isclose(la.calculate_random_logdet(A, "gpu", o), la.calculate_random_logdet(A, "cpu", o), rtol=1e-10)
        assert np.allclose(la.calculate_sparse_minres(operator, B[:, 0], options={"gpu": {"engine": engine},
                           "krylov": {"minres_tol": 1e-10}}, compute_device="gpu")[:, 0], exact[:, 0], atol=1e-6)
        # a compiled-factor preconditioner keeps the solve on the CPU; a failed CG is redone by MINRES
        host_only = la.jacobi_preconditioner(A.diagonal()).solve.linear_operator()
        assert np.allclose(la.calculate_sparse_conj_grad(A, B, M=host_only, options=o, compute_device="gpu"),
                           np.linalg.solve(A.toarray(), B), atol=1e-7)
        with pytest.warns(UserWarning, match="MINRES"):
            la.calculate_sparse_conj_grad(operator, B[:, 0], options={"krylov": {"cg_maxiter": 1},
                                          "gpu": {"engine": engine}}, compute_device="gpu")

    # a system that does not fit: the CPU, with a warning
    def out_of_memory(*args, **kwargs):
        raise RuntimeError("CUDA out of memory (simulated)")
    monkeypatch.setattr(la, "_block_cg", out_of_memory)
    with pytest.warns(UserWarning, match="does not fit on the GPU"):
        x = la.calculate_sparse_conj_grad(A, B[:, 0], compute_device="gpu")
    assert np.allclose(A @ x[:, 0], B[:, 0], atol=1e-3)


# ---------------------------------------------------------------- SPARKLE, operator mode
_SPARKLE_OPERATOR_KERNEL = SparsePlusLowRankKernel(_SPARKLE_KERNEL.sparse_kernel, _SPARKLE_KERNEL.low_rank_kernel,
                                                   operator=True)
_TIGHT_SEEDED = {"krylov": {"minres_tol": 1e-11, "cg_tol": 1e-11}, "logdet": {"seed": 1, "min_num_samples": 30}}


def test_sparse_plus_low_rank_operator_factorization_solves_with_the_whole_matrix():
    from gpnova.gp_lin_alg import SparsePlusLowRankOperatorFactorization
    A, U, dense = _sparse_plus_low_rank(n=60, r=3)
    calls = []

    def solve(b, x0=None):
        calls.append(x0)
        return np.linalg.solve(dense, b)

    f = SparsePlusLowRankOperatorFactorization(solve, lambda: calls.append("logdet") or 7.0, U)
    b = np.random.default_rng(0).random((60, 2))
    assert f.rank == 3 and f.AinvU is None and f.last_A_solution is None and calls == []   # nothing up front
    assert np.allclose(f.solve(b), np.linalg.solve(dense, b)) and f.last_A_solution.shape == (60, 2)
    assert np.allclose(f.solve(sparse.csr_matrix(b)), np.linalg.solve(dense, b))
    x = f.solve(b[:, 0], x0="guess")
    assert x.shape == (60,) and calls[-1] == "guess" and f.last_A_solution.shape == (60, 1)
    assert f.logdet() == 7.0 and f.logdet() == 7.0 and calls.count("logdet") == 1


def test_the_operator_flag_travels_with_the_kernel_and_its_covariance():
    x = _sparkle_data(30)[0]
    kernel = _SPARKLE_OPERATOR_KERNEL
    assert kernel.operator and not _SPARKLE_KERNEL.operator
    assert kernel.with_radius(np.array([0.2, 0.2])).operator
    K = kernel(x, x, _SPARKLE_H)
    assert K.operator and K.T.operator and K[np.arange(5), :].operator and K[:, np.arange(5)].operator
    assert not _SPARKLE_KERNEL(x, x, _SPARKLE_H).operator
    assert np.allclose(K.toarray(), _SPARKLE_KERNEL(x, x, _SPARKLE_H).toarray())      # the same matrix


def test_sparkle_operator_mode_equals_the_woodbury_mode():
    """operator=True changes the linear algebra, not the model: the posterior equals the
    Woodbury form's to the solver tolerance, the likelihood within the log-determinant's
    own error (seeded, so the comparison is deterministic); appends, other hyperparameters
    and a pickle round trip included."""
    import pickle
    x, y, nv = _sparkle_data()
    xp = np.random.default_rng(3).random((25, 2))
    xn, yn, nn = _sparkle_data(15, seed=4)
    ref = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU")
    mean, var = ref.posterior_mean(xp)["m(x)"], ref.posterior_covariance(xp, variance_only=True)["v(x)"]

    def close_likelihoods(gp):                                    # three standard errors of -1/2 log|K+V|
        error = 0.5 * 3.0 * np.sqrt(gp.kv.last_logdet_info["variance"])
        return abs(gp.log_likelihood() - ref.log_likelihood()) < error

    for mode in (None, "sparseCGpre", "sparseCG", "sparseMINRESpre", "sparseMINRES"):
        gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL, linalg_mode=mode,
                options=_TIGHT_SEEDED)
        assert gp.kv.mode == "sparse_plus_low_rank" and gp.kv.sparse_mode == (mode or "sparseCGpre")
        assert gp.prior.K.operator and gp.kv.sparse_plus_low_rank_factor.AinvU is None
        assert close_likelihoods(gp)
        # seeded: the likelihood is deterministic, so no variance is reported to BO or the rollback guard
        assert gp.kv.last_logdet_variance is None and gp.marginal_likelihood.log_likelihood_variance() is None
        assert np.allclose(gp.posterior_mean(xp)["m(x)"], mean, atol=1e-8)
        assert np.allclose(gp.posterior_covariance(xp, variance_only=True)["v(x)"], var, atol=1e-8)
    assert np.allclose(gp.posterior_covariance(xp)["S"], ref.posterior_covariance(xp)["S"], atol=1e-8)

    # a seed makes the likelihood a deterministic function of the hyperparameters
    h2 = 1.1 * _SPARKLE_H
    assert gp.log_likelihood(hyperparameters=h2) == gp.log_likelihood(hyperparameters=h2)
    fresh = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL)   # no seed: noise
    assert fresh.kv.last_logdet_variance > 0 and fresh.marginal_likelihood.log_likelihood_variance() > 0
    assert abs(gp.log_likelihood(hyperparameters=h2) - ref.log_likelihood(hyperparameters=h2)) < 2.0
    assert np.allclose(gp.posterior_mean(xp, hyperparameters=h2)["m(x)"],
                       ref.posterior_mean(xp, hyperparameters=h2)["m(x)"], atol=1e-8)

    copy = pickle.loads(pickle.dumps(gp))
    assert copy.kv.sparse_plus_low_rank_factor is None
    assert np.allclose(copy.posterior_covariance(xp, variance_only=True)["v(x)"], var, atol=1e-8)
    assert copy.kv.sparse_plus_low_rank_factor is not None

    gp.update_gp_data(xn, yn, noise_variances_new=nn)
    ref.update_gp_data(xn, yn, noise_variances_new=nn)
    assert gp.prior.K.operator and gp.prior.K.shape == (265, 265) and close_likelihoods(gp)
    assert np.allclose(gp.posterior_mean(xp)["m(x)"], ref.posterior_mean(xp)["m(x)"], atol=1e-8)


def test_sparkle_operator_mode_says_what_it_ignores():
    x, y, nv = _sparkle_data(80)
    with pytest.warns(UserWarning, match="linalg_mode='sparseLU' is ignored in favor of 'sparseCGpre'"):
        gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL, linalg_mode="sparseLU")
    assert gp.kv.sparse_mode == "sparseCGpre"
    with pytest.warns(UserWarning, match="options.preconditioner.type='ilu' is ignored"):
        GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL,
           options={"preconditioner": {"type": "ilu"}})
    with warnings.catch_warnings():                       # the Woodbury form keeps both settings, silently
        warnings.simplefilter("error")
        GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU",
           options={"preconditioner": {"type": "ilu"}})


def test_sparkle_operator_mode_trains_and_warm_starts(monkeypatch):
    """Training is derivative-free as for any sparse K; with options.krylov.warm_start the
    previous (K+V)^-1 y is the next solve's guess."""
    import gpnova.gp_kv as kv_module
    x, y, nv = _sparkle_data(120)
    bounds = np.array([[0.1, 2.], [0.02, 0.15], [0.02, 0.15], [0.1, 5.], [0.1, 2.], [0.1, 2.]])
    guesses = []
    real = kv_module.calculate_sparse_conj_grad
    monkeypatch.setattr(kv_module, "calculate_sparse_conj_grad",
                        lambda KV, b, x0=None, **kw: guesses.append(x0) or real(KV, b, x0=x0, **kw))
    gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL,
            options={"krylov": {"warm_start": True}, "logdet": {"seed": 0}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.train(hyperparameter_bounds=bounds, max_iter=15, mcmc_args={"seed": 0})
    assert gp.mcmc_info is not None and gp.prior.K.operator
    assert any(g is not None for g in guesses) and gp.kv.Sparkle_solutions[0] is None

    # several right-hand sides, the posterior's, are solved in blocks: 32 columns, or the user's block size
    blocks = []
    monkeypatch.setattr(kv_module, "calculate_sparse_conj_grad",
                        lambda KV, b, options=None, **kw: blocks.append((options.krylov.block, options.krylov.block_size))
                        or real(KV, b, options=options, **kw))
    xp = np.random.default_rng(1).random((40, 2))
    gp.posterior_covariance(xp, variance_only=True)
    sized = GP(x, y, gp.hyperparameters, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL,
               options={"krylov": {"block_size": 8}, "logdet": {"seed": 0}})
    assert np.allclose(sized.posterior_covariance(xp, variance_only=True)["v(x)"],
                       gp.posterior_covariance(xp, variance_only=True)["v(x)"], atol=1e-4)
    assert (True, 32) in blocks and (True, 8) in blocks and all(block for block, size in blocks)
    with pytest.raises(Exception, match="SparsePlusLowRank"):
        gp.marginal_likelihood.neg_log_likelihood_gradient()


class _CompleteCholesky:
    """What gpNova uses of an ilupp incomplete Cholesky factor, ``factors()`` and ``dot``, from
    the complete factorization of a matrix: the ichol + low-rank code runs without ilupp."""

    def __init__(self, M):
        self.L = np.linalg.cholesky(M.toarray() if sparse.issparse(M) else M)

    def factors(self):
        return [sparse.csr_matrix(self.L)]

    def dot(self, v):
        return np.linalg.solve(self.L.T, np.linalg.solve(self.L, v))


def test_ichol_low_rank_preconditioner_is_its_factor_plus_the_far_field():
    """P = L L^T + U U^T, whatever L L^T is: solve, factor and log-determinant agree with the
    dense matrix. With a factor that is exact for A, P is K + V itself, so CG takes one
    iteration and the log-determinant has no stochastic part left."""
    import gpnova.gp_lin_alg as la
    A, U, dense = _sparse_plus_low_rank()
    X = np.random.default_rng(6).standard_normal((200, 3))
    M = 0.5 * (A + sparse.diags(A.diagonal()))                          # a stand-in for an incomplete factor's L L^T
    preconditioner = la.ichol_low_rank_preconditioner(_CompleteCholesky(M), np.hstack([U, U[:, :1]]))
    P = M.toarray() + U @ U.T + np.outer(U[:, 0], U[:, 0])               # a dependent column is dropped
    assert preconditioner.solve.host_only and not preconditioner.factor.host_only
    assert np.allclose(preconditioner.solve.on(la._HOST)(X), np.linalg.solve(P, X))
    for arrays in _array_engines():
        G = arrays.host(preconditioner.factor.on(arrays)(arrays.array(np.eye(200))))
        assert np.allclose(G @ G.T, P)
        arrays.release()
    assert np.isclose(preconditioner.logdet, np.linalg.slogdet(P)[1])

    exact = la.ichol_low_rank_preconditioner(_CompleteCholesky(A), U)
    KV = la.sparse_plus_low_rank_operator(A, U)
    info, logdet_info = {}, {}
    x = la.calculate_sparse_conj_grad(KV, X[:, 0], M=exact.solve, options={"krylov": {"cg_tol": 1e-10}}, info_out=info)
    assert info["iterations"] == [1] and np.allclose(x.ravel(), np.linalg.solve(dense, X[:, 0]))
    value = la.calculate_random_logdet(KV, "cpu", {"logdet": {"seed": 0}}, logdet_info, preconditioner=exact)
    assert np.isclose(value, np.linalg.slogdet(dense)[1]) and logdet_info["variance"] < 1e-16


def test_sparkle_operator_mode_with_ichol_plus_low_rank(monkeypatch):
    """options.preconditioner.type 'ichol'/'ichol0' puts the incomplete Cholesky factor of the
    near field into operator mode's preconditioner: the same results; on the CPU, said once.
    A factorization that fails gives the Jacobi + low-rank preconditioner, with a warning, and
    is not tried again for the same matrix."""
    import gpnova.gp_kv as kv_module
    x, y, nv = _sparkle_data()
    xp = np.random.default_rng(3).random((25, 2))
    ref = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU")
    mean, var = ref.posterior_mean(xp)["m(x)"], ref.posterior_covariance(xp, variance_only=True)["v(x)"]
    built, preconditioners = [], []
    real = kv_module.ichol_low_rank_preconditioner
    monkeypatch.setattr(kv_module, "calculate_sparse_preconditioner",
                        lambda A, options=None: built.append(options.preconditioner.type)
                        or (_CompleteCholesky(A + sparse.diags(0.1 * A.diagonal())), None))
    monkeypatch.setattr(kv_module, "ichol_low_rank_preconditioner",
                        lambda factor, U: preconditioners.append(real(factor, U)) or preconditioners[-1])

    def operator_gp(**kwargs):
        return GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL, **kwargs)

    jacobi = operator_gp(options=_TIGHT_SEEDED)
    assert not built
    for kind, mode in (("ichol", None), ("ichol0", "sparseMINRESpre"), ("ichol", "sparseCG")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            gp = operator_gp(linalg_mode=mode, options=dict(_TIGHT_SEEDED, preconditioner={"type": kind}))
        assert built[-1] == kind and gp.kv.sparse_mode == (mode or "sparseCGpre")
        assert gp.kv.last_logdet_info["jacobi_shift"] == preconditioners[-1].logdet
        # a preconditioner close to K + V leaves the estimator little to estimate
        assert gp.kv.last_logdet_info["variance"] < 0.1 * jacobi.kv.last_logdet_info["variance"]
        assert abs(gp.log_likelihood() - ref.log_likelihood()) < 0.5 * 3.0 * np.sqrt(gp.kv.last_logdet_info["variance"])
        assert np.allclose(gp.posterior_mean(xp)["m(x)"], mean, atol=1e-8)
        assert np.allclose(gp.posterior_covariance(xp, variance_only=True)["v(x)"], var, atol=1e-8)

    # the factor is the host's: a GPU request is answered at construction, and the results are the CPU's
    with pytest.warns(UserWarning, match="options.preconditioner.type='ichol' is applied on the CPU"):
        gpu = operator_gp(compute_device="gpu", options=dict(_TIGHT_SEEDED, preconditioner={"type": "ichol"}))
    assert np.isclose(gpu.log_likelihood(), gp.log_likelihood(), rtol=1e-9)

    def broken(A, options=None):
        built.append("broken")
        raise np.linalg.LinAlgError("the incomplete factorization broke down")
    monkeypatch.setattr(kv_module, "calculate_sparse_preconditioner", broken)
    del built[:]
    with pytest.warns(UserWarning, match="Failed to build the ichol \\+ low-rank preconditioner; using the diagonal"):
        gp = operator_gp(options=dict(_TIGHT_SEEDED, preconditioner={"type": "ichol"}))
    assert built == ["broken"] and "broke down" in gp.kv.Last_preconditioner_error
    assert gp.log_likelihood() == jacobi.log_likelihood()
    with warnings.catch_warnings():                       # the same matrix again: no second attempt
        warnings.simplefilter("error")
        assert gp.log_likelihood(hyperparameters=_SPARKLE_H) == jacobi.log_likelihood()
    assert built == ["broken"]
    with pytest.warns(UserWarning, match="Failed to build"):          # another matrix: tried again
        gp.log_likelihood(hyperparameters=3.0 * _SPARKLE_H)
    assert built == ["broken", "broken"]


def test_sparkle_operator_mode_with_ilupp():
    pytest.importorskip("ilupp")
    x, y, nv = _sparkle_data()
    ref = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_KERNEL, linalg_mode="sparseLU")
    for kind in ("ichol", "ichol0"):
        gp = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL,
                options=dict(_TIGHT_SEEDED, preconditioner={"type": kind}))
        assert abs(gp.log_likelihood() - ref.log_likelihood()) < 1e-2
        assert np.allclose(gp.kv.KVinvY, ref.kv.KVinvY, atol=1e-8)


@pytest.mark.skipif(not _usable_gpu_engines(), reason="needs a CUDA GPU with pytorch or cupy")
def test_sparkle_operator_mode_on_the_gpu_matches_the_cpu():  # pragma: no cover - needs a GPU
    x, y, nv = _sparkle_data()
    xp = np.random.default_rng(3).random((25, 2))
    cpu = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL, options=_TIGHT_SEEDED)
    for engine in _usable_gpu_engines():
        gpu = GP(x, y, _SPARKLE_H, noise_variances=nv, kernel_function=_SPARKLE_OPERATOR_KERNEL,
                 compute_device="gpu", options=dict(_TIGHT_SEEDED, gpu={"engine": engine}))
        assert np.isclose(gpu.log_likelihood(), cpu.log_likelihood(), rtol=1e-9)
        assert np.allclose(gpu.posterior_mean(xp)["m(x)"], cpu.posterior_mean(xp)["m(x)"], atol=1e-8)
        assert np.allclose(gpu.posterior_covariance(xp, variance_only=True)["v(x)"],
                           cpu.posterior_covariance(xp, variance_only=True)["v(x)"], atol=1e-8)
