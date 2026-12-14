import importlib
import inspect
import os
import warnings
from concurrent.futures import ThreadPoolExecutor as _ThreadPoolExecutor

import numpy as np
import scipy.sparse as sparse
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

# One source of truth for which GPU backend is active: gp_lin_alg honors
# options.gpu.engine / options.gpu.device and warns when a request cannot be met.
# Private aliases keep these out of `from .kernels import *`.
from .gp_lin_alg import (get_gpu_engine as _get_gpu_engine,
                         _torch_gpu_device as _get_torch_gpu_device)
from .options import KroneckerOptions as _KroneckerOptions
from .covariances import LowRank, SparsePlusLowRank
from .covariances import _factor as _low_rank_factor, hstack_factors as _hstack_factors


def squared_exponential_kernel(distance, length):
    """
    Function for the squared exponential kernel.
    kernel = np.exp(-(distance ** 2) / (2.0 * (length ** 2)))

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    length : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """
    kernel = np.exp(-(distance ** 2) / (2.0 * (length ** 2)))
    return kernel


def squared_exponential_kernel_robust(distance, phi):
    """
    Function for the squared exponential kernel (robust version)
    kernel = np.exp(-(distance ** 2) * (phi ** 2))

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    phi : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """
    kernel = np.exp(-(distance ** 2) * (phi ** 2))
    return kernel


def exponential_kernel(distance, length):
    """
    Function for the exponential kernel.
    kernel = np.exp(-(distance) / (length))

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    length : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """

    kernel = np.exp(-distance / length)
    return kernel


def exponential_kernel_robust(distance, phi):
    """
    Function for the exponential kernel (robust version)
    kernel = np.exp(-(distance) * (phi**2))

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    phi : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """

    kernel = np.exp(-(distance) * (phi ** 2))
    return kernel


def matern_kernel_diff1(distance, length):
    """
    Function for the Matern kernel, order of differentiability = 1.
    kernel = (1 + sqrt(3)*d/l) * exp(-sqrt(3)*d/l)

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    length : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """

    kernel = (1.0 + ((np.sqrt(3.0) * distance) / length)) * np.exp(
        -(np.sqrt(3.0) * distance) / length
    )
    return kernel


def matern_kernel_diff1_grad(distance, dist_der):
    """
    Derivative of the Matern-1 kernel with respect to the hyperparameters.
    kernel_der = -sqrt(3)*d * dist_der * exp(-sqrt(3)*d)

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    dist_der : scalar or np.ndarray
        The derivative of the distance matrix. We assume here that the distance is a function of the hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """
    a = (np.sqrt(3.0) * distance)
    dadl = np.sqrt(3.0) * dist_der
    ea = np.exp(-a)
    kernel_der = dadl * ea - (1.+a) * dadl * ea
    return kernel_der


def matern_kernel_diff1_robust(distance, phi):
    """
    Function for the Matern kernel, order of differentiability = 1, robust version.
    kernel = (1 + sqrt(3)*d*phi**2) * exp(-sqrt(3)*d*phi**2)

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    phi : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """
    ##1/l --> phi**2
    kernel = (1.0 + ((np.sqrt(3.0) * distance) * (phi ** 2))) * np.exp(
        -(np.sqrt(3.0) * distance) * (phi ** 2))
    return kernel


def matern_kernel_diff2(distance, length):
    """
    Function for the Matern kernel, order of differentiability = 2.
    kernel = (1 + sqrt(5)*d/l + 5*d**2/(3*l**2)) * exp(-sqrt(5)*d/l)

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    length : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """

    kernel = (
                 1.0
                 + ((np.sqrt(5.0) * distance) / (length))
                 + ((5.0 * distance ** 2) / (3.0 * length ** 2))
             ) * np.exp(-(np.sqrt(5.0) * distance) / length)
    return kernel


def matern_kernel_diff2_robust(distance, phi):
    """
    Function for the Matern kernel, order of differentiability = 2, robust version.
    kernel = (1 + sqrt(5)*d*phi**2 + 15*d**2*phi**4) * exp(-sqrt(5)*d*phi**2)

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    phi : scalar
        The length scale hyperparameters.

    Return
    ------
    Kernel output : same as distance parameter.
    """

    kernel = (
                 1.0
                 + ((np.sqrt(5.0) * distance) * (phi ** 2))
                 + ((5.0 * distance ** 2) * (3.0 * phi ** 4))
             ) * np.exp(-(np.sqrt(5.0) * distance) * (phi ** 2))
    return kernel


def sparse_kernel(distance, radius):
    """
    Function for a compactly supported kernel.

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    radius : scalar
        Radius of support.

    Return
    ------
    Kernel output : same as distance parameter.
    """

    d = np.array(distance)
    d[d == 0.0] = 10e-6
    d[d > radius] = radius
    kernel = (np.sqrt(2.0) / (3.0 * np.sqrt(np.pi))) * \
             ((3.0 * (d / radius) ** 2 * np.log((d / radius) / (1 + np.sqrt(1.0 - (d / radius) ** 2)))) +
              ((2.0 * (d / radius) ** 2 + 1.0) * np.sqrt(1.0 - (d / radius) ** 2)))
    return kernel


def periodic_kernel(distance, length, p):
    """
    Function for a periodic kernel.
    kernel = np.exp(-(2.0/length**2)*(np.sin(np.pi*distance/p)**2))

    Parameters
    ----------
    distance : scalar or np.ndarray
        Distance between a set of points.
    length : scalar
        Length scale.
    p : scalar
        Period.

    Return
    ------
    Kernel output : same as distance parameter.
    """

    kernel = np.exp(-(2.0 / length ** 2) * (np.sin(np.pi * distance / p) ** 2))
    return kernel


def linear_kernel(x1, x2, hp1, hp2, hp3):
    """
    Function for a linear kernel.
    kernel = hp1 + (hp2*(x1-hp3)*(x2-hp3))

    Parameters
    ----------
    x1 : float
        Point 1.
    x2 : float
        Point 2.
    hp1 : float
        Hyperparameter.
    hp2 : float
        Hyperparameter.
    hp3 : float
        Hyperparameter.

    Return
    ------
    Kernel output : same as distance parameter.
    """
    kernel = hp1 + (hp2 * (x1 - hp3) * (x2 - hp3))
    return kernel


def dot_product_kernel(x1, x2, hp, matrix):
    """
    Function for a dot-product kernel.
    kernel = hp + x1.T @ matrix @ x2

    Parameters
    ----------
    x1 : np.ndarray
        Point 1.
    x2 : np.ndarray
        Point 2.
    hp : float
        Offset hyperparameter.
    matrix : np.ndarray
        PSD matrix defining the inner product.

    Return
    ------
    Kernel output : same as distance parameter.
    """
    kernel = hp + x1.T @ matrix @ x2
    return kernel


def polynomial_kernel(x1, x2, p):
    """
    Polynomial kernel: ``(1 + x1ᵀ x2) ** p``.

    Parameters
    ----------
    x1 : np.ndarray
        Point 1, shape (D,).
    x2 : np.ndarray
        Point 2, shape (D,).
    p : float
        Degree hyperparameter.

    Returns
    -------
    kernel : float
        Kernel value.
    """
    kernel = (1.0 + x1.T @ x2) ** p
    return kernel


def wendland_kernel(d):
    """
    Function for the Wendland kernel with a given distance matrix.
    The Wendland kernel is compactly supported, leading to sparse covariance matrices.

    Parameters
    ----------
    d : np.ndarray
        Distance matrix.

    Return
    ------
    Covariance matrix : np.ndarray
    """
    d[d > 1.] = 1.
    kernel = (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)
    return kernel


def wendland_anisotropic(x1, x2, hyperparameters):
    """
    Function for the Wendland kernel.
    The Wendland kernel is compactly supported, leading to sparse covariance matrices.

    Parameters
    ----------
    x1 : np.ndarray
        Numpy array of shape (U x D).
    x2 : np.ndarray
        Numpy array of shape (V x D).
    hyperparameters : np.ndarray
        Array of hyperparameters. For this kernel we need D + 1 hyperparameters.

    Return
    ------
    Covariance matrix : np.ndarray
    """
    hps = hyperparameters
    distance_matrix = np.zeros((len(x1), len(x2)))
    for i in range(len(x1[0])): distance_matrix += abs(np.subtract.outer(x1[:, i], x2[:, i]) / hps[1 + i]) ** 2
    d = np.sqrt(distance_matrix)
    d[d > 1.] = 1.
    kernel = (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)
    return hps[0] * kernel


def non_stat_kernel(x1, x2, x0, w, l):
    """
    Non-stationary kernel.
    kernel = g(x1) g(x2)

    Parameters
    ----------
    x1 : np.ndarray
        Numpy array of shape (U x D).
    x2 : np.ndarray
        Numpy array of shape (V x D).
    x0 : np.ndarray
        Numpy array of the basis function locations.
    w : np.ndarray
        1d np.ndarray of weights. len(w) = len(x0).
    l : float
        Width measure of the basis functions.

    Return
    ------
    Covariance matrix : np.ndarray
    """
    non_stat = np.outer(_g(x1, x0, w, l), _g(x2, x0, w, l))
    return non_stat


def non_stat_kernel_gradient(x1, x2, x0, w, l):
    """
    Non-stationary kernel gradient.
    kernel = g(x1) g(x2)

    Parameters
    ----------
    x1 : np.ndarray
        Numpy array of shape (U x D).
    x2 : np.ndarray
        Numpy array of shape (V x D).
    x0 : np.ndarray
        Numpy array of the basis function locations.
    w : np.ndarray
        1d np.ndarray of weights. len(w) = len(x0).
    l : float
        Width measure of the basis functions.

    Return
    ------
    Covariance matrix : np.ndarray
    """
    dkdw = (np.einsum('ij,k->ijk', _dgdw(x1, x0, w, l), _g(x2, x0, w, l))
            + np.einsum('ij,k->ikj', _dgdw(x2, x0, w, l), _g(x1, x0, w, l)))
    dkdl = (np.outer(_dgdl(x1, x0, w, l), _g(x2, x0, w, l)) +
            np.outer(_dgdl(x2, x0, w, l), _g(x1, x0, w, l)).T)
    res = np.empty((len(w) + 1, len(x1), len(x2)))
    res[0:len(w)] = dkdw
    res[-1] = dkdl
    return res


def get_distance_matrix(x1, x2):
    """
    Function to calculate the pairwise distance matrix of
    points in x1 and x2.

    Parameters
    ----------
    x1 : np.ndarray
        Numpy array of shape (U x D).
    x2 : np.ndarray
        Numpy array of shape (V x D).

    Return
    ------
    distance matrix : np.ndarray
    """
    d = np.zeros((len(x1), len(x2)))
    for i in range(x1.shape[1]): d += (x1[:, i].reshape(-1, 1) - x2[:, i]) ** 2
    return np.sqrt(d)


def get_anisotropic_distance_matrix(x1, x2, hps):
    """
    Function to calculate the pairwise axial-anisotropic distance matrix of
    points in x1 and x2.

    Parameters
    ----------
    x1 : np.ndarray
        Numpy array of shape (U x D).
    x2 : np.ndarray
        Numpy array of shape (V x D).
    hps : np.ndarray
        1d array of values. The diagonal of the metric tensor describing the axial anisotropy.

    Return
    ------
    distance matrix : np.ndarray
    """
    d = np.zeros((len(x1), len(x2)))
    for i in range(len(x1[0])): d += abs(np.subtract.outer(x1[:, i], x2[:, i]) / hps[i]) ** 2
    return np.sqrt(d)


def _g(x, x0, w, l):
    d = get_distance_matrix(x, x0)
    e = np.exp(-(d ** 2) / l)
    return np.sum(w * e, axis=1)


def _dgdw(x, x0, w, l):
    d = get_distance_matrix(x, x0)
    e = np.exp(-(d ** 2) / l).T
    return e


def _dgdl(x, x0, w, l):
    d = get_distance_matrix(x, x0)
    e = np.exp(-(d ** 2) / l)
    return np.sum(w * e * (d ** 2 / l ** 2), axis=1)


def wendland_anisotropic_gp2Scale_cpu(x1, x2, hps):
    """
    Function for the anisotropic Wendland kernel computed on the CPU.
    The Wendland kernel is compactly supported, leading to sparse covariance matrices.

    Parameters
    ----------
    x1 : np.ndarray
        Numpy array of shape (U x D).
    x2 : np.ndarray
        Numpy array of shape (V x D).
    hps : np.ndarray
        Array of hyperparameters. For this kernel we need D + 1 hyperparameters.

    Return
    ------
    Covariance matrix : np.ndarray
    """
    distance_matrix = np.zeros((len(x1), len(x2)))
    for i in range(len(x1[0])): distance_matrix += (np.subtract.outer(x1[:, i], x2[:, i]) / hps[1 + i]) ** 2
    d = np.sqrt(distance_matrix)
    d[d > 1.] = 1.
    return _wendland_anisotropic_polynomial(d, hps[0])


def _wendland_anisotropic_polynomial(d, amplitude):
    return amplitude * (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)


def _get_distance_matrix_gpu(x1, x2, device, hps):  # pragma: no cover
    import torch
    d = torch.zeros((len(x1), len(x2))).to(device, dtype=torch.float32)
    for i in range(x1.shape[1]):
        d += ((x1[:, i].reshape(-1, 1) - x2[:, i]) / hps[1 + i]) ** 2
    return torch.sqrt(d)


def wendland_anisotropic_gp2Scale_gpu(x1, x2, hps, options=None):  # pragma: no cover
    """
    Function for the anisotropic Wendland kernel computed on the GPU.
    Picks the first usable GPU backend (torch CUDA or MPS, else cupy); falls back
    to the CPU implementation with a UserWarning if no GPU backend is available.
    The Wendland kernel is compactly supported, leading to sparse covariance matrices.

    Parameters
    ----------
    x1 : np.ndarray
        Numpy array of shape (U x D).
    x2 : np.ndarray
        Numpy array of shape (V x D).
    hps : np.ndarray
        Array of hyperparameters. For this kernel we need D + 1 hyperparameters.
    options : gpnova.options.GPOptions or dict, optional
        ``options.gpu.engine`` ("torch"/"pytorch" or "cupy") and ``options.gpu.device``
        select the backend; an unsatisfiable request warns. A GP passes its own
        ``options``.

    Return
    ------
    Covariance matrix : np.ndarray
    """
    engine = _get_gpu_engine(options)
    if engine == "torch":
        import torch
        device = _get_torch_gpu_device(options)
        x1_dev = torch.as_tensor(x1, device=device, dtype=torch.float32)
        x2_dev = torch.as_tensor(x2, device=device, dtype=torch.float32)
        hps_dev = torch.as_tensor(hps, device=device, dtype=torch.float32)
        d = _get_distance_matrix_gpu(x1_dev, x2_dev, device, hps_dev)
        d = torch.clamp(d, max=1.0)
        kernel = hps_dev[0] * (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)
        return kernel.detach().cpu().numpy()
    if engine == "cupy":
        import cupy as cp
        x1_dev = cp.asarray(x1, dtype=cp.float32)
        x2_dev = cp.asarray(x2, dtype=cp.float32)
        hps_dev = cp.asarray(hps, dtype=cp.float32)
        d = cp.zeros((len(x1), len(x2)), dtype=cp.float32)
        for i in range(x1.shape[1]):
            d += ((x1_dev[:, i].reshape(-1, 1) - x2_dev[:, i]) / hps_dev[1 + i]) ** 2
        d = cp.sqrt(d)
        d = cp.minimum(d, cp.float32(1.0))
        kernel = hps_dev[0] * (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)
        return cp.asnumpy(kernel)

    warnings.warn(
        "No usable GPU backend was found for wendland_anisotropic_gp2Scale_gpu; "
        "falling back to the CPU Wendland implementation.",
        stacklevel=2,
    )
    return wendland_anisotropic_gp2Scale_cpu(x1, x2, hps)


# --------------------------------------------------------------------------
# Support-aware (sparse-COO) anisotropic Wendland kernels for gp2Scale.
#
# These mirror wendland_anisotropic_gp2Scale_{cpu,gpu} but return a scipy.sparse
# COO block directly, built from an output-sensitive cKDTree neighbor search in
# the whitened (anisotropy-corrected) coordinates instead of a dense all-pairs
# evaluation.  Intended for gp2Scale workflows where the data has spatial
# locality and batches are sorted by a progression column.
# --------------------------------------------------------------------------

_GP2SCALE_SPARSE_SORT_WARNING_EMITTED = False


def _warn_gp2scale_sparse_kernel_sorting():
    global _GP2SCALE_SPARSE_SORT_WARNING_EMITTED
    if _GP2SCALE_SPARSE_SORT_WARNING_EMITTED:
        return
    warnings.warn(
        "The support-aware gp2Scale Wendland kernels work best when gp2Scale batches preserve locality. "
        "If your data have a progression column, such as day in a climate dataset, sort by that column before batching.",
        stacklevel=2,
    )
    _GP2SCALE_SPARSE_SORT_WARNING_EMITTED = True


def _wendland_triplets_from_neighbor_lists(neighbor_lists):
    row_parts = []
    col_parts = []
    for row_idx, neighbors in enumerate(neighbor_lists):
        if not neighbors:
            continue
        cols = np.asarray(neighbors, dtype=np.int64)
        row_parts.append(np.full(cols.size, row_idx, dtype=np.int64))
        col_parts.append(cols)

    if not row_parts:
        return (
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    return np.concatenate(row_parts), np.concatenate(col_parts)


def _empty_gp2scale_sparse_block(x1, x2):
    return sparse.coo_matrix((len(x1), len(x2)))


def _whiten_gp2scale_points(x1, x2, hps):
    scales = np.asarray(hps[1:], dtype=float)
    z1 = np.asarray(x1, dtype=float) / scales
    z2 = np.asarray(x2, dtype=float) / scales
    return z1, z2


def _gp2scale_whitened_block_distance(z1, z2):
    mins_1 = np.min(z1, axis=0)
    maxs_1 = np.max(z1, axis=0)
    mins_2 = np.min(z2, axis=0)
    maxs_2 = np.max(z2, axis=0)
    gap = np.maximum(0.0, np.maximum(mins_1 - maxs_2, mins_2 - maxs_1))
    return np.linalg.norm(gap)


def _wendland_support_aware_cpu_triplets(x1, x2, hps):
    """
    Output-sensitive COO triplets for the anisotropic Wendland gp2Scale kernel.
    The support condition is an ellipsoid in the original coordinates and a unit
    ball in whitened coordinates, so block assembly can be written as a radius
    search rather than dense all-pairs evaluation.
    """
    if len(x1) == 0 or len(x2) == 0:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    z1, z2 = _whiten_gp2scale_points(x1, x2, hps)
    if _gp2scale_whitened_block_distance(z1, z2) > 1.0:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    tree1 = cKDTree(z1)
    tree2 = cKDTree(z2)
    neighbor_lists = tree1.query_ball_tree(tree2, r=1.0)

    rows, cols = _wendland_triplets_from_neighbor_lists(neighbor_lists)
    if rows.size == 0:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    diff = z2[cols] - z1[rows]
    dist_sq = np.sum(diff * diff, axis=1)
    inside_mask = dist_sq <= 1.0
    # query_ball_tree already bounds the radius, so this only guards a floating-point edge
    if not np.all(inside_mask):  # pragma: no cover - defensive
        rows = rows[inside_mask]
        cols = cols[inside_mask]
        dist_sq = dist_sq[inside_mask]
        if rows.size == 0:
            return (
                np.empty(0, dtype=float),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )

    distances = np.sqrt(np.minimum(dist_sq, 1.0))
    values = _wendland_anisotropic_polynomial(distances, hps[0])
    nonzero_mask = values != 0.0
    if not np.all(nonzero_mask):
        rows = rows[nonzero_mask]
        cols = cols[nonzero_mask]
        values = values[nonzero_mask]
        if rows.size == 0:
            return (
                np.empty(0, dtype=float),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
            )

    return values, rows, cols


def wendland_anisotropic_gp2Scale_cpu_sparse(x1, x2, hps):
    """
    Support-aware anisotropic Wendland kernel for gp2Scale.

    Preserves the usual kernel interface but performs block-local support checks
    and radius-search assembly internally, returning a sparse COO matrix
    directly. Intended for gp2Scale workflows where the batchwise kernel is
    assembled on sparse blocks. Sort batches by a locality-preserving column
    (e.g. time) for best performance.
    """
    _warn_gp2scale_sparse_kernel_sorting()
    values, rows, cols = _wendland_support_aware_cpu_triplets(x1, x2, hps)
    if values.size == 0:
        return _empty_gp2scale_sparse_block(x1, x2)
    return sparse.coo_matrix((values, (rows, cols)), shape=(len(x1), len(x2)))


def _wendland_support_aware_gpu_triplets(x1, x2, hps, options=None):  # pragma: no cover
    """
    Output-sensitive COO triplets for the anisotropic Wendland gp2Scale kernel
    with GPU-backed distance/polynomial evaluation when a usable GPU backend is
    available. Neighbor search remains host-side.
    """
    if len(x1) == 0 or len(x2) == 0:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    z1, z2 = _whiten_gp2scale_points(x1, x2, hps)
    if _gp2scale_whitened_block_distance(z1, z2) > 1.0:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    tree1 = cKDTree(z1)
    tree2 = cKDTree(z2)
    neighbor_lists = tree1.query_ball_tree(tree2, r=1.0)
    rows, cols = _wendland_triplets_from_neighbor_lists(neighbor_lists)
    if rows.size == 0:
        return (
            np.empty(0, dtype=float),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.int64),
        )

    diff = z2[cols] - z1[rows]
    engine = _get_gpu_engine(options)
    if engine == "torch":
        import torch
        device = _get_torch_gpu_device(options)
        diff_dev = torch.as_tensor(diff, device=device, dtype=torch.float32)
        dist_sq_dev = torch.sum(diff_dev * diff_dev, dim=1)
        inside_mask = (dist_sq_dev <= 1.0).detach().cpu().numpy()
        if not np.all(inside_mask):
            rows = rows[inside_mask]
            cols = cols[inside_mask]
            dist_sq_dev = dist_sq_dev[inside_mask]
            if rows.size == 0:
                return (
                    np.empty(0, dtype=float),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                )
        distances = torch.sqrt(torch.clamp(dist_sq_dev, max=1.0))
        values = (_wendland_anisotropic_polynomial(distances, float(hps[0]))).detach().cpu().numpy()
    elif engine == "cupy":
        import cupy as cp
        diff_dev = cp.asarray(diff, dtype=cp.float32)
        dist_sq_dev = cp.sum(diff_dev * diff_dev, axis=1)
        inside_mask = cp.asnumpy(dist_sq_dev <= cp.float32(1.0))
        if not np.all(inside_mask):
            rows = rows[inside_mask]
            cols = cols[inside_mask]
            dist_sq_dev = dist_sq_dev[inside_mask]
            if rows.size == 0:
                return (
                    np.empty(0, dtype=float),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                )
        distances = cp.sqrt(cp.minimum(dist_sq_dev, cp.float32(1.0)))
        values = cp.asnumpy(_wendland_anisotropic_polynomial(distances, float(hps[0])))
    else:
        warnings.warn(
            "No usable GPU backend was found for the support-aware GPU Wendland kernel; "
            "falling back to the CPU sparse Wendland kernel.",
            stacklevel=2,
        )
        return _wendland_support_aware_cpu_triplets(x1, x2, hps)

    nonzero_mask = values != 0.0
    if not np.all(nonzero_mask):
        rows = rows[nonzero_mask]
        cols = cols[nonzero_mask]
        values = values[nonzero_mask]

    return values, rows, cols


def wendland_anisotropic_gp2Scale_gpu_sparse(x1, x2, hps, options=None):  # pragma: no cover
    """
    GPU-backed support-aware anisotropic Wendland kernel for gp2Scale.

    Neighbor discovery remains host-side; only the distance/polynomial
    evaluation on the discovered support graph is GPU-backed when a usable
    backend (torch CUDA/MPS or cupy) is available. Falls back to the CPU
    sparse variant with a UserWarning otherwise.
    """
    _warn_gp2scale_sparse_kernel_sorting()
    values, rows, cols = _wendland_support_aware_gpu_triplets(x1, x2, hps, options)
    if values.size == 0:
        return _empty_gp2scale_sparse_block(x1, x2)
    return sparse.coo_matrix((values, (rows, cols)), shape=(len(x1), len(x2)))


#: gpNova's GPU kernels; their fourth argument is the GP's options, not the user's args
GPU_KERNELS = (wendland_anisotropic_gp2Scale_gpu, wendland_anisotropic_gp2Scale_gpu_sparse)


class WithGPOptions:
    """A GPU kernel with the GP's options bound: ``k(x1, x2, hps)`` calls ``kernel(x1, x2, hps, options)``.

    :py:class:`gpnova.GP` wraps the kernels in :py:data:`GPU_KERNELS` in it, so they see
    ``options.gpu`` rather than the user's ``args``, which every other four-argument kernel
    receives. A class rather than a closure, so that it pickles to dask workers.
    """

    def __init__(self, kernel, options):
        self.kernel = kernel
        self.options = options

    def __call__(self, x1, x2, hps):
        return self.kernel(x1, x2, hps, self.options)


def wasserstein_1d(a, b):
    """
    The 1d Wasserstein distance.

    Parameters
    ----------
    a : np.ndarray
        1d Numpy array. Input distribution.
    b : np.ndarray
        1d Numpy array. Input distribution.

    Return
    ------
    Wasserstein distance : float
    """
    a = a / np.sum(a)
    b = b / np.sum(b)
    a_sorted = np.sort(a)
    b_sorted = np.sort(b)
    return np.mean(np.abs(a_sorted - b_sorted))


def wasserstein_1d_outer_vec(a, b):
    """
    Vectorized pairwise 1-D Wasserstein distance between all rows of ``a`` and ``b``.

    Parameters
    ----------
    a : np.ndarray
        Array of shape (M, K); each row is an unnormalized 1-D measure.
    b : np.ndarray
        Array of shape (N, K); each row is an unnormalized 1-D measure.

    Returns
    -------
    W : np.ndarray
        Distance matrix of shape (M, N).
    """
    a = a / a.sum(axis=1, keepdims=True)
    b = b / b.sum(axis=1, keepdims=True)

    a_sorted = np.sort(a, axis=1)
    b_sorted = np.sort(b, axis=1)
    s = a_sorted[:, None, :] - b_sorted[None, :, :]
    return np.mean(np.abs(s), axis=2)


def bump(d, r, beta=1., ampl=1.):
    """
    Smooth compactly-supported bump function evaluated over a distance array.

    Parameters
    ----------
    d : np.ndarray
        Distance values (non-negative).
    r : float
        Support radius; the function is zero for ``d >= r``.
    beta : float, optional
        Sharpness parameter (default 1).
    ampl : float, optional
        Amplitude scale (default 1).

    Returns
    -------
    bump : np.ndarray
        Bump values, same shape as ``d``.
    """
    #x_new = x - x0
    #d = np.linalg.norm(x_new, axis = 1)
    a = np.zeros(d.shape)
    a = 1.0 - (d**2/r**2)
    i = np.where(a > 0.0)
    bump = np.zeros(a.shape)
    e = np.exp((-beta/a[i])+beta)
    bump[i] = ampl * e
    return bump


def sle_kernel(x1, x2, hps, args):
    """
    Sparse-Landmark-Embedding (SLE) kernel.

    Embeds points via a bump-function basis centered on the training set, then
    applies a squared-exponential kernel on the embedded space.
    Requires ``args["x_data"]`` (the training locations) to construct the basis.

    Parameters
    ----------
    x1 : np.ndarray
        Query points, shape (N1, D).
    x2 : np.ndarray
        Query points, shape (N2, D).
    hps : np.ndarray
        Hyperparameters ``[amplitude, radius, beta, length_scale]``.
    args : dict
        Must contain key ``"x_data"`` with the training point locations.

    Returns
    -------
    K : np.ndarray
        Covariance matrix of shape (N1, N2).
    """
    # Distance to each training point (using all dimensions)
    x_data = args["x_data"]
    d1 = get_distance_matrix(x1, x_data)  # (n1, m) - can be geodesic/non-cnd!
    d2 = get_distance_matrix(x2, x_data)  # (n2, m)

    # Apply bump to create embedding
    phi_x1 = bump(d1, hps[1], beta=hps[2], ampl=1.0)  # (n1, m)
    phi_x2 = bump(d2, hps[1], beta=hps[2], ampl=1.0)  # (n2, m)

    # RBF on embeddings
    D_mat = cdist(phi_x1, phi_x2, metric='euclidean')
    return hps[0] * np.exp(-D_mat ** 2 / hps[3])


#: The largest number of outputs for which GP(multi_task_mode='kronecker') defaults to the
#: coregionalization kernel; above it B (n_out x n_out) and its n_out * (rank + 1)
#: hyperparameters cost more than they are worth. Override with
#: options.kronecker.coregionalization_max_outputs.
COREGIONALIZATION_MAX_OUTPUTS = _KroneckerOptions().coregionalization_max_outputs


def _n_parameters(f):
    return len(inspect.signature(f).parameters)


class KroneckerKernel:
    """A separable kernel for ``GP(multi_task_mode='kronecker')``: K = K_x ⊗ F_1 ⊗ ... ⊗ F_m.

    The kernel of Kronecker mode, and the only one: the mode needs a ``KroneckerKernel`` and a
    ``KroneckerKernel`` needs the mode. K is never formed; the GP works on the factors.

    Parameters
    ----------
    input_kernel : callable
        ``input_kernel(x1, x2, hyperparameters)``, or with ``args`` fourth: K_x, the (len(x1),
        len(x2)) covariance of the inputs. Any kernel, on Euclidean or non-Euclidean inputs.
    output_factors : list
        The output factors F_1, ..., F_m, each a function ``F(hyperparameters)`` returning an
        (n_f, n_f) covariance matrix, or a fixed such matrix. The product of their sizes is the
        number of outputs; the outputs are ordered as ``np.kron`` orders them (the last factor
        varies fastest). For a 100 x 100 image, two 100 x 100 factors, rows and columns.
    input_kernel_grad : callable, optional
        ``input_kernel_grad(x1, x2, hyperparameters, direction)``: dK_x/dh for hyperparameter
        ``direction``, or None if K_x does not depend on it. Without it, central differences.
    output_factor_grads : list, optional
        One entry per output factor: a function ``dF(hyperparameters, direction)`` returning
        dF/dh, or None if F does not depend on it; or None for central differences (a fixed
        matrix needs none).

    Notes
    -----
    The likelihood gradient applies the product rule: per hyperparameter, every factor's
    derivative is contracted with the likelihood's gradient with respect to that factor.
    :py:class:`CoregionalizationKernel` replaces that by an exact map.
    """

    def __init__(self, input_kernel, output_factors, input_kernel_grad=None, output_factor_grads=None):
        if not callable(input_kernel):
            raise TypeError("KroneckerKernel needs a callable input_kernel(x1, x2, hyperparameters).")
        if callable(output_factors) or isinstance(output_factors, np.ndarray):
            raise TypeError("output_factors is a list of output factors, each a function of the "
                            "hyperparameters or a fixed matrix.")
        output_factors = list(output_factors)
        if not output_factors:
            raise ValueError("A KroneckerKernel needs at least one output factor.")
        for k, F in enumerate(output_factors):
            if callable(F): continue
            F = np.asarray(F, dtype=float)
            if F.ndim != 2 or F.shape[0] != F.shape[1]:
                raise ValueError(f"Output factor {k} must be a function of the hyperparameters or a square "
                                 f"matrix; got an array of shape {F.shape}.")
            output_factors[k] = F
        if input_kernel_grad is not None and not callable(input_kernel_grad):
            raise TypeError("input_kernel_grad must be a function input_kernel_grad(x1, x2, hyperparameters, "
                            "direction).")
        if output_factor_grads is None: output_factor_grads = [None] * len(output_factors)
        output_factor_grads = list(output_factor_grads)
        if len(output_factor_grads) != len(output_factors) or \
                any(g is not None and not callable(g) for g in output_factor_grads):
            raise ValueError("output_factor_grads needs one entry per output factor: a function "
                             "dF(hyperparameters, direction), or None.")
        if _n_parameters(input_kernel) not in (3, 4):
            raise TypeError("The input kernel of a KroneckerKernel takes (x1, x2, hyperparameters) or "
                            "(x1, x2, hyperparameters, args).")
        self.input_kernel = input_kernel
        self.output_factors = output_factors
        self.input_kernel_grad = input_kernel_grad
        self.output_factor_grads = output_factor_grads

    def input_factor(self, x1, x2, hyperparameters, args=None):
        """K_x(x1, x2)."""
        if _n_parameters(self.input_kernel) == 3: K = self.input_kernel(x1, x2, hyperparameters)
        else: K = self.input_kernel(x1, x2, hyperparameters, args)
        return np.asarray(K, dtype=float)

    def output_factor(self, k, hyperparameters):
        """F_k at the hyperparameters."""
        F = self.output_factors[k]
        return np.asarray(F(hyperparameters), dtype=float) if callable(F) else F

    def __call__(self, x1, x2, hyperparameters, args=None):
        """The factors [K_x(x1, x2), F_1, ..., F_m]."""
        return [self.input_factor(x1, x2, hyperparameters, args)] + \
               [self.output_factor(k, hyperparameters) for k in range(len(self.output_factors))]

    def factor_derivatives(self, x, hyperparameters, direction, args=None):
        """[dK_x, dF_1, ..., dF_m] with respect to one hyperparameter, None for a factor that
        does not depend on it: from the gradient functions where given, else central differences."""
        h = np.asarray(hyperparameters, dtype=float)
        up, down = h.copy(), h.copy()
        epsilon = 1e-8
        up[direction] += epsilon
        down[direction] -= epsilon

        def nonzero(d):
            return None if d is None or not np.any(d) else np.asarray(d, dtype=float)

        if self.input_kernel_grad is not None: dK = self.input_kernel_grad(x, x, h, direction)
        else: dK = (self.input_factor(x, x, up, args) - self.input_factor(x, x, down, args)) / (2.0 * epsilon)
        derivatives = [nonzero(dK)]
        for k, (F, dF) in enumerate(zip(self.output_factors, self.output_factor_grads)):
            if dF is not None: d = dF(h, direction)
            elif callable(F): d = (self.output_factor(k, up) - self.output_factor(k, down)) / (2.0 * epsilon)
            else: d = None
            derivatives.append(nonzero(d))
        return derivatives

    def hyperparameter_gradient(self, x, hyperparameters, factor_gradients, args=None):
        """dL/dh for every hyperparameter, given G_f = dL/dF_f for every factor: the sum over
        the factors of <G_f, dF_f/dh>, one hyperparameter at a time."""
        gradient = np.zeros(len(hyperparameters))
        for i in range(len(hyperparameters)):
            derivatives = self.factor_derivatives(x, hyperparameters, i, args)
            gradient[i] = sum(np.sum(G * d) for G, d in zip(factor_gradients, derivatives) if d is not None)
        return gradient

    def __repr__(self):
        return f"KroneckerKernel({getattr(self.input_kernel, '__name__', self.input_kernel)}, " \
               f"{len(self.output_factors)} output factor(s))"


class CoregionalizationKernel(KroneckerKernel):
    """The intrinsic coregionalization model (ICM) for ``GP(multi_task_mode='kronecker')``: K = K_x kron B.

    K_x is the anisotropic Matern kernel (first-order differentiable, unit variance) on the
    inputs, and B = W W^T + diag(kappa) the coregionalization matrix of the outputs, with
    W of shape (n_out, rank): ``rank`` latent processes shared by all outputs, and one
    independent process per output. B carries the whole scale -- a signal variance on K_x
    would only duplicate it. The hyperparameters are

        [l_1, ..., l_D, W (row-major, n_out * rank), kappa_1, ..., kappa_n_out]

    The default kernel of ``GP(multi_task_mode='kronecker')`` up to
    ``options.kronecker.coregionalization_max_outputs`` outputs (500), and usable explicitly
    as ``kernel_function`` (e.g. with another rank). Its likelihood gradient is exact and
    nearly free: the gradient of the likelihood with respect to K_x and B is mapped to the
    hyperparameters directly.

    Parameters
    ----------
    n_out : int
        The number of outputs.
    input_dim : int
        D, the input dimension.
    rank : int, optional
        The number of shared latent processes, the columns of W. Default 1.
    """

    def __init__(self, n_out, input_dim, rank=1):
        self.n_out = int(n_out)
        self.input_dim = int(input_dim)
        self.rank = int(rank)
        super().__init__(self._input_matern, [self._coregionalization_matrix])

    @property
    def n_hyperparameters(self):
        return self.input_dim + self.n_out * (self.rank + 1)

    def _split(self, hyperparameters):
        D, n, r = self.input_dim, self.n_out, self.rank
        return (hyperparameters[:D], np.reshape(hyperparameters[D:D + n * r], (n, r)),
                hyperparameters[D + n * r:D + n * (r + 1)])

    def _input_matern(self, x1, x2, hyperparameters):
        lengths, _, _ = self._split(hyperparameters)
        return matern_kernel_diff1(get_anisotropic_distance_matrix(x1, x2, lengths), 1)

    def _coregionalization_matrix(self, hyperparameters):
        _, W, kappa = self._split(hyperparameters)
        return W @ W.T + np.diag(kappa)

    def hyperparameter_gradient(self, x, hyperparameters, factor_gradients, args=None):
        """dL/dh for every hyperparameter, given G_x = dL/dK_x and G_B = dL/dB.

        Exact: d<G_B, W W^T>/dW = (G_B + G_B^T) W and d<G_B, diag(kappa)>/dkappa = diag(G_B);
        for a length scale, the analytic Matern derivative. O(D n_x^2 + n_out^2 rank).
        Indices outside this kernel's range (mean or noise hyperparameters) get zero.
        """
        G_x, G_B = factor_gradients
        D, n, r = self.input_dim, self.n_out, self.rank
        lengths, W, _ = self._split(hyperparameters)
        gradient = np.zeros(len(hyperparameters))
        distance = get_anisotropic_distance_matrix(x, x, lengths)
        nonzero = distance != 0.0
        for i in range(D):
            ddistance = np.zeros(distance.shape)
            ddistance[nonzero] = (-np.subtract.outer(x[:, i], x[:, i])[nonzero] ** 2
                                  / (lengths[i] ** 3 * distance[nonzero]))
            gradient[i] = np.sum(G_x * matern_kernel_diff1_grad(distance, ddistance))
        gradient[D:D + n * r] = ((G_B + G_B.T) @ W).ravel()
        gradient[D + n * r:D + n * (r + 1)] = np.diag(G_B)
        return gradient

    @staticmethod
    def _output_variances(y):
        variances = np.var(y, axis=0)
        fallback = float(np.var(y)) or 1.0
        return np.where(variances > 0.0, variances, fallback)

    def default_hyperparameters(self, x, y):
        """Length scales at the input ranges; B with each output's variance on its diagonal.

        W must not start at zero, where dB/dW vanishes and the optimizer could never leave.
        Its columns are cosines of increasing frequency over the outputs (a DCT basis), so
        that for rank > 1 they start distinct; identical columns would stay identical.
        """
        ranges = np.ptp(x, axis=0)
        variances = self._output_variances(y)
        o = np.arange(self.n_out)
        basis = np.column_stack([np.ones(self.n_out)] +
                                [np.sqrt(2.0) * np.cos(np.pi * c * (o + 0.5) / self.n_out)
                                 for c in range(1, self.rank)])
        W = np.sqrt(0.9 * variances / self.rank)[:, None] * basis
        return np.concatenate([np.where(ranges > 0.0, ranges, 1.0), W.ravel(), 0.1 * variances])

    def default_bounds(self, x, y):
        """Length scales within [range/100, 10 range]; ``|W|`` up to sqrt(10 var); kappa in [var/1000, 10 var]."""
        ranges = np.ptp(x, axis=0)
        ranges = np.where(ranges > 0.0, ranges, 1.0)
        variances = self._output_variances(y)
        w = np.repeat(np.sqrt(10.0 * variances), self.rank)
        return np.vstack([np.column_stack([ranges / 100.0, ranges * 10.0]),
                          np.column_stack([-w, w]),
                          np.column_stack([variances / 1000.0, variances * 10.0])])


class FlatOutputKernel(KroneckerKernel):
    """The Kronecker default above ``options.kronecker.coregionalization_max_outputs`` outputs:
    an anisotropic Matern kernel on the inputs times a Matern kernel on the flat output index
    0 ... n_out-1, with the D + 2 hyperparameters ``[signal variance, l_1, ..., l_D, l_out]``.
    It treats the outputs as a 1-d sequence and respects no other output geometry."""

    def __init__(self, n_out, input_dim):
        self.n_out, self.input_dim = int(n_out), int(input_dim)
        super().__init__(self._input_matern, [self._output_matern])

    def _input_matern(self, x1, x2, hyperparameters):
        D = self.input_dim
        return hyperparameters[0] * matern_kernel_diff1(
            get_anisotropic_distance_matrix(x1, x2, hyperparameters[1:D + 1]), 1)

    def _output_matern(self, hyperparameters):
        outputs = np.arange(self.n_out, dtype=float)
        return matern_kernel_diff1(abs(np.subtract.outer(outputs, outputs)) / hyperparameters[self.input_dim + 1], 1)


#: the samplers :py:func:`fourier_directions` accepts
FOURIER_SAMPLERS = ("orthogonal", "iid", "sobol")


def fourier_directions(n_frequencies, input_dim, method="orthogonal", nu=None, seed=0):
    """The fixed frequency directions of :py:class:`FourierKernel`, one per row: (M, D).

    The arguments are FourierKernel's, described there. ``nu`` rescales every row to a
    multivariate Student-t vector with 2 nu degrees of freedom (the Matern spectral
    density); None leaves the Gaussian one (squared exponential).
    """
    from scipy.stats import norm, qmc
    rng = np.random.default_rng(seed)
    if method == "iid":
        Z = rng.standard_normal((n_frequencies, input_dim))
    elif method == "orthogonal":
        blocks = []
        for _ in range(int(np.ceil(n_frequencies / input_dim))):
            Q, _ = np.linalg.qr(rng.standard_normal((input_dim, input_dim)))
            radii = np.sqrt(rng.chisquare(df=input_dim, size=input_dim))
            blocks.append(radii[:, None] * Q.T)       # the rows of Q.T are orthonormal
        Z = np.vstack(blocks)[:n_frequencies]
    elif method == "sobol":
        u = qmc.Sobol(input_dim, scramble=True, seed=rng).random(n_frequencies)
        Z = norm.ppf(np.clip(u, 1e-12, 1.0 - 1e-12))
    else:
        raise ValueError(f"Unknown Fourier sampler {method!r}; choose one of {FOURIER_SAMPLERS}.")
    if nu is not None:
        u = rng.chisquare(df=2.0 * nu, size=n_frequencies)
        Z = Z * np.sqrt(2.0 * nu / u)[:, None]
    return Z


class LowRankKernel:
    """A kernel of finite rank r, given by its basis functions: k(x, x') = phi(x) phi(x')^T.

    Pass it as ``kernel_function``, and the GP uses the exact low-rank linear algebra by
    itself: K is never formed, K + V is factored by the Woodbury identity and the determinant
    lemma, and the gradient and the posterior stay in factor form. K = Phi Phi^T is positive
    semi-definite for any basis functions.

    Parameters
    ----------
    basis_functions : callable
        ``basis_functions(x, hyperparameters)``, or with ``args`` third: Phi, the r basis
        functions at the points, an array of shape (len(x), r). The GP is Bayesian linear
        regression on them, with independent standard normal weights. They may depend on the
        hyperparameters (a length scale, a signal variance as a common factor sqrt(sigma^2)).
        Localized basis functions (compactly supported bumps, B-splines, finite elements) may
        return Phi as a scipy sparse matrix or array, in any format: the low-rank linear
        algebra, the gradient and the posterior then keep it sparse.
    basis_functions_grad : callable, optional
        ``basis_functions_grad(x, hyperparameters, direction)``: dPhi/dh for hyperparameter
        ``direction``, shape (len(x), r), dense or sparse, or None if Phi does not depend on it.
        gpNova forms dK = dPhi Phi^T + Phi dPhi^T from it, in factor form. Without it, central
        differences of Phi.

    Examples
    --------
    A polynomial basis of degree 3 with a signal variance:

    >>> def basis(x, hps):
    ...     return np.sqrt(hps[0]) * np.column_stack([x[:, 0] ** p for p in range(4)])
    >>> kernel = LowRankKernel(basis)

    :py:class:`FourierKernel` is a ``LowRankKernel`` of random Fourier features.
    """

    def __init__(self, basis_functions, basis_functions_grad=None):
        if not callable(basis_functions):
            raise TypeError("LowRankKernel needs a callable basis_functions(x, hyperparameters) returning "
                            "an array of shape (len(x), r).")
        if _n_parameters(basis_functions) not in (2, 3):
            raise TypeError("basis_functions takes (x, hyperparameters) or (x, hyperparameters, args).")
        if basis_functions_grad is not None and not callable(basis_functions_grad):
            raise TypeError("basis_functions_grad must be a function basis_functions_grad(x, hyperparameters, "
                            "direction) returning dPhi/dh, (len(x), r), or None.")
        self._basis_functions = basis_functions
        self._basis_functions_grad = basis_functions_grad

    def basis(self, x, hyperparameters, args=None):
        """Phi at the points x, (len(x), r), checked: a float array, or a CSR matrix if sparse."""
        f = self._basis_functions
        phi = f(x, hyperparameters) if _n_parameters(f) == 2 else f(x, hyperparameters, args)
        phi = _low_rank_factor(phi)
        if phi.ndim != 2 or phi.shape[0] != len(x):
            raise ValueError(f"basis_functions(x, hyperparameters) must return an array of shape (len(x), r), "
                             f"here ({len(x)}, r); got shape {phi.shape}.")
        return phi

    def basis_derivative(self, x, hyperparameters, direction, args=None):
        """dPhi/dh for one hyperparameter, (len(x), r), dense or CSR, or None if Phi does not depend on it."""
        if self._basis_functions_grad is not None:
            d = self._basis_functions_grad(x, hyperparameters, direction)
        else:
            h = np.asarray(hyperparameters, dtype=float)
            up, down = h.copy(), h.copy()
            epsilon = 1e-8
            up[direction] += epsilon
            down[direction] -= epsilon
            d = (self.basis(x, up, args) - self.basis(x, down, args)) / (2.0 * epsilon)
        if d is None: return None
        d = _low_rank_factor(d)
        return d if (d.count_nonzero() if sparse.issparse(d) else np.any(d)) else None

    def __call__(self, x1, x2, hyperparameters, args=None):
        """K = Phi(x1) Phi(x2)^T as a :py:class:`gpnova.LowRank`, never multiplied out; the same
        factor on both sides when x2 is x1."""
        phi1 = self.basis(x1, hyperparameters, args)
        return LowRank(phi1, phi1 if x2 is x1 else self.basis(x2, hyperparameters, args))

    def gradient(self, x1, x2, hyperparameters, direction=None, args=None):
        """dK/dh in factor form, dPhi(x1) Phi(x2)^T + Phi(x1) dPhi(x2)^T as a LowRank of rank 2r,
        or None for a hyperparameter Phi does not depend on; for all hyperparameters as a list
        (``direction=None``)."""
        if direction is None:
            return [self.gradient(x1, x2, hyperparameters, i, args) for i in range(len(hyperparameters))]
        d1 = self.basis_derivative(x1, hyperparameters, direction, args)
        if d1 is None: return None
        f1 = self.basis(x1, hyperparameters, args)
        if x2 is x1: f2, d2 = f1, d1
        else: f2, d2 = self.basis(x2, hyperparameters, args), self.basis_derivative(x2, hyperparameters, direction, args)
        if d2 is None: d2 = sparse.csr_matrix(f2.shape) if sparse.issparse(f2) else np.zeros_like(f2)
        return LowRank(_hstack_factors([d1, f1]), _hstack_factors([f2, d2]))

    def __repr__(self):
        return f"LowRankKernel({getattr(self._basis_functions, '__name__', self._basis_functions)})"


class FourierKernel(LowRankKernel):
    """A stationary kernel of fixed, finite rank: random Fourier features with ARD length scales.

        k(x, x') = sigma^2 / M  sum_j cos(w_j^T (x - x')),   w_j = z_j / l  (elementwise),

    with M fixed random directions z_j and the hyperparameters
    ``[sigma^2, l_1, ..., l_D]``: D + 1, like the default kernel; any further ones (noise, mean)
    are left alone. Through cos(a - b) = cos a cos b + sin a sin b the kernel is the inner
    product of the basis functions

        phi(x) = sqrt(sigma^2 / M) [cos(w_1^T x), ..., cos(w_M^T x), sin(w_1^T x), ..., sin(w_M^T x)],

    so it is a :py:class:`LowRankKernel` of rank r = 2M, positive semi-definite for any
    hyperparameters, and k(x, x) = sigma^2 exactly. Its basis functions have an analytic
    derivative, so the likelihood gradient is exact.

    As M grows, k tends to the ARD squared exponential kernel (``nu=None``) or the ARD Matern
    kernel of smoothness ``nu``. At finite M it is a kernel of its own, with two properties to
    know: far from each other, points stay correlated at about sigma^2 / sqrt(2M); and since
    every basis function spans the whole domain, the posterior variance away from the data
    shrinks with N ("variance starvation"), which matters wherever decisions depend on it.
    Scale the inputs to [0, 1]; the length scales' lower bound then sets the highest frequency.
    The method is described in ``dev/fixed_rank_fourier_kernel_gpNova.md``.

    Parameters
    ----------
    input_dim : int
        D, the input dimension.
    n_frequencies : int, optional
        M; the rank is 2M. Default 200. Useful when N is much larger than 2M.
    method : str, optional
        How the directions are drawn. ``"orthogonal"`` (the default): orthogonal random
        features, blocks of D mutually orthogonal directions with chi_D-distributed norms
        (Yu et al., 2016), which lowers the variance of the kernel approximation without
        changing its distribution. ``"iid"``: independent standard normal directions.
        ``"sobol"``: scrambled Sobol points through the inverse normal CDF (choose M a
        power of 2).
    nu : float, optional
        None (the default) for the squared exponential kernel; a number for the Matern
        kernel of smoothness nu.
    seed : int, optional
        The random seed of the directions. Default 0. The directions stay fixed for the life
        of the kernel: drawing new ones would make the likelihood a random function of the
        hyperparameters.
    """

    def __init__(self, input_dim, n_frequencies=200, method="orthogonal", nu=None, seed=0):
        if int(input_dim) < 1 or int(n_frequencies) < 1:
            raise ValueError("FourierKernel needs input_dim >= 1 and n_frequencies >= 1.")
        self.input_dim = int(input_dim)
        self.n_frequencies = int(n_frequencies)
        self.method, self.nu, self.seed = method, nu, seed
        self.directions = fourier_directions(self.n_frequencies, self.input_dim, method, nu, seed)
        super().__init__(self.basis_functions, self.basis_functions_grad)

    @property
    def rank(self):
        return 2 * self.n_frequencies

    def _check(self, hps):
        if len(hps) < self.input_dim + 1:
            raise ValueError(f"FourierKernel needs {self.input_dim + 1} hyperparameters "
                             f"[signal variance, {self.input_dim} length scales], got {len(hps)}.")

    def _projections(self, x, hps):
        """P[a, j] = w_j^T x_a, (len(x), M)."""
        return np.asarray(x, dtype=float) @ (self.directions / np.asarray(hps[1:self.input_dim + 1])).T

    def basis_functions(self, x, hps):
        """phi(x), (len(x), 2M)."""
        self._check(hps)
        P = self._projections(x, hps)
        return np.sqrt(hps[0] / self.n_frequencies) * np.hstack([np.cos(P), np.sin(P)])

    def basis_functions_grad(self, x, hps, direction):
        """dphi/dh, (len(x), 2M): phi / (2 sigma^2) for the signal variance, analytic for a
        length scale, None for a hyperparameter beyond the D + 1 of this kernel."""
        self._check(hps)
        if direction > self.input_dim: return None
        if direction == 0: return self.basis_functions(x, hps) / (2.0 * hps[0])
        i = direction - 1
        P = self._projections(x, hps)
        # dP/dl_i = -x_i z_ji / l_i^2
        dP = -np.outer(np.asarray(x, dtype=float)[:, i], self.directions[:, i]) / hps[1 + i] ** 2
        return np.sqrt(hps[0] / self.n_frequencies) * np.hstack([-np.sin(P) * dP, np.cos(P) * dP])

    def __repr__(self):
        return f"FourierKernel(input_dim={self.input_dim}, n_frequencies={self.n_frequencies})"


# --------------------------------------------------------------------------
# SparseKernel: a compactly supported kernel, evaluated pairwise, with its worst-case support.
# A GP with a SparseKernel builds the mask -- every pair of data points that can covary -- once
# from the support, and evaluates the kernel only there (gpnova.mask, the per-GP state that
# SparseKernel.bind creates; dev/kernel_return_types.md section 4). The kernel is paired: it gets two
# arrays of equal length and returns one value per row; it never sees the mask. The support is
# the worst case and the user's responsibility, so the kernel must be monotonic in its
# hyperparameters; it may be non-stationary. A radius goes through a KD-tree
# (distance_support), never through the Gram matrix.

#: Pairs per kernel call. The gathered points of one call hold 2 * PAIR_CHUNK * D floats,
#: 48 MB in 3-D, whatever the size of the mask; on the host one call runs per thread.
PAIR_CHUNK = 1 << 20

#: Point sets at least this large get the threaded pair search (_unit_ball_pairs).
PARALLEL_PAIRS_MIN = 1 << 17


def _cpu_threads():
    return os.cpu_count() or 1


def _take(x, idx):
    """The points of x at the indices idx: an array for Euclidean points, a list otherwise."""
    if isinstance(x, list): return [x[k] for k in idx]
    return x[idx]


def _euclidean(x, what):
    if isinstance(x, list):
        raise TypeError(f"A support radius needs Euclidean points, a 2-d array; {what} is a list. For other "
                        f"input spaces, give the SparseKernel a support function instead.")
    x = np.asarray(x, dtype=float)
    if x.ndim != 2: raise ValueError(f"{what} must be a 2-d array (points x dimensions), got shape {x.shape}.")
    return x


def _radii(r, n):
    """A radius function's output: one positive, finite radius per point."""
    r = np.asarray(r, dtype=float)
    if r.shape != (n,) or not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError(f"A support radius function must return one positive, finite radius per point, "
                         f"shape ({n},); got shape {r.shape}.")
    return r


def _pairs_from_lists(lists):
    """KD-tree neighbor lists (one list per query point) as index pairs."""
    lengths = np.fromiter((len(neighbors) for neighbors in lists), dtype=np.int64, count=len(lists))
    i = np.repeat(np.arange(len(lists), dtype=np.int64), lengths)
    if not lengths.sum(): return i, np.empty(0, dtype=np.int64)
    return i, np.concatenate([np.asarray(neighbors, dtype=np.int64) for neighbors in lists])


def _sorted_unique(i, j, n2):
    """The pairs, without duplicates, sorted by (i, j)."""
    key = np.unique(np.asarray(i, dtype=np.int64) * n2 + np.asarray(j, dtype=np.int64))
    return key // n2, key % n2


def _unit_ball_pairs(z, threads=None):
    """The pairs i < j with |z_i - z_j| <= 1, an (m, 2) int64 array in no particular order.

    A KD-tree's pair search is serial, and at gp2Scale sizes it is most of the mask's
    construction (measured: 15 s of 46 s at 6.7 million points). Large point sets are cut
    into slabs along the widest coordinate, each searched with its own tree in a thread
    (scipy releases the GIL in the search). A slab also holds the points up to 1 beyond its
    upper edge, so every pair is found; it keeps the pairs whose lower point (along that
    coordinate) it owns, so every pair is kept exactly once.
    """
    n = len(z)
    threads = _cpu_threads() if threads is None else threads
    if n >= PARALLEL_PAIRS_MIN and threads > 1:
        axis = int(np.argmax(np.ptp(z, axis=0)))
        c = z[:, axis]
        order = np.argsort(c, kind="stable")
        cs = c[order]
        # equal point counts, but slabs at least 2 wide, so that the halo stays the smaller part
        n_slabs = min(4 * threads, int((cs[-1] - cs[0]) // 2))
    else:
        n_slabs = 1
    if n_slabs < 2:
        return cKDTree(z).query_pairs(1.0, output_type="ndarray")
    edges = np.append(cs[(np.arange(n_slabs) * n) // n_slabs], np.inf)

    def slab(k):
        a, b = np.searchsorted(cs, edges[k], "left"), np.searchsorted(cs, edges[k + 1], "left")
        if b <= a: return np.empty((0, 2), dtype=np.int64)  # an edge repeated by tied coordinates
        # the halo: everything within 1 of the slab, with a margin for rounding in the distances
        h = np.searchsorted(cs, edges[k + 1] + 1.0 + 1e-9 * (1.0 + abs(edges[k + 1])), "right")
        p = cKDTree(z[order[a:h]]).query_pairs(1.0, output_type="ndarray")
        p = p[np.minimum(cs[a + p[:, 0]], cs[a + p[:, 1]]) < edges[k + 1]]  # the lower point is owned here
        p = order[a + p]
        p.sort(axis=1)  # i < j in the original numbering
        return p

    with _ThreadPoolExecutor(threads) as pool:
        return np.concatenate(list(pool.map(slab, range(n_slabs))))


def _radius_array(radius, dim):
    """A scalar or per-dimension support radius as an array, validated."""
    r = np.asarray(radius, dtype=float)
    if r.shape not in ((), (dim,)) or not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError(f"A support radius must be one positive number or one per dimension, "
                         f"shape ({dim},); got {radius!r}.")
    return r


def support_tree(x, radius):
    """A KD-tree of the points x for repeated :py:func:`distance_support` queries against them.

    Pass it as ``tree1`` with the same x and radius. gpNova keeps one for the data of a
    masked gp2Scale GP (with the mask), so that a posterior call searches only around the
    prediction points: at 18.8 million 3-d points the tree takes 4.4 s to build and holds
    0.8 GB (46 bytes per point), and 2000 prediction points are searched in 7 ms.

    Parameters
    ----------
    x : np.ndarray
        Points, (N, D).
    radius : float or np.ndarray
        A scalar or one radius per dimension, as in :py:func:`distance_support`. A radius
        function has no tree; its queries go from both sides.
    """
    x = _euclidean(x, "x")
    # unbalanced: built in 60% of the time, searched as fast (measured at 18.8 million points)
    return cKDTree(x / _radius_array(radius, x.shape[1]), balanced_tree=False)


def distance_support(x1, x2=None, radius=1.0, tree1=None):
    """The index pairs (i, j) for which x1[i] and x2[j] lie within a support radius.

    This is the KD-tree search gpNova uses to build the mask of a :py:class:`SparseKernel`
    with a support radius; it is public so that a support function can use it too. No
    kernel value is computed.

    Parameters
    ----------
    x1 : np.ndarray
        Points, (N1, D).
    x2 : np.ndarray, optional
        Points, (N2, D). The default, None, means x1 with itself; only the upper triangle
        is returned then, the pairs with i <= j, diagonal included.
    radius : float, np.ndarray or callable
        A scalar, the same radius everywhere; an array of D radii, one per dimension (an
        axis-aligned ellipsoid, for anisotropic kernels); or a function ``radius(x)``
        returning one radius per point, for non-stationary kernels. With radii per point, a
        pair is in the support when its distance is at most the larger of its two radii.
    tree1 : scipy.spatial.cKDTree, optional
        A KD-tree of x1 that gpNova keeps for repeated searches against the same points
        (``gpnova.kernels.support_tree(x1, radius)``; x2 given, scalar or per-dimension
        radius): x2's points are then searched in it, and x1 is not read. Not needed in a
        support function.

    Returns
    -------
    i, j : np.ndarray
        The pairs, int64, sorted by (i, j).
    """
    symmetric = x2 is None
    x1 = _euclidean(x1, "x1")
    x2 = x1 if symmetric else _euclidean(x2, "x2")
    if x1.shape[1] != x2.shape[1]:
        raise ValueError(f"x1 and x2 have {x1.shape[1]} and {x2.shape[1]} dimensions.")
    n1, n2 = len(x1), len(x2)
    if n1 == 0 or n2 == 0: return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

    if callable(radius):
        r1 = _radii(radius(x1), n1)
        r2 = r1 if symmetric else _radii(radius(x2), n2)
        # d <= max(r_i, r_j) is the union of d <= r_i (queried from x1) and d <= r_j (from x2)
        i, j = _pairs_from_lists(cKDTree(x2).query_ball_point(x1, r1, return_sorted=False))
        if symmetric:
            # the pairs found from x2 are the transposes of these; keep each pair once, i <= j
            return _sorted_unique(np.minimum(i, j), np.maximum(i, j), n2)
        jj, ii = _pairs_from_lists(cKDTree(x1).query_ball_point(x2, r2, return_sorted=False))
        return _sorted_unique(np.concatenate([i, ii]), np.concatenate([j, jj]), n2)

    r = _radius_array(radius, x1.shape[1])
    # a radius per dimension is a unit ball after rescaling each axis by it
    if symmetric:
        p = _unit_ball_pairs(x1 / r)
        diagonal = np.arange(n1, dtype=np.int64)
        return _sorted_unique(np.concatenate([p[:, 0], diagonal]), np.concatenate([p[:, 1], diagonal]), n2)
    # One tree, the other set's points searched in it, in threads; at 18.8 million points and
    # 2000 queries 7 ms, against 1.7 s for the dual-tree search. The tree goes on the larger
    # set, so that the neighbor lists (one per query) are the fewer.
    if tree1 is not None and (tree1.n != n1 or tree1.m != x1.shape[1]):
        raise ValueError(f"tree1 holds {tree1.n} points of {tree1.m} dimensions, x1 {n1} of {x1.shape[1]}: "
                         f"it must be support_tree(x1, radius).")
    if tree1 is not None or n1 >= n2:
        tree = cKDTree(x1 / r, balanced_tree=False) if tree1 is None else tree1
        j, i = _pairs_from_lists(tree.query_ball_point(x2 / r, 1.0, return_sorted=False, workers=-1))
    else:
        i, j = _pairs_from_lists(cKDTree(x2 / r, balanced_tree=False).query_ball_point(
            x1 / r, 1.0, return_sorted=False, workers=-1))
    return _sorted_unique(i, j, n2)


class SparseKernel:
    """A compactly supported kernel, evaluated pairwise, with its worst-case support.

    Pass it as ``kernel_function``: the GP then builds the *mask*, every pair of data points
    that can covary, once from the support, and calls the kernel only at the mask's entries
    (:py:class:`gpnova.GP`, Notes, "Sparse kernels and the mask"). ``gp2Scale``, a
    ``dask_client`` and the size of the mask decide only whether the evaluation is
    distributed. A sparse K is full rank; for a sparse near field plus a low-rank far field,
    combine a ``SparseKernel`` with a :py:class:`LowRankKernel` in a
    :py:class:`SparsePlusLowRankKernel`.

    Parameters
    ----------
    kernel : callable
        ``kernel(x1, x2, hps)``, or ``kernel(x1, x2, hps, args)`` to receive the GP's
        ``args``. **Paired**: x1 and x2 have the same length, the rows of the pairs found in
        the support, and the kernel returns the 1-D array of k(x1[k], x2[k]), not a matrix.
        The point sets themselves may differ in size (data and prediction points); gpNova
        gathers the pairs between them before calling the kernel.
    support_radius : float, np.ndarray or callable
        The worst-case support as a radius: a scalar, one radius per dimension, or a function
        ``support_radius(x)`` returning one radius per point (see :py:func:`distance_support`).
        gpNova builds the mask from it with a KD-tree. Needs Euclidean inputs.
    support : callable
        The worst-case support as a function ``support(x1, x2) -> (i, j)``: two 1-d integer
        arrays, every pair of rows ``(x1[i[k]], x2[j[k]])`` that can be nonzero, for supports
        that are not balls (periodic domains, landmark overlap, graphs) and for non-Euclidean
        inputs. It is called with the data on both sides, where each pair may come once, in
        either order, and the diagonal is added; and with the data and prediction points, or
        old and appended points, where it must return all pairs. Duplicates are removed.
        Give ``support_radius`` or ``support``, exactly one.

    Notes
    -----
    Either support is the **worst case**, the largest support at any hyperparameters the GP
    will be evaluated at, and the user is responsible for it: a support too small drops
    covariance entries silently. A kernel whose support grows monotonically in its
    hyperparameters has such a worst case; it may be non-stationary.

    Calling the object, ``kernel(x1, x2, hps)``, evaluates **all** pairs and returns a CSR
    matrix, zeros dropped: a reference, N1 x N2 evaluations. A GP never does that.

    The kernel is called from several threads at once, so it must not keep state between
    calls. How the GP uses the object: :py:class:`gpnova.GP`, Notes, "Sparse kernels and the
    mask".

    Examples
    --------
    A radius per dimension, for an anisotropic kernel: the upper bounds of its length scales.

    >>> from gpnova import GP, SparseKernel
    >>> from gpnova.kernels import wendland_anisotropic_paired
    >>> sk = SparseKernel(wendland_anisotropic_paired, support_radius=np.array([0.1, 0.02]))
    >>> gp = GP(x, y, init_hyperparameters=np.array([1.0, 0.05, 0.01]), kernel_function=sk)

    A radius function, for a non-stationary kernel: a Wendland kernel in the warped coordinate
    g(x) = x + 2 x^2 on [0, 1], whose range shrinks fivefold from x = 0 to x = 1. Since
    g'(x) = 1 + 4x grows, two points within reach are at most 0.04 / g'(x) apart, for the
    larger of their two radii (0.04 is the upper bound of the length scale).

    >>> def warped(x1, x2, hps):
    ...     g = lambda x: x[:, :1] + 2.0 * x[:, :1] ** 2
    ...     return wendland_anisotropic_paired(g(x1), g(x2), hps)
    >>> sk = SparseKernel(warped, support_radius=lambda x: 0.04 / (1.0 + 4.0 * x[:, 0]))

    A support function, for a support that is not a ball: points on a circle of circumference
    1, where x = 0.99 and x = 0.01 are neighbors. The radius search
    :py:func:`distance_support` does the work, on three copies of the circle. (The Wendland
    kernel of the distance along a circle stays positive definite while its support is
    shorter than half the circumference.)

    >>> from gpnova import distance_support
    >>> def periodic_wendland(x1, x2, hps):   # of the distance along the circle
    ...     d = np.abs(x1[:, :1] - x2[:, :1])
    ...     return wendland_anisotropic_paired(np.minimum(d, 1.0 - d), np.zeros_like(d), hps)
    >>> def on_circle(x1, x2):
    ...     pairs = [distance_support(x1, x2 + shift, 0.04) for shift in (-1.0, 0.0, 1.0)]
    ...     return np.concatenate([i for i, _ in pairs]), np.concatenate([j for _, j in pairs])
    >>> sk = SparseKernel(periodic_wendland, support=on_circle)

    A support function on a non-Euclidean input space: words covary only when they start with
    the same letter (fine for small sets; group by letter for large ones).

    >>> def word_kernel(x1, x2, hps):   # paired, on lists of words
    ...     same = np.array([a[0] == b[0] for a, b in zip(x1, x2)])
    ...     dlen = np.array([len(a) - len(b) for a, b in zip(x1, x2)], dtype=float)
    ...     return hps[0] * same * np.exp(-dlen ** 2 / hps[1])
    >>> def same_first_letter(x1, x2):
    ...     return np.nonzero(np.equal.outer([w[0] for w in x1], [w[0] for w in x2]))
    >>> sk = SparseKernel(word_kernel, support=same_first_letter)
    """

    def __init__(self, kernel, support_radius=None, support=None):
        if not callable(kernel):
            raise TypeError("SparseKernel needs a callable kernel(x1, x2, hps), paired: one value per row.")
        if support_radius is not None and support is not None:
            raise ValueError("Give a SparseKernel support_radius or support, not both.")
        if support_radius is None and support is None:
            raise ValueError("A SparseKernel needs its worst-case support: a support_radius (a number, one per "
                             "dimension, or a function of the points) or a support function. The mask is built "
                             "from it. A kernel without a known support is a plain kernel_function returning a "
                             "(sparse) matrix.")
        if support is not None and not callable(support):
            raise TypeError("support must be a function support(x1, x2) -> (i, j).")
        if support_radius is not None and not callable(support_radius):
            r = np.asarray(support_radius, dtype=float)
            if r.ndim > 1 or not np.all(np.isfinite(r)) or np.any(r <= 0):
                raise ValueError(f"support_radius must be a positive number, one per dimension, or a function "
                                 f"of the points; got {support_radius!r}.")
            support_radius = r
        self.kernel = kernel
        self.support_radius = support_radius
        self.support = support
        self._n_params = len(inspect.signature(kernel).parameters)
        if self._n_params not in (3, 4):
            raise TypeError("The kernel of a SparseKernel takes (x1, x2, hps) or (x1, x2, hps, args).")
        # set only for gpNova's default kernel: the hyperparameters that are its radius (see
        # wendland_sparse_kernel), so that the GP can derive the radius from the bounds
        self.radius_hyperparameters = None

    @property
    def sparse_kernel(self):
        """The kernel itself, the part evaluated on the mask (a SparsePlusLowRankKernel's is its near field)."""
        return self

    def bind(self, prior, batch_size):
        """The per-GP state of the mask -- the mask, its search tree, the scattered parts -- for
        the GP whose prior this is (``gpnova.mask.MaskedCovariance``). The kernel itself
        keeps no state, so it can serve several GPs."""
        from .mask import MaskedCovariance
        return MaskedCovariance(prior, batch_size)

    def covariance(self, S, x1, x2, hps, args=None):
        """The covariance from its values on the mask, S: S itself, a sparse matrix."""
        return S

    def with_radius(self, support_radius):
        """A copy with another support radius (the same kernel)."""
        k = SparseKernel(self.kernel, support_radius=support_radius)
        k.radius_hyperparameters = self.radius_hyperparameters
        return k

    def support_tree(self, x):
        """A KD-tree of x for repeated ``pairs(x, x2, tree1=...)``, or None when the support
        is not a scalar or per-dimension radius (see :py:func:`support_tree`)."""
        if self.support_radius is None or callable(self.support_radius): return None
        return support_tree(x, self.support_radius)

    def pairs(self, x1, x2=None, tree1=None):
        """The pairs in the support: of x1 with itself (x2=None; i <= j, diagonal included),
        or of x1 with x2 (all pairs). int64 arrays, sorted by (i, j). ``tree1`` is
        ``support_tree(x1)``, reused across calls (ignored without a radius)."""
        if self.support_radius is not None:
            return distance_support(x1, x2, self.support_radius, tree1=None if callable(self.support_radius) else tree1)
        n1, n2 = len(x1), len(x1 if x2 is None else x2)
        i, j = self.support(x1, x1 if x2 is None else x2)
        i, j = np.asarray(i), np.asarray(j)
        if (i.ndim != 1 or i.shape != j.shape or not np.issubdtype(i.dtype, np.integer)
                or not np.issubdtype(j.dtype, np.integer)):
            raise ValueError("A support function must return two 1-d integer arrays (i, j) of equal length.")
        if len(i) and (i.min() < 0 or j.min() < 0 or i.max() >= n1 or j.max() >= n2):
            raise ValueError(f"A support function returned indices outside the point sets ({n1} and {n2} points).")
        if x2 is not None: return _sorted_unique(i, j, n2)
        # with itself: each pair once, as i <= j, and the diagonal always (k(x, x) > 0, and V goes there)
        diagonal = np.arange(n1, dtype=np.int64)
        return _sorted_unique(np.concatenate([np.minimum(i, j), diagonal]),
                              np.concatenate([np.maximum(i, j), diagonal]), n2)

    def values(self, x1, x2, hps, args=None):
        """The paired kernel: one value per row of x1 and x2, checked."""
        v = self.kernel(x1, x2, hps) if self._n_params == 3 else self.kernel(x1, x2, hps, args)
        v = np.asarray(v, dtype=float)
        if v.shape != (len(x1),):
            raise ValueError(f"The kernel of a SparseKernel is paired: for {len(x1)} pairs of points it must "
                             f"return {len(x1)} values, shape ({len(x1)},); got shape {v.shape}.")
        return v

    def evaluate(self, x1, x2, i, j, hps, args=None, chunk=PAIR_CHUNK, threads=None):
        """k(x1[i[k]], x2[j[k]]) for every pair, in chunks of pairs; a 1-D array.

        The chunks run in a thread pool, one per CPU by default (numpy releases the GIL in
        the gathers and the arithmetic; measured 3x faster on 16 cores), so the kernel is
        called from several threads at once and must not keep state between calls.
        ``threads=1`` evaluates serially; the dask workers do, their own threads already
        run in parallel.
        """
        out = np.empty(len(i))
        starts = range(0, len(i), chunk)

        def one(a):
            b = min(a + chunk, len(i))
            out[a:b] = self.values(_take(x1, i[a:b]), _take(x2, j[a:b]), hps, args)

        threads = _cpu_threads() if threads is None else threads
        if threads <= 1 or len(starts) <= 1:
            for a in starts: one(a)
        else:
            with _ThreadPoolExecutor(min(threads, len(starts))) as pool:
                list(pool.map(one, starts))  # list() re-raises a kernel's exception here
        return out

    def __call__(self, x1, x2, hps, args=None):
        """k(x1, x2) as a CSR matrix: every pair evaluated, zeros dropped (no mask)."""
        n1, n2 = len(x1), len(x2)
        rows = max(1, PAIR_CHUNK // max(n2, 1))
        vals, ii, jj = [], [], []
        for a in range(0, n1, rows):
            b = min(a + rows, n1)
            i = np.repeat(np.arange(a, b), n2)
            j = np.tile(np.arange(n2), b - a)
            v = self.values(_take(x1, i), _take(x2, j), hps, args)
            keep = v != 0.0
            vals.append(v[keep]); ii.append(i[keep]); jj.append(j[keep])
        if not vals: return sparse.csr_matrix((n1, n2))
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(ii), np.concatenate(jj))), shape=(n1, n2))

    def __repr__(self):
        if self.support is not None: support = f"support={getattr(self.support, '__name__', self.support)}"
        elif callable(self.support_radius): support = "support_radius=<function>"
        else: support = f"support_radius={self.support_radius}"
        return f"SparseKernel({getattr(self.kernel, '__name__', self.kernel)}, {support})"


class SparsePlusLowRankKernel:
    """A sparse near field plus a low-rank far field (SPARKLE): k = k_sparse + phi(x) phi(x')^T.

    The near field is a :py:class:`SparseKernel`, evaluated on its mask exactly as a
    ``SparseKernel`` alone would be -- the same support, distribution and appends; the far
    field is a :py:class:`LowRankKernel`. K is kept as these two parts, never added up: the GP
    solves with the sparse part plus the noise and corrects for the far field exactly, by the
    Woodbury identity and the determinant lemma. The far field carries the long-range
    correlation, so the near field can keep a much shorter support. Training is
    derivative-free, as for any sparse K.

    Parameters
    ----------
    sparse_kernel : SparseKernel
        The near field, with its worst-case support.
    low_rank_kernel : LowRankKernel
        The far field, given by its basis functions.
    operator : bool, optional
        How the GP solves with K + V = (S + V) + Phi Phi^T. False (the default): the Woodbury
        identity, one solve with S + V per basis function for every new set of
        hyperparameters, exact when ``linalg_mode`` names an exact solver for S + V. True:
        K + V is applied as an operator, one sparse product plus two products with Phi, and
        solved by one preconditioned conjugate-gradient run per right-hand side, whatever the
        rank; the preconditioner holds the far field exactly and the diagonal of S + V. The
        log-determinant is then the preconditioner's, exact, plus a stochastic estimate of
        the rest (``options.logdet``; a ``seed`` makes it a deterministic function of the
        hyperparameters). Only the linear algebra changes, not the model. Choose it for
        training with hundreds of basis functions or a dense near field, where the solves
        with S + V per basis function dominate. The preconditioner does nothing for the near
        field, so a solve takes as many iterations as conjugate gradients without a
        preconditioner on S + V: tens when the noise is comparable to the signal, hundreds
        when it is much smaller. ``options.preconditioner.type`` ``"ichol"`` or ``"ichol0"``
        (the ilupp package; no other type applies) puts the incomplete Cholesky factor of
        S + V in the place of its diagonal, on the CPU only: a few iterations per solve at
        any noise, and a log-determinant estimate 10 to 2000 times more precise per probe,
        for one factorization per set of hyperparameters; where that factorization breaks
        down, the diagonal is used, with a warning. The measurements are in the
        :py:class:`gpnova.GP` Notes ("Sparse plus low rank"). Several
        right-hand sides (posterior covariances) are solved in blocks of
        ``options.krylov.block_size`` (32 when not set). ``linalg_mode`` names the solver for
        K + V: ``"sparseCGpre"`` (the default), ``"sparseCG"``, ``"sparseMINRESpre"`` or
        ``"sparseMINRES"``; with ``compute_device="gpu"`` the conjugate gradients and the
        log-determinant run on the GPUs.

    Examples
    --------
    The two parts share the hyperparameter vector and each reads its own entries: here the
    near field ``hps[0:2]`` (signal variance, length scale) and the far field ``hps[2:4]``.

    >>> fourier = FourierKernel(input_dim=1, n_frequencies=30)
    >>> def near(x1, x2, hps):                 # paired, as in any SparseKernel
    ...     return wendland_anisotropic_paired(x1, x2, hps[0:2])
    >>> def far(x, hps):                       # the far field's basis functions
    ...     return fourier.basis_functions(x, hps[2:4])
    >>> kernel = SparsePlusLowRankKernel(SparseKernel(near, support_radius=0.01), LowRankKernel(far))
    """

    def __init__(self, sparse_kernel, low_rank_kernel, operator=False):
        if not isinstance(sparse_kernel, SparseKernel):
            raise TypeError("The near field of a SparsePlusLowRankKernel is a SparseKernel (a paired kernel "
                            "with its support).")
        if not isinstance(low_rank_kernel, LowRankKernel):
            raise TypeError("The far field of a SparsePlusLowRankKernel is a LowRankKernel (given by its basis "
                            "functions).")
        self.sparse_kernel = sparse_kernel
        self.low_rank_kernel = low_rank_kernel
        self.operator = bool(operator)

    # the mask machinery reads the near field
    @property
    def support_radius(self):
        return self.sparse_kernel.support_radius

    @property
    def radius_hyperparameters(self):
        return self.sparse_kernel.radius_hyperparameters

    def with_radius(self, support_radius):
        """A copy whose near field has another support radius."""
        return SparsePlusLowRankKernel(self.sparse_kernel.with_radius(support_radius), self.low_rank_kernel,
                                       self.operator)

    def pairs(self, x1, x2=None, tree1=None):
        return self.sparse_kernel.pairs(x1, x2, tree1=tree1)

    def support_tree(self, x):
        return self.sparse_kernel.support_tree(x)

    def evaluate(self, x1, x2, i, j, hps, args=None, chunk=PAIR_CHUNK, threads=None):
        return self.sparse_kernel.evaluate(x1, x2, i, j, hps, args, chunk=chunk, threads=threads)

    def bind(self, prior, batch_size):
        """The per-GP state of the near field's mask (see :py:meth:`SparseKernel.bind`)."""
        from .mask import MaskedCovariance
        return MaskedCovariance(prior, batch_size)

    def covariance(self, S, x1, x2, hps, args=None):
        """The covariance from the near field's values on the mask, S: S plus the far field."""
        return SparsePlusLowRank(S, self.low_rank_kernel(x1, x2, hps, args), self.operator)

    def __call__(self, x1, x2, hps, args=None):
        """k(x1, x2) with the near field on all pairs (a reference; a GP uses the mask)."""
        return SparsePlusLowRank(self.sparse_kernel(x1, x2, hps, args), self.low_rank_kernel(x1, x2, hps, args),
                                 self.operator)

    def __repr__(self):
        return f"SparsePlusLowRankKernel({self.sparse_kernel!r}, {self.low_rank_kernel!r})"


#: The kernel classes that declare a structure; a plain kernel function returns a dense or sparse matrix.
KERNEL_CLASSES = (SparseKernel, SparsePlusLowRankKernel, LowRankKernel, KroneckerKernel)


def wendland_anisotropic_paired(x1, x2, hps):
    """The anisotropic Wendland kernel of the gp2Scale default, paired: k(x1[k], x2[k]).

    Hyperparameters ``[signal variance, length scale per dimension]``, as
    :py:func:`gpnova.kernels.wendland_anisotropic_gp2Scale_cpu`; the length scales are the
    semi-axes of the support ellipsoid.
    """
    d = np.sqrt(np.sum(((np.asarray(x1, dtype=float) - x2) / hps[1:1 + np.shape(x1)[1]]) ** 2, axis=1))
    d = np.minimum(d, 1.0)
    return hps[0] * (1. - d) ** 8 * (32. * d ** 3 + 25. * d ** 2 + 8. * d + 1.)


def wendland_sparse_kernel(radius):
    """The anisotropic Wendland kernel as a :py:class:`SparseKernel`, with the upper bounds of
    its length scales as the support radius: hyperparameters ``[signal variance, l_1, ...,
    l_D]``, as for gp2Scale's default kernel, which it replaces when passed as
    ``kernel_function`` (the mask instead of the blocks). Its radius is hyperparameters 1 ... D,
    so the GP rebuilds the mask when training gets other bounds or the hyperparameters go
    beyond the radius.

    Parameters
    ----------
    radius : float or np.ndarray
        The upper bounds of the length scales, one per dimension (or one for all).
    """
    k = SparseKernel(wendland_anisotropic_paired, support_radius=np.asarray(radius, dtype=float))
    k.radius_hyperparameters = np.arange(1, 1 + len(np.atleast_1d(radius)))
    return k
