import importlib
import inspect
import warnings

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
        ``options`` (see :py:class:`WithGPOptions`).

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


class CoregionalizationKernel:
    """The intrinsic coregionalization model (ICM) for ``GP(multi_task_mode='kronecker')``: K = K_x kron B.

    K_x is the anisotropic Matern kernel (first-order differentiable, unit variance) on the
    inputs, and B = W W^T + diag(kappa) the coregionalization matrix of the outputs, with
    W of shape (n_out, rank): ``rank`` latent processes shared by all outputs, and one
    independent process per output. B carries the whole scale -- a signal variance on K_x
    would only duplicate it. The hyperparameters are

        [l_1, ..., l_D, W (row-major, n_out * rank), kappa_1, ..., kappa_n_out]

    The default kernel of ``GP(multi_task_mode='kronecker')`` up to ``COREGIONALIZATION_MAX_OUTPUTS``
    outputs, and usable explicitly as ``kernel_function`` (e.g. with another rank). Its
    likelihood gradient is exact and nearly free: :py:meth:`chain_rule` maps the gradient of
    the likelihood with respect to K_x and B to the hyperparameters directly.
    """

    def __init__(self, n_out, rank=1):
        self.n_out = int(n_out)
        self.rank = int(rank)

    def n_hyperparameters(self, input_dim):
        return input_dim + self.n_out * (self.rank + 1)

    def _split(self, hyperparameters, input_dim):
        n, r = self.n_out, self.rank
        return (hyperparameters[:input_dim],
                np.reshape(hyperparameters[input_dim:input_dim + n * r], (n, r)),
                hyperparameters[input_dim + n * r:input_dim + n * (r + 1)])

    def __call__(self, x1, x2, hyperparameters):
        lengths, W, kappa = self._split(hyperparameters, x1.shape[1])
        K_x = matern_kernel_diff1(get_anisotropic_distance_matrix(x1, x2, lengths), 1)
        return [K_x, W @ W.T + np.diag(kappa)]

    def chain_rule(self, x, hyperparameters, factor_gradients):
        """dL/dh for every hyperparameter, given G_x = dL/dK_x and G_B = dL/dB.

        Exact: d<G_B, W W^T>/dW = (G_B + G_B^T) W and d<G_B, diag(kappa)>/dkappa = diag(G_B);
        for a length scale, the analytic Matern derivative. O(D n_x^2 + n_out^2 rank).
        Indices outside this kernel's range (mean or noise hyperparameters) get zero.
        """
        G_x, G_B = factor_gradients
        D, n, r = x.shape[1], self.n_out, self.rank
        lengths, W, _ = self._split(hyperparameters, D)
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


#: the samplers :py:func:`fourier_directions` accepts
FOURIER_SAMPLERS = ("orthogonal", "iid", "sobol")


def fourier_directions(n_frequencies, input_dim, method="orthogonal", nu=None, seed=0):
    """The fixed frequency directions of :py:class:`FourierKernel`, one per row: (M, D).

    Parameters
    ----------
    n_frequencies : int
        M, the number of frequencies.
    input_dim : int
        D, the input dimension.
    method : str, optional
        ``"orthogonal"`` (the default): orthogonal random features, blocks of D mutually
        orthogonal rows with chi_D-distributed norms (Yu et al., 2016), which lowers the
        variance of the kernel approximation without changing its distribution.
        ``"iid"``: independent standard normal rows. ``"sobol"``: scrambled Sobol points
        through the inverse normal CDF (choose M a power of 2).
    nu : float, optional
        None (the default) for the squared exponential kernel (Gaussian spectral density);
        a number for the Matern kernel of smoothness nu, by rescaling every row to a
        multivariate Student-t vector with 2 nu degrees of freedom.
    seed : int, optional
        The random seed. The directions must stay fixed for the life of a GP: drawing new
        ones would make the likelihood a random function of the hyperparameters.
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


class FourierKernel:
    """A stationary kernel of fixed, finite rank: random Fourier features with ARD length scales.

        k(x, x') = sigma^2 / M  sum_j cos(w_j^T (x - x')),   w_j = z_j / l  (elementwise),

    with M fixed directions z_j (:py:func:`fourier_directions`) and the hyperparameters
    ``[sigma^2, l_1, ..., l_D]``: D + 1, like the default kernel; any further ones (noise, mean)
    are left alone. Through cos(a - b) = cos a cos b + sin a sin b the kernel is the inner
    product of the features

        phi(x) = sqrt(sigma^2 / M) [cos(w_1^T x), ..., cos(w_M^T x), sin(w_1^T x), ..., sin(w_M^T x)],

    so it returns ``LowRank(phi(x1), phi(x2))``: rank r = 2M, positive semi-definite for any
    hyperparameters, and k(x, x) = sigma^2 exactly. A GP with this kernel uses the low-rank
    mode on its own -- K is never formed -- at O(N r^2) per likelihood evaluation and O(N r)
    memory, and the likelihood gradient comes from :py:meth:`gradient`, also without forming
    any N x N matrix.

    As M grows, k tends to the ARD squared exponential kernel (``nu=None``) or the ARD Matern
    kernel of smoothness ``nu``. At finite M it is a kernel of its own, with two properties to
    know: far from each other, points stay correlated at about sigma^2 / sqrt(2M); and since
    every feature spans the whole domain, the posterior variance away from the data shrinks
    with N ("variance starvation"), which matters wherever decisions depend on it. Scale the
    inputs to [0, 1]; the length scales' lower bound then sets the highest frequency. The
    method is described in ``dev/fixed_rank_fourier_kernel_gpNova.md``.

    Parameters
    ----------
    input_dim : int
        D, the input dimension.
    n_frequencies : int, optional
        M; the rank is 2M. Default 200. Useful when N is much larger than 2M.
    method, nu, seed
        Passed to :py:func:`fourier_directions`: the sampler (``"orthogonal"`` by default),
        the Matern smoothness (None, squared exponential), and the seed (0).
    """

    def __init__(self, input_dim, n_frequencies=200, method="orthogonal", nu=None, seed=0):
        if int(input_dim) < 1 or int(n_frequencies) < 1:
            raise ValueError("FourierKernel needs input_dim >= 1 and n_frequencies >= 1.")
        self.input_dim = int(input_dim)
        self.n_frequencies = int(n_frequencies)
        self.method, self.nu, self.seed = method, nu, seed
        self.directions = fourier_directions(self.n_frequencies, self.input_dim, method, nu, seed)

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

    def features(self, x, hps):
        """phi(x), (len(x), 2M)."""
        self._check(hps)
        P = self._projections(x, hps)
        return np.sqrt(hps[0] / self.n_frequencies) * np.hstack([np.cos(P), np.sin(P)])

    def __call__(self, x1, x2, hps):
        f1 = self.features(x1, hps)
        return LowRank(f1, f1 if x2 is x1 else self.features(x2, hps))

    def gradient(self, x1, x2, hps, direction=None):
        """dk/dh in factor form: a LowRank per hyperparameter, None for those the kernel does not use.

        All of them as a list, or the one for ``direction``. For a length scale,
        dK = dphi(x1) phi(x2)^T + phi(x1) dphi(x2)^T, a LowRank of rank 4M; for the signal
        variance dK = K / sigma^2. Usable as ``kernel_function_grad`` with either setting of
        ``gradient_per_direction``; a GP with this kernel uses it even when none is given.
        """
        if direction is None:
            return [self.gradient(x1, x2, hps, i) for i in range(len(hps))]
        self._check(hps)
        if direction > self.input_dim:
            return None
        f1 = self.features(x1, hps)
        f2 = f1 if x2 is x1 else self.features(x2, hps)
        if direction == 0:
            return LowRank(f1 / hps[0], f2)
        i = direction - 1
        scale = np.sqrt(hps[0] / self.n_frequencies)

        def dphi(x):
            P = self._projections(x, hps)
            # dP/dl_i = -x_i z_ji / l_i^2
            dP = -np.outer(np.asarray(x, dtype=float)[:, i], self.directions[:, i]) / hps[1 + i] ** 2
            return scale * np.hstack([-np.sin(P) * dP, np.cos(P) * dP])

        d1 = dphi(x1)
        d2 = d1 if x2 is x1 else dphi(x2)
        return LowRank(np.hstack([d1, f1]), np.hstack([f2, d2]))


# --------------------------------------------------------------------------
# SparseKernel: a compactly supported kernel, evaluated pairwise, with its worst-case support.
# With GP(..., gp2Scale=True, gp2Scale_mask=True), gpNova builds the mask -- every pair of data
# points that can covary -- once from the support, and evaluates the kernel only there
# (gpnova.gp2Scale, dev/kernel_return_types.md section 4). The kernel is paired: it gets two
# arrays of equal length and returns one value per row; it never sees the mask. The support is
# the worst case and the user's responsibility, so the kernel must be monotonic in its
# hyperparameters; it may be non-stationary. A radius goes through a KD-tree
# (distance_support), never through the Gram matrix.

#: Pairs per kernel call. The gathered points of one call hold 2 * PAIR_CHUNK * D floats,
#: 48 MB in 3-D, whatever the size of the mask.
PAIR_CHUNK = 1 << 20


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


def distance_support(x1, x2=None, radius=1.0):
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

    r = np.asarray(radius, dtype=float)
    if r.shape not in ((), (x1.shape[1],)) or not np.all(np.isfinite(r)) or np.any(r <= 0):
        raise ValueError(f"A support radius must be one positive number or one per dimension, "
                         f"shape ({x1.shape[1]},); got {radius!r}.")
    # a radius per dimension is a unit ball after rescaling each axis by it
    z1 = x1 / r
    if symmetric:
        p = cKDTree(z1).query_pairs(1.0, output_type="ndarray")
        diagonal = np.arange(n1, dtype=np.int64)
        return _sorted_unique(np.concatenate([p[:, 0], diagonal]), np.concatenate([p[:, 1], diagonal]), n2)
    m = cKDTree(z1).sparse_distance_matrix(cKDTree(x2 / r), 1.0, output_type="ndarray")
    return _sorted_unique(m["i"], m["j"], n2)


class SparseKernel:
    """A compactly supported kernel, evaluated pairwise, with its worst-case support.

    Pass it as ``kernel_function`` with ``GP(..., gp2Scale=True, gp2Scale_mask=True)``:
    gpNova then builds the mask once from the support and calls the kernel only at the
    mask's entries (:py:mod:`gpnova.gp2Scale`; ``dev/kernel_return_types.md`` §4).

    Parameters
    ----------
    kernel : callable
        ``kernel(x1, x2, hps)``, or ``kernel(x1, x2, hps, args)`` to receive the GP's
        ``args``. **Paired**: x1 and x2 have the same length, and the kernel returns the 1-D
        array of k(x1[k], x2[k]), not a matrix.
    support_radius : float, np.ndarray or callable, optional
        The worst-case support as a radius: a scalar, one radius per dimension, or a function
        ``support_radius(x)`` returning one radius per point (see :py:func:`distance_support`).
        gpNova builds the mask from it with a KD-tree. Needs Euclidean inputs.
    support : callable, optional
        The worst-case support as a function ``support(x1, x2) -> (i, j)``, every pair of
        indices that can be nonzero, for supports that are not balls (landmark overlap,
        non-Euclidean inputs). It is called for the data with itself and for the data with
        prediction points. Give ``support_radius`` or ``support``, not both.
    features : callable, optional
        A low-rank far field (SPARKLE): ``features(x, hps)`` returns the (len(x), r) factor phi,
        and the covariance becomes the sparse part plus phi(x1) phi(x2)^T, a
        :py:class:`gpnova.covariances.SparsePlusLowRank`. gpNova then solves with the sparse
        part plus the noise and corrects for the low-rank term by the Woodbury identity. The
        far field is what lets the sparse part keep a short support.

    Notes
    -----
    Either support is the **worst case**, the largest support at any hyperparameters the GP
    will be evaluated at, and the user is responsible for it: a support too small drops
    covariance entries silently. A kernel whose support grows monotonically in its
    hyperparameters has such a worst case; it may be non-stationary.

    Without ``gp2Scale_mask`` (or without a support), the GP calls the object like an
    ordinary kernel: it evaluates **all** pairs, row block by row block, drops the zeros and
    returns a CSR matrix. That costs N1 x N2 kernel evaluations, and a kernel that is not
    actually sparse becomes a dense matrix stored as CSR.
    """

    def __init__(self, kernel, support_radius=None, support=None, features=None):
        if not callable(kernel):
            raise TypeError("SparseKernel needs a callable kernel(x1, x2, hps), paired: one value per row.")
        if support_radius is not None and support is not None:
            raise ValueError("Give a SparseKernel support_radius or support, not both.")
        if support is not None and not callable(support):
            raise TypeError("support must be a function support(x1, x2) -> (i, j).")
        if features is not None and not callable(features):
            raise TypeError("features must be a function features(x, hps) -> (len(x), r).")
        if support_radius is not None and not callable(support_radius):
            r = np.asarray(support_radius, dtype=float)
            if r.ndim > 1 or not np.all(np.isfinite(r)) or np.any(r <= 0):
                raise ValueError(f"support_radius must be a positive number, one per dimension, or a function "
                                 f"of the points; got {support_radius!r}.")
            support_radius = r
        self.kernel = kernel
        self.support_radius = support_radius
        self.support = support
        self.features = features
        self._n_params = len(inspect.signature(kernel).parameters)
        if self._n_params not in (3, 4):
            raise TypeError("The kernel of a SparseKernel takes (x1, x2, hps) or (x1, x2, hps, args).")
        # set only for gpNova's default kernel: the hyperparameters that are its radius (see
        # wendland_sparse_kernel), so that the GP can derive the radius from the bounds
        self.radius_hyperparameters = None

    @property
    def has_support(self):
        """Whether a support radius or a support function was given, as the mask needs."""
        return self.support_radius is not None or self.support is not None

    def with_radius(self, support_radius):
        """A copy with another support radius (the same kernel)."""
        k = SparseKernel(self.kernel, support_radius=support_radius, features=self.features)
        k.radius_hyperparameters = self.radius_hyperparameters
        return k

    def pairs(self, x1, x2=None):
        """The pairs in the support: of x1 with itself (x2=None; i <= j, diagonal included),
        or of x1 with x2 (all pairs). int64 arrays, sorted by (i, j)."""
        if not self.has_support:
            raise ValueError("This SparseKernel has no support: give it a support_radius or a support function.")
        if self.support_radius is not None: return distance_support(x1, x2, self.support_radius)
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

    def low_rank(self, x1, x2, hps):
        """The far field phi(x1) phi(x2)^T as a LowRank, from ``features``; the same factor
        object on both sides when x2 is x1."""
        phi1 = self._factor(x1, hps)
        return LowRank(phi1, phi1 if x2 is x1 else self._factor(x2, hps))

    def with_low_rank(self, S, x1, x2, hps):
        """The covariance from its sparse part S: S itself, or S plus the far field (SPARKLE)."""
        if self.features is None: return S
        return SparsePlusLowRank(S, self.low_rank(x1, x2, hps))

    def _factor(self, x, hps):
        phi = np.asarray(self.features(x, hps), dtype=float)
        if phi.ndim != 2 or len(phi) != len(x):
            raise ValueError(f"features(x, hps) must return the factor of shape (len(x), r), "
                             f"here ({len(x)}, r); got shape {phi.shape}.")
        return phi

    def evaluate(self, x1, x2, i, j, hps, args=None, chunk=PAIR_CHUNK):
        """k(x1[i[k]], x2[j[k]]) for every pair, in chunks of pairs; a 1-D array."""
        out = np.empty(len(i))
        for a in range(0, len(i), chunk):
            b = min(a + chunk, len(i))
            out[a:b] = self.values(_take(x1, i[a:b]), _take(x2, j[a:b]), hps, args)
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
        if not vals: S = sparse.csr_matrix((n1, n2))
        else: S = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(ii), np.concatenate(jj))), shape=(n1, n2))
        return self.with_low_rank(S, x1, x2, hps)

    def __repr__(self):
        if self.support is not None: support = f"support={getattr(self.support, '__name__', self.support)}"
        elif callable(self.support_radius): support = "support_radius=<function>"
        elif self.support_radius is not None: support = f"support_radius={self.support_radius}"
        else: support = "no support"
        far = ", features" if self.features is not None else ""
        return f"SparseKernel({getattr(self.kernel, '__name__', self.kernel)}, {support}{far})"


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
    """gpNova's default kernel for ``gp2Scale_mask``: the anisotropic Wendland kernel, with
    the length-scale upper bounds as its support radius. Its radius is hyperparameters
    1 ... D, so the GP can rebuild the mask from new bounds or from hyperparameters beyond it."""
    k = SparseKernel(wendland_anisotropic_paired, support_radius=np.asarray(radius, dtype=float))
    k.radius_hyperparameters = np.arange(1, 1 + len(np.atleast_1d(radius)))
    return k
