"""Compactly supported kernels evaluated only where the covariance can be nonzero.

With ``GP(..., gp2Scale=True, gp2Scale_mask=True)`` and a :py:class:`SparseKernel` as the
kernel, gpNova computes the sparsity pattern of K once -- the *mask*, every pair of data
points that can covary at all -- and from then on asks the kernel for values at the mask's
entries only. The design rationale is ``dev/kernel_return_types.md`` §4; in short:

* **The kernel is paired.** It receives two arrays of equal length and returns one value
  per row, k(x1[k], x2[k]). It never sees the mask, indices or how K is assembled; the
  caller knows where each value goes. No kernel value outside the mask is computed.
* **The support is the user's responsibility.** A ``SparseKernel`` states it at the worst
  case -- the largest support at any hyperparameters the GP will be evaluated at -- as a
  scalar radius, a radius per dimension, a radius function over the domain, or a support
  function. A wrong worst case silently drops covariance entries and changes the model.
  The kernel must therefore be monotonic in its hyperparameters; it may be non-stationary.
* **The mask is built without kernel values.** A radius goes through a KD-tree
  (:py:func:`distance_support`), never through the Gram matrix.
* **One data vector.** The mask holds the upper-triangle pairs (row <= column). Their values
  are one 1-D array, mirrored into a CSR matrix whose structure is computed once: every
  evaluation refills only ``data``. K is stored in full, because imate, ILU, ``splu`` and AMG
  need the full matrix anyway; only the kernel evaluations are halved.
* **Zeros are kept on the mask.** A value that vanishes at the current hyperparameters stays
  an explicit zero, so the structure is the same at every evaluation.
"""
import inspect

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

__all__ = ["SparseKernel", "distance_support"]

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
    mask's entries (module docstring; ``dev/kernel_return_types.md`` §4).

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

    def __init__(self, kernel, support_radius=None, support=None):
        if not callable(kernel):
            raise TypeError("SparseKernel needs a callable kernel(x1, x2, hps), paired: one value per row.")
        if support_radius is not None and support is not None:
            raise ValueError("Give a SparseKernel support_radius or support, not both.")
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
    def has_support(self):
        """Whether a support radius or a support function was given, as the mask needs."""
        return self.support_radius is not None or self.support is not None

    def with_radius(self, support_radius):
        """A copy with another support radius (the same kernel)."""
        k = SparseKernel(self.kernel, support_radius=support_radius)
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
        if not vals: return sparse.csr_matrix((n1, n2))
        return sparse.csr_matrix((np.concatenate(vals), (np.concatenate(ii), np.concatenate(jj))), shape=(n1, n2))

    def __repr__(self):
        if self.support is not None: support = f"support={getattr(self.support, '__name__', self.support)}"
        elif callable(self.support_radius): support = "support_radius=<function>"
        elif self.support_radius is not None: support = f"support_radius={self.support_radius}"
        else: support = "no support"
        return f"SparseKernel({getattr(self.kernel, '__name__', self.kernel)}, {support})"


class Mask:
    """The fixed sparsity pattern of K: its upper-triangle pairs and the full CSR structure.

    ``rows``/``cols`` are the pairs with row <= column, the entries the kernel is evaluated
    at. ``indptr``/``indices`` are the CSR structure of the full symmetric matrix, and
    ``mirror`` maps each entry of its ``data`` to the upper-triangle value it copies, so
    that ``assemble`` is one gather.
    """

    def __init__(self, rows, cols, n):
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        if np.any(rows > cols): raise ValueError("A mask holds the upper triangle only, pairs with i <= j.")
        if np.count_nonzero(rows == cols) != n:
            raise ValueError("A mask must contain the whole diagonal.")
        self.n = n
        nu = len(rows)
        strict = np.flatnonzero(rows != cols)
        r = np.concatenate([rows, cols[strict]])
        c = np.concatenate([cols, rows[strict]])
        source = np.concatenate([np.arange(nu, dtype=np.int64), strict])
        order = np.lexsort((c, r))
        index = np.int32 if max(len(r), n) < np.iinfo(np.int32).max else np.int64
        self.rows, self.cols = rows.astype(index), cols.astype(index)
        self.indices = c[order].astype(index)
        self.indptr = np.zeros(n + 1, dtype=index)
        np.cumsum(np.bincount(r, minlength=n), out=self.indptr[1:])
        self.mirror = source[order].astype(index)

    @property
    def nnz(self):
        """The stored entries of the full matrix."""
        return len(self.indices)

    def holds(self, K):
        """Whether K was assembled on this mask: the same CSR structure."""
        return (K.shape == (self.n, self.n) and K.nnz == self.nnz and np.array_equal(K.indptr, self.indptr)
                and np.array_equal(K.indices, self.indices))

    def upper_values(self, K):
        """The values at the upper-triangle pairs, read back from a matrix assembled on this mask."""
        rows = np.repeat(np.arange(self.n, dtype=self.indices.dtype), np.diff(self.indptr))
        upper = np.flatnonzero(rows <= self.indices)  # each pair's own entry, not its mirror image
        values = np.empty(len(self.rows))
        values[self.mirror[upper]] = K.data[upper]
        return values

    def extended(self, rows, cols, n):
        """The mask for n points with more upper-triangle pairs (an append): the old pairs keep
        their places at the front of the pair list, the new ones follow."""
        return Mask(np.concatenate([self.rows, rows]), np.concatenate([self.cols, cols]), n)

    def assemble(self, values):
        """The full CSR matrix from the values at the upper-triangle pairs; zeros are kept."""
        K = sparse.csr_matrix((values[self.mirror], self.indices, self.indptr), shape=(self.n, self.n))
        K.has_canonical_format = True  # sorted, no duplicates: by construction
        return K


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
