"""The mask: a sparse kernel evaluated only where it can be nonzero.

A GP whose kernel is a :py:class:`gpnova.kernels.SparseKernel` (or the near field of a
:py:class:`gpnova.kernels.SparsePlusLowRankKernel`) computes, once, the *mask*: every pair of
data points that can covary at all, from the kernel's worst-case support, with a KD-tree and
without evaluating the kernel. From then on the kernel is evaluated only at the mask's
upper-triangle pairs, mirrored into a CSR matrix whose structure is computed once: every
evaluation refills only ``data``, and zeros are kept, so the structure is the same at every
evaluation. K is stored in full, because imate, ILU, ``splu`` and AMG need the full matrix;
only the kernel evaluations are halved. Design: ``dev/kernel_return_types.md`` §4.

:py:class:`MaskedCovariance` holds the state -- the mask, the search tree of the data, the
scattered parts -- for one GP; the kernel creates it (``kernel.bind``) and keeps no state of its
own. :py:class:`gpnova.gp_prior.GPprior` hands it every covariance.

**Distribution.** With ``gp2Scale=True``, a ``dask_client`` and more pairs than one part holds,
the mask's pairs -- one long 1-D array -- are cut into contiguous parts of ``batch_size`` pairs
(``gp2Scale_batch_size`` is the length of the value vector one worker computes). The parts are
scattered once, when the mask is built, and stay on their workers; per evaluation only the
hyperparameters go out, and each part returns one value vector, written into its slice of the
result. Otherwise the host computes the values, in threads.
"""

import time
from functools import partial

import dask.distributed as distributed
import numpy as np
import scipy.sparse as sparse
from loguru import logger

from .covariances import LowRank, SparsePlusLowRank, vstack_factors
from .gp2Scale import ranges, _harvest, scatter
import warnings


##########################################################################
###################### distributed evaluation ############################
##########################################################################
def mask_part_values(part, x, hyperparameters, kernel, args):
    """The kernel at one part of a mask: ``part`` is a (2, m) array of index pairs into x."""
    return kernel.evaluate(x, x, part[0], part[1], hyperparameters, args, threads=1)



def mask_parts(rows, cols, batch_size):
    """The mask's pairs cut into parts of at most ``batch_size`` pairs: the ranges into the
    pair arrays, and each part as a (2, m) index array, ready to scatter."""
    part_ranges = ranges(len(rows), batch_size)
    return part_ranges, [np.vstack([rows[a:b], cols[a:b]]) for a, b in part_ranges]


def distributed_mask_values(client, kernel, hyperparameters, x_future, part_futures, part_ranges,
                            args=None):
    """The kernel at every pair of a mask, computed across the cluster: a 1-D array.

    ``part_futures`` are the scattered parts of :py:func:`mask_parts`, which stay on their
    workers across evaluations, and ``part_ranges`` their slices of the pair arrays.
    ``x_future`` is the scattered point set. ``kernel`` is a
    :py:class:`SparseKernel <gpnova.kernels.SparseKernel>`.
    """
    st = time.time()
    worker = partial(mask_part_values, hyperparameters=hyperparameters, kernel=kernel, args=args)
    futures = client.map(worker, part_futures, [x_future] * len(part_futures), pure=False)
    where = {future.key: r for future, r in zip(futures, part_ranges)}
    values = np.empty(part_ranges[-1][1])  # a mask is never empty: it holds the diagonal
    for future, result in distributed.as_completed(futures, with_results=True):
        a, b = where[future.key]
        values[a:b] = _harvest((future, result))
    logger.debug("        gp2Scale mask values ({} pairs, {} parts) after {} seconds.",
                 len(values), len(part_futures), time.time() - st)
    return values


class Mask:
    """The fixed sparsity pattern of K: its upper-triangle pairs and the full CSR structure.

    ``rows``/``cols`` are the pairs with row <= column, the entries the kernel is evaluated
    at. ``indptr``/``indices`` are the CSR structure of the full symmetric matrix, and
    ``mirror`` maps each entry of its ``data`` to the upper-triangle value it copies, so
    that ``assemble`` is one gather.

    ``support_tree`` is the KD-tree of the data the posterior searches for its pairs with
    prediction points, set by :py:class:`MaskedCovariance` on first use. It is kept here because it
    is for the same points and support radius as the mask, so it goes whenever the mask does.
    """

    def __init__(self, rows, cols, n):
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        if np.any(rows > cols): raise ValueError("A mask holds the upper triangle only, pairs with i <= j.")
        if np.count_nonzero(rows == cols) != n:
            raise ValueError("A mask must contain the whole diagonal.")
        self.n = n
        nu = len(rows)
        index = np.int32 if max(2 * nu - n, n) < np.iinfo(np.int32).max else np.int64
        self.rows, self.cols = rows.astype(index), cols.astype(index)
        self.indptr, self.indices, self.mirror = self._full_structure(rows, cols, n, index)
        self.support_tree = None

    @staticmethod
    def _full_structure(rows, cols, n, index):
        """The CSR structure of the full symmetric matrix and its mirror, in linear time.

        The upper pairs, sorted by (row, column), are the upper triangle as a CSR matrix U
        whose data is each pair's position in the pair list. U's transpose, which scipy
        forms by a counting sort, holds the lower triangle with each row sorted by column
        and the diagonal last. Row r of the full matrix is row r of the strict lower part
        followed by row r of U, so both are scattered into place. A lexsort of the full
        index set did the same at about 3x the time and memory (measured: 22.7 s against
        4.6 s at 6.7 million points), and was the peak of a gp2Scale run.
        """
        nu = len(rows)
        source = np.arange(nu, dtype=index)
        key = rows * n + cols
        if np.any(key[1:] < key[:-1]):  # an extended mask: its new pairs come after the old ones
            order = np.argsort(key, kind="stable")
            rows, cols, source = rows[order], cols[order], source[order]
            del order
        del key
        upper_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=n), out=upper_ptr[1:])
        U = sparse.csr_matrix((source, cols.astype(index), upper_ptr.astype(index)), shape=(n, n))
        L = U.T.tocsr()
        lower_rows = np.repeat(np.arange(n, dtype=index), np.diff(L.indptr))
        strict = L.indices != lower_rows  # the diagonal is U's
        lower_rows = lower_rows[strict]
        lower_cols, lower_source = L.indices[strict], L.data[strict]
        del L, strict
        lower_ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(lower_rows, minlength=n), out=lower_ptr[1:])
        indptr = lower_ptr + upper_ptr
        indices = np.empty(indptr[-1], dtype=index)
        mirror = np.empty(indptr[-1], dtype=index)
        position = indptr[lower_rows] + (np.arange(len(lower_rows)) - lower_ptr[lower_rows])
        indices[position], mirror[position] = lower_cols, lower_source
        del position, lower_rows, lower_cols, lower_source
        lower_count = np.diff(lower_ptr)
        position = indptr[rows] + lower_count[rows] + (np.arange(nu) - upper_ptr[rows])
        indices[position], mirror[position] = cols, source
        return indptr.astype(index), indices, mirror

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


##########################################################################
###################### the per-GP state ##################################
##########################################################################
class MaskedCovariance:
    """The mask of one GP and every covariance computed on it.

    Created by the kernel (``SparseKernel.bind``) for the GP whose prior this is; the prior hands
    it every covariance -- the prior, the posterior's cross-covariance, any other point sets, an
    append -- and otherwise knows nothing about the mask. Everything it reads from the GP goes
    through the properties at the top; the kernel is the prior's, and a radius change replaces
    it there.

    It computes on the host, or, with ``gp2Scale=True``, a dask client and more pairs than one
    part holds (``batch_size``), by parts of the pair array on the client.
    """

    def __init__(self, prior, batch_size=10000):
        self.prior = prior
        self.batch_size = batch_size
        self.mask = None  # built lazily for the current x_data, dropped when x_data changes
        # with a client: (scattered x, scattered parts, their ranges), made with the mask and dropped with it
        self._mask_futures = None

    ##############################################################
    @property
    def client(self):
        """The dask client, under gp2Scale only: gp2Scale decides whether the mask is distributed."""
        return self.prior.client if self.prior.gp2Scale else None

    @property
    def compute_workers(self):
        return self.prior.compute_workers

    @property
    def kernel(self):
        return self.prior.kernel

    @kernel.setter
    def kernel(self, value):
        self.prior.kernel = value

    @property
    def args(self):
        return self.prior.args

    # the kernel's (a SparseKernel or SparsePlusLowRankKernel), with the user's args bound
    @property
    def radius_hyperparameters(self):
        return self.kernel.radius_hyperparameters

    @property
    def support_radius(self):
        return self.kernel.support_radius

    @property
    def sparse_kernel(self):
        return self.kernel.sparse_kernel

    def with_radius(self, radius):
        return self.kernel.with_radius(radius)

    def support_tree(self, x):
        return self.kernel.support_tree(x)

    def pairs(self, x1, x2=None, tree1=None):
        return self.kernel.pairs(x1, x2, tree1=tree1)

    def evaluate(self, x1, x2, i, j, hyperparameters):
        return self.kernel.evaluate(x1, x2, i, j, hyperparameters, self.args)

    def covariance(self, S, x1, x2, hyperparameters):
        """The kernel's values on the mask, S, as K (a SparsePlusLowRankKernel adds its far field)."""
        return self.kernel.covariance(S, x1, x2, hyperparameters, self.args)

    def basis(self, x, hyperparameters):
        """A SparsePlusLowRankKernel's far-field basis functions."""
        return self.kernel.low_rank_kernel.basis(x, hyperparameters, self.args)

    @property
    def x_data(self):
        return self.prior.x_data

    @property
    def K(self):
        return self.prior.K

    ##############################################################
    def prior_covariance(self, x, hyperparameters):
        """K = k(x, x) on the mask. Every caller passes the current x_data.

        With a dask client and more pairs than one part holds (batch_size), the pairs are
        cut into parts, scattered with x once per mask and kept on the workers; each evaluation
        sends only the hyperparameters. Otherwise the host computes them."""
        self._check_mask_radius(hyperparameters)
        if self.mask is None or self.mask.n != len(x):
            # dropping the old futures releases them (overwrite, as for a persistent scatter)
            self.mask, self._mask_futures = Mask(*self.pairs(x), len(x)), None
            logger.debug("mask built: {} points, {} stored entries ({:.1f} per row)",
                         len(x), self.mask.nnz, self.mask.nnz / max(len(x), 1))
        rows, cols = self.mask.rows, self.mask.cols
        if self.client is not None and len(rows) > self.batch_size:
            if self._mask_futures is None:
                part_ranges, parts = mask_parts(rows, cols, self.batch_size)
                # a list scatters element-wise: the parts are spread over the workers, x is broadcast
                part_futures = self.client.scatter(parts, workers=self.compute_workers, hash=False)
                self._mask_futures = (scatter(self.client, x, self.compute_workers), part_futures, part_ranges)
            v = distributed_mask_values(self.client, self.sparse_kernel, hyperparameters,
                                        *self._mask_futures, args=self.args)
        else:
            v = self.evaluate(x, x, rows, cols, hyperparameters)
        # a SparsePlusLowRankKernel adds its far field: SparsePlusLowRank, the mask its sparse part
        return self.covariance(self.mask.assemble(v), x, x, hyperparameters)

    def data_cross_covariance(self, x_pred, hyperparameters):
        """k(x_data, x_pred) for the posterior, sparse, the prediction points searched in the
        data's KD-tree, which is kept on the mask."""
        self._check_mask_radius(hyperparameters)
        return self._support_covariances(self.x_data, x_pred, hyperparameters, tree1=self._data_support_tree())

    def covariances(self, x1, x2, hyperparameters):
        """k(x1, x2) for any other point sets (prediction points, an append's blocks): the pairs
        from the support, then the paired kernel. A one-off; nothing is cached."""
        self._check_mask_radius(hyperparameters)
        return self._support_covariances(x1, x2, hyperparameters)

    def append(self, x_old, x_new, hyperparameters):
        """K after an append: only the new covariances are computed, those between old and new
        points and among the new points; the old values are read back from the current K. The
        mask is extended by the new pairs (its CSR structure is re-sorted, without kernel values).

        Everything is recomputed instead when K is not on the current mask (the mask was rebuilt
        for a new radius since K was computed), or when the new pairs exceed one part (batch_size)
        with a client, so that a large append is distributed like a new mask."""
        self._check_mask_radius(hyperparameters)
        mask, n_old = self.mask, len(x_old)
        K = self.K.sparse if isinstance(self.K, SparsePlusLowRank) else self.K
        if mask is None or mask.n != n_old or not mask.holds(K):
            self.mask = None
            return self.prior_covariance(self.x_data, hyperparameters)
        i1, j1 = self.pairs(x_old, x_new)
        i2, j2 = self.pairs(x_new)
        if self.client is not None and len(i1) + len(i2) > self.batch_size:
            self.mask = None
            return self.prior_covariance(self.x_data, hyperparameters)
        values = np.concatenate([mask.upper_values(K),
                                 self.evaluate(x_old, x_new, i1, j1, hyperparameters),
                                 self.evaluate(x_new, x_new, i2, j2, hyperparameters)])
        self.mask = mask.extended(np.concatenate([i1, i2 + n_old]), np.concatenate([j1, j2]) + n_old,
                                  n_old + len(x_new))
        self._mask_futures = None  # the parts are cut from the new pair list when next distributed
        logger.debug("mask extended by {} pairs for {} new points", len(i1) + len(i2), len(x_new))
        S = self.mask.assemble(values)
        if not isinstance(self.K, SparsePlusLowRank): return S
        # the far field's factor for the old points is unchanged: append the new points' basis functions
        phi_new = self.basis(x_new, hyperparameters)
        return SparsePlusLowRank(S, LowRank(vstack_factors([self.K.low_rank.left, phi_new])), self.K.operator)

    def data_replaced(self):
        """x_data was replaced, not appended to: no mask until the next K."""
        self.mask, self._mask_futures = None, None

    def update_bounds(self, bounds):
        """New hyperparameter bounds for training: a kernel from
        :py:func:`gpnova.kernels.wendland_sparse_kernel` takes its support radius from them, so
        its mask is rebuilt when they change. Any other SparseKernel states its own worst case,
        and bounds do not touch it."""
        idx = self.radius_hyperparameters
        if idx is None: return
        radius = np.asarray(bounds, dtype=float)[idx, 1]
        if not np.array_equal(radius, self.support_radius):
            self._set_mask_radius(radius)

    ##############################################################
    def _check_mask_radius(self, hyperparameters):
        """A kernel from wendland_sparse_kernel: hyperparameters beyond the radius the mask was
        built for (set_hyperparameters, a posterior call with explicit ones) would lose
        covariance entries, so the mask is rebuilt for a radius covering them."""
        idx = self.radius_hyperparameters
        if idx is None: return
        radius = self.support_radius
        h = np.asarray(hyperparameters, dtype=float)[idx]
        if np.any(h > radius):
            warnings.warn(f"The length scales {h} exceed the support radius {radius} the mask was built "
                          f"for (the upper hyperparameter bounds). The mask is rebuilt for the larger radius.")
            self._set_mask_radius(np.maximum(h, radius))

    def _set_mask_radius(self, radius):
        logger.debug("mask: new support radius {}, mask rebuilt", radius)
        self.kernel = self.with_radius(radius)
        self.mask = None

    def _support_covariances(self, x1, x2, hyperparameters, tree1=None):
        i, j = self.pairs(x1, x2, tree1=tree1)
        v = self.evaluate(x1, x2, i, j, hyperparameters)
        S = sparse.csr_matrix((v, (i, j)), shape=(len(x1), len(x2)))
        return self.covariance(S, x1, x2, hyperparameters)

    def _data_support_tree(self):
        """The KD-tree of x_data for the posterior's pairs, kept on the mask (see Mask), or None
        without a mask for the current data (it is rebuilt with the next K) or without a radius.
        Without it every posterior call built a tree of all the data: the posterior mean at 2000
        points took 10-14 s at 18.8 million data points, now 0.09 s after the first call."""
        mask = self.mask
        if mask is None or mask.n != len(self.x_data): return None
        if mask.support_tree is None: mask.support_tree = self.support_tree(self.x_data)
        return mask.support_tree

    def __getstate__(self):
        # no futures (they belong to a client) and no mask (as large as K; rebuilt on first use,
        # and with it its support tree)
        state = dict(self.__dict__)
        state.update(mask=None, _mask_futures=None)
        return state
