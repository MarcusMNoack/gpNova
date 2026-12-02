"""gp2Scale: how K is computed, on the host or over a dask client, with or without a mask.

:py:class:`GP2Scale` holds the state -- the persistent scatter of x_data, the mask and its
scattered parts -- and is owned by :py:class:`gpnova.gp_prior.GPprior`, which hands it every
covariance under ``gp2Scale=True``. The rest of this module are the functions it uses: the
distributed evaluation and assembly, the worker functions, and the :py:class:`Mask`.

Without the mask, every kernel evaluation gp2Scale distributes goes through
:py:func:`distributed_covariance`: the symmetric prior covariance, the rectangular and
symmetric blocks needed when data is appended, and the training-set cross-covariance the
posterior needs.  They differ only in whether the two point sets are the same
(``symmetric``), which is a flag rather than a separate code path.

Two ways of cutting the work across the cluster are available, chosen with
``distribution``:

``"blockwise"``
    Tasks are (row block, column block) pairs.  When ``symmetric`` only the upper
    triangle is scheduled, so the cluster does half the kernel evaluations, and the host
    mirrors the result.  This is the historical behavior and remains the default.

``"rowwise"``
    Tasks are row strips: one kernel call per strip against *every* column, returning a
    finished CSR strip.  The COO-to-CSR sort therefore happens in parallel on the
    workers, and host assembly is a plain ``vstack`` -- a concatenation of
    ``data``/``indices`` with an offset ``indptr``, with no global COO and no mirroring.
    Symmetry cannot be exploited, so the cluster does twice the kernel evaluations; in
    exchange the host stops being the bottleneck and its peak memory drops to the
    finished matrix plus one strip.

    Giving the kernel a whole row at once is the point: a support-aware kernel prunes an
    entire row in one pass, and a kernel that vectorizes or offloads gets one large call
    rather than many small ones.  The cost is that a *dense* kernel materializes
    ``strip_width x n2`` values on the worker, so ``batch_size`` -- the strip width here
    -- is what bounds worker memory.

A third way serves the mask (``gp2Scale_mask``, see below), and is the
only one used with it: :py:func:`distributed_mask_values`. The mask's upper-triangle pairs are
one long 1-D array, cut into contiguous parts of ``batch_size`` pairs: ``gp2Scale_batch_size``
is the length of the value vector one worker computes. The parts are scattered once, when the mask is built, and stay on their workers; per
evaluation only the hyperparameters go out, and each part returns one value vector, written
into its slice of the result. There is no COO, no sort and no assembly beyond that.

The functions do not own scatter futures. Nothing but :py:class:`GP2Scale` scatters or
releases, which keeps the scatter-lifecycle rules in one place.

**The mask** (``gp2Scale_mask``, a :py:class:`gpnova.kernels.SparseKernel`; design in
``dev/kernel_return_types.md`` §4). The mask holds the upper-triangle pairs (row <= column)
of every pair of data points that can covary, from the kernel's worst-case support. Their
values are one 1-D array, mirrored into a CSR matrix whose structure is computed once: every
evaluation refills only ``data``, and zeros are kept, so the structure is the same at every
evaluation. K is stored in full, because imate, ILU, ``splu`` and AMG need the full matrix;
only the kernel evaluations are halved.
"""

import itertools
import time
import warnings
from functools import partial

import dask.distributed as distributed
import numpy as np
import scipy.sparse as sparse
from loguru import logger

from .covariances import LowRank, SparsePlusLowRank, stack_augmented_covariance, _as_csr, _reject_low_rank

_DISTRIBUTIONS = ("blockwise", "rowwise")


def ranges(n, batch_size):
    """Split ``range(n)`` into ``(start, end)`` chunks of at most ``batch_size``.

    ``batch_size`` is a maximum, not a target: every chunk is exactly ``batch_size``
    except the last, which carries the remainder. 100 000 points at 15 000 give six
    chunks of 15 000 and one of 10 000.

    This used to divide ``n`` into ``n // batch_size`` *equal* chunks, which made
    ``batch_size`` a lower bound instead -- 19 999 points at 15 000 came out as a single
    19 999-wide chunk, a 3.2 GB dense block from a setting that reads like a promise of
    15 000. Peak memory per worker now follows the number the user actually set.
    """
    batch_size = max(1, int(batch_size))
    return [(start, min(start + batch_size, n)) for start in range(0, n, batch_size)]


def task_budget(n1, batch_size, distribution):
    """Entries one task is meant to hold, as ``gp2Scale_batch_size`` already implies.

    The user's ``B`` is not the same physical quantity in the two distributions, and this
    is where that becomes explicit:

    * ``"blockwise"`` -- a task is a ``B x B`` block, so ``B * B`` entries.
    * ``"rowwise"``   -- a task is a strip spanning the data, so ``N * B`` entries.

    At ``B = 10000`` and N = 1e6 those are 0.8 GB and 80 GB respectively: the same number
    sanctions 100x different memory depending on the mode. Two users who wrote the same
    ``B`` have not asked for the same thing, which is why the same problem can be
    distributed under one mode and computed locally under the other. Deriving the budget
    per mode is the point -- it respects what each user actually declared.
    """
    batch_size = max(1, int(batch_size))
    if distribution == "blockwise":
        return batch_size * batch_size
    return n1 * batch_size


def should_distribute(n1, n2, batch_size, distribution):
    """Whether a covariance of this shape is worth sending to the cluster at all.

    A result that fits inside one task's RAM budget is cheaper to compute in a single
    kernel call than to schedule: a 10 000 x 2 cross-covariance took 0.83 ms directly
    against 1.8 s spread over 1000 dask tasks of 20 entries each.
    """
    return n1 * n2 > task_budget(n1, batch_size, distribution)


def strip_width(long_axis, short_axis, budget):
    """Width of a cross-covariance strip: as wide as the budget allows, at least 1.

    A strip spans the long axis, so it can never hold fewer than ``long_axis`` entries --
    when the budget is smaller than that (a small ``B`` under ``"blockwise"``) the width
    clamps to 1 and the strip necessarily exceeds the nominal budget. No chunking can do
    better; the alternative is blocking, which multiplies the task count without reducing
    per-task memory, because the long axis has to be traversed either way.
    """
    return int(max(1, min(short_axis, budget // max(long_axis, 1))))


def index_dtype_for(n1, n2):
    """int32 indices whenever the matrix is small enough for them.

    Halves both the bytes serialized back from every worker and the size of the host
    index arrays, which for a matrix with billions of nonzeros is the difference between
    fitting in memory and not.
    """
    return np.int32 if max(n1, n2) < 2 ** 31 else np.int64


##########################################################################
###################### worker-side functions #############################
##########################################################################
def evaluate_kernel(kernel, x1, x2, hyperparameters, k_n_params, args):
    """Call the kernel with whichever signature it declares.

    Mirrors :py:meth:`gpnova.gp_prior.GPprior.compute_covariances`.  The historical
    gp2Scale workers called ``kernel(x1, x2, hps)`` unconditionally, so a four-argument
    ``args``-taking kernel -- supported everywhere else -- raised ``TypeError`` on the
    worker.
    """
    if k_n_params == 4:
        return kernel(x1, x2, hyperparameters, args)
    elif k_n_params == 3:
        return kernel(x1, x2, hyperparameters)
    else:
        raise Exception("No valid kernel function signature")


def block_to_coo(k, index_dtype):
    """A dense or sparse kernel block as ``(data, rows, cols)`` in block-local indices.

    A kernel that is already support-aware (see
    :py:func:`gpnova.kernels.wendland_anisotropic_gp2Scale_cpu_sparse`) hands us a sparse
    block, and is passed straight through rather than round-tripped via dense.
    """
    _reject_low_rank(k)
    if sparse.issparse(k):
        k = k.tocoo()
        return k.data, k.row.astype(index_dtype, copy=False), k.col.astype(index_dtype, copy=False)
    k = np.asarray(k)
    rows, cols = np.nonzero(k)
    return k[rows, cols], rows.astype(index_dtype, copy=False), cols.astype(index_dtype, copy=False)


def block_triplets(range_ij, x1, x2, hyperparameters, kernel,
                   k_n_params, args, symmetric, index_dtype):
    """COO triplets of one block, in *global* matrix coordinates.

    ``x1``/``x2`` arrive as the materialized values of the caller's scatter futures.
    Returning triplets rather than a sparse block keeps the wire format independent of
    where the block sits in the matrix.
    """
    (i_start, i_end), (j_start, j_end) = range_ij
    k = evaluate_kernel(kernel, x1[i_start:i_end], x2[j_start:j_end],
                        hyperparameters, k_n_params, args)
    data, rows, cols = block_to_coo(k, index_dtype)

    # Blocks straddling the diagonal of a symmetric matrix are computed once and mirrored
    # by the host, so only their upper triangle may be reported.
    if symmetric and i_start == j_start and data.size:
        mask = rows <= cols
        data, rows, cols = data[mask], rows[mask], cols[mask]

    return data, rows + index_dtype(i_start), cols + index_dtype(j_start)


def row_strip_csr(range_i, x1, x2, hyperparameters, kernel,
                  k_n_params, args, n2, index_dtype):
    """One finished CSR row strip, tagged with its first row index.

    A strip is the whole row: ``k(x1[i_start:i_end], x2)`` in a single kernel call
    against every column, which is what makes this row-wise rather than block-wise with
    a different task shape. The kernel therefore sees one ``(strip_width x n2)`` call and
    can use the full row -- a support-aware kernel prunes the whole row at once, and a
    kernel with its own vectorization or GPU offload gets one large call instead of
    ``n2 / strip_width`` small ones.

    The price is peak worker memory: a *dense* kernel materializes
    ``strip_width x n2`` values here. ``gp2Scale_batch_size`` is the strip width, and is
    the dial for that -- see the note in :py:func:`distributed_covariance`.

    Converted to CSR here so the sort happens on the workers in parallel rather than on
    the host over the assembled whole.
    """
    i_start, i_end = range_i
    k = evaluate_kernel(kernel, x1[i_start:i_end], x2, hyperparameters, k_n_params, args)
    data, rows, cols = block_to_coo(k, index_dtype)

    shape = (i_end - i_start, n2)
    if data.size == 0:
        return i_start, sparse.csr_matrix(shape)
    return i_start, sparse.coo_matrix((data, (rows, cols)), shape=shape).tocsr()



def col_strip_csc(range_j, x1, x2, hyperparameters, kernel,
                  k_n_params, args, n1, index_dtype):
    """One finished CSC column strip, tagged with its first column index.

    The mirror image of :py:func:`row_strip_csr`, for a covariance that is tall and thin:
    ``k(x1, x2[j_start:j_end])`` in a single kernel call spanning every row. Returned as
    **CSC** on purpose -- ``scipy.sparse`` concatenates CSC along columns (and CSR along
    rows) by splicing ``indptr``, and falls back to rebuilding through COO otherwise.
    """
    j_start, j_end = range_j
    k = evaluate_kernel(kernel, x1, x2[j_start:j_end], hyperparameters, k_n_params, args)
    data, rows, cols = block_to_coo(k, index_dtype)

    shape = (n1, j_end - j_start)
    if data.size == 0:
        return j_start, sparse.csc_matrix(shape)
    return j_start, sparse.coo_matrix((data, (rows, cols)), shape=shape).tocsc()


##########################################################################
###################### host-side assembly ################################
##########################################################################
def mask_part_values(part, x, hyperparameters, kernel, args):
    """The kernel at one part of a mask: ``part`` is a (2, m) array of index pairs into x."""
    return kernel.evaluate(x, x, part[0], part[1], hyperparameters, args, threads=1)


def _harvest(future_result):
    """Take a result off the wire and drop the client's reference to its future.

    A cancelled task is handed back *as* its exception rather than raised, so without
    this check a scheduler-side cancellation would flow into the assembly and fail there
    as an unrelated shape or type error, far from its cause.
    """
    future, result = future_result
    future.release()
    if isinstance(result, BaseException):
        raise Exception(
            f"A gp2Scale covariance block failed on the cluster: "
            f"{type(result).__name__}: {result}") from result
    return result


def assemble_triplets(harvest, n1, n2, symmetric, index_dtype):
    """Assemble global COO triplets into CSR with a single allocation.

    The parts are sized first, then copied into one preallocated set of arrays, each part
    being written together with its mirror image and dropped immediately afterwards.  COO
    does not care about ordering, so interleaving a block and its mirror costs nothing
    and lets the gathered results be freed as we go.  The alternative -- ``np.hstack``
    over every block and then a second ``np.hstack`` for the mirrored half -- holds three
    to four copies of the matrix at peak.
    """
    parts, total, dtypes = [], 0, []
    for data, rows, cols in harvest:
        if data.size == 0: continue
        parts.append((data, rows, cols))
        dtypes.append(data.dtype)
        total += data.size
        # Only entries off the diagonal get mirrored.  Diagonal entries exist solely in
        # blocks that straddle the diagonal, so this counts zero for every other block.
        if symmetric: total += data.size - int(np.count_nonzero(rows == cols))

    if not parts:
        return sparse.csr_matrix((n1, n2))

    out_data = np.empty(total, dtype=np.result_type(*dtypes))
    out_rows = np.empty(total, dtype=index_dtype)
    out_cols = np.empty(total, dtype=index_dtype)

    position = 0
    while parts:
        data, rows, cols = parts.pop()
        n = data.size
        out_data[position:position + n] = data
        out_rows[position:position + n] = rows
        out_cols[position:position + n] = cols
        position += n
        if symmetric:
            off_diagonal = rows != cols
            n = int(np.count_nonzero(off_diagonal))
            if n:
                out_data[position:position + n] = data[off_diagonal]
                out_rows[position:position + n] = cols[off_diagonal]
                out_cols[position:position + n] = rows[off_diagonal]
                position += n
        del data, rows, cols

    K = sparse.coo_matrix((out_data, (out_rows, out_cols)), shape=(n1, n2))
    del out_data, out_rows, out_cols
    return K.tocsr()


def assemble_row_strips(harvest, n1, n2):
    """Assemble finished CSR row strips in row order."""
    strips = dict(harvest)
    if not strips:
        return sparse.csr_matrix((n1, n2))
    return sparse.vstack([strips[key] for key in sorted(strips)], format="csr")


def assemble_col_strips(harvest, n1, n2):
    """Assemble finished CSC column strips in column order, returning CSR.

    ``hstack`` of CSC blocks is the fast path (an ``indptr`` splice); the single
    conversion to CSR at the end is what every caller expects back.
    """
    strips = dict(harvest)
    if not strips:
        return sparse.csr_matrix((n1, n2))
    return sparse.hstack([strips[key] for key in sorted(strips)], format="csc").tocsr()


##########################################################################
###################### the single entry point ############################
##########################################################################
def distributed_covariance(client, kernel, hyperparameters,
                           x1_future, n1, x2_future, n2,
                           batch_size, symmetric=False, distribution="blockwise",
                           k_n_params=3, args=None):
    """Compute ``k(x1, x2)`` across a dask cluster and return it as CSR.

    Parameters
    ----------
    client : distributed.Client
        The cluster the kernel blocks are mapped over.
    kernel : callable
        ``f(x1, x2, hyperparameters)`` or ``f(x1, x2, hyperparameters, args)``, selected
        by ``k_n_params``.  May return a dense array or a sparse block.
    hyperparameters : np.ndarray
    x1_future, x2_future : distributed.Future
        Scattered point sets.  For ``symmetric=True`` these must be the same future, so
        that the workers slice one broadcast copy.
    n1, n2 : int
        Number of points behind each future; the shape of the result.
    batch_size : int
        Maximum points per chunk, not a target: every chunk is exactly ``batch_size``
        except the last along each axis, which carries the remainder.

        Its meaning differs by distribution. For ``"blockwise"`` it is the side of a
        square block, so a worker evaluates ``batch_size x batch_size``. For
        ``"rowwise"`` it is the **strip width**: a worker evaluates
        ``batch_size x n2``, the whole row at once. A dense kernel therefore allocates
        ``batch_size * n2`` values per row-wise task, which is the number to size against
        worker memory -- at n2 = 100 000 and a strip width of 10 000 that is 8 GB in
        float64. Sparse (support-aware) kernels never materialize it.

        Row-wise also produces far fewer tasks -- ``n1 / batch_size`` against
        ``(n1 / batch_size)^2 / 2`` for block-wise -- so on a large cluster it usually
        wants a smaller ``batch_size`` than block-wise would.
    symmetric : bool
        Whether the result is ``k(x, x)``, which lets ``"blockwise"`` schedule only the
        upper triangle.
    distribution : str
        ``"blockwise"`` or ``"rowwise"``; see the module docstring.
    k_n_params : int
        3 or 4, the kernel's arity.
    args : dict or None
        Passed to a four-argument kernel.

    Return
    ------
    Covariance matrix : scipy.sparse.csr_matrix
    """
    if distribution not in _DISTRIBUTIONS:
        raise Exception(f"Unknown gp2Scale distribution `{distribution}`. "
                        f"Choose from: {list(_DISTRIBUTIONS)}")
    if symmetric:
        assert n1 == n2, "a symmetric covariance must be square"
        assert x1_future is x2_future, \
            "a symmetric covariance must be computed from a single scattered point set"

    st = time.time()
    index_dtype = index_dtype_for(n1, n2)
    logger.debug("gp2Scale covariance ({}, symmetric={}) on client {}",
                 distribution, symmetric, client.id)

    # Shape decides the strategy; `batch_size` decides the size. A symmetric covariance --
    # the prior, and k(x_new, x_new) on an append -- is computed the way the user asked
    # for. A cross-covariance is tall or thin, and is always cut into strips whatever
    # `distribution` says: blocking it would multiply the task count without reducing
    # per-task memory, since the long axis has to be traversed either way.
    strategy = distribution if symmetric else "stripwise"

    if strategy == "blockwise":
        row_ranges = ranges(n1, batch_size)
        col_ranges = row_ranges if symmetric else ranges(n2, batch_size)
        tasks = list(itertools.product(row_ranges, col_ranges))
        # filter the lower triangle; the host mirrors instead
        if symmetric: tasks = [task for task in tasks if task[0][0] <= task[1][0]]
        worker = partial(block_triplets,
                         hyperparameters=hyperparameters, kernel=kernel,
                         k_n_params=k_n_params, args=args,
                         symmetric=symmetric, index_dtype=index_dtype)
    elif strategy == "rowwise":
        tasks = ranges(n1, batch_size)
        worker = partial(row_strip_csr,
                         hyperparameters=hyperparameters, kernel=kernel,
                         k_n_params=k_n_params, args=args, n2=n2,
                         index_dtype=index_dtype)
    else:
        # split the short axis; each task spans the long one, as wide as the budget allows
        budget = task_budget(n1, batch_size, distribution)
        if n2 <= n1:
            width = strip_width(n1, n2, budget)
            tasks = ranges(n2, width)
            worker = partial(col_strip_csc,
                             hyperparameters=hyperparameters, kernel=kernel,
                             k_n_params=k_n_params, args=args, n1=n1,
                             index_dtype=index_dtype)
        else:
            width = strip_width(n2, n1, budget)
            tasks = ranges(n1, width)
            worker = partial(row_strip_csr,
                             hyperparameters=hyperparameters, kernel=kernel,
                             k_n_params=k_n_params, args=args, n2=n2,
                             index_dtype=index_dtype)
        strategy = "colstrips" if n2 <= n1 else "rowwise"

    logger.debug("        gp2Scale covariance init done after {} seconds ({} tasks).",
                 time.time() - st, len(tasks))

    futures = client.map(worker, tasks, [x1_future] * len(tasks), [x2_future] * len(tasks))
    harvest = map(_harvest, distributed.as_completed(futures, with_results=True))

    if strategy == "blockwise":
        K = assemble_triplets(harvest, n1, n2, symmetric, index_dtype)
    elif strategy == "colstrips":
        K = assemble_col_strips(harvest, n1, n2)
    else:
        K = assemble_row_strips(harvest, n1, n2)

    logger.debug("        gp2Scale covariance assembled after {} seconds.", time.time() - st)
    logger.debug("        gp2Scale covariance sparsity = {}.", float(K.nnz) / float(n1 * n2))
    return K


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


##########################################################################
###################### the mask ##########################################
##########################################################################
class Mask:
    """The fixed sparsity pattern of K: its upper-triangle pairs and the full CSR structure.

    ``rows``/``cols`` are the pairs with row <= column, the entries the kernel is evaluated
    at. ``indptr``/``indices`` are the CSR structure of the full symmetric matrix, and
    ``mirror`` maps each entry of its ``data`` to the upper-triangle value it copies, so
    that ``assemble`` is one gather.

    ``support_tree`` is the KD-tree of the data the posterior searches for its pairs with
    prediction points, set by :py:class:`GP2Scale` on first use. It is kept here because it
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
###################### GP2Scale: the state ###############################
##########################################################################
class GP2Scale:
    """How gp2Scale computes K, and all the state that takes.

    Created by :py:class:`gpnova.gp_prior.GPprior` when ``gp2Scale=True``; the prior hands it
    every covariance it needs and otherwise knows nothing about gp2Scale. Two modes:

    * **Without the mask** (``gp2Scale_mask=False``): any kernel, distributed over the dask
      client by block or row strip (:py:func:`distributed_covariance`), from a persistent
      scatter of x_data (``x_data_scatter_future``). Prediction points are evaluated by the
      prior directly; only the data cross-covariance goes through here.
    * **With the mask**: a :py:class:`gpnova.kernels.SparseKernel`, evaluated only on the mask
      built from its support -- on the host, or by parts of the pair array on the client
      (:py:func:`distributed_mask_values`). All covariances go through here, prediction
      points included (``covariances``), and an append computes only the new pairs.

    Everything it reads from the GP goes through the properties at the top; the kernel is
    the prior's, and a mask radius change replaces it there.
    """

    def __init__(self, prior, batch_size=10000, distribution="blockwise", mask=False):
        assert distribution in _DISTRIBUTIONS, "gp2Scale_distribution must be `blockwise` or `rowwise`"
        self.prior = prior
        self.batch_size = batch_size
        self.distribution = distribution
        self.uses_mask = mask
        self.mask = None  # built lazily for the current x_data, dropped when x_data changes
        # with a client: (scattered x, scattered parts, their ranges), made with the mask and dropped with it
        self._mask_futures = None
        self.x_data_scatter_future = None  # the persistent scatter of x_data, without the mask
        if mask:
            from .kernels import SparseKernel
            if not isinstance(self.kernel, SparseKernel):
                raise TypeError("gp2Scale_mask=True needs the kernel_function to be a gpnova.SparseKernel: a paired "
                                "kernel together with its worst-case support (a support radius or a support "
                                "function), from which the mask is built.")
            if not self.kernel.has_support:
                raise ValueError("gp2Scale_mask=True needs a SparseKernel with a support: give it a support_radius "
                                 "(a number, one per dimension, or a function of the points) or a support function. "
                                 "It is the worst case, the largest support at any hyperparameters the GP will be "
                                 "evaluated at.")
        elif self.client is not None:
            self.x_data_scatter_future = self._scatter(self.x_data)

    ##############################################################
    @property
    def client(self):
        return self.prior.client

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
    def k_n_params(self):
        return self.prior.k_n_params

    @property
    def args(self):
        return self.prior.args

    @property
    def x_data(self):
        return self.prior.x_data

    @property
    def K(self):
        return self.prior.K

    def compute_covariances(self, x1, x2, hyperparameters):
        return self.prior.compute_covariances(x1, x2, hyperparameters)

    ##############################################################
    def prior_covariance(self, x, hyperparameters):
        """K = k(x, x) for the current x_data."""
        if self.uses_mask: return self._mask_covariance(x, hyperparameters)
        # Every caller hands over the current training set, so the persistent scatter is the
        # right one to slice -- but only reuse it when the lengths agree, in case a caller ever
        # does otherwise. len(), not np.shape(): a non-Euclidean point is an arbitrary object.
        future = self.x_data_scatter_future
        if future is not None and len(x) != len(self.x_data): future = None
        return self._distributed_covariance(x, x, hyperparameters, symmetric=True, x1_future=future)

    def data_cross_covariance(self, x_pred, hyperparameters):
        """k(x_data, x_pred) for the posterior, sparse: no (N x n_pred) dense array.

        Without the mask it goes through the same distributed assembler as the prior, which
        decides for itself whether the shape is worth distributing (it was once gated on
        len(x_data) > batch_size, a row count, true for any real dataset however few columns
        are asked for)."""
        if self.uses_mask:
            self._check_mask_radius(hyperparameters)
            return self._support_covariances(self.x_data, x_pred, hyperparameters, tree1=self._data_support_tree())
        return self._distributed_covariance(self.x_data, x_pred, hyperparameters,
                                            x1_future=self.x_data_scatter_future)

    def covariances(self, x1, x2, hyperparameters):
        """With the mask, k(x1, x2) for any other point sets (prediction points, an append's
        blocks): the pairs from the support, then the paired kernel. A one-off; nothing is cached."""
        self._check_mask_radius(hyperparameters)
        return self._support_covariances(x1, x2, hyperparameters)

    def _support_covariances(self, x1, x2, hyperparameters, tree1=None):
        i, j = self.kernel.pairs(x1, x2, tree1=tree1)
        v = self.kernel.evaluate(x1, x2, i, j, hyperparameters, self.args)
        S = sparse.csr_matrix((v, (i, j)), shape=(len(x1), len(x2)))
        return self.kernel.with_low_rank(S, x1, x2, hyperparameters)

    def append(self, x_old, x_new, hyperparameters):
        """K after x_new was appended to x_old (x_data is already both)."""
        if self.uses_mask: return self._append_to_mask(x_old, x_new, hyperparameters)
        # The persistent scatter still holds x_old here; it is refreshed to the full data after.
        # The x_new scatter is ours, so it is ours to release.
        x_new_future = self._scatter(x_new)
        try:
            B = self._distributed_covariance(x_old, x_new, hyperparameters,
                                             x1_future=self.x_data_scatter_future, x2_future=x_new_future)
            D = self._distributed_covariance(x_new, x_new, hyperparameters,
                                             symmetric=True, x1_future=x_new_future)
        finally:
            x_new_future.release()
        # Overwrite (no explicit release): the old future loses its only Python ref and is
        # cleaned up via __del__. Race-free within one GP's lifetime; do NOT churn many GP
        # instances back-to-back without `del gp; gc.collect(); client.run(lambda: None)`.
        self.x_data_scatter_future = self._scatter(self.x_data)
        return stack_augmented_covariance(self.K, B, D)

    def data_replaced(self):
        """x_data was replaced, not appended to: a new scatter, and no mask until the next K."""
        self.mask, self._mask_futures = None, None
        if not self.uses_mask:
            self.x_data_scatter_future = self._scatter(self.x_data)

    def update_bounds(self, bounds):
        """New hyperparameter bounds for training: gpNova's default kernel takes its support
        radius from them, so its mask is rebuilt when they change. A user's SparseKernel states
        its own worst case, and bounds do not touch it."""
        idx = getattr(self.kernel, "radius_hyperparameters", None)
        if not self.uses_mask or idx is None: return
        radius = np.asarray(bounds, dtype=float)[idx, 1]
        if not np.array_equal(radius, self.kernel.support_radius):
            self._set_mask_radius(radius)

    ##############################################################
    def _check_mask_radius(self, hyperparameters):
        """gpNova's default kernel: hyperparameters beyond the radius the mask was built for
        (set_hyperparameters, a posterior call with explicit ones) would lose covariance
        entries, so the mask is rebuilt for a radius covering them."""
        idx = self.kernel.radius_hyperparameters
        if idx is None: return
        radius = self.kernel.support_radius
        h = np.asarray(hyperparameters, dtype=float)[idx]
        if np.any(h > radius):
            warnings.warn(f"The length scales {h} exceed the support radius {radius} the gp2Scale mask was built "
                          f"for (the upper hyperparameter bounds). The mask is rebuilt for the larger radius.")
            self._set_mask_radius(np.maximum(h, radius))

    def _data_support_tree(self):
        """The KD-tree of x_data for the posterior's pairs, kept on the mask (see Mask), or None
        without a mask for the current data (it is rebuilt with the next K) or without a radius.
        Without it every posterior call built a tree of all the data: the posterior mean at 2000
        points took 10-14 s at 18.8 million data points, now 0.09 s after the first call."""
        mask = self.mask
        if mask is None or mask.n != len(self.x_data): return None
        if mask.support_tree is None: mask.support_tree = self.kernel.support_tree(self.x_data)
        return mask.support_tree

    def _set_mask_radius(self, radius):
        logger.debug("gp2Scale mask: new support radius {}, mask rebuilt", radius)
        self.kernel = self.kernel.with_radius(radius)
        self.mask = None

    def _mask_covariance(self, x, hyperparameters):
        """K on the mask: the paired kernel at the mask's upper-triangle pairs, mirrored into
        the CSR structure computed once with the mask. Every caller passes the current x_data.

        With a dask client and more pairs than one part holds (batch_size), the pairs are
        cut into parts, scattered with x once per mask and kept on the workers; each evaluation
        sends only the hyperparameters. Otherwise the host computes them."""
        self._check_mask_radius(hyperparameters)
        if self.mask is None or self.mask.n != len(x):
            # dropping the old futures releases them (overwrite, as for x_data_scatter_future)
            self.mask, self._mask_futures = Mask(*self.kernel.pairs(x), len(x)), None
            logger.debug("gp2Scale mask built: {} points, {} stored entries ({:.1f} per row)",
                         len(x), self.mask.nnz, self.mask.nnz / max(len(x), 1))
        rows, cols = self.mask.rows, self.mask.cols
        if self.client is not None and len(rows) > self.batch_size:
            if self._mask_futures is None:
                part_ranges, parts = mask_parts(rows, cols, self.batch_size)
                # a list scatters element-wise: the parts are spread over the workers, x is broadcast
                part_futures = self.client.scatter(parts, workers=self.compute_workers, hash=False)
                self._mask_futures = (self._scatter(x), part_futures, part_ranges)
            v = distributed_mask_values(self.client, self.kernel, hyperparameters, *self._mask_futures,
                                        args=self.args)
        else:
            v = self.kernel.evaluate(x, x, rows, cols, hyperparameters, self.args)
        # with features, the far field is added: SparsePlusLowRank (SPARKLE), the mask its sparse part
        return self.kernel.with_low_rank(self.mask.assemble(v), x, x, hyperparameters)

    def _append_to_mask(self, x_old, x_new, hyperparameters):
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
            return self._mask_covariance(self.x_data, hyperparameters)
        i1, j1 = self.kernel.pairs(x_old, x_new)
        i2, j2 = self.kernel.pairs(x_new)
        if self.client is not None and len(i1) + len(i2) > self.batch_size:
            self.mask = None
            return self._mask_covariance(self.x_data, hyperparameters)
        values = np.concatenate([mask.upper_values(K),
                                 self.kernel.evaluate(x_old, x_new, i1, j1, hyperparameters, self.args),
                                 self.kernel.evaluate(x_new, x_new, i2, j2, hyperparameters, self.args)])
        self.mask = mask.extended(np.concatenate([i1, i2 + n_old]), np.concatenate([j1, j2]) + n_old,
                                  n_old + len(x_new))
        self._mask_futures = None  # the parts are cut from the new pair list when next distributed
        logger.debug("gp2Scale mask extended by {} pairs for {} new points", len(i1) + len(i2), len(x_new))
        S = self.mask.assemble(values)
        if not isinstance(self.K, SparsePlusLowRank): return S
        # the far field's factor for the old points is unchanged: append the new points' features
        return SparsePlusLowRank(S, LowRank(np.vstack([self.K.low_rank.left,
                                                       self.kernel._factor(x_new, hyperparameters)])))

    def _scatter(self, x):
        """Broadcast a point set to the compute workers, under a key of its own.

        ``hash=False`` is what makes the key unique.  By default dask keys scattered data
        by a hash of its content, so scattering the same array twice -- a new GP on the
        same data, a second prediction at the same points, a re-scatter after an append
        that did not change x -- lands on one key.  The first copy's release then
        schedules a ``_dec_ref`` that races the second scatter inside the scheduler, and
        the tasks depending on it come back as ``KeyError`` or ``CancelledError``.  A
        unique key per scatter removes the collision at its source; the only thing given
        up is a de-duplication we never wanted, since each copy is released with the
        object that made it.
        """
        # A non-Euclidean point set is a plain list, and dask scatters a list
        # *element-wise*, handing back a list of futures rather than one future for the
        # whole set. Wrapping it in a single-element list and taking that one future
        # keeps the point set together, which is what the workers slice.
        if isinstance(x, list):
            return self.client.scatter([x], workers=self.compute_workers, broadcast=True,
                                       direct=True, hash=False)[0]
        return self.client.scatter(x, workers=self.compute_workers, broadcast=True,
                                   direct=True, hash=False)

    def _distributed_covariance(self, x1, x2, hyperparameters, symmetric=False,
                                x1_future=None, x2_future=None):
        """The single distributed kernel evaluation without the mask: prior, append and posterior.

        Owns nothing but scatter lifetime: a future passed in belongs to the caller and is
        left alone (this is how the persistent ``x_data_scatter_future`` survives), while
        any future created here is released before returning.
        """
        if self.client is None:
            raise Exception("gp2Scale needs a dask client to compute covariances.")

        # Below one task's RAM budget there is nothing to distribute: scheduling costs
        # more than the kernel call. Measured, a 10 000 x 2 cross-covariance took 0.83 ms
        # in one call against 1.8 s spread over 1000 dask tasks of 20 entries each.
        # `_as_csr` because everything downstream assumes gp2Scale's K is sparse --
        # GPkv._select_sparse_mode reads KV.nnz, which a dense array does not have. A
        # support-aware kernel already returns sparse and passes straight through.
        if not should_distribute(len(x1), len(x2), self.batch_size, self.distribution):
            return _as_csr(self.compute_covariances(x1, x2, hyperparameters))

        own1 = x1_future is None
        if own1: x1_future = self._scatter(x1)
        if symmetric:
            # One broadcast copy, sliced on both axes -- the assembler relies on this to
            # schedule only the upper triangle.
            # len(), not np.shape(): non-Euclidean points are arbitrary objects
            assert x2 is x1 or len(x2) == len(x1), "symmetric requires x1 == x2"
            x2_future, own2 = x1_future, False
        else:
            own2 = x2_future is None
            if own2: x2_future = self._scatter(x2)

        try:
            return distributed_covariance(
                self.client, self.kernel, hyperparameters,
                x1_future=x1_future, n1=len(x1),
                x2_future=x2_future, n2=len(x2),
                batch_size=self.batch_size,
                symmetric=symmetric,
                distribution=self.distribution,
                k_n_params=self.k_n_params,
                args=self.args)
        finally:
            if own1: x1_future.release()
            if own2: x2_future.release()

    def __getstate__(self):
        # no futures (they belong to a client) and no mask (as large as K; rebuilt on first use,
        # and with it its support tree)
        state = dict(self.__dict__)
        state.update(mask=None, _mask_futures=None, x_data_scatter_future=None)
        return state
