# Vecchia (KL-optimal sparse inverse Cholesky) preconditioner for sparse GP covariance matrices

Purpose: a preconditioner for conjugate gradients (CG) on A = K + τI, where K is a sparse (compactly supported)
covariance matrix and τ can be very small. It also gives most of log|A| for free (see `operator-slq.md`).
Written for porting into gpNova. Code: [`code/iterative.py`](../code/iterative.py) in this repository
(GitHub `MarcusMNoack/SparseLowRankGP`, commit after 2026-11-20).

## 1. Idea

Order the N points as x_{π(1)}, ..., x_{π(N)}. For each point i (in this order) choose a conditioning set c(i) of at
most m points that come earlier in the order. The Vecchia approximation of the Gaussian density,

    p(f) ≈ ∏_i p(f_i | f_{c(i)}),

has a sparse precision matrix. In matrix form,

    A^{-1} ≈ Πᵀ Bᵀ D^{-1} B Π,

where:
- Π is the permutation matrix of the ordering (Π x = x[order]);
- B is unit lower triangular in the ordering, with B_ii = 1 and B_{i,c(i)} = −A_{i,c} A_{c,c}^{-1} (row i has at most
  m + 1 nonzeros);
- D is diagonal, with D_i = A_ii − A_{i,c} A_{c,c}^{-1} A_{c,i} (the conditional variance).

For a given sparsity pattern, this factor minimizes the Kullback–Leibler divergence between N(0, A) and the
approximation among all sparse inverse Cholesky factors with that pattern (Schäfer, Katzfuss and Owhadi 2021, "Sparse
Cholesky factorization by Kullback–Leibler minimization", SIAM J. Sci. Comput.). Each row needs only one small m × m
solve, so all rows are independent: the setup is embarrassingly parallel and needs no global factorization.

Applying the preconditioner M = Πᵀ Bᵀ D^{-1} B Π costs two sparse matrix-vector products (with B and Bᵀ), one
diagonal scaling and two permutations.

## 2. Algorithm as implemented

1. **Ordering**: `coarse_to_fine(X, seed)` ([iterative.py:110](../code/iterative.py#L110)). This is an approximate
   maximin ordering built from grid levels. Starting from a cell size of half the domain extent, at each level the
   first not-yet-ordered point of every grid cell is appended (points are visited in a random order). The cell size is
   then halved. The result runs coarse to fine: early points are spread out and later points fill in. The cost is
   O(N log N). It is an approximation of the exact maximin ordering of Schäfer et al. and needs no priority queue.
2. **Conditioning sets**: one KD-tree query (`cKDTree.query`, k = 4m + 1) on the ordered points. For each point,
   c(i) is the m nearest points that come earlier in the order. Points early in the order can have fewer than m
   earlier points among their 4m + 1 nearest neighbors; their sets are smaller (padded and masked).
3. **Rows of B and D**: `vecchia(kern, X, m, chunk, seed, workers)` ([iterative.py:131](../code/iterative.py#L131)).
   The rows are processed in chunks of size `chunk`. For each chunk, A_{c,c} (chunk × m × m), A_{c,i} (chunk × m) and
   A_ii are evaluated directly from the kernel. These entries are not taken from the assembled sparse matrix, because
   a pair in c(i) × c(i) can be outside the stored pattern; for a compactly supported kernel such entries are simply 0.
   The chunk then needs one batched Cholesky (`np.linalg.cholesky` on the stack) and two batched triangular solves.
   Padded set entries are set to the identity, so the batch shape is fixed. `workers > 1` runs the chunks on a thread
   pool; numpy's batched LAPACK calls release the GIL. The speedup is measured in `code/iter_test2.py`.
4. **Application**: `vecchia_precond(B, D, order)` ([iterative.py:179](../code/iterative.py#L179)) returns a
   `scipy.sparse.linalg.LinearOperator` for `cg(..., M=...)`.

The kernel is passed as a callable `kern(I, J)` on index arrays of any (broadcastable) shape. It returns the kernel
values including τ on the diagonal. Example: `DiscKernel` ([iterative.py:33](../code/iterative.py#L33)), the
non-stationary disc process-convolution kernel. For gpNova, any vectorized kernel `k(x_I, x_J)` plus the noise term
on the diagonal works.

## 3. Results (topography core, N = 24,000, one thread, `code/iter_test.py`, log `code/runs/iter_test.log`)

Matrix: non-stationary compactly supported disc kernel at fitted hyperparameters, about 208 nonzeros per row,
τ = 9·10⁻⁶ (relative to the signal variance). This is a hard case: the spectrum of A reaches down to τ.
CG to a relative residual of 10⁻⁸; error relative to the CHOLMOD solution.

| preconditioner | setup | CG iterations | solve time | relative error |
|---|---|---|---|---|
| none | — | 5,860 | 24.9 s | 4·10⁻⁷ |
| Jacobi | — | 425 | 1.5 s | 4·10⁻⁸ |
| block Jacobi (blocks of 256, recursive bisection) | 0.05 s | 164 | 9.4 s (Python loop) | 6·10⁻⁸ |
| smoothed-aggregation AMG (pyamg) | 0.3 s | 456 | 15.5 s | 1·10⁻⁷ |
| Vecchia m = 10 | 0.5 s | 133 | 0.62 s | 5·10⁻⁸ |
| **Vecchia m = 30** | 2.7 s | **76** | **0.39 s** | 7·10⁻⁸ |
| Vecchia m = 60 | 10 s | 64 | 0.36 s | 8·10⁻⁸ |

With τ = 10⁻² the ranking is the same (Vecchia m = 30: 62 iterations; no preconditioner: 1,545).
ILUPP preconditioners (IChol(0), ICholT, ILU++, function `ilupp_precond`,
[iterative.py:89](../code/iterative.py#L89)) are being compared in `code/iter_test2.py`; results go to
`code/runs/iter_test2.log` and to `notes/STATUS.md` (section 5e).

## 4. Notes for porting to gpNova

- **Reuse across hyperparameters.** The ordering and the conditioning sets depend only on X. Compute them once and
  recompute only the values of B and D when the hyperparameters change. In the code they are computed together; a
  port should split `vecchia` into `vecchia_structure(X, m)` (ordering and sets) and `vecchia_values(kern, structure)`.
- **Choice of m.** m = 30 was the best trade-off here: setup grows like m³ per row and the iteration count falls
  slowly beyond m ≈ 30.
- **Memory.** One chunk needs chunk·m² doubles for A_{c,c} (chunk 20,000, m = 30: 144 MB). B has N(m + 1) nonzeros.
  The KD-tree query stores N(4m + 1) indices and distances; at N = 10⁷ and m = 30 that is about 19 GB, so query the
  neighbors in chunks at that size.
- **Parallelism.** Rows are independent, so the setup parallelizes over chunks (threads, processes, or MPI ranks
  that own spatial regions). Applying the preconditioner is two sparse matvecs with B, Bᵀ.
- **Ordering quality.** The grid-level ordering is an approximation. The exact reverse maximin ordering with the
  supernodal aggregation of Schäfer et al. is expected to need fewer nonzeros for the same accuracy. Not yet tried.
- **Other kernels.** Nothing in the construction uses compact support. For a dense kernel A_{c,c} is dense m × m as
  well, so the same code works; compact support only makes many of the entries 0.

## 5. References

- F. Schäfer, M. Katzfuss, H. Owhadi (2021). Sparse Cholesky factorization by Kullback–Leibler minimization. SIAM J.
  Sci. Comput. 43(3), A2019–A2046.
- A. V. Vecchia (1988). Estimation and model identification for continuous spatial processes. J. R. Stat. Soc. B 50.
- M. Katzfuss, J. Guinness (2021). A general framework for Vecchia approximations of Gaussian processes. Stat. Sci.
