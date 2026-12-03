# Kernel Return Types and Fixed Sparsity Patterns

*Design note, November 30, 2026; revised December 1, 2026 (the mask: built by gpNova from a `SparseKernel`'s support, kernel values only at the mask's entries, K stored in full, the `gp2Scale` flag redefined). Status: decided; §5 (LowRank), the sparse return type and the mask (§4; 2026-12-01), on the host and on Dask, implemented; SPARKLE (§6) not yet. Roadmap: §3.2.1, §3.3.1–3.3.5.*

> **Revision, December 2, 2026: kernel classes declare the structure.** Decision 1 is refined: a plain kernel
> function returns a dense or sparse matrix, and every other structure comes from a kernel class -- `SparseKernel`
> (sparse, full rank, always on its mask), `LowRankKernel(basis_functions, basis_functions_grad)`,
> `SparsePlusLowRankKernel(SparseKernel, LowRankKernel)` and `KroneckerKernel(input_kernel, output_factors, ...)`.
> A plain function returning a `LowRank`, a `SparsePlusLowRank` or a list raises. `gp2Scale_mask` and
> `SparseKernel(features=...)` are gone: a `SparseKernel` always means the mask, and `gp2Scale` (with a client)
> decides only whether it is distributed (decision 2 and 6 below are superseded on that point). The mask lives in a
> per-GP `gpnova.mask.MaskedCovariance` that the stateless kernel creates (`bind`). The classes own their
> gradients; `kernel_function_grad` is for plain functions only. The default kernel under gp2Scale stays the
> block Wendland kernel, with a warning pointing to `wendland_sparse_kernel`. Why: one comprehensible rule for
> users ("a sparse K is full rank; low rank is its own class"), the structure known at construction, PSD by
> construction for low rank, and a simpler GP core. The sections below describe the earlier API where they
> mention `gp2Scale_mask` or `features`.

## 1. Decisions

1. **The kernel's return type selects the linear algebra** (decided 2026-11-30). gpNova does not guess a structure from values, and `linalg_mode` only chooses among solvers for the structure the kernel declares. Kronecker mode already works this way: a list of factors selects it.
2. **The mask: gpNova builds it once and evaluates the kernel only on it** (revised 2026-12-01). With `gp2Scale=True` and `gp2Scale_mask=True`, gpNova computes the sparsity pattern (the mask) from the support a `SparseKernel` describes, keeps it, and asks the kernel for values at the mask's entries only, as a 1-D array. The kernel never sees the mask or how K is assembled; the caller knows where every value goes. The result is a CSR matrix, so the linear algebra downstream is the existing sparse path (§4).
3. **The support is the user's responsibility** (decided 2026-11-30, revised 2026-12-01). A custom `SparseKernel` states its support at the worst case: a scalar radius, a radius function over the domain, or a support function (§4.1). Only the default Wendland kernel gets its radius from the hyperparameter bounds.
4. **A low-rank kernel returns its factor, not an operator** (§5).
5. **K is stored in full; only the upper triangle is evaluated** (revised 2026-12-01; on 2026-11-30 the plan was to store the triangle). The mask holds the pairs with row ≤ column; their values are mirrored into the full CSR matrix through an index map built with the mask: half the kernel evaluations, and no consumer of K has to know about symmetry (§4.3).
6. **The `gp2Scale` flag stays, redefined** (decided 2026-12-01): the umbrella for the mask, sparse kernels and distributed computation; it acts at construction only, and nothing downstream reads it (§4.4; roadmap §3.3.5). A wrapper class replacing the flag was considered the same day and dropped.

## 2. Why

- **No dense matrix, ever, on the sparse paths.** Once gp2Scale and SPARKLE run on one node (§3.3.2), K can be tens of gigabytes even when fully sparse. Anything that forms it densely, or converts it between formats on every evaluation, is ruled out.
- **Format conversions are not free at this size.** COO → CSR is a sort plus a second copy: a transient 2–3× the matrix in memory, on every likelihood evaluation. Today every gp2Scale block goes through `block_to_coo` and a host-side assembly.
- **Low-rank kernels know their factor and throw it away.** `dev/rff_kernel.py` computes the features cos(P) and sin(P), an N × 2M array, and multiplies them out to N × N. The low-rank mode then factors that N × N matrix again with a pivoted Cholesky, using only the knowledge that its rank is low.

## 3. The return types

| `kernel(x1, x2, hps)` returns | Linear algebra | Status |
|---|---|---|
| `np.ndarray` | dense: Cholesky and the other dense modes | exists |
| a `scipy.sparse` matrix, any format | sparse; converted to CSR once per evaluation | exists, with or without gp2Scale (2026-11-30) |
| a `SparseKernel` with `gp2Scale_mask=True` (§4): values at the mask's entries, assembled by gpNova | sparse, as the row above; the mask is CSR from the start, so nothing is converted | new (§3.3.1) |
| `LowRank(U, W)`, meaning U Wᵀ (§5) | Woodbury and the determinant lemma; K never formed | exists (`gpnova.LowRank`) |
| `SparsePlusLowRank(S, LowRank(U, U))` (§6) | SPARKLE: sparse solves with S + V, Q × Q Woodbury correction | new (§3.3.3) |
| a list `[K_x, F_1, …]` | Kronecker | exists |

`LowRank` and `SparsePlusLowRank` are small frozen classes in gpNova, like the option groups. The cross-covariance between data and prediction points is the same call with x1 ≠ x2, so it automatically comes back in the matching form.

Mixing is rejected, not resolved: a kernel that returns a dense array for some calls and `LowRank` for others raises on the second structure. The structure is fixed by the first evaluation (`GPkv` mode), as Kronecker mode is.

## 4. Sparse kernels on a mask

### 4.1 The `SparseKernel` class

A user who wants the mask passes a `SparseKernel` as the kernel and sets `gp2Scale=True, gp2Scale_mask=True`. The object holds:

- **The kernel function, paired:** `kernel(x1, x2, hps)` takes two arrays of equal length and returns the 1-D array of k(x1[k], x2[k]). It never sees indices, the mask or the assembly; it does not return a matrix.
- **The support, one of:**
  - a **scalar support radius**,
  - a **support radius function over the domain**, `support_radius(x)`, one radius per point (non-stationary kernels; per-dimension radii for anisotropy are a rescaling of the coordinates),
  - a **support function**, `support(x1, x2) -> (i, j)`, the pairs that can be nonzero, for supports that are not balls (SLE's landmark overlap, non-Euclidean inputs).

Each of them is the worst case, the largest support at any hyperparameters the GP will be evaluated at; the user is responsible for it (§4.5), and no separate worst-case hyperparameter vector is needed. Each also works for any pair of point sets, so the same support serves the training data, appends and prediction points. A mask given directly as index pairs was considered and dropped (2026-12-01): it covers the training data only, so the posterior and appends would have had nothing to go on. With a radius, gpNova builds the mask with a KD-tree (§4.2); the helper is public. A `SparseKernel` without a kernel function, or without one of the three supports, raises with `gp2Scale_mask=True`, and the message says what is missing.

**Non-stationary kernels** are fine; what the mask needs is monotonicity in the hyperparameters, so that the worst-case support contains every other. gpNova warns once, with `gp2Scale_mask=True` and a custom kernel, that a sparse custom kernel may be non-stationary but must be monotonic.

**The default Wendland kernel** comes with both forms of evaluation, and its radius is the upper bound of its radius hyperparameter, so `gp2Scale_mask=True` with it requires hyperparameter bounds; an exception says so when they are missing. When training is given other bounds, the mask is rebuilt.

**Flags.** `gp2Scale_mask` defaults to False. `gp2Scale_mask=True` without `gp2Scale=True` warns, and neither is active.

**A `SparseKernel` without the mask** (`gp2Scale_mask=False`): its radius or support function is ignored, with a warning. It then evaluates the paired kernel on all pairs, row block by row block, drops the zeros, and returns a CSR matrix, so it runs on the existing sparse path (§3). That costs N² kernel evaluations, and a kernel that is not actually sparse ends up as a dense matrix stored in CSR, which is slower and larger than the dense path; the docs say so. Dropping zeros is right here, where the structure is rebuilt at every evaluation; on the mask it would be wrong (§4.3, kept zeros).

### 4.2 Building the mask: KD-tree, no Gram matrix

No kernel values are needed to build the mask, and the full Gram matrix is never computed. With a scalar radius r, the mask is the pairs with distance ≤ r. With a radius function, `query_ball_point` takes one radius per point: querying every point with its own rᵢ and adding the mirrored pairs gives exactly the pairs with d ≤ max(rᵢ, rⱼ), which contains the support of any kernel whose pair support is a ball no larger than that; a tighter rule is a filter afterwards. Supports that are not balls (SLE's landmark overlap, non-Euclidean inputs) come as a support function, which gpNova calls instead.

The KD-tree (`scipy.spatial.cKDTree`) is the fastest general tool we have for this. For a scalar radius, `query_pairs` returns the pairs as one array; the per-point query returns Python lists, which may need a compiled or chunked path at 10⁶ points. A uniform grid of cells (cell lists) can beat it in 2-D and 3-D with near-uniform data; worth measuring, not assuming.

### 4.3 Storage: one data vector, full CSR

For reasoning, take COO: the mask is two index arrays (rows, cols), and the values are one long 1-D array. Sorted by row, that array is already the `data` of the CSR matrix: `indptr` and `indices` are computed once from the mask, and every evaluation only refills `data`. Evaluating K means: for each chunk of mask entries, gather the paired points, call the kernel, write the returned vector into the chunk's slice of `data`.

- **No waste.** The kernel computes exactly the mask's entries. (Calling a matrix kernel on chosen points instead wastes 3–9×: measured 2026-12-01, 10⁵ points, 40 entries per row, blocks of 16–64 rows in 2-D and 3-D.)
- **Upper triangle evaluated, full matrix stored** (decision 5). The mask holds the pairs with row ≤ column. An index map `mirror` of length nnz(K), built with the mask, gives the full `data` as `upper_values[mirror]`: one gather per evaluation, 4 or 8 bytes per entry at rest.
- **Kept zeros.** Values that vanish at the current hyperparameters stay in `data` as explicit zeros; building the matrix from (`data`, `indices`, `indptr`) directly never drops them.
- The diagonal is always in the mask: k(x, x) > 0 and V is added there (`GPkv.addKV` uses `setdiag`, which keeps the structure when the diagonal entries exist).
- K is symmetric, so its CSR arrays are also its CSC arrays: `splu` and CHOLMOD take them without a copy. CG, MINRES, imate and the pivoted Cholesky work on CSR.
- **Memory of the gathered points:** a chunk of n pairs holds 2·n·D floats, 48 MB for 10⁶ pairs in 3-D; the caller sizes the chunks. On a GPU the gathered points cost 2·D·8 bytes per entry against about 8 for indices, ~2 s per 10⁹ entries at 25 GB/s, small against the log-determinant; an index-based variant can come later if it matters.

**Why not store the triangle** (the plan of 2026-11-30). It would halve K's memory at rest, but nothing else profits:

- imate rejects a `LinearOperator` and returns `nan` for the upper triangle alone (checked 2026-11-30), so every log-determinant would build the full K temporarily; the peak memory, which decides whether a problem fits, would be that of the full matrix anyway. ILU, `splu` and AMG need the full matrix too.
- CG and MINRES would need a symmetric product, `U @ v + U.T @ v − d ⊙ v`: two passes over U instead of one over K. Measured (2026-12-01, N = 2·10⁵, 41 entries per row): 8.3 ms against 7.3 ms, about 15% slower in every CG and MINRES iteration and every imate probe.
- Every consumer of K would need a triangle branch, and the GP a return type to tell a triangle from a non-symmetric matrix.

Revisit with gpNova's own SLQ (roadmap §6.1): it can run on the symmetric product, which removes the first reason, and then storing U halves the peak memory as well.

### 4.4 Distribution and the `gp2Scale` flag

The same loop over chunks of the mask runs on the host or on Dask workers (implemented 2026-12-01). Distributed, the upper-triangle pairs are cut into contiguous parts of `gp2Scale_batch_size` pairs, the block-wise budget; each part is a task owning a slice of the value vector. The parts are scattered once per mask, element-wise so that they spread over the workers, and x is broadcast; per evaluation only the hyperparameters go out and each part's values come back, and "assembly" is writing each slice into its place. There is no COO, no sort and no mirroring step beyond the gather of §4.3. This replaces row-wise and block-wise cutting on the mask path; without the mask, `distributed_covariance` (block-wise or row-wise) stays.

A mask that fits in one part is computed on the host even with a client, as gp2Scale already does for any covariance within one task's budget; no warning, since nothing is lost. Without a client the host computes it, and `GP` no longer creates a local client for the mask. Not yet done: the mask's size is known before any values are computed (12 bytes per stored entry, plus the mirror map), so without a client gpNova could raise before allocating a mask that does not fit.

`gp2Scale` stays as the umbrella flag (decision 6) and acts at construction: it sets up how K is computed. The linear algebra still follows the return type (decision 1), so a sparse kernel without the flag keeps working. Still on the flag: synchronous-only training (the client is busy computing K), `gp2Scale_batch_size` (chunk size) and `gp2Scale_distribution` (the no-mask path).

### 4.5 Safety

The mask is valid only while the worst-case support contains the support at the hyperparameters in use.

- **Custom kernels:** the radius or support function the user gives is the contract; gpNova cannot check it. A wrong radius silently drops covariance entries and so changes the model. For a non-stationary kernel whose radius depends on basis-function weights of either sign, no worst case exists; such a kernel has to be parametrized monotonically (nonnegative weights, as `dev/compact_nonstationary_kernels.md` §9 recommends).
- **Default Wendland:** the radius is a hyperparameter, so gpNova can check it: a radius beyond the bound the mask was built for (`set_hyperparameters`, a posterior call with explicit hyperparameters) rebuilds the mask with a warning.
- **Appended data:** the mask is extended with the pairs between old and new points and among the new points, and only those are evaluated; the old values are read back from K (implemented 2026-12-01). The CSR structure is re-sorted, without kernel values. Everything is recomputed when K is not on the current mask (rebuilt for a new radius since), or when, with a client, the new pairs exceed one part, so that a large append is distributed.
- **Prediction points:** the pairs between data and prediction points, from the same radius or support function, then paired values; the cross-covariance comes back sparse, as now.
- **Optional verification** for tests: the support at the current hyperparameters must be a subset of the mask.

### 4.6 The cost of the worst case

Stored zeros cost time in every matrix-vector product: every CG and MINRES iteration and every imate probe. The number of stored entries grows like r_max^d. A worst-case radius twice the optimal one stores 4× the entries in 2-D and 8× in 3-D. Mitigations, simplest first:

1. Tight bounds or radii. For SLE, the sparsity budget of `dev/sle_gp2scale_plan_rev2.md` §5.3 chooses r_max.
2. The size check of §4.4, before allocating.
3. Later: once training has narrowed down (MCMC after burn-in), rebuild the mask for the region actually sampled.

## 5. Low-rank kernels

### 5.1 Return the factor

The kernel returns `LowRank(Φ(x1), Φ(x2))` with K = ΦΦᵀ, Φ of shape (N, r). Then:

- **Memory** is N·r instead of N².
- **No pivoted Cholesky.** Φ is the factor the Woodbury identity and the determinant lemma use, so the likelihood stays exact, as in today's `LowRankPlusDiagonal`.
- **Prediction** uses Φ(x*): the posterior mean costs O(r) per point after training, the variance O(r²).
- **Gradients** never form dK/dθ = dΦ Φᵀ + Φ dΦᵀ: their trace and quadratic terms cost O(N r²) per hyperparameter. This removes the "forms each dK/dθ densely" problem of §3.2.1. It concerns the dense-scale low-rank mode; gradient-based training of gp2Scale and SPARKLE stays in §6.3 of the roadmap.

`dev/rff_kernel.py` becomes a few lines shorter: return `LowRank` of its features instead of their product.

### 5.2 Why not an operator

An operator (a function computing K v) is the more general interface but the wrong one here. The exact formulas need UᵀD⁻¹U, which takes the factor itself. With only matrix-vector products, the solves become iterative and the log-determinant stochastic, and the exactness that makes the low-rank mode worth having is gone.

An operator-like interface does fit the other half of §3.2.1: kernels that are low-rank but have no explicit features. For those, the pivoted Cholesky can ask the kernel for K's diagonal and individual rows on demand, `kernel(x[j:j+1], x, hps)`, instead of reading them from a stored K. Memory stays O(N r).

## 6. SPARKLE

*Implemented 2026-12-01* (`gpnova.covariances.SparsePlusLowRank`, `GPkv` mode `"sparse_plus_low_rank"`, `gp_lin_alg.SparsePlusLowRankFactorization`). "SPARKLE" here means this mode; the name may later go to a class upstream.

`SparsePlusLowRank(S, LowRank(U, U))`, with S a CSR matrix on the mask (§4) and U the far-field factor. For SLE, `dev/sle_gp2scale_plan_rev2.md` gives both terms (Theorem 1, §3.3) and the algebra (§3.4). A SPARKLE kernel is a `SparseKernel` for S with a `features(x, hps)` method for U, computed once for all points rather than per chunk of the mask; for SLE the paired values must be exactly the sparse term of the separation; the linear algebra is a `GPkv` mode set by the return type, with `LowRankPlusDiagonal` as the template for the Woodbury part (§5.9 of the SLE plan).

As built: with A = S + V, the solve is z − A⁻¹U C⁻¹ Uᵀz with z = A⁻¹b and C = I + UᵀA⁻¹U, and log|K + V| = log|A| + log|C|. A is solved in whatever sparse mode `linalg_mode` or the size heuristic picks for it (`GPkv._sparse_operations`: LU, Cholesky, CG, MINRES, preconditioned, a custom triple), so SPARKLE is exactly as exact as A's own linear algebra: exact with LU, a stochastic log-determinant with MINRES (whose variance reaches BO's noise model as before). The factorization costs r solves with A; each further solve one, plus O(N r). The log-determinant of A is computed only when asked for. Two ways in: any kernel returning `SparsePlusLowRank` (`S` in any sparse format), and a `SparseKernel` with `features(x, hps)` under `gp2Scale_mask`, where S is the mask's matrix. An append computes only the new covariances: the sparse blocks are stacked (or the mask extended), and the new points' features are appended to the factor. Training is derivative-free, as for any sparse K. gp2Scale without the mask rejects it (its block assembly is sparse only). A's iterative solves take the sparse modes' paths (2026-12-01): the cached preconditioner (lazy and drift-checked in training, rebuilt with the state after new hyperparameters, one per factorization for all its solves), and warm starts from the previous A⁻¹U and A⁻¹y, drift-checked in training under `options.krylov.warm_start` and always used, zero-padded, on an append. A posterior shortcut like `LowRank`'s was built and dropped (2026-12-01): the low-rank parts are closed-form ((K+V)⁻¹U = A⁻¹U C⁻¹, Uᵀ(K+V)⁻¹U = I − C⁻¹), but S_cᵀA⁻¹S_c still needs one solve with A per prediction point. Measured at N = 20,000, rank 100, 1,000 variances: sparse LU 4.09 s → 3.80 s; MINRES 156 s → 238 s, slower, since the near-field columns alone are localized right-hand sides that converge more slowly than the smooth dense columns of the general path. A real gain needs solves that exploit the sparse right-hand side (half-solves with the LU's L factor, or selected inversion of A⁻¹), not a rearrangement.

## 7. Open questions

None at present.

Tabled (2026-11-30): **the round trip through the host.** The kernel's values come back from the GPU to the host, and imate copies K to its GPUs again for the log-determinant. This is fine in practice: imate's GPUs are not the ones that assemble K, so the matrix has to move between them anyway. gpNova's own SLQ (roadmap §6.1) would change this only if assembly and log-determinant shared GPUs.

Settled (2026-12-01): the mask is built and kept by gpNova, not by the kernel (replaces the kernel object holding the pattern, and the `pattern=` argument and `options.sparsity` of 2026-11-30); the kernel returns values at the mask's entries only; the support comes as a scalar radius, a radius function or a support function, each of them the worst case (a mask given directly was dropped: it covers no new points); a `SparseKernel` without the mask ignores its support with a warning, evaluates all pairs and drops zeros; the `gp2Scale` flag stays; full storage with upper-triangle evaluation.

## 8. Order of work

1. *Done (2026-11-30).* `LowRank` return type and the low-rank mode using it (§5.1), with `kernels.FourierKernel` as its first kernel.
2. *Done (2026-11-30).* A kernel returning a scipy sparse matrix selects the sparse linear algebra without gp2Scale (roadmap §3.3.2).
3. *Done (2026-12-01).* The `SparseKernel` class and `gp2Scale_mask` on the host (§4.1–4.3, §4.5): the KD-tree mask (`gpnova.distance_support`), the data vector, upper-triangle evaluation, the Wendland default with its radius from the new `GP(hyperparameter_bounds=...)`. Tested against the sparse GP with the same kernel, at the worst case and inside it.
4. *Done (2026-12-01).* The mask path on Dask (§4.4): parts of `gp2Scale_batch_size` pairs, scattered once per mask and kept on the workers (`gp2Scale.distributed_mask_values`); a mask that fits in one part runs on the host. Not done: the memory check before allocating (§4.4, second paragraph).
5. *Done (2026-12-01).* `SparsePlusLowRank` and the SPARKLE `GPkv` mode (§6), with and without the mask. SLE is next (roadmap §3.3.4).
