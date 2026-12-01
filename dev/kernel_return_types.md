# Kernel Return Types and Fixed Sparsity Patterns

*Design note, November 30, 2026; revised December 1, 2026 (the pattern lives in the kernel object, K is stored in full, gp2Scale becomes a kernel wrapper). Status: decided; §5 (LowRank) and the sparse return type implemented, the rest not yet. Roadmap: §3.2.1, §3.3.1–3.3.5.*

## 1. Decisions

1. **The kernel's return type selects the linear algebra** (decided 2026-11-30). gpNova does not guess a structure from values, and `linalg_mode` only chooses among solvers for the structure the kernel declares. Kronecker mode already works this way: a list of factors selects it.
2. **A compactly supported kernel computes its sparsity pattern once and keeps it** (revised 2026-12-01). The kernel is an object, a `CompactKernel`, that finds the pattern at the worst-case hyperparameters, stores it, and returns a CSR matrix on it at every evaluation (§4). The GP receives an ordinary sparse matrix and needs no change: no pattern store, no `pattern=` argument, no `options.sparsity`.
3. **The user supplies the worst-case hyperparameters and is responsible for them** (decided 2026-11-30), as a constructor argument of the kernel object. The pattern depends only on them (§4.1).
4. **A low-rank kernel returns its factor, not an operator** (§5).
5. **K is stored in full; only the upper triangle is evaluated** (revised 2026-12-01; on 2026-11-30 the plan was to store the triangle). The kernel computes the values with row ≤ column and mirrors them into the full CSR matrix through an index map built with the pattern: half the kernel evaluations, and no consumer of K has to know about symmetry (§4.3).
6. *Superseded the same day:* the `gp2Scale` flag stays, redefined as the umbrella for mask, sparse kernels and distribution, acting at construction only (roadmap §3.3.5). §4.1, §4.4 and §4.7 still describe the kernel-object design and will be revised once the mask's design is settled.

## 2. Why

- **No dense matrix, ever, on the sparse paths.** Once gp2Scale and SPARKLE run on one node (§3.3.2), K can be tens of gigabytes even when fully sparse. Anything that forms it densely, or converts it between formats on every evaluation, is ruled out.
- **Format conversions are not free at this size.** COO → CSR is a sort plus a second copy: a transient 2–3× the matrix in memory, on every likelihood evaluation. Today every gp2Scale block goes through `block_to_coo` and a host-side assembly.
- **Low-rank kernels know their factor and throw it away.** `dev/rff_kernel.py` computes the features cos(P) and sin(P), an N × 2M array, and multiplies them out to N × N. The low-rank mode then factors that N × N matrix again with a pivoted Cholesky, using only the knowledge that its rank is low.

## 3. The return types

| `kernel(x1, x2, hps)` returns | Linear algebra | Status |
|---|---|---|
| `np.ndarray` | dense: Cholesky and the other dense modes | exists |
| a `scipy.sparse` matrix, any format | sparse; converted to CSR once per evaluation | exists, with or without gp2Scale (2026-11-30) |
| a CSR matrix on a pattern the kernel object keeps (§4) | sparse, as the row above; the structure arrives as CSR, so nothing is converted | new (§3.3.1) |
| `LowRank(U, W)`, meaning U Wᵀ (§5) | Woodbury and the determinant lemma; K never formed | exists (`gpnova.LowRank`) |
| `SparsePlusLowRank(S, LowRank(U, U))` (§6) | SPARKLE: sparse solves with S + V, Q × Q Woodbury correction | new (§3.3.3) |
| a list `[K_x, F_1, …]` | Kronecker | exists |

`LowRank` and `SparsePlusLowRank` are small frozen classes in gpNova, like the option groups. The cross-covariance between data and prediction points is the same call with x1 ≠ x2, so it automatically comes back in the matching form.

Mixing is rejected, not resolved: a kernel that returns a dense array for some calls and `LowRank` for others raises on the second structure. The structure is fixed by the first evaluation (`GPkv` mode), as Kronecker mode is.

## 4. Sparse kernels on a fixed pattern

### 4.1 Protocol

A compactly supported kernel is an object that holds its pattern. gpNova ships the base class; a kernel implements two methods, and the base class's `__call__` does the rest:

```python
class CompactKernel:
    def __init__(self, worst_case_hyperparameters, max_nnz=None): ...

    def support(self, x1, x2, hps):
        """The pattern: a CSR structure (indptr, indices, shape) holding every pair
        (i, j) that can be nonzero at hps. No kernel values."""

    def values(self, x1, x2, hps, pattern):
        """The kernel at the pairs of pattern, in the order of pattern.indices."""

    def __call__(self, x1, x2, hps):
        """k(x1, x2) as a CSR matrix (provided by the base class)."""
```

`__call__` keeps the GP's three-argument signature, so the GP calls it like any other kernel and receives a CSR matrix, which the existing sparse path (`GPprior.compute_covariances`, `GPkv`) takes without conversion. Inside it:

- **The symmetric call k(x, x)** for the point set the kernel has seen before reuses the stored pattern: `values` on the upper triangle, mirrored into the full matrix (§4.3), and a CSR matrix that shares the stored `indptr`/`indices`, with only `data` new. The point set is recognized by a fingerprint of `x` (shape plus a hash of the bytes; tens of milliseconds at N = 10⁶, small against an evaluation). A new point set, for example after an append, means one new neighbor search at the worst case.
- **Any other call** (the posterior's k(x_data, x_pred), an append's k(x_old, x_new) and k(x_new, x_new)) is a one-off: `support` at the *current* hyperparameters, which is tighter than the worst case, then `values`. Nothing is cached.

In COO terms the pattern is a list of index pairs, `rows = np.repeat(np.arange(n1), np.diff(indptr))` and `cols = indices`. A helper, `pattern_pairs(pattern) -> (rows, cols)`, gives them safely: `.nonzero()` and `eliminate_zeros()` drop explicit zeros, which the pattern must keep.

On a GPU, `values` transfers only the rows of `x1` and `x2` that the pattern touches, plus the index arrays (4 bytes per entry), computes there, and returns the values (8 bytes per entry). Gathering the two points of every pair instead would move 2·D·8 bytes per entry.

The same two methods are what the gp2Scale wrapper calls (§4.4). Keeping them separate from `__call__` is what lets the distributed case keep each worker's slice of the pattern on that worker; a wrapper that only called `__call__` on row strips would never see the full point set, so the kernel would search for neighbors again in every task of every evaluation.

Practicalities of state in a kernel object:

- **Pickling drops the cache** (`__getstate__`), so async training and a pickled GP do not ship a pattern of gigabytes; it is rebuilt on first use.
- **One kernel object per GP.** The cache holds one point set; two GPs on different data sharing one object would rebuild it on every call. The docs say so.
- **A plain function keeps today's path**, so nothing existing breaks.

**The contract.** The pattern depends only on `h_max`, and the user is responsible for it: the support at `h_max` must contain the support at every hyperparameter vector the GP will be evaluated at. For the usual kernels this is a corner of the bounds (Wendland: the largest length scales; SLE: r_max). gpNova cannot verify it in general; a wrong `h_max` silently drops covariance entries and so changes the model. Two consequences:

- For some kernels no such vector exists, for example a non-stationary radius built from basis functions whose weights may have either sign. Then the kernel has to be parametrized so that its support grows monotonically in the hyperparameters (nonnegative weights, as `dev/compact_nonstationary_kernels.md` §9 already recommends).
- The optional subset check of §4.5 (`CompactKernel.check_support(x, hps)`) is the safety net in tests and when debugging a new kernel.

### 4.2 Who runs the neighbor search

The kernel, not gpNova. Finding the pairs that can be nonzero is a geometric question, and only the kernel knows its geometry:

- **Anisotropic Wendland:** an ellipsoid; a KD-tree on rescaled coordinates. This code exists (`kernels._wendland_support_aware_cpu_triplets`) and currently repeats the search on every evaluation.
- **SLE:** landmark overlap, not a distance threshold (`dev/sle_gp2scale_plan_rev2.md`, Corollary 3). A KD-tree on the inputs gives the wrong pattern.
- **Non-Euclidean inputs** (strings, graphs, distributions): no KD-tree; cover trees, vantage-point trees or precomputed distances.

gpNova provides helpers for the common case, so a distance-based Euclidean kernel stays short: `distance_support(x1, x2, radii)` (an ellipsoidal KD-tree search) and `pairs_from_neighbor_lists`. The alternative, gpNova running a KD-tree on declared support radii, covers only the first case.

Nothing about the pattern requires evaluating the kernel on the full matrix: `support` returns pairs only.

### 4.3 Storage: full CSR, values from the upper triangle

- K is symmetric, so its CSR arrays are also its CSC arrays. Direct sparse solvers that want CSC (`splu`, CHOLMOD) take them without a copy.
- CG, MINRES and imate work on CSR. The pivoted Cholesky reads rows from CSR.
- The diagonal is always in the pattern: k(x, x) > 0 and V is added there (`GPkv.addKV` uses `setdiag`, which keeps the structure when the diagonal entries exist).
- **Kept zeros.** Entries inactive at the current hyperparameters are stored as explicit zeros. SciPy drops explicit zeros in several operations (sums of matrices, products, `eliminate_zeros`), so arithmetic on K goes through `data` or through operations that preserve the structure.
- **The upper triangle is evaluated, the full matrix stored** (decision 5). With the pattern, the kernel builds once an index map `mirror` of length nnz(K): entry e of the full CSR `data` is entry `mirror[e]` of the upper-triangle values. Each evaluation is then `values` on the upper pairs and one gather, `K.data = upper_values[mirror]`: half the kernel evaluations, and a pass over memory that costs little next to them. The map costs 4 or 8 bytes per entry at rest.

**Why not store the triangle** (the plan of 2026-11-30). It would halve K's memory at rest, but nothing else profits:

- imate rejects a `LinearOperator` and returns `nan` for the upper triangle alone (checked 2026-11-30), so every log-determinant would build the full K temporarily. The peak memory, which is what decides whether a problem fits, would be that of the full matrix anyway. ILU, `splu` and AMG need the full matrix too.
- CG and MINRES would need a symmetric product, `U @ v + U.T @ v − d ⊙ v`: two passes over U instead of one over K. Measured (2026-12-01, N = 2·10⁵, 41 entries per row): 8.3 ms against 7.3 ms, so about 15% slower in every CG and MINRES iteration and every imate probe.
- Every consumer of K (pivoted Cholesky, posterior, appends, preconditioners) would need a triangle branch, and the GP a return type to tell a triangle from a non-symmetric matrix.

Revisit with gpNova's own SLQ (roadmap §6.1): it can run on the symmetric product, which removes the first reason, and then storing U halves the peak memory as well.

### 4.4 Distribution: the gp2Scale wrapper

gp2Scale becomes a kernel class that wraps another kernel and a Dask client, for example `gp2Scale(kernels.Wendland(...), client)` (name and signature to be settled). It returns a CSR matrix like any sparse kernel, so the GP sees nothing of the distribution and the `gp2Scale` flag, `gp2Scale_distribution` and `GPprior`'s scatter state go (roadmap §3.3.5). It composes with the other axes: an SLE kernel, wrapped in gp2Scale, returning `SparsePlusLowRank` (§6). gp2Scale as a subclass of `GP` would need a class for every combination.

- **Local or distributed by size.** The wrapper computes locally when the work fits the memory budget (`gp2Scale_batch_size` today; anything that fits one task is computed in one call, as now) and distributes otherwise.
- **For a `CompactKernel`,** a worker gets a range of rows a..b and the matching `x` rows. It runs `support(x[a:b], x, h_max)` itself, once, and keeps its slice of the pattern; per evaluation only the hyperparameters go out and only the upper-triangle values of its rows come back. The host concatenates the slices in row order and applies `mirror` (§4.3). There is no COO, no sort and no host assembly.
- **For any other sparse kernel,** today's `distributed_covariance` (block-wise or row-wise) stays.
- The persistent scatter of `x`, its lifecycle and the one-GP-per-client guard move from `GPprior` into the wrapper, with the same fingerprint as §4.1. Pickling drops the client.

What the flag does today that still needs a home:

- **The Wendland default kernel:** dropped. The user names the kernel; a kernel object can report its default hyperparameters and bounds, as `CoregionalizationKernel` does.
- **Synchronous-only training** (the client is busy computing K): the wrapper declares that it uses a client, and `GP.train` reads that instead of the flag.
- **The posterior's chunk size over prediction points** (`gp2Scale_batch_size` today, for any sparse K since 2026-11-30): becomes an option.

### 4.5 Safety: leaving the worst case

The pattern is valid only for hyperparameters inside the support of `h_max`. gp2Scale trains with `mcmc` and `bo`, which stay inside the bounds. `set_hyperparameters`, a posterior call with explicit hyperparameters, or an append can step outside or add points. The kernel object applies these rules itself, since every call passes it the hyperparameters and the points:

- **Hyperparameters beyond the worst case:** the kernel knows its geometry, so it can test this properly (Wendland: a length scale above its worst-case value). It then rebuilds the pattern for a worst case enlarged to cover them, with a warning. For kernels that cannot tell, the contract of §4.1 is all there is.
- **Appended data:** the next k(x, x) sees a new point set and runs one neighbor search at the worst case (§4.1). Extending the pattern instead (`support(x_old, x_new, h_max)` and `support(x_new, x_new, h_max)`) would save that search but needs the kernel to know which points are old; not worth it while a search costs about one evaluation.
- **Prediction points:** `support(x_data, x_pred, hps)` at the *current* hyperparameters, not `h_max`; it is a one-off and tighter.
- **Optional verification** for tests, `check_support(x, hps)`: `support(x, x, hps)` at the current hyperparameters must be a subset of the stored pattern.

### 4.6 The cost of the worst case

Stored zeros cost time in every matrix-vector product: every CG and MINRES iteration and every imate probe. The number of stored entries grows like ℓ_max^d. Bounds at twice the optimal length scale store 4× the entries in 2-D and 8× in 3-D. Mitigations, simplest first:

1. Tight bounds. For SLE, the sparsity budget of `dev/sle_gp2scale_plan_rev2.md` §5.3 chooses r_max.
2. A guard: the kernel's `max_nnz` raises when the pattern's size exceeds it, before the values are allocated (also the check roadmap §3.3.2 needs for one node).
3. Later: once training has narrowed down (MCMC after burn-in), rebuild the pattern for the region actually sampled.

### 4.7 Settings

No option group. The settings belong to the kernel object, as constructor arguments: the worst case `h_max` (required; the user's responsibility, §4.1) and `max_nnz` (the memory guard of §4.6; None for no limit). Whether the fixed pattern is used is decided by the kernel the user passes: a `CompactKernel` uses it, a plain function does not. The `options.sparsity` group of the 2026-11-30 plan is dropped.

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

`SparsePlusLowRank(S, LowRank(U, U))`, with S a CSR matrix on the pattern the kernel object keeps (§4) and U the far-field factor. For SLE, `dev/sle_gp2scale_plan_rev2.md` gives both terms (Theorem 1, §3.3) and the algebra (§3.4). A SPARKLE kernel object is a `CompactKernel` for S with a `features(x, hps)` method for U, so the gp2Scale wrapper distributes it like any other; the linear algebra is a `GPkv` mode set by the return type, with `LowRankPlusDiagonal` as the template for the Woodbury part (§5.9 of the SLE plan).

## 7. Open questions

None at present.

Tabled (2026-11-30): **the round trip through the host.** The kernel's values come back from the GPU to the host, and imate copies K to its GPUs again for the log-determinant. This is fine in practice: imate's GPUs are not the ones that assemble K, so the matrix has to move between them anyway. gpNova's own SLQ (roadmap §6.1) would change this only if assembly and log-determinant shared GPUs.

Settled: who supplies the worst case, and what happens for kernels whose support is not largest at a single corner (§4.1, the contract); who keeps the pattern (the kernel object, decision 2, 2026-12-01; replaces the `pattern=` argument and `options.sparsity`); full storage with upper-triangle evaluation (decision 5, 2026-12-01; replaces storing the triangle); gp2Scale as a kernel wrapper (decision 6).

## 8. Order of work

1. *Done (2026-11-30).* `LowRank` return type and the low-rank mode using it (§5.1), with `kernels.FourierKernel` as its first kernel.
2. *Done (2026-11-30).* A kernel returning a scipy sparse matrix selects the sparse linear algebra without gp2Scale (roadmap §3.3.2).
3. The `CompactKernel` base class (§4.1–4.3, §4.5–4.7): the pattern kept in the kernel object, upper-triangle values mirrored into the full CSR matrix, with the anisotropic Wendland kernel as the first implementation. No change to the GP. Tested against today's gp2Scale path at the worst case and inside it.
4. The gp2Scale kernel wrapper (§4.4): distribution by row ranges with the pattern kept on the workers, local below the memory budget; the `gp2Scale` flag retired (roadmap §3.3.5).
5. `SparsePlusLowRank` and the SPARKLE `GPkv` mode (§6). SLE is tabled until these exist (roadmap §3.3.4).
