# Kernel Return Types and Fixed Sparsity Patterns

*Design note, November 30, 2026. Status: decided in principle, not implemented. Roadmap: §3.2.1, §3.3.1–3.3.5.*

## 1. Decisions

1. **The kernel's return type selects the linear algebra** (decided 2026-11-30). gpNova does not guess a structure from values, and `linalg_mode` only chooses among solvers for the structure the kernel declares. Kronecker mode already works this way: a list of factors selects it.
2. **A compactly supported kernel reports its own support**, so gpNova computes the sparsity pattern once per training run and evaluates the kernel only on that pattern (§4). A user setting switches the fixed pattern on or off.
3. **The user supplies the worst-case hyperparameters and is responsible for them** (decided 2026-11-30). The pattern depends only on them (§4.1).
4. **A low-rank kernel returns its factor, not an operator** (§5).
5. **Only the upper triangle is stored and evaluated** (decided 2026-11-30): half the kernel evaluations and half the memory at rest (§4.3).

## 2. Why

- **No dense matrix, ever, on the sparse paths.** Once gp2Scale and SPARKLE run on one node (§3.3.2), K can be tens of gigabytes even when fully sparse. Anything that forms it densely, or converts it between formats on every evaluation, is ruled out.
- **Format conversions are not free at this size.** COO → CSR is a sort plus a second copy: a transient 2–3× the matrix in memory, on every likelihood evaluation. Today every gp2Scale block goes through `block_to_coo` and a host-side assembly.
- **Low-rank kernels know their factor and throw it away.** `dev/rff_kernel.py` computes the features cos(P) and sin(P), an N × 2M array, and multiplies them out to N × N. The low-rank mode then factors that N × N matrix again with a pivoted Cholesky, using only the knowledge that its rank is low.

## 3. The return types

| `kernel(x1, x2, hps)` returns | Linear algebra | Status |
|---|---|---|
| `np.ndarray` | dense: Cholesky and the other dense modes | exists |
| a `scipy.sparse` matrix, any format | sparse; converted to CSR once per evaluation | exists |
| values on a fixed pattern (§4) | sparse; written into a stored CSR pattern, no conversion | new (§3.3.1) |
| `LowRank(U, W)`, meaning U Wᵀ (§5) | Woodbury and the determinant lemma; K never formed | new (§3.2.1) |
| `SparsePlusLowRank(S, LowRank(U, U))` (§6) | SPARKLE: sparse solves with S + V, Q × Q Woodbury correction | new (§3.3.3) |
| a list `[K_x, F_1, …]` | Kronecker | exists |

`LowRank` and `SparsePlusLowRank` are small frozen classes in gpNova, like the option groups. The cross-covariance between data and prediction points is the same call with x1 ≠ x2, so it automatically comes back in the matching form.

Mixing is rejected, not resolved: a kernel that returns a dense array for some calls and `LowRank` for others raises on the second structure. The structure is fixed by the first evaluation (`GPkv` mode), as Kronecker mode is.

## 4. Sparse kernels on a fixed pattern

### 4.1 Protocol

A compactly supported kernel keeps the usual signature, `k(x1, x2, hps[, args])`, and adds one method:

```python
class CompactKernel:
    def support(self, x1, x2, hps):
        """(rows, cols): every pair that can be nonzero at hps. No kernel values."""
    def __call__(self, x1, x2, hps):
        """On the fixed-pattern path: x1[i] and x2[i] form one pair, and the result is the
        1-d array k(x1[i], x2[i]). Elsewhere: the usual (len(x1), len(x2)) matrix."""
```

The kernel never sees the pattern (decided 2026-11-30): gpNova gathers the two points of every stored pair, `x[rows]` and `x[cols]`, and passes them as `x1` and `x2`. How the kernel tells a pairwise call from a matrix call is open (§7).

Per training run:

1. The user gives the worst-case hyperparameters `h_max` as `options.sparsity.support_hyperparameters`; without them, the fixed pattern raises an error saying so.
2. It calls `support(x, x, h_max)` once and stores the pattern as CSR (`indptr`, `indices`), with an empty `data` array of the same length.
3. Every evaluation calls the kernel on the gathered pairs and writes the result into `data`. Nothing is converted, sorted or reassembled.

A kernel that is a plain function keeps today's path, so nothing existing breaks.

**The contract.** The pattern depends only on `h_max`, and the user is responsible for it: the support at `h_max` must contain the support at every hyperparameter vector the GP will be evaluated at. For the usual kernels this is a corner of the bounds (Wendland: the largest length scales; SLE: r_max). gpNova cannot verify it in general; a wrong `h_max` silently drops covariance entries and so changes the model. Two consequences:

- For some kernels no such vector exists, for example a non-stationary radius built from basis functions whose weights may have either sign. Then the kernel has to be parametrized so that its support grows monotonically in the hyperparameters (nonnegative weights, as `dev/compact_nonstationary_kernels.md` §9 already recommends).
- The optional subset check of §4.5 is the safety net in tests and when debugging a new kernel.

### 4.2 Who runs the neighbor search

The kernel, not gpNova. Finding the pairs that can be nonzero is a geometric question, and only the kernel knows its geometry:

- **Anisotropic Wendland:** an ellipsoid; a KD-tree on rescaled coordinates. This code exists (`kernels._wendland_support_aware_cpu_triplets`) and currently repeats the search on every evaluation.
- **SLE:** landmark overlap, not a distance threshold (`dev/sle_gp2scale_plan_rev2.md`, Corollary 3). A KD-tree on the inputs gives the wrong pattern.
- **Non-Euclidean inputs** (strings, graphs, distributions): no KD-tree; cover trees, vantage-point trees or precomputed distances.

gpNova provides helpers for the common case, so a distance-based Euclidean kernel stays short: `distance_support(x1, x2, radii)` (an ellipsoidal KD-tree search) and `pairs_from_neighbor_lists`. The alternative, gpNova running a KD-tree on declared support radii, covers only the first case.

Nothing about the pattern requires evaluating the kernel on the full matrix: `support` returns pairs only.

### 4.3 Storage: CSR

- K is symmetric, so its CSR arrays are also its CSC arrays. Direct sparse solvers that want CSC (`splu`, CHOLMOD) take them without a copy.
- CG, MINRES and imate work on CSR. The pivoted Cholesky reads rows from CSR.
- The diagonal is always in the pattern: k(x, x) > 0 and V is added there (`GPkv.addKV` uses `setdiag`, which keeps the structure when the diagonal entries exist).
- **Kept zeros.** Entries inactive at the current hyperparameters are stored as explicit zeros. SciPy drops explicit zeros in several operations (sums of matrices, products, `eliminate_zeros`), so arithmetic on K goes through `data` or through operations that preserve the structure.
- **Upper triangle only** (decision 5). The pattern holds the pairs with row ≤ column, and `values` runs on those. Every consumer of K must then work from the upper triangle U, with K = U + Uᵀ − diag(U):
  - CG, MINRES: a symmetric matrix-vector product, `U @ v + U.T @ v - d * v`, as a `LinearOperator`. Two passes over U instead of one over K.
  - The pivoted Cholesky: row j of K is row j of U plus column j of U.
  - Incomplete Cholesky works from one triangle anyway; CHOLMOD accepts one triangle (`stype`).
  - **imate does not**: it rejects a `LinearOperator`, and given the upper triangle alone it returns `nan` (checked 2026-11-30). So each imate call needs the full K built temporarily from U, and the peak memory is that of the full matrix again. With gpNova's own SLQ (roadmap §6.1) the log-determinant runs on the symmetric product above and the full K is never needed. ILU, `splu` and AMG also need the full matrix.

### 4.4 Distribution

A dask worker gets a range of rows: the slice `indices[indptr[a]:indptr[b]]` and the matching `x` rows. It returns that slice of `data`. The host concatenates the slices in order. There is no assembly, no COO and no mirroring step, so the block-wise/row-wise distinction of `gp2Scale_covariance` disappears on this path. Without Dask (§3.3.2), the same loop runs locally.

### 4.5 Safety: leaving the worst case

The pattern is valid only for hyperparameters inside the support of `h_max`. gp2Scale trains with `mcmc` and `bo`, which stay inside the bounds. `set_hyperparameters`, a posterior call with explicit hyperparameters, or an append can step outside or add points. Rules:

- **Hyperparameters beyond the worst case:** a cheap coordinate-wise comparison with `h_max` catches the common case (a length scale above its worst-case value). gpNova then rebuilds the pattern for a worst case enlarged to cover them, with a warning. For kernels whose support is not ordered by coordinates, the contract of §4.1 is all there is.
- **Appended data:** extend the pattern with `support(x_old, x_new, h_max)` and `support(x_new, x_new, h_max)`, the analogue of today's rank-n update.
- **Prediction points:** `support(x_data, x_pred, hps)` at the *current* hyperparameters, not `h_max`; it is a one-off and tighter.
- **Optional verification** for tests: `support(x, x, hps)` at the current hyperparameters must be a subset of the stored pattern.

### 4.6 The cost of the worst case

Stored zeros cost time in every matrix-vector product: every CG and MINRES iteration and every imate probe. The number of stored entries grows like ℓ_max^d. Bounds at twice the optimal length scale store 4× the entries in 2-D and 8× in 3-D. Mitigations, simplest first:

1. Tight bounds. For SLE, the sparsity budget of `dev/sle_gp2scale_plan_rev2.md` §5.3 chooses r_max.
2. A guard: warn when the pattern's size exceeds a memory budget, before allocating it (also the check §3.3.2 needs for one node).
3. Later: once training has narrowed down (MCMC after burn-in), rebuild the pattern for the region actually sampled.

### 4.7 Options

A new group, `options.sparsity`:

| Field | Meaning |
|---|---|
| `fixed_pattern` | `"auto"` (default): use the fixed pattern when the kernel offers `support`; `False`: today's path |
| `support_hyperparameters` | the worst case `h_max`, required for the fixed pattern; the user's responsibility (§4.1) |
| `max_pattern_nnz` | the memory guard of §4.6; None for no limit |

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

`SparsePlusLowRank(S, LowRank(U, U))`, with S on a fixed pattern (§4) and U the far-field factor. For SLE, `dev/sle_gp2scale_plan_rev2.md` gives both terms (Theorem 1, §3.3) and the algebra (§3.4). A SPARKLE kernel object implements `support`/`values` for S and a `features(x, hps)` method for U; the linear algebra is a `GPkv` mode set by the return type, with `LowRankPlusDiagonal` as the template for the Woodbury part (§5.9 of the SLE plan).

## 7. Open questions

1. **Pairwise call or matrix call?** With one signature, a kernel called with `len(x1) == len(x2)` cannot know whether a matrix or pairwise values are wanted. Options: a keyword (`pairwise=True`), a separate method, or a kernel class that only ever works pairwise and leaves matrices to gpNova.
2. **Kernel values on the GPU** (decided in outline 2026-11-30): only the input points that are needed go to the GPU, the values are computed there and come back to the host, where they are written into the pattern for the linear algebra. Two things to settle in the implementation:
   - *Where the gather happens.* Gathered on the host, the pairs are two arrays of nnz × D numbers, 2·D times the size of the values that come back (12 GB each at nnz = 5·10⁸, D = 3), so the inputs, not the results, dominate the traffic, and they must go in chunks. Gathered on the GPU from x (N × D, small) and the pattern indices kept there across evaluations, only the values cross the bus. gpNova can do this without the kernel knowing.
   - *The round trip.* imate copies K to its GPUs again for the log-determinant, so K crosses the bus twice per evaluation. With gpNova's own SLQ on the GPU (roadmap §6.1) it would stay there. To measure on Perlmutter against the CPU path.

Settled: who supplies the worst case, and what happens for kernels whose support is not largest at a single corner (§4.1, the contract); storing the upper triangle only (decision 5).

## 8. Order of work

1. `LowRank` return type and the low-rank mode using it (§5.1). Small, exact, testable against today's low-rank mode; makes the Fourier kernel (§3.3.5) efficient.
2. The `CompactKernel` protocol, `options.sparsity`, the upper-triangle CSR pattern store and its rules (§4), with the anisotropic Wendland kernel as the first implementation. Tested against today's gp2Scale path at the worst case and inside it.
3. Distribution by row ranges (§4.4) and gp2Scale without Dask (§3.3.2).
4. `SparsePlusLowRank` and the SPARKLE `GPkv` mode (§6). SLE is tabled until these exist (roadmap §3.3.4).
