# Matrix-free stochastic Lanczos quadrature (SLQ) for log-determinants, with a Vecchia split

Purpose: compute log|A| for a large sparse SPD matrix A = K + τI without a Cholesky factorization and without forming
any matrix product explicitly. Written for porting into gpNova. Code: [`code/iterative.py`](../code/iterative.py) in
this repository (GitHub `MarcusMNoack/SparseLowRankGP`). Companion note: `vecchia-preconditioner.md`.

## 1. Why plain SLQ on A fails for small τ

SLQ estimates log|A| = tr(log A) with Hutchinson's estimator, E[zᵀ log(A) z] for random z, and approximates each
quadratic form by Gauss quadrature from k Lanczos steps. The quadrature error depends on how well a degree-k
polynomial approximates log λ on the spectrum [λ_min, λ_max]. With λ_min ≈ τ = 10⁻⁵ the logarithm is steep at the
bottom of the spectrum, and k = 20 is far too small.

Measured (topography core, N = 24,000, τ = 9·10⁻⁶, exact log|A| = −42,912 from CHOLMOD): IMATE
`logdet(A, method='slq', lanczos_degree=20, error_rtol=1e-3)`, i.e. the call in fvgp `gp_lin_alg.calculate_random_logdet`,
returned −24,155. That is an error of +18,757 (44%) after the maximum of 1,000 samples. This is a likely reason for
the fvgp/gp2Scale comment that the random logdet does not work well.

## 2. Split with the Vecchia factor

With the Vecchia factor A^{-1} ≈ Πᵀ Bᵀ D^{-1} B Π (B unit lower triangular), define G = D^{-1/2} B Π. Then
G A Gᵀ ≈ I and, because det B = 1,

    log|A| = Σ_i log D_i + log|G A Gᵀ|.

- The first term is exact for the factor and costs nothing once D is known. Alone it is the Vecchia approximation of
  log|A| (error +2,160 at m = 30 in the test above: about 0.09 per point).
- The second term is the log-determinant of a well-conditioned matrix (spectrum clustered around 1), so SLQ converges
  with a small Lanczos degree. Its estimate is unbiased up to the quadrature error; the remaining error is the
  sampling noise of the Hutchinson estimator.

Results with IMATE SLQ on the explicit sparse product G A Gᵀ (`logdet_vecchia`,
[iterative.py:272](../code/iterative.py#L272)): error −1.7 / −0.1 / +2.1 for m = 10 / 30 / 60 at τ = 9·10⁻⁶, and
+0.9 / −3.6 / +2.0 at τ = 10⁻². The explicit product has about 540 nonzeros per row at m = 30 (5·10⁹ at N = 10⁷),
which is why the matrix-free version below was written.

## 3. Matrix-free SLQ as implemented

`slq_logdet_op(matvec, N, degree=30, block=16, min_samples=32, max_samples=1024, atol=1.0, seed=12345)`
([iterative.py:216](../code/iterative.py#L216)):

1. Draw a block of `block` Rademacher probe vectors Z (N × block) from a generator with a fixed `seed`.
2. Run `degree` Lanczos steps on all probes at once. Each step needs one `matvec` on an N × block matrix (one sparse
   matrix times a dense block, which is much faster than `block` separate products). Full reorthogonalization against
   all previous Lanczos vectors is done twice per step, which costs degree·N·block per step. The run stops early for
   the block if a β coefficient falls below 10⁻¹² (invariant subspace).
3. For each probe, form the tridiagonal matrix T (α on the diagonal, β off the diagonal) and compute its eigenvalues
   θ_k and eigenvectors. The quadratic form is zᵀ log(C) z ≈ |z|² Σ_k (V_{1k})² log θ_k, with |z|² = N for
   Rademacher probes.
4. Repeat with new blocks until the standard error of the mean is below `atol` (absolute, in nats) and at least
   `min_samples` probes were used, or until `max_samples`.

Returns (estimate, info) with `samples`, `stderr`, `degree`, `seconds`.

`logdet_vecchia_op(A, B, D, order, **kw)` ([iterative.py:256](../code/iterative.py#L256)) applies it to C = G A Gᵀ.
The matvec is Y ↦ D^{-1/2} B Π A Πᵀ Bᵀ D^{-1/2} Y: two sparse products with B, one with A, two permutations and two
diagonal scalings. The result is Σ log D_i plus the SLQ estimate.

## 4. Fixed probes (common random numbers)

The probes come from a fixed seed, so every call with the same N, degree and block uses the same probe vectors.
The estimate is then a deterministic, smooth function of the hyperparameters, and the optimizer does not see sampling
noise between evaluations. The error with respect to the true log|A| (the sampling error) stays, but it is the same
draw at every evaluation, so it shifts the objective by a slowly varying amount. Check: `code/iter_test2.py` prints the
difference of two calls with the same seed (expected 0).

## 5. Results and open items

Accuracy and cost of the matrix-free version (degree 20 and 40; atol 2.0 and 0.5) are measured in
`code/iter_test2.py`; results go to `code/runs/iter_test2.log` and `notes/STATUS.md` (section 5e). Expected from
the explicit version: errors of a few nats at atol ≈ 1.

Open items for gpNova:
- **Memory.** The Lanczos basis holds degree·N·block doubles (degree 30, block 16, N = 10⁷: 38 GB). For large N use
  block = 4–8 or drop full reorthogonalization: for a well-conditioned C, plain Lanczos with degree ≤ 20 is usually
  sufficient, and then only 3 vectors per probe are needed.
- **Gradient.** For gradient-based hyperparameter optimization, ∂ log|A| / ∂θ = tr(A^{-1} ∂A/∂θ) can use the same
  fixed probes: Hutchinson with preconditioned CG solves A^{-1} z (Vecchia-preconditioned, so few iterations).
- **Relation to IMATE.** The algorithm is the same as IMATE's `slq` method (Ubaru, Chen, Saad 2017). The difference is
  that it takes a matvec function. IMATE's `logdet` takes only explicit matrices (numpy, scipy.sparse, or
  `imate.Matrix`).
- **Low-rank part.** For K = S + τI + Q diag(b) Qᵀ (sparse plus low rank), the matrix determinant lemma gives
  log|K| = log|A| + log|I + D_b Qᵀ A^{-1} Q D_b|, with D_b = diag(√b). The second term is an n × n determinant and
  needs n preconditioned CG solves A^{-1} Q, so only log|A| needs SLQ.

## 6. References

- S. Ubaru, J. Chen, Y. Saad (2017). Fast estimation of tr(f(A)) via stochastic Lanczos quadrature. SIAM J. Matrix
  Anal. Appl. 38(4), 1075–1099.
- M. F. Hutchinson (1989). A stochastic estimator of the trace of the influence matrix for Laplacian smoothing splines.
- S. Ameli, S. C. Shadden. IMATE (implicit matrix trace estimator), https://ameli.github.io/imate
- F. Schäfer, M. Katzfuss, H. Owhadi (2021), see `vecchia-preconditioner.md`.
