# Roadmap to gpNova 1.0.0

**Status:** Planning document. Nothing below is decided unless marked so. Finished items are removed; what changed is recorded in `HISTORY.rst`.

---

## 1. Decisions so far

- **gpNova is public (2026-12-11).** The repository is `github.com/MarcusMNoack/gpNova`. The import and PyPI name is `gpnova`; nothing is on PyPI or Read the Docs yet (both names are free).
- **gpNova 1.0.0 is the final API, so every breaking change has to land before it.**
- **No backward compatibility, no deprecations (decided 2026-11-06).** gpNova is new software, rolled out as part of a major gpCAM update that carries a clear warning and a summary of the changes. Breaking changes land directly: no FutureWarnings, no aliases for old arguments. What is needed instead is that the new API is correctly documented (docstrings, `HISTORY.rst`), and that removed inputs fail with a clear error rather than being ignored.
- **License: Berkeley Lab's modified BSD license (`BSD-3-Clause-LBNL`), since 2026-12-11.** `LICENSE` holds it, with a notice on AI-assisted development; `LEGAL.md` holds the copyright notice.
- **Open:** the timing.
- **No shim.** At the moment of the switch, the predecessor package gets a final release from the same code, and there is never another one. All development continues in gpNova. Consequences:
  - It works because almost all users come through gpCAM: once gpCAM depends on `gpnova`, they move with that major gpCAM update, whose warning and summary of changes tell them what is different.
  - **Pickles:** gpNova does not load objects pickled with the predecessor; users use one package or the other. No compatibility aliases (decided). gpCAM's changelog should say so at the switch.

---

## 2. Where gpNova stands

Capabilities relevant to the framing:

- **Three multi-task modes** through `GP(multi_task_mode=...)`:
  - `"independent"` (default): several GPs sharing one set of hyperparameters (one input covariance, several right-hand sides).
  - `"cartesian"`: full multi-task learning over the input × output space, any kernel, missing outputs allowed.
  - `"kronecker"`: full-grid data with a separable kernel K = K_x ⊗ F_1 ⊗ … ⊗ F_m, never formed; N = 10⁷ (1000 inputs × a 100 × 100 image) trains on one node.
- **Kronecker default kernel:** intrinsic coregionalization, K_x ⊗ (W Wᵀ + diag(κ)), with an exact gradient, up to 500 outputs; flat-index Matérn above that.
- **Low-rank mode** `linalg_mode="low_rank_<r>"`: exact likelihood for kernels of known rank, via Woodbury and the determinant lemma.
- **gp2Scale:** distributed, sparse, compactly supported kernels; stochastic log-determinant; Bayesian optimization of hyperparameters for the noisy regime.
- **Training:** local (multi-start, the default, also asynchronous), global, HGDL, MCMC, Adam, BO.
- **Non-Euclidean inputs:** arbitrary objects as inputs with user kernels, in every multi-task mode.
- **One posterior result contract** for every mode (`GP` class docstring, Notes).

---

## 3. Candidate changes

### 3.1 Breaking: must be in 1.0.0 (made directly, no deprecations; see §1)

1. **Result objects for the posterior methods.** The posterior contract is in place on plain dicts: the same keys and shapes in every mode (`GP` class docstring, Notes). Next: a frozen dataclass per method with readable attributes (`mean`, `variance`, `covariance`, …) and the shape table as field docs, optionally implementing read-only `Mapping` under the old keys; a deprecation period is not needed (§1). Not named tuples: the old keys are not identifiers, positional unpacking would make field order API, and tuple `==` on arrays raises.
2. **Typed `mcmc_args` and `bo_args`.** The constructor's settings are typed (`GPOptions`); `train()`'s `mcmc_args` and `bo_args` are still dicts. `mcmc_args` already rejects an unknown key, `bo_args` does not (see §3.2.6). Same style: frozen dataclasses, accepted as a dataclass or a nested dict.
3. **The extension modules** `ggmp.py` and `deep_kernel_network.py` are excluded from the tests and from coverage. Drop them, move them to a separate package, or bring them under test.
4. **Adam settings and result.** Adam is unconstrained by design (results outside the bounds are kept, with a warning). Two limitations remain: its learning rate is fixed at 0.01 and cannot be set through `train`, and it returns the last iterate rather than the best one seen.

### 3.2 Non-breaking: any release, ideally before 1.0.0

The solver issues found in the SPARKLE experiments are tracked on GitHub (#1–#9), not here. #5 (a seed for the stochastic log-determinant) is item 2. The plan agreed on 2026-12-11 goes upstream to downstream, the linear algebra first, as new capabilities nothing uses yet. The rule is one implementation per algorithm: CG, MINRES and the log-determinant are each written once against a function that applies the matrix to a block of vectors, with array operators only (the pattern of `gp_lin_alg._minres`), so that a stored matrix or an operator, on the CPU or a GPU, are four uses of the same code.

- **a. CPU solves with an operator, and iteration counts (#2).** scipy's CG and MINRES take an operator already; gpNova's wrappers assert a sparse matrix.
- **b. gpNova's own stochastic log-determinant** (`dev/operator-slq.md`; formerly §6.1), probes as a block, with a seed (#5) and the preconditioned form (#4: the same estimator on the preconditioned operator plus an exact term; today's Jacobi scaling is its diagonal case).
- **c. The same on the GPU, and GPU CG (#6)**, pytorch and cupy; several GPUs by giving each device a share of the probes or right-hand sides and its own copy of the matrix. The matrix is never split across devices.
- **d. Operator mode for SPARKLE (#8):** `SparsePlusLowRankKernel(..., operator=True)`, carried by the `SparsePlusLowRank` it returns and read there by `GPkv`. The flag decides which matrix the solver sees (K + V instead of A = S + V); `linalg_mode` still names the solver, CG or MINRES only. Jacobi + low-rank preconditioner first; the log-determinant is its exact part plus b on the remainder.
- **e. Small and independent:** #7 (recognize ilupp's storage error, no shift retries, no preconditioner as the fallback), then #3.

**imate stays the log-determinant of a stored matrix (`operator=False`) for now.** Whether b can replace it needs profiling first, over N, density, probe count, thread count, CPU and GPU: accuracy at equal cost and time at equal accuracy. Only if b is at least as fast everywhere does the dependency go, with its workarounds (the pilot run for the relative tolerance, the warnings capture, the CUDA source build). One first measurement (2026-12-11, 64 probes, degree 20, 16 cores, single runs, a plain numpy version): N = 20,000 0.8–1.1 s against imate's 0.25 s; N = 200,000 16–27 s against 38 s; equal within the probe error.

Tabled: #1 (block application of factor preconditioners; open, needs discussion — measured 3× for ILU on that step, nothing for ilupp, and operator mode has one right-hand side). Deferred: #9 (profiled far-field amplitudes; Woodbury mode only).

1. **Matrix-free low-rank mode for kernels without explicit features.** A kernel that knows its features returns `LowRank` and never forms K (done). `linalg_mode="low_rank_<r>"`, for low-rank kernels without explicit features, still forms the full N × N matrix before its pivoted Cholesky, so it stops near the dense limit (N ≈ 2–5·10⁴). The pivoted Cholesky could instead ask the kernel for K's diagonal and individual rows on demand: O(N r) memory (`dev/kernel_return_types.md` §5.2). The gradient there would need the same treatment.
2. **Reuse stochastic-Lanczos probes across MCMC steps** (common random numbers). Measured at N = 8000: log-determinant *differences* to ±1.6 with 10 fixed probes, against ±47 with independent ones. Blocker: multithreaded imate is not reproducible with a fixed seed. Options: gpNova's own trace estimator (§6.1), which would let us fix the probes or seed each probe independently of the thread and GPU count, or deterministic per-probe seeding upstream in imate.
   Measured on 2026-11-30 (imate 0.29.7, sparse Wendland K, N = 4000, 20 seeds):
   - **Reproducibility.** With a fixed seed, the default threading gave a spread of 12 in log|K+V| across repeats; one thread was exact. One thread is 4.7× slower at N = 50,000 on 16 cores (2.1 s against 0.45 s for 100 probes). The probe set also depends on the thread count. Whether imate's GPU path is reproducible was not tested.
   - **What fixed probes buy.** The error of log-determinant differences, fixed against fresh probes, at 10 probes: 0.28 vs 33 for a 1% length-scale step, 2.7 vs 34 at 10%, 22 vs 47 at 2×, 45 vs 57 at 4×. That is 10–100× for MCMC-sized steps and little for BO-sized jumps. With fixed probes, the error is smooth in θ: about 0.5–1% of the true difference at 10 probes.
   - **BO does not need its noise model with fixed probes** (`dev/experiments/bo_fixed_seed.py`: 4 hyperparameters, data drawn from the model, 80 evaluations, 5 replicates). The mean gap to the exact optimum was 175 nats with a fixed seed and no noise model, 216 with fresh probes and the noise model, and 228 for the current default. The differences are within the spread between replicates. BO's own error dominates: with an exact log-determinant it still missed by 74 nats at the median, and one run never left its warm start.
3. **Per-output noise in Kronecker mode**, e.g. per-pixel detector noise. `KroneckerFactorization` already takes per-axis noise, so this is additive if wanted.
4. **Report the imate bug upstream:** `convergence_tools.cpp:204` compares against `error_rtol * mean` instead of `|mean|`; gpNova works around it.
5. **Unmeasured cases:** the lazy preconditioner above N = 10⁵ (its intended range); preconditioner choice in 2-D/3-D; HGDL's BLAS oversubscription on non-nanny Dask workers (a per-walker thread cap was proposed).
6. **Unknown-key check for `bo_args`.** `mcmc_args` raises on an unknown key (`gp_mcmc.resolve_mcmc_args`); `bo_args` still ignores one silently.
7. **One log-scale rule for hyperparameters.** `mcmc` logs a hyperparameter when its bounds are positive and span at least a decade (`gp_mcmc.resolve_log_scale`); `bo` logs whenever they are positive (`gp_bo._LogAffineTransform`). They disagree on bounds like [0.1, 0.9] or [1, 5]. Aligning them leaves one rule to document, though the decade threshold would not prevent the harm BO's docstring measures for additive parameters at wide bounds ([0.1, 100]).
8. **Sparse-mode defaults and posterior variances.** Measured 2026-11-30 on a 2-D Wendland kernel, N = 40,000, 50 entries per row:
   - **The solver heuristic** (`GPkv._select_sparse_mode`, inherited from gp2Scale) picks `sparseLU` only below a density of 1e-4, i.e. fewer than 4 entries per row here, so realistic sparse kernels get `sparseMINRES` with a stochastic log-determinant above N = 2000. `sparseLU` was exact and faster for the likelihood here (4.3 s against 6.1 s). The threshold should depend on the expected fill (the input dimension), not on the density alone.
   - **Posterior variances** need diag(kᵀ C⁻¹ k) for every prediction point: 1,000 points took 53 s with `sparseLU` (one solve per point) and 731 s with `sparseMINRES` (one iterative solve per point). Options: block CG for the right-hand sides (`krylov.block` exists, for CG only), a preconditioner, and for an exact factorization a sparse Cholesky, whose forward solve alone gives ‖L⁻¹k‖² and exploits the sparsity of k.
   - **The sparse LU's scaling looks off** (2026-12-01, `dev/experiments/jacobi_lanczos.py`, 2-D Wendland with 40 entries per row, `splu` with `MMD_AT_PLUS_A` and `diag_pivot_thresh=0`, as `sparseLU` uses): 4.5 s at N = 10,000, 45 s at 20,000 under load, 7.5–34 s at 20,000 without it, and N = 100,000 did not finish in 12 minutes. The 2026-11-30 figures (3.4 s at 40,000 with 50 per row; 9.5 s at 160,000 in the fill-in study) do not fit that, so the cases differ somewhere -- point ordering, the diagonal, threads, the ordering's cost. To measure separately: the ordering and the numerical factorization timed apart, `MMD_AT_PLUS_A` against `COLAMD`, and with the points sorted along a space-filling curve. It matters beyond the experiment: `sparseLU` is the exact sparse mode.
9. **Override for the `local` restart draws.** Restart points are drawn log-uniformly by a hard-coded `resolve_log_scale("auto", bounds)` in `GPtraining.local_optimize`, so a positive, additive hyperparameter cannot opt out. Low cost, since it only changes where the starts land.
10. **Jacobi-scale K+V before the stochastic log-determinant.** *Implemented 2026-12-01 as `options.logdet.jacobi`, on by default (`gp_lin_alg._jacobi_scaled`).* Measured at N = 20,000 (`dev/experiments/jacobi_lanczos.py`; 2-D Wendland, 40 entries per row, 30 probes, 6 estimates, so bias differences below ~50 nats are noise; probe std 30–80 throughout). Bias in nats, plain / Jacobi: constant diagonal 200 / 228 at degree 20, −23 / −14 at 50, 21 / −9 at 100; signal variance 0.1–10: **1407 / 306** at 20, 53 / 33 at 50, −41 / −22 at 100; noise 1e-3–1: 178 / 134, 5 / 14, −32 / 3. Seconds per estimate 0.06–0.4 at degree 20, 0.2–1.0 at 50, 0.4–2.1 at 100; Jacobi costs nothing measurable. So degree 20 is biased by several standard deviations in every case, degree 50 is within one, and 100 buys nothing more at twice the cost; Jacobi matters most where the bias is large. **The default Lanczos degree is now 50** (decided 2026-12-01). The N = 100,000 run was dropped: the exact reference (sparse LU) took 4.5 s at N = 10,000 and 45 s at 20,000 under load, too slow for the reference at 100,000. With D = diag(K+V) and A = D^-½ (K+V) D^-½, log|K+V| = log|A| + Σ log dᵢ exactly, and imate only estimates log|A|, which has a unit diagonal. Found very beneficial in preliminary SPARKLE tests (another session, 2026-12-01: a sparse kernel with wildly varying signal variance), which also found that the default Lanczos degree should be higher. Measured the same day (`calculate_random_logdet` settings, 2-D Wendland, N = 6000, 30 probes, 12 seeds, exact value from `splu`):
   - **Signal variance varying 0.1–10 over the inputs** (diagonal 0.11–10): the bias at Lanczos degree 20, the default then, fell from 450 to 87 nats, at degree 50 from 14 to −3. The probe standard deviation stayed at ~25 in every case: scaling removes the quadrature error, not the probe noise.
   - **Constant diagonal:** identical results, as expected; scaling is then a scalar shift, which Rademacher-type probes reproduce exactly.
   - **Noise 1e-4–1 under a unit signal** (diagonal 1–2): a small gain (bias 101 → 94 at degree 20).
   - So the gain grows with the spread of the diagonal: heteroscedastic noise of the order of the signal or larger, non-stationary signal variance.
   This matters beyond accuracy. The bias is systematic, depends on the hyperparameters, and is not in imate's reported variance, which is all that BO's noise model (`log_likelihood_variance`) sees. Points for the implementation: scale the `data` of K+V in place, or of a copy (one more nnz in memory; O(nnz) work); convert `error_rtol` to an absolute target with the total log|K+V|, not log|A|, whose magnitude can differ greatly either way (Σ log dᵢ has either sign); an option `options.logdet.jacobi` (default on, if measurements on gp2Scale-sized problems agree). **Raise the default Lanczos degree** (`options.logdet.lanczos_degree`, 20): both sessions found it too low. Here even a constant diagonal left a bias of 56 at degree 20 against a standard deviation of 25 (degree 50: −7). The new default should come from a measurement at gp2Scale sizes, together with the Jacobi option, since scaling lowers the degree needed; the cost of a higher degree is linear in it per probe.

### 3.3 Scaling: sparse and sparse-plus-low-rank covariances

Items 1–4 build on each other. The theory and a validated reference implementation for 3 and 4 are in `dev/sle_gp2scale_plan_rev2.md` and `dev/sle_test_point_bumps.md`. The interface is in `dev/kernel_return_types.md`: the kernel's return type selects the linear algebra (decided 2026-11-30), a compactly supported kernel reports its own support, and a low-rank kernel returns its factor.

1. **Covariance on a fixed sparsity pattern.** *Done (2026-12-01): `gp2Scale_mask` and `gpnova.SparseKernel`, on the host and distributed by parts of the mask's pair array; the memory check before allocating remains (`dev/kernel_return_types.md` §4.4).* For a kernel whose support is known, compute the sparsity pattern once per training run, at the hyperparameters within the bounds that give the least sparsity (for example, the largest length scales or support radii). Store those indices and evaluate the prior covariance only there, so no zeros are ever computed. With `gp2Scale_mask=True`, a `SparseKernel` states its worst-case support (a scalar radius, a radius function over the domain, or a support function; the user is responsible for it), gpNova builds the mask with a KD-tree, without computing the Gram matrix, and the kernel returns values only at the mask's upper-triangle entries, as a 1-D array that gpNova writes into the full CSR matrix (revised 2026-12-01; `dev/kernel_return_types.md` §4). The pattern must keep explicit zeros, which several SciPy sparse operations drop.
2. **gp2Scale without Dask.** *Partly done (2026-11-30):* a kernel returning a sparse matrix gets gp2Scale's sparse linear algebra on one node, without `gp2Scale`; the linear algebra follows K's structure, not the flag. Remaining: item 1 makes the covariance computation, the only part gp2Scale distributes, much cheaper, so that one node suffices at larger N; the default Wendland kernel and a memory guard (check the size of the sparsity pattern, warn if it is too large for one node) should then apply without Dask too. Note that the stochastic log-determinant, not the covariance, dominates a gp2Scale likelihood evaluation; a fixed pattern also lets a sparse Cholesky reuse its symbolic analysis (the ordering), but that is the minor part of its cost; the numerical factorization, repeated at every evaluation, is set by fill-in, which depends on the input dimension. Measured with ~40 neighbors per row (scipy `splu`, 2026-11-30): in 2-D the factor grows from 130 to 260 entries per row between N = 10⁴ and 1.6·10⁵ (0.34 GB, 9.5 s), so N ≈ 10⁶ is within reach (a few GB); in 3-D it grows from 440 to 1,080 entries per row between 10⁴ and 4·10⁴, extrapolating to about 70 GB and hours per factorization at 10⁶. An exact Cholesky is therefore an alternative to the stochastic log-determinant for 1-D and 2-D inputs up to about 10⁶ points, not in 3-D or for SLE's landmark graphs at the target scales. Training stays derivative-free (`mcmc`, `bo`); gradient-based training is in §6.
3. **SPARKLE gp2Scale** (SParse And low-Rank Kernel for Likelihood-driven Exact GPs). *Done (2026-12-01): `gpnova.covariances.SparsePlusLowRank` and the `"sparse_plus_low_rank"` mode (`dev/kernel_return_types.md` §6).* Kernels that return two terms, a sparse one and a low-rank one, K = S + UUᵀ. The linear algebra treats them separately: sparse solves and log-determinants with S + V, and a Q × Q Woodbury and determinant-lemma correction for UUᵀ. This scales like gp2Scale while allowing kernels with global support.
4. **SLE with SPARKLE.** *Tabled (2026-11-30): an application of items 1–3, to be built once they exist.* The sparse landmark embedding (SLE) kernel splits exactly into a sparse and a low-rank term (`dev/sle_gp2scale_plan_rev2.md`, Theorem 1), so item 3 covers it. Planned as the first class of a new module on top of `GP` that will collect classes setting up the GP in different ways.
5. **Redefine the `gp2Scale` flag** (decided 2026-12-01; replaces retiring it). `gp2Scale` names a principle: a mask on the Gram matrix, sparse kernels, and distributed computation when a Dask client is given. SPARKLE extends it with a low-rank far field, with which the sparse kernel can shrink its radius; SLE is a kernel, and falls under SPARKLE because it separates exactly into a sparse and a low-rank term. The flag stays as the umbrella for all of this, but it acts at construction only: `GP.__init__` sets up how K is computed (mask, distribution), and nothing downstream reads it. The linear algebra still follows K's return type (`dev/kernel_return_types.md` decision 1), so a sparse kernel without the flag keeps working. With a mask, its size is known before any values are computed: with a client, gpNova distributes and warns when the host could hold the computation; without a client, it computes on the host, or raises before allocating when the mask does not fit. Since item 2, the flag no longer affects the linear algebra, and `GPkv`, `GPMarginalLikelihood` and `GPposterior` do not read it. The mask: `gp2Scale_mask` (default False; item 1, `dev/kernel_return_types.md` §4).

### 3.4 Known scaling limits, for the docs

| Mode | Binding limit | Rough ceiling on one node |
|---|---|---|
| Dense (Cholesky) | forming and factoring the N × N matrix | N ≈ 2–5·10⁴ |
| Low rank, kernel returns `LowRank` | the features, O(N r); gradients O(N r²) per hyperparameter | N = 10⁵ at r = 400 in ~4 GB, a likelihood evaluation in ~1 s; 10⁶ fits in memory |
| Low rank, `linalg_mode="low_rank_<r>"` | forming K (the linear algebra is O(N r²)) | same as dense until matrix-free (3.2.1) |
| Kronecker | the dense eigendecomposition of each factor; the N-sized tensors in RAM | inputs n_x ≈ 10⁴; N ≈ 10⁹ |
| Kronecker, coregionalization default | the n_out × n_out output factor and its n_out·(rank + 1) hyperparameters | 500 outputs by default (configurable) |
| gp2Scale | sparsity of K; the stochastic log-determinant dominates training | 10⁶–10⁷ points |

---

## 4. Ecosystem

- **At the switch:** gpCAM changes its dependency to `gpnova`. gpAtlas and gp2Scale follow; HGDL is unaffected.

---

## 5. Suggested order

1. Make the remaining breaking changes in §3.1, directly (§1).
2. Non-breaking features as wanted (§3.2, §3.3).
3. Release gpNova 1.0.0, the final API. The predecessor gets its final release from the same code, with no shim.
4. A major gpCAM update switches its dependency, with a clear warning and a summary of the changes; that moves almost all users.

---

## 6. Ideas for later

Not planned. Kept because they may become relevant again.

1. **Operator-valued stochastic Lanczos quadrature** as an alternative to imate (`dev/operator-slq.md`). Planned since 2026-12-11 (§3.2, b); what follows from it is kept here. Three things in the plan would follow from owning the trace estimator: (a) fixed or per-probe-seeded probes, reproducible on any number of threads or GPUs, which unblocks §3.2.2; (b) a log-determinant computed from the upper triangle alone, whereas imate needs the full K, so K could then be stored as its triangle, halving its peak memory (`dev/kernel_return_types.md` §4.3); (c) K staying on the GPU, with no round trip to the host per evaluation (`dev/kernel_return_types.md` §7).
2. **Vecchia preconditioner** for the iterative sparse solvers (`dev/vecchia-preconditioner.md`). Experimental; set aside.
3. **Gradient-based training for gp2Scale and SPARKLE.** Set aside because the covariance matrices are large even when fully sparse: often gigabytes, sometimes tens of gigabytes. The derivative matrices dK/dθ cannot be stored, and evaluating them is very expensive. These models also carry tens to hundreds of hyperparameters, one derivative matrix each. Training therefore stays derivative-free (`mcmc`, `bo`). The SLE plan's gradient formulas (`dev/sle_gp2scale_plan_rev2.md`, Section 3.5) remain as theory for this idea.
