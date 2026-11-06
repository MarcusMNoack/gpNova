# Roadmap to gpNova 1.0.0

**Status:** Planning document. Nothing below is decided unless marked so. Items are marked **Done** as they land, with the commit.

---

## 1. Decisions so far

- **gpNova is internal for now.** Nothing user-facing has changed. The repository is `github.com/MarcusMNoack/gpNova`, private since 2026-11-02. The import and PyPI name is `gpnova`.
- **gpNova 1.0.0 is the final API, so every breaking change has to land before it.** Moving users to gpNova changes only the import path, so 1.0.0 is where semantic versioning allows the breaks. Deprecations should land first wherever possible, so 1.0.0 only removes what users were already warned about.
- **Waiting for the license (as of 2026-11-04).** The software disclosure form is the related paperwork. gpNova stays private until the license arrives; other work can continue in the meantime.
- **Open:** the timing.
- **No shim.** At the moment of the switch, the predecessor package gets a final release from the same code, and there is never another one. All development continues in gpNova. Consequences:
  - It works because almost all users come through gpCAM: once gpCAM depends on `gpnova`, they move without noticing.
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

### 3.1 Breaking: must be in 1.0.0 (deprecate first where possible)

1. **One class. Done:** `GP` takes `multi_task_mode`, and the shape of `y_data` decides single- vs. multi-task, with one data representation per mode.
2. **Remove matrix-valued noise.** A noise function or gradient returning a matrix is deprecated (FutureWarning). Correlated noise belongs in the kernel; the low-rank and Kronecker modes already require vector noise.
3. **Make the multi-task setting an explicit argument. Done** with item 1.
4. **A consistent posterior result contract. Done** as a strict, documented contract on the existing dicts: the same keys and shapes in every mode (`GP` class docstring, Notes), with independent outputs defined as the Cartesian GP with a kernel that is zero between outputs. **Follow-up for 1.0.0:** result objects — a frozen dataclass per method with readable attributes (`mean`, `variance`, `covariance`, …) and the shape table as field docs, implementing read-only `Mapping` under the old keys for a deprecation period. Not named tuples: the old keys are not identifiers, positional unpacking would make field order API, and tuple `==` on arrays raises.
5. **Typed options instead of the `args` dict.** `args` has grown to dozens of string keys (preconditioners, imate, low rank, Kronecker, GPU). A misspelled key is silently ignored. Typed option groups would catch that.
6. **The extension modules** `ggmp.py` and `deep_kernel_network.py` are excluded from the tests and from coverage. Drop them, move them to a separate package, or bring them under test.
7. **Remove `posterior_mean_grad`'s `component`,** deprecated (FutureWarning): the gradient covers every requested output. This might be wrong, `component` here refers to the direction of the input space not the output index. Please check. 
8. **One contract for the validation metrics. Done** (`4a7126a`): `y_test` is (V)/(V, 1) single-task or (V, No) multi-task, every metric takes `x_out`, an undefined score raises `ValueError` instead of returning inf/NaN, and `nlpd`/`crps`/`msll` use the predictive variance by default, so their values change.

### 3.2 Non-breaking: any release, ideally before 1.0.0

1. **Bug: `method='adam'` ignores the hyperparameter bounds.** It returned values outside them in gpCAM's example notebooks.
2. **Matrix-free low-rank mode.** The low-rank mode still forms the full N × N covariance matrix first, so it stops near the usual dense limit (N ≈ 2–5·10⁴). The pivoted Cholesky needs only K's diagonal and r rows, which the kernel could compute on demand: O(N r) memory, N = 10⁶ and beyond. The gradient needs reworking too (it forms each dK/dθ densely). The biggest scaling gain still on the table.
3. **Reuse stochastic-Lanczos probes across MCMC steps** (common random numbers). Measured at N = 8000: log-determinant *differences* to ±1.6 with 10 fixed probes, against ±47 with independent ones. Blocker: multithreaded imate is not reproducible with a fixed seed. Options: gpNova's own block Lanczos, or deterministic per-probe seeding upstream in imate.
4. **Per-output noise in Kronecker mode**, e.g. per-pixel detector noise. `KroneckerFactorization` already takes per-axis noise, so this is additive if wanted.
5. **Report the imate bug upstream:** `convergence_tools.cpp:204` compares against `error_rtol * mean` instead of `|mean|`; gpNova works around it.
6. **Unmeasured cases:** the lazy preconditioner above N = 10⁵ (its intended range); preconditioner choice in 2-D/3-D; HGDL's BLAS oversubscription on non-nanny Dask workers (a per-walker thread cap was proposed).
7. **MCMC settings in `mcmc_args`, like `bo_args`. Done:** the six `mcmc_*` flags of `train` are keys of `mcmc_args` (`prior`, `prior_args`, `proposal_distributions`, `burn_in`, `break_condition`, `seed`, `log_scale`), validated by `gp_mcmc.resolve_mcmc_args`: an unknown key raises. No compatibility for the old flags (gpNova is new software). The prior's data, formerly all of `mcmc_args`, is `prior_args`. Follow-up: give `bo_args` the same unknown-key check.
8. **One log-scale rule for hyperparameters.** `mcmc` logs a hyperparameter when its bounds are positive and span at least a decade (`gp_mcmc.resolve_log_scale`); `bo` logs whenever they are positive (`gp_bo._LogAffineTransform`). They disagree on bounds like [0.1, 0.9] or [1, 5]. Aligning them leaves one rule to document, though the decade threshold would not prevent the harm BO's docstring measures for additive parameters at wide bounds ([0.1, 100]).
9. **Consistent log-scale override values. Done** with item 7: `mcmc_args["log_scale"]` and `bo_args["log_scale"]` both take `"auto"` (default, the guess), True, False/None (none) and a mask. `None` used to mean the guess in `bo_args`.
10. **Override for the `local` restart draws.** Restart points are drawn log-uniformly by a hard-coded `resolve_log_scale("auto", bounds)` in `GPtraining.local_optimize`, so a positive, additive hyperparameter cannot opt out. Low cost, since it only changes where the starts land.
11. **Local training's stopping rule and failed starts. Done** (`8d2bb57`), from a real test's notes. `tolerance` defaults to None: scipy's own stopping rules for `local` (1e-4 for `global`), because 1e-4 set L-BFGS-B's relative `ftol`, which loosens in absolute terms as the total likelihood grows with N. A start that raises is skipped and the best of the others kept. An early stop under TNC, SLSQP or COBYLA no longer fails. Left as is: L-BFGS-B's first unscaled step lands on the box's bounds; the line search recovers.

### 3.3 Known scaling limits, for the docs

| Mode | Binding limit | Rough ceiling on one node |
|---|---|---|
| Dense (Cholesky) | forming and factoring the N × N matrix | N ≈ 2–5·10⁴ |
| Low rank | forming K (the linear algebra is O(N r²)) | same as dense until matrix-free (3.2.2) |
| Kronecker | the dense eigendecomposition of each factor; the N-sized tensors in RAM | inputs n_x ≈ 10⁴; N ≈ 10⁹ |
| Kronecker, coregionalization default | the n_out × n_out output factor and its n_out·(rank + 1) hyperparameters | 500 outputs by default (configurable) |
| gp2Scale | sparsity of K; the stochastic log-determinant dominates training | 10⁶–10⁷ points |

---

## 4. Ecosystem

- **At the switch:** gpCAM changes its dependency to `gpnova`. gpAtlas and gp2Scale follow; HGDL is unaffected.

---

## 5. Suggested order

1. Fix the ADAM bounds bug (§3.2.1).
2. Release the deprecations for everything open in §3.1.
3. Non-breaking features as wanted, matrix-free low rank first (§3.2).
4. Receive the license (§1), which is required before anything goes public.
5. Release gpNova 1.0.0: the deprecated pieces removed, the final API. The predecessor gets its final release from the same code, with no shim.
6. gpCAM switches its dependency, which moves almost all users.
