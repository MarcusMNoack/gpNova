=======
History
=======

Unreleased
----------

The gpNova code base. :py:class:`gpnova.GP` is its one GP class, for single- and multi-task GPs; the shape
of ``y_data`` decides between them and ``multi_task_mode`` (``'independent'``, ``'cartesian'``,
``'kronecker'``) how several outputs are modeled. Every posterior and information method returns the same
keys and shapes in every mode (the ``GP`` class docstring, Notes).

:py:meth:`gpnova.GP.nlpd`, :py:meth:`gpnova.GP.crps` and :py:meth:`gpnova.GP.msll` now use the predictive
variance, including the noise, like the other interval metrics, so **their values change**. They take
``add_noise=True``; pass ``add_noise=False`` for noise-free targets, which gives the previous values.
The second value of :py:meth:`gpnova.GP.crps` is now the standard error of the mean (np.nan for a single
pair), not the standard deviation of the scores.

All validation metrics share one contract for ``y_test``: (V) or (V, 1) for a single-task GP, (V, No) for a
multi-task GP, anything else a ``ValueError`` (was an ``AssertionError``, and :py:meth:`gpnova.GP.picp` used
to broadcast (V, 1) against (V) and return a wrong number). A multi-task score averages over all
(point, output) pairs. np.nan marks an unobserved output in ``'cartesian'`` mode and raises elsewhere.
All of them take ``x_out`` to score only the requested outputs, as the posterior methods do.
A metric that is undefined for its input raises a ``ValueError`` instead of returning ``inf``, ``-inf`` or
NaN: ``r2``/``nrmse`` of a ``y_test`` without variance, ``mape`` of a zero, ``nlpd``/``msll`` at zero variance,
infinite ``y_test``, an empty test set, and an ``interval`` outside (0, 1).

Sparse kernels on a mask: ``GP(..., gp2Scale=True, gp2Scale_mask=True)`` computes the sparsity pattern of K once
from the kernel's worst-case support, with a KD-tree and never from the Gram matrix, and evaluates the kernel only
at its entries: the upper triangle, mirrored into a CSR matrix whose structure is computed once, so every
evaluation refills only the values. The kernel is a :py:class:`gpnova.SparseKernel`, a paired kernel (one value
per pair of points) with a support radius (a number, one per dimension, or a function of the points, for
non-stationary kernels) or a support function. The support is the worst case and the user's responsibility; the
kernel must be monotonic in its hyperparameters. :py:func:`gpnova.kernels.wendland_sparse_kernel` is the
anisotropic Wendland kernel on the mask, with the upper bounds of its length scales as the radius; training with
other bounds (``train(hyperparameter_bounds=...)``) rebuilds the mask, and length scales beyond the radius grow it
with a warning. ``GP`` takes no ``hyperparameter_bounds``: bounds are a training setting. With a ``dask_client``, the mask's pairs
are cut into parts of ``gp2Scale_batch_size`` pairs, scattered once and kept on the workers, so each evaluation
sends only the hyperparameters and gets one value vector back per part. An append evaluates only the new pairs; a mask that fits in one part, or a GP
without a client, is computed on the host. :py:func:`gpnova.distance_support` is the KD-tree search, public.

SPARKLE: a kernel may return :py:class:`gpnova.SparsePlusLowRank`, a sparse near field plus a low-rank
far field, ``SparsePlusLowRank(S, LowRank(phi(x1), phi(x2)))``. gpNova then solves with S + V in the sparse mode
``linalg_mode`` or the size heuristic picks for it and corrects for the low-rank term by the Woodbury identity and
the determinant lemma, exact whenever the sparse solver is. A :py:class:`gpnova.SparseKernel` takes the far field as
``features(x, hps)``, with and without ``gp2Scale_mask``. Training is derivative-free, as for any sparse K. The
solves with S + V take the sparse modes' paths: the cached, lazily built preconditioner and warm starts from the
previous solutions (``options.krylov.warm_start``), with the same drift checks.

The stochastic log-determinant is Jacobi-scaled (``options.logdet.jacobi``, on by default): imate estimates log|A| for
A = D^-1/2 (K+V) D^-1/2 with D = diag(K+V), and the exact sum(log D) is added back. The identity is exact; it removes
much of the Lanczos quadrature's systematic error when the diagonal spreads (a signal variance varying over the
inputs, heteroscedastic noise), an error the estimator's reported variance does not contain. The default Lanczos degree is now 50 (was 20), which
makes each estimate about 2.5 times slower: at 20 the quadrature's bias was several probe standard deviations in every
case measured, at 50 within one.

``method='bo'`` returns hyperparameters within the bounds: mapping a result on the upper bound back from the log scale
could round past it (exp(log(0.04)) = 0.04000000000000001) and set off the out-of-bounds warning.

``options.krylov.minres_tol`` now bounds the relative residual ``||b - (K+V) x|| / ||b||``, as ``cg_tol`` does,
so **MINRES solutions change**. MINRES's own stopping test is relative to ``||K+V|| ||x||``, looser by up to the
condition number of K+V: measured on sparse Wendland K+V (N = 8000, 3-d), the default 1e-5 left relative residuals
of 5e-4 to 3e-3, solutions 6% to 89% off, and a likelihood error of up to 113 nats, where CG at 1e-5 was within
0.3%. MINRES now checks the true residual and restarts from its result with a tolerance scaled by the shortfall,
on the CPU and the GPU, and warns if it ends above the tolerance; the same matrices then solve to 2e-6 to 5e-6 (0.01%
to 0.5% error), at roughly CG's cost (0.2-0.7 s -> 0.6-15 s; CG 0.4-13 s). This is the default solver of a sparse K
above N = 2000 and the fallback of CG.

``compute_device="gpu"`` now also moves the sparse MINRES solves to the GPU, on pytorch or cupy, whichever
``options.gpu.engine`` selects (one implementation, scipy's MINRES written with array operators, runs on both). K+V
is copied to the device for each solve and its memory released afterwards, for imate's log-determinant, which
copies the matrix to every GPU; a matrix that does not fit is solved on the CPU with a warning, and a preconditioned
MINRES stays on the CPU. Measured on 18.8 million points of climate data (436 million mask entries), with a GTX 1080 Ti
and a 1660 Ti: building the GP took 93 s instead of 1137 s, MINRES 4.6 s instead of 24 s, the stochastic
log-determinant 24 s instead of 960 s (imate built with CUDA), with the mask changes below.

The mask is built in linear time and in less memory: its full CSR structure comes from the sorted upper pairs
through scipy's transpose (a counting sort) instead of a lexsort of the full index set, the KD-tree pair search runs
on slabs of the points in threads, and :py:meth:`gpnova.SparseKernel.evaluate` runs its chunks in threads (the
kernel must therefore not keep state between calls). Measured at 18.8 million points: the mask 134 s -> 79 s,
the kernel 38 s -> 8 s, peak memory 27.1 GB -> 22.1 GB.

**Kernel classes declare the structure of K** (no backward compatibility). A plain ``kernel_function`` returns a
dense or sparse matrix; every other structure comes from a class, and a plain function returning a ``LowRank``, a
``SparsePlusLowRank`` or a list now raises, naming the class to use:

* :py:class:`gpnova.SparseKernel` is only sparse (full rank): a paired kernel with its worst-case support, now
  required. A GP with one **always** evaluates it on its mask, with or without ``gp2Scale``; gp2Scale, a dask client
  and the size of the mask decide only whether the evaluation is distributed. ``gp2Scale_mask`` is removed, and with
  it ``SparseKernel(features=...)``. The mask lives in a per-GP object the kernel creates (``bind``), in the new
  internal module ``gpnova.mask``; the kernel keeps no state and can serve several GPs.
* :py:class:`gpnova.LowRankKernel` ``(basis_functions, basis_functions_grad=None)``: k = phi phi^T from r basis
  functions (len(x), r). It selects the low-rank mode by itself; the derivative comes from ``basis_functions_grad``
  (dPhi/dh per hyperparameter) or central differences of phi, and gpNova forms dK in factor form.
  :py:class:`gpnova.kernels.FourierKernel` is a ``LowRankKernel``; its ``features`` method is now
  ``basis_functions``. Basis functions may return phi as a scipy sparse matrix or array (localized bases): the
  factor then stays sparse in the Woodbury factorization, the gradient, the posterior and appends, also as a
  ``SparsePlusLowRankKernel``'s far field, with the same results as the dense phi. Its rank is the number of
  basis functions; a rank given as ``options.low_rank.rank`` or ``linalg_mode="low_rank_<r>"`` was silently
  ignored and now warns, and ``linalg_mode="low_rank"`` no longer asks a ``LowRankKernel`` for a rank.
* :py:class:`gpnova.SparsePlusLowRankKernel` ``(SparseKernel, LowRankKernel)`` is the one way to SPARKLE: the near
  field on its mask, exactly as a ``SparseKernel``, plus the far field.
* :py:class:`gpnova.KroneckerKernel` ``(input_kernel, output_factors, input_kernel_grad=None,
  output_factor_grads=None)``: ``multi_task_mode='kronecker'`` requires it and it requires the mode. Output factors
  are functions of the hyperparameters or fixed matrices. :py:class:`gpnova.kernels.CoregionalizationKernel`
  (now ``CoregionalizationKernel(n_out, input_dim, rank=1)``, ``n_hyperparameters`` a property) and the flat default
  above the output threshold (:py:class:`gpnova.kernels.FlatOutputKernel`) are ``KroneckerKernel`` subclasses.
* ``kernel_function_grad`` is for plain kernel functions; with a kernel class it raises. A ``LowRankKernel`` with
  ``gp2Scale`` raises (nothing to distribute).
* ``gp2Scale`` without a kernel keeps the block Wendland kernel and warns that
  :py:func:`gpnova.kernels.wendland_sparse_kernel`, the same kernel on its mask, is usually much faster.
* ``GP.prior.gp2Scale_engine`` is now ``GP.prior.covariance_engine``.

Documentation: the :py:class:`gpnova.GP` docstring is the central page and links to the other classes' pages. New
Notes there, "Sparse kernels and the mask", explain how to set up a mask with the default kernel or a
:py:class:`gpnova.SparseKernel`, and each way to give its support (a radius, one per dimension, a radius function, a
support function), with examples in the ``SparseKernel`` docstring and a new section of the gp2Scale notebook.
``kernel_function`` lists what a kernel may return and treats each in turn; ``kernel_function_grad`` says how to
pass a gradient for each of them (dense, ``LowRank``, Kronecker factors; none for sparse K). The signatures given
for gradients with ``gradient_per_direction`` were wrong (``f(x, hyperparameters, direction)``; it is
``f(x1, x2, hyperparameters, direction)`` for the kernel). ``index_set_dim``, ``input_set_dim``, ``mcmc_info``,
``gp2Scale`` and ``dask_client`` appear in the API reference now.

:py:attr:`gpnova.GP.index_set_dim` is D in ``multi_task_mode='kronecker'`` (was D + 1): it is the dimension of the
points the GP computes on, and only the Cartesian points [x, output] carry the output index as a coordinate. The
default Kronecker kernel above the coregionalization threshold still has D + 2 hyperparameters. A non-Euclidean GP
without a kernel or initial hyperparameters now says so in every mode (was a generic message without
``init_hyperparameters``). Independent outputs on a non-Euclidean input space are tested against single-task GPs.
The ``noise_variances`` docstring no longer points to the ``noise_function`` for correlated noise (that belongs in
the kernel) and states the default noise correctly, ``(mean(|y_data|) / 100) ** 2``.

The posterior of a masked gp2Scale GP no longer builds a KD-tree of all the data on every call. The tree is
built on the first call and kept with the mask (``Mask.support_tree``; it goes when the mask does: an append, new
data, a new radius), and the prediction points are searched in it in threads. Measured at 18.8 million points and
2000 prediction points: the posterior mean took 10-14 s per call, now 4.7 s for the first and 0.09 s after it; the
tree holds 0.8 GB. :py:func:`gpnova.support_tree` builds such a tree for :py:func:`gpnova.distance_support`
(new ``tree1`` argument), whose search between two point sets now puts one tree on the larger set and queries the
other's points in it instead of a dual-tree search (1.7 s -> 7 ms for the same search, tree aside).

``compute_device="gpu"`` with imate from PyPI, whose wheels are CPU-only, now computes the log-determinant on the
CPU with a warning saying so; it raised an ImportError inside imate (gpNova asked imate for its GPU count, which
counts the machine's GPUs, not the ones imate was compiled for). ``cholesky_update_rank_1`` with
``compute_device="gpu"`` and no usable GPU engine falls back to the CPU like every other function; it returned None.

Modules: ``gpnova.kernels`` holds all kernels, :py:class:`gpnova.SparseKernel` included; ``gpnova.covariances`` the
structures a kernel returns (:py:class:`gpnova.LowRank`); ``gpnova.gp2Scale`` (was ``gpnova.gp2Scale_covariance``)
everything about how gp2Scale computes K, including its state, which ``GPprior`` no longer holds.

Noise is a vector: a ``noise_function`` returns one variance per point, shape (len(x),), and a
``noise_function_grad`` one derivative per hyperparameter and point, shape (len(hyperparameters), N), or (N,)
per direction with ``gradient_per_direction=True``. Anything else, a noise matrix (dense or sparse) included,
raises a ``ValueError``. Correlated noise belongs in the kernel function.

The prior mean is checked wherever it is evaluated -- in training, at prediction points, in gradients --
not only on the data: a shape other than (N,) or (N, No), or a NaN or inf, raises a ``ValueError`` naming
the mean function. A mean that returns a list now works.

:py:meth:`gpnova.GP.gp_mutual_information`, :py:meth:`gpnova.GP.gp_total_correlation`,
:py:meth:`gpnova.GP.gp_entropy` and :py:meth:`gpnova.GP.gp_entropy_grad` now include the data noise: they
are about the observations y(x_data) and f(x_pred), so **their values change**. They used to treat the data
as noise-free, which made a prediction at a data point return a value set by the 1e-9 jitter (mutual
information about 10 instead of 0.5 log(1 + prior variance / noise)) and replicates singular.
:py:meth:`gpnova.GP.joint_gp_prior` is unchanged: it is the prior over f.
With ``add_noise=True``, :py:meth:`gpnova.GP.gp_relative_information_entropy` (and ``_set``) adds the noise to
the prior as well as to the posterior; it used to compare the noise-free prior with the noisy posterior,
which reported information gained far from any data.

:py:meth:`gpnova.GP.posterior_mean_grad` no longer takes ``component``; select outputs with ``x_out``.
``GP.get_hyperparameters()`` is gone; use the :py:attr:`gpnova.GP.hyperparameters` property.

All settings of ``method='mcmc'`` are keys of :py:meth:`gpnova.GP.train`'s ``mcmc_args``: ``prior``,
``prior_args``, ``proposal_distributions``, ``burn_in``, ``break_condition``, ``seed`` and ``log_scale``.
The flags ``mcmc_prior``, ``mcmc_prop_distrs``, ``mcmc_burn_in``, ``mcmc_break_condition``, ``mcmc_seed``
and ``mcmc_log_scale`` are gone. The data a custom prior receives as its third argument, which used to be
all of ``mcmc_args``, is now ``mcmc_args['prior_args']``. An unknown key raises a ``ValueError``, whatever
the method, as does an invalid ``burn_in``, ``break_condition`` or ``prior`` (were ``AssertionError``\ s).
``bo_args['log_scale']`` takes the same values as ``mcmc_args['log_scale']``: ``"auto"`` (the default) for
the guess from the bounds, ``True`` for all, ``False`` or ``None`` for none (``None`` used to mean the
guess), or a boolean mask.

A kernel returning a sparse matrix (scipy sparse matrix or array, any format) now gets the sparse linear
algebra without ``gp2Scale``: K stays sparse (stored as CSR), the solver is chosen from N and the density unless
``linalg_mode`` names one, data can be appended, and posterior variances work -- before, the gradient, the
variances, appending and training failed, and the default mode turned K + V dense. Training with a sparse K is
derivative-free, as under gp2Scale: ``mcmc`` is the default, ``bo`` is allowed, and any other method is
switched to ``mcmc`` with a warning (under gp2Scale this used to happen without one). The likelihood gradient
raises for a sparse K. A GP in ``linalg_mode="sparseLU"`` can now be pickled. The sparse LU factorization uses a
symmetric ordering without pivoting, which K + V, positive definite, never needs: on a 2-D Wendland K + V with
N = 40,000 the factorization is five times faster with half the fill-in (likelihood 4.3 s instead of 13 s), and
a K + V that is not positive definite now raises ``NonPositiveDefiniteError`` instead of passing silently.

A kernel can return :py:class:`gpnova.LowRank`, its feature matrices ``LowRank(phi(x1), phi(x2))`` with
k(x1, x2) = phi(x1) phi(x2)^T, and the GP then selects the low-rank mode by itself, without a ``linalg_mode``:
K is never formed, the likelihood stays exact (Woodbury identity and determinant lemma from phi), and the
gradient and the posterior work in factor form, at O(N r^2) and O(N r) memory. At N = 10^5 with rank 400,
where a dense K would take 80 GB, a likelihood evaluation takes about a second. Gradients come from a
``kernel_function_grad`` returning ``LowRank`` derivatives (or arrays), from the kernel's own ``gradient``
method, or from central differences of the factors. :py:class:`gpnova.kernels.FourierKernel` is the first
such kernel: random Fourier features with fixed directions (orthogonal, i.i.d. or Sobol; squared exponential
or Matern) and ARD length scales, ``[signal variance, length scales]``, with an exact factor-form gradient.
gp2Scale does not accept a ``LowRank`` kernel.

gpNova's settings moved from ``args`` to typed options: ``GP(..., options=...)`` takes a
:py:class:`gpnova.GPOptions` -- groups :py:class:`gpnova.LogdetOptions`, :py:class:`gpnova.KrylovOptions`,
:py:class:`gpnova.PreconditionerOptions`, :py:class:`gpnova.LowRankOptions`, :py:class:`gpnova.KroneckerOptions`
and :py:class:`gpnova.GPUOptions` -- or the same structure as a nested dict, e.g.
``options={"preconditioner": {"type": "amg"}}`` for the former ``args={"sparse_preconditioner_type": "amg"}``.
An unknown group or field, and an invalid value, raise when the GP is created; a misspelled ``args`` key used to
be ignored without a word. ``args`` is now only user data for the kernel, mean and noise functions: a former
settings key in it raises a ``ValueError`` naming its new place. Renamed on the way: the preconditioner's
``drop_tol``, ``fill_factor``, ``drop_rule``, ``permc_spec`` and ``diag_pivot_thresh`` are ``ilu_*``,
``sparse_krylov_mode`` is the boolean ``krylov.block``, and the ``Chol_*_compute_device`` keys are
``gpu.chol_*_device``. Removed: ``cg_minres_tol`` and CG reading ``sparse_minres_tol`` (use ``krylov.cg_tol``),
``sparse_krylov_maxiter`` (use ``cg_maxiter`` and ``minres_maxiter``), the ``sparse_preconditioner_ic_shift*``
aliases (use ``preconditioner.shift*``), and the never-read ``random_logdet_lanczos_compute_device`` and
``update_Chol_factor_compute_device``. The ``gp_lin_alg`` functions take ``options=`` instead of ``args=``, and
the GPU Wendland kernels take ``options`` as their fourth argument.

``method='adam'`` does not enforce ``hyperparameter_bounds``, by design. Trained hyperparameters outside the
bounds -- from ``adam``, a callable method, or a ``local_optimizer`` that ignores bounds -- are now named in a
``UserWarning``, from :py:meth:`gpnova.GP.train` and, for asynchronous training, from
:py:meth:`gpnova.GP.update_hyperparameters`. They are kept as returned, not clipped.

:py:meth:`gpnova.GP.train` takes ``tolerance=None`` by default (was 1e-4): ``method='local'`` then uses
scipy's own stopping rules, ``'global'`` keeps 1e-4. For L-BFGS-B, ``tol`` sets a relative ``ftol``, and the
negative log likelihood grows with the number of points, so 1e-4 stopped ever further from the optimum
as the data grew; **local fits now run a few iterations longer and get closer**. An explicit ``tolerance``
behaves as before. A local start that raises (e.g. a failed factorization) is now skipped with a warning and
the best of the others kept, where it used to end the whole training run; only if every start fails does the
error propagate. A stop of asynchronous ``local`` training under TNC, SLSQP or COBYLA no longer fails.

``x_out`` holds output indices in every mode. ``'cartesian'`` used to accept any number, returning
misleading results for values between the outputs and the prior for values outside them; those now raise a
``ValueError``. Predictions between tasks are a single-task GP with the task as an input.
:py:meth:`gpnova.GP.r2` and :py:meth:`gpnova.GP.msll` now compare each output with its own level, so their
multi-task values change.
