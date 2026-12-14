=======
History
=======

0.10.0 (unreleased)
-------------------

Iterative linear algebra on operators and GPUs, for sparse and sparse-plus-low-rank GPs. Everything here is
opt-in except the default preconditioner.

* **Operator mode for sparse plus low rank.** ``SparsePlusLowRankKernel(..., operator=True)`` applies
  K + V = (S + V) + Phi Phi^T as an operator and solves with it by preconditioned conjugate gradients, one run
  per right-hand side whatever the rank, where the default (the Woodbury identity) needs one solve with S + V
  per basis function for every new set of hyperparameters. The preconditioner is the far field plus the
  diagonal of S + V; the log-determinant is the preconditioner's, exact, plus a stochastic estimate of the
  rest. ``linalg_mode`` names the solver for K + V (``"sparseCGpre"``, the default, ``"sparseCG"``,
  ``"sparseMINRESpre"``, ``"sparseMINRES"``), and several right-hand sides are solved in blocks. The model is
  the same. It pays for training with hundreds of basis functions or a dense near field and noise comparable
  to the signal; with small noise the default remains the better choice (the ``GP`` class docstring, Notes,
  "Sparse plus low rank", has the measurements). With ``options.preconditioner.type`` ``"ichol"`` or
  ``"ichol0"`` (ilupp, CPU only) the incomplete Cholesky factor of S + V takes the place of its diagonal in
  the preconditioner: measured at N = 20,000, rank 200, a solve takes 2 to 17 iterations instead of 18 to
  225, and the log-determinant's probes spread 10 to 2000 times less, for one factorization per set of
  hyperparameters. A factorization that breaks down gives the diagonal one, with a warning.
* An incomplete Cholesky factorization that breaks down with zeros on its diagonal instead of NaN (ilupp's
  thresholded IC on a dense K + V with small noise: N = 20,000, 439 entries per row) now counts as a failed
  build, like a NaN factor: the solve goes to MINRES at once. Conjugate gradients used to run to their
  iteration cap with it first.
* An explicit ``"ichol"`` or ``"ichol0"`` preconditioner under gp2Scale failed to build ("A must be a
  csr_matrix") and fell back to no preconditioner; ilupp now gets the matrix class it accepts.
* **gpNova's own stochastic log-determinant**, ``options.logdet.estimator="gpnova"``: stochastic Lanczos
  quadrature on the CPU or the GPU engine (pytorch or cupy). imate stays the default for a stored K + V.
  ``options.logdet.seed`` selects gpNova's estimator and fixes its probes, so the likelihood is a
  deterministic, smooth function of the hyperparameters, on any number of threads or devices. With a seed
  the likelihood counts as exact: ``train(method='bo')`` gets no observation noise from it and
  ``accept_only_if_improved`` compares without a tolerance.
* **Conjugate gradients on the GPU.** ``compute_device="gpu"`` now moves CG, like MINRES, to the GPU engine
  when no factor preconditioner is used. The iterative solves and gpNova's log-determinant use every visible
  CUDA device, each with a share of the right-hand sides or probes; ``options.gpu.device`` or
  ``device_index`` names a single one.
* **The default preconditioner is** ``"ichol"`` **when ilupp is installed**, ``"ilu"`` otherwise. Measured on
  a 2-D Wendland K + V, N = 20,000 with 98 entries per row: 0.4 s to build and 5 CG iterations, against
  5.3 s and 2 iterations.
* ilupp running out of its factor storage ("insufficient memory reserved") is no longer retried with diagonal
  shifts, which cannot help; the build fails once, with a message that says so, and the solve proceeds
  without a preconditioner.
* ``gp_lin_alg.calculate_sparse_conj_grad`` and ``calculate_sparse_minres`` take an operator as well as a
  sparse matrix, and CG reports its iteration counts, fallbacks and true residuals (``info_out``); the debug
  log's CG line carries the iteration counts.
* The gpMCMC page of the documentation lists ``gp_mcmc.split_rhat`` and ``gp_mcmc.ess``, the convergence
  diagnostics ``train``'s documentation recommends.

0.9.0 (2026-12-11)
------------------

The first public release of gpNova, under Berkeley Lab's modified BSD license (``BSD-3-Clause-LBNL``;
``LICENSE``, with the copyright notice in ``LEGAL.md``). The API is close to final but not frozen: 1.0.0 will
fix it, and the changes that remain until then are made directly, without deprecation periods.

gpNova continues the code of its predecessor package under a new name and with a reworked API. The sections
below describe gpNova as it is. The last one is for users of the predecessor: results that differ, and
arguments that are gone.

One class for single- and multi-task GPs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:py:class:`gpnova.GP` is the one GP class. The shape of ``y_data`` decides between a single-task and a
multi-task GP, and ``multi_task_mode`` how several outputs are modeled:

* ``'independent'`` (the default): outputs sharing one kernel and its hyperparameters.
* ``'cartesian'``: one GP over the input x output space, with any kernel; np.nan marks an unobserved output.
* ``'kronecker'``: a separable kernel on a full grid, K = K_x (x) F_1 (x) ... (x) F_m, never formed. Without a
  kernel it learns the output covariance (:py:class:`gpnova.kernels.CoregionalizationKernel`, or
  :py:class:`gpnova.kernels.FlatOutputKernel` above 500 outputs).

Every posterior and information method returns the same keys and shapes in every mode (the ``GP`` class
docstring, Notes). ``x_out`` holds output indices in every mode; anything else raises a ``ValueError``, and a
prediction between tasks is a single-task GP with the task as an input. Inputs may be arbitrary objects in all
three modes, given a kernel that compares them; such a GP without a kernel or initial hyperparameters says so.

Kernel classes declare the structure of K
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The structure of K selects the linear algebra. A plain ``kernel_function`` returns a dense or a sparse matrix;
every other structure comes from a kernel class, and a plain function returning one raises, naming the class:

* :py:class:`gpnova.SparseKernel`: a paired kernel (one value per pair of points) with its worst-case support,
  as a radius (a number, one per dimension, or a function of the points, for non-stationary kernels) or a
  support function. The support is the user's responsibility, and the kernel must be monotonic in its
  hyperparameters. :py:func:`gpnova.kernels.wendland_sparse_kernel` is the anisotropic Wendland kernel in this
  form.
* :py:class:`gpnova.LowRankKernel` ``(basis_functions, basis_functions_grad=None)``: k = phi phi^T from r basis
  functions. K is never formed, and the likelihood, its gradient and the posterior are exact in factor form
  (Woodbury identity and determinant lemma), at O(N r^2) time and O(N r) memory: at N = 10^5 and rank 400,
  where a dense K would take 80 GB, a likelihood evaluation takes about a second. The derivative comes from
  ``basis_functions_grad`` or from central differences of phi. Basis functions may be sparse (localized bases).
  :py:class:`gpnova.kernels.FourierKernel` is such a kernel: random Fourier features with fixed directions and
  ARD length scales, with an exact gradient. For a kernel of known rank without explicit basis functions,
  ``linalg_mode="low_rank_<r>"`` factors the computed K instead.
* :py:class:`gpnova.SparsePlusLowRankKernel` ``(SparseKernel, LowRankKernel)``, SPARKLE: a sparse near field
  plus a low-rank far field. gpNova solves with the sparse part and corrects for the low-rank term by the
  Woodbury identity and the determinant lemma, exact whenever the sparse solver is.
* :py:class:`gpnova.KroneckerKernel` ``(input_kernel, output_factors, input_kernel_grad=None,
  output_factor_grads=None)``: ``multi_task_mode='kronecker'`` requires it, and it requires the mode. Output
  factors are functions of the hyperparameters or fixed matrices.

``kernel_function_grad`` is for plain kernel functions; the classes own their derivatives.

Sparse covariances, with or without gp2Scale
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A kernel returning a sparse matrix (scipy sparse matrix or array, any format) or a ``SparseKernel`` gets the
sparse linear algebra on one node, without ``gp2Scale``: K stays sparse, the solver is chosen from N and the
density unless ``linalg_mode`` names one, data can be appended, and posterior variances are computed in chunks.
``gp2Scale=True`` adds the distributed computation of K on a Dask cluster. Training with a sparse K is
derivative-free: ``mcmc`` is the default, ``bo`` is allowed, any other method is switched to ``mcmc`` with a
warning, and the likelihood gradient raises.

A GP with a ``SparseKernel`` builds a mask, the sparsity pattern of K, once from the kernel's support, with a
KD-tree and never from the Gram matrix, and evaluates the kernel only there, so no zeros are computed and every
evaluation refills only the values of one CSR matrix. An append evaluates only the new pairs. With
``gp2Scale`` and a ``dask_client``, the mask's pairs are cut into parts of ``gp2Scale_batch_size`` pairs,
scattered once and kept on the workers; each evaluation sends the hyperparameters and gets one value vector
back per part. The pair search and the kernel evaluation run in threads on the host, so a paired kernel must
not keep state between calls. The posterior searches the prediction points in a KD-tree of the data that is
kept with the mask. Measured on 18.8 million points of climate data (436 million mask entries): the mask
79 s, a kernel evaluation 8 s, the posterior mean at 2000 points 0.09 s after the first call.
:py:func:`gpnova.distance_support` and :py:func:`gpnova.support_tree` are the KD-tree searches, public.

``gp2Scale`` without a kernel uses the block Wendland kernel and warns that ``wendland_sparse_kernel``, the
same kernel on its mask, is usually much faster. For that kernel, training with new bounds
(``train(hyperparameter_bounds=...)``) rebuilds the mask, and length scales beyond the radius grow it, with a
warning.

Solvers and settings
~~~~~~~~~~~~~~~~~~~~

gpNova's settings are typed options: ``GP(..., options=...)`` takes a :py:class:`gpnova.GPOptions` -- groups
:py:class:`gpnova.LogdetOptions`, :py:class:`gpnova.KrylovOptions`, :py:class:`gpnova.PreconditionerOptions`,
:py:class:`gpnova.LowRankOptions`, :py:class:`gpnova.KroneckerOptions` and :py:class:`gpnova.GPUOptions` -- or
the same structure as a nested dict, e.g. ``options={"preconditioner": {"type": "amg"}}``. An unknown group or
field, and an invalid value, raise when the GP is created. ``args`` is only user data for the kernel, mean and
noise functions.

* ``options.krylov.minres_tol`` bounds the relative residual ``||b - (K+V) x|| / ||b||``, as ``cg_tol`` does.
  MINRES's own stopping test is relative to ``||K+V|| ||x||``, looser by up to the condition number of K+V, so
  gpNova checks the true residual and restarts until it holds, on the CPU and the GPU, at roughly CG's cost.
* The stochastic log-determinant is Jacobi-scaled (``options.logdet.jacobi``, on by default): imate estimates
  log|A| for A = D^-1/2 (K+V) D^-1/2 with D = diag(K+V), and the exact sum(log D) is added back. This removes
  much of the Lanczos quadrature's systematic error when the diagonal spreads (a signal variance varying over
  the inputs, heteroscedastic noise), an error the estimator's reported variance does not contain. The default
  Lanczos degree is 50.
* The sparse LU factorization uses a symmetric ordering without pivoting, which a positive definite K + V
  never needs; a K + V that is not positive definite raises ``NonPositiveDefiniteError``. A GP in
  ``linalg_mode="sparseLU"`` can be pickled.
* ``compute_device="gpu"`` moves the dense linear algebra, the GPU Wendland kernels and the sparse MINRES
  solves to pytorch or cupy (``options.gpu.engine``), and the stochastic log-determinant to imate's own CUDA
  backend. Whatever cannot run on a GPU -- no usable device, a matrix that does not fit, imate from PyPI, whose
  wheels are CPU-only, or a CUDA build of imate that does not load -- runs on the CPU with a warning that
  names the cause. On the climate data above, with a
  GTX 1080 Ti and a 1660 Ti: MINRES 4.6 s instead of 24 s, the stochastic log-determinant 24 s instead of 960 s.

Training
~~~~~~~~

* :py:meth:`gpnova.GP.train` defaults to ``method='local'`` from five starting points, and to ``'mcmc'`` for
  a sparse K. Bounds are a training setting: ``train(hyperparameter_bounds=...)``.
* ``tolerance=None`` (the default) leaves ``'local'`` to scipy's own stopping rules; ``'global'`` keeps 1e-4.
* A local start that raises (e.g. a failed factorization) is skipped with a warning and the best of the others
  kept; only if every start fails does the error propagate.
* All settings of ``method='mcmc'`` are keys of ``mcmc_args``: ``prior``, ``prior_args``,
  ``proposal_distributions``, ``burn_in``, ``break_condition``, ``seed`` and ``log_scale``. An unknown key or
  an invalid value raises a ``ValueError``, whatever the method. ``bo_args['log_scale']`` takes the same values
  as ``mcmc_args['log_scale']``: ``"auto"`` (the default) for the guess from the bounds, ``True`` for all,
  ``False`` or ``None`` for none, or a boolean mask.
* ``method='adam'`` does not enforce the bounds, by design. Trained hyperparameters outside the bounds -- from
  ``adam``, a callable method, or a ``local_optimizer`` that ignores bounds -- are named in a ``UserWarning``,
  from ``train`` and, for asynchronous training, from :py:meth:`gpnova.GP.update_hyperparameters`. They are
  kept as returned, not clipped. ``method='bo'`` returns hyperparameters within the bounds.

Noise, prior mean and validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Noise is a vector: a ``noise_function`` returns one variance per point, shape (len(x),), and a
  ``noise_function_grad`` one derivative per hyperparameter and point, shape (len(hyperparameters), N), or
  (N,) per direction with ``gradient_per_direction=True``. Anything else, a noise matrix included, raises a
  ``ValueError``. Correlated noise belongs in the kernel.
* The prior mean is checked wherever it is evaluated -- in training, at prediction points, in gradients: a
  shape other than (N,) or (N, No), or a NaN or inf, raises a ``ValueError`` naming the mean function.
* All validation metrics share one contract for ``y_test``: (V) or (V, 1) for a single-task GP, (V, No) for a
  multi-task GP, anything else a ``ValueError``. A multi-task score averages over all (point, output) pairs,
  and ``x_out`` scores only the requested outputs. A metric that is undefined for its input raises a
  ``ValueError`` instead of returning ``inf`` or NaN: ``r2``/``nrmse`` of a ``y_test`` without variance,
  ``mape`` of a zero, ``nlpd``/``msll`` at zero variance, infinite ``y_test``, an empty test set, and an
  ``interval`` outside (0, 1).

Coming from the predecessor package
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

gpNova does not load objects pickled with the predecessor, and old arguments are rejected, not accepted with a
warning.

Results that change:

* :py:meth:`gpnova.GP.nlpd`, :py:meth:`gpnova.GP.crps` and :py:meth:`gpnova.GP.msll` use the predictive
  variance, including the noise, like the interval metrics. Pass ``add_noise=False`` for noise-free targets,
  which gives the previous values. The second value of ``crps`` is the standard error of the mean (np.nan for
  a single pair), not the standard deviation of the scores.
* :py:meth:`gpnova.GP.picp` used to broadcast a (V, 1) ``y_test`` against (V) and return a wrong number.
* :py:meth:`gpnova.GP.r2` and :py:meth:`gpnova.GP.msll` compare each output of a multi-task GP with its own
  level.
* :py:meth:`gpnova.GP.gp_mutual_information`, :py:meth:`gpnova.GP.gp_total_correlation`,
  :py:meth:`gpnova.GP.gp_entropy` and :py:meth:`gpnova.GP.gp_entropy_grad` include the data noise: they are
  about the observations y(x_data) and f(x_pred). Treating the data as noise-free made a prediction at a data
  point return a value set by the 1e-9 jitter, and made replicates singular.
  :py:meth:`gpnova.GP.joint_gp_prior` is unchanged: it is the prior over f.
* With ``add_noise=True``, :py:meth:`gpnova.GP.gp_relative_information_entropy` (and ``_set``) adds the noise
  to the prior as well as to the posterior; comparing a noise-free prior with a noisy posterior reported
  information gained far from any data.
* MINRES solutions are more accurate (``minres_tol`` above). Measured on sparse Wendland K+V (N = 8000, 3-d),
  the default 1e-5 used to leave solutions 6% to 89% off and the likelihood up to 113 nats off; they are now
  within 0.5%. MINRES is the default solver of a sparse K above N = 2000 and the fallback of CG.
* The stochastic log-determinant uses Lanczos degree 50 (was 20), about 2.5 times slower per estimate: at 20
  the quadrature's bias was several probe standard deviations in every case measured, at 50 within one.
* Local fits run a few iterations longer and get closer: with the old default ``tolerance=1e-4``, L-BFGS-B's
  relative stopping test stopped ever further from the optimum as the data grew. An explicit ``tolerance``
  behaves as before.
* The sparse LU factorization is faster, five times with half the fill-in on a 2-D Wendland K + V with
  N = 40,000, and a K + V that is not positive definite raises where it used to pass silently.
* ``x_out`` in ``'cartesian'`` mode used to accept any number, returning misleading results between the
  outputs and the prior outside them.
* :py:attr:`gpnova.GP.index_set_dim` is D in ``'kronecker'`` mode: only the Cartesian points [x, output] carry
  the output index as a coordinate.

Removed and renamed:

* Settings in ``args``: a former settings key raises a ``ValueError`` naming its place in ``options``, e.g.
  ``options={"preconditioner": {"type": "amg"}}`` for ``args={"sparse_preconditioner_type": "amg"}``. A
  misspelled key used to be ignored without a word. Renamed on the way: the preconditioner's ``drop_tol``,
  ``fill_factor``, ``drop_rule``, ``permc_spec`` and ``diag_pivot_thresh`` are ``ilu_*``,
  ``sparse_krylov_mode`` is the boolean ``krylov.block``, and the ``Chol_*_compute_device`` keys are
  ``gpu.chol_*_device``. Without replacement: ``cg_minres_tol`` and CG reading ``sparse_minres_tol`` (use
  ``krylov.cg_tol``), ``sparse_krylov_maxiter`` (use ``cg_maxiter`` and ``minres_maxiter``), the
  ``sparse_preconditioner_ic_shift*`` aliases (use ``preconditioner.shift*``), and the never-read
  ``random_logdet_lanczos_compute_device`` and ``update_Chol_factor_compute_device``.
* The ``gp_lin_alg`` functions take ``options=`` instead of ``args=``, and the GPU Wendland kernels take
  ``options`` as their fourth argument.
* The ``train`` flags ``mcmc_prior``, ``mcmc_prop_distrs``, ``mcmc_burn_in``, ``mcmc_break_condition``,
  ``mcmc_seed`` and ``mcmc_log_scale`` are keys of ``mcmc_args``. The data a custom prior receives as its
  third argument, which used to be all of ``mcmc_args``, is ``mcmc_args['prior_args']``.
  ``bo_args['log_scale']=None`` means no log scale; it used to mean the guess, now ``"auto"``.
* ``GP`` takes no ``hyperparameter_bounds``; pass them to ``train``.
* ``GP.get_hyperparameters()``: use the :py:attr:`gpnova.GP.hyperparameters` property.
* ``component`` of :py:meth:`gpnova.GP.posterior_mean_grad`: select outputs with ``x_out``.
* A noise matrix from a ``noise_function``: noise is a vector.
* Invalid input raises a ``ValueError`` where it used to raise an ``AssertionError``: ``y_test`` of the wrong
  shape, an invalid ``burn_in``, ``break_condition`` or ``prior``.
