import warnings
import weakref
import numpy as np
from loguru import logger
from distributed import Client
from scipy.stats import norm
from scipy.sparse import issparse
from .covariances import SparsePlusLowRank
from .gp_prior import GPprior
from .gp_data import GPdata
from .gp_marginal_likelihood import GPMarginalLikelihood
from .gp_likelihood import GPlikelihood
from .gp_training import GPtraining
from .gp_posterior import GPposterior
from .gp_kv import GPkv, sequential_linalg_state
from .gp_mcmc import resolve_mcmc_args
from .kernels import (CoregionalizationKernel, FlatOutputKernel, KroneckerKernel, LowRankKernel, SparseKernel,
                      SparsePlusLowRankKernel)
from .options import GPOptions, check_user_args
import importlib
warnings.simplefilter("once", UserWarning)

# Tracks live GP instances per dask client (gp2Scale mode only).  Used to detect
# the case where a user creates a second GP on a client that still has a live GP,
# which triggers race conditions between the new init scatter and the pending
# `_dec_ref` callbacks from the previous GP's scatter activity.
_GP_INSTANCES_PER_CLIENT = weakref.WeakValueDictionary()

# TODO: also search below "TODO" 

class GP:
    """
    This class provides all the tools for single- and multi-task Gaussian Processes (GPs).
    This class allows full HPC distributed training via the ``hgdl`` package, large-scale sparse distributed GPs
    via ``gp2Scale`` and offers GPU support.
    

    V ... number of input points

    D ... input space dimensionality

    No ... number of outputs

    N ... arbitrary integers (N1, N2,...)


    The shape of ``y_data`` decides what is modeled: (V) or (V, 1) is a single-task GP;
    (V, No) with No > 1 is a multi-task GP, in one of three modes chosen with
    ``multi_task_mode`` (see there): ``'independent'`` (the default) for No tasks that share
    one GP's hyperparameters but are otherwise unrelated, ``'cartesian'`` for full multi-task
    learning with any kernel and missing outputs, and ``'kronecker'`` for data on a full grid
    with a separable kernel, scaling to millions of input-output pairs.

    The main logic of the ``'cartesian'`` mode is that any multi-task GP is just a single-task GP
    over a Cartesian product space of input and output space, as long as the kernel
    is flexible enough. This is the best
    way to give the user optimal control and power. At various instances, for example,
    prior-mean function, noise function, and kernel function definitions, you will
    see that the input ``x`` is defined over this combined space.
    For example, if your input space is a Euclidean 2d space and your output
    is labelled [0,1], the input to the mean, kernel, and noise functions might be

    x =

    [[0.2, 0.3,0],[0.9,0.6,0],

    [0.2, 0.3,1],[0.9,0.6,1]]

    This has to be understood and taken into account when customizing a multi-task GP.
    The data are also stored in this form: :py:attr:`x_data`, :py:attr:`y_data` and
    :py:attr:`noise_variances` are (V * No, D + 1), (V * No, 1) and (V * No), less the
    missing outputs. In the other modes they are stored as given. The examples will provide
    deeper insights.

    **Where to read on.** This page is gpNova's central documentation: every argument is
    described below, and the Notes explain the posterior results and how to set up sparse
    kernels and the mask. The classes and functions you hand to a GP are documented on their
    own pages:

    * **Kernels**: :py:mod:`gpnova.kernels`, all built-in kernels -- Matern, squared
      exponential, the Wendland kernels (dense, sparse, paired, GPU),
      :py:class:`gpnova.kernels.FourierKernel` (low rank) and
      :py:class:`gpnova.kernels.CoregionalizationKernel` (Kronecker mode) -- and the **kernel
      classes**, which declare the structure of K:
      :py:class:`SparseKernel <gpnova.kernels.SparseKernel>` (sparse, evaluated on its mask),
      :py:class:`LowRankKernel <gpnova.kernels.LowRankKernel>` (low rank, from basis
      functions), :py:class:`SparsePlusLowRankKernel <gpnova.kernels.SparsePlusLowRankKernel>`
      (both) and :py:class:`KroneckerKernel <gpnova.kernels.KroneckerKernel>` (separable, for
      Kronecker mode). ``kernel_function`` describes them all; ``kernel_function_grad`` and the
      classes say how to give gradients.
    * **Sparse kernels and the mask**: how to set up a ``SparseKernel`` is in the Notes
      below, "Sparse kernels and the mask"; the radius search for a support function is
      :py:func:`distance_support <gpnova.kernels.distance_support>`.
    * **Settings**: :py:class:`gpnova.GPOptions` and its groups, passed as ``options``.
    * **MCMC**: :py:class:`gpnova.gpMCMC` and :py:class:`gpnova.ProposalDistribution`, the
      sampler behind ``train(method='mcmc')``, usable on its own.
    * **Examples**: :doc:`the example notebooks </examples/index>`; the gp2Scale notebook
      shows the mask and every way to give a support.


    Parameters
    ----------
    x_data : np.ndarray or list
        The input point positions. Shape (V x D), where D is the :py:attr:`gpnova.GP.input_set_dim`.
        The index set dimension, :py:attr:`gpnova.GP.index_set_dim`, is the dimension of the
        points the GP computes on: D + 1 with ``multi_task_mode='cartesian'``, whose points
        [x, output] carry the output index as one more coordinate, and D otherwise (a single
        task, ``'independent'``, and ``'kronecker'``, whose kernel sees x and returns the
        output factors itself).
        If dealing with non-Euclidean inputs
        x_data should be a list, not a numpy array.
        In this case, both the index set and the input space dim are set to 1.
    y_data : np.ndarray
        The values of the data points. Shape (V) or (V, 1) for a single-task GP, (V, No) for a
        multi-task GP (see ``multi_task_mode``). With ``multi_task_mode='cartesian'`` not every
        entry in ``x_data`` needs all its outputs: ``y_data`` may have np.nan as the
        corresponding entries.
    init_hyperparameters : np.ndarray, optional
        Vector of hyperparameters used to initiate the GP.
        The default is an array of ones with the right length for the anisotropic Matern
        kernel with automatic relevance determination (ARD); with ``multi_task_mode='cartesian'``
        the output direction is simply considered a separate dimension. If ``gp2Scale`` is
        enabled, the default kernel changes to the anisotropic Wendland kernel. With
        ``multi_task_mode='kronecker'`` and the default coregionalization kernel, the default is
        :py:meth:`gpnova.kernels.CoregionalizationKernel.default_hyperparameters`, drawn from the data.
        The full hyperparameter vector is passed to the kernel, mean, and noise callables,
        but the index ranges used by each callable are **disjoint and user-defined**.
        Each callable must only read the indices reserved for it. The gradient
        computation relies on this: when a hyperparameter index belongs to the mean
        function its kernel derivative is assumed zero, and vice versa.
    noise_variances : np.ndarray, optional
        A numpy array defining the uncertainties/noise in the
        ``y_data`` in form of a point-wise variance. Shape (V).
        Note: if no noise_variances are provided here, the noise_function
        callable will be used; if the callable is not provided, the noise variances
        will be set to ``(np.mean(np.abs(y_data)) / 100.0) ** 2``. The noise is independent per
        point; correlated noise belongs in ``kernel_function``.
        Only provide a noise function OR ``noise_variances``, not both.
        With ``multi_task_mode='cartesian'`` the shape is (V, No), one variance per observation,
        with np.nan where ``y_data`` has np.nan. With ``'independent'`` and ``'kronecker'`` it
        stays (V): one variance per input point, the same for every output.
    compute_device : str, optional
        One of ``cpu`` or ``gpu``, determines how linear algebra computations are executed. The default is ``cpu``.
        For ``gpu``, pytorch or cupy has to be installed manually. GPU engine and device: ``options.gpu``.
        With a sparse K, ``gpu`` moves the iterative solves (MINRES, and conjugate gradients
        without a factor preconditioner; pytorch or cupy) and the stochastic log-determinant to
        the GPU, on every visible GPU unless ``options.gpu`` names one. imate's log-determinant
        needs imate built with CUDA, and warns and computes on the CPU otherwise; gpNova's own
        (``options.logdet.estimator``) uses pytorch or cupy.
        If ``gp2Scale`` is enabled but no kernel is provided, the choice of the ``compute_device``
        will be particularly important. In that case, the default Wendland kernel will be computed on
        the cpu or the gpu which will significantly change the compute time depending on the compute
        architecture.
    kernel_function : Callable, optional
        The covariance function: a plain kernel function returning a matrix, or one of four
        kernel classes declaring the structure of K, which selects the linear algebra. In turn:

        * **A plain function** ``k(x1, x2, hyperparameters)`` (or with ``args`` fourth),
          returning the (len(x1), len(x2)) covariances as a dense array -- solved as
          ``linalg_mode`` says -- or as a scipy sparse matrix in any format: K is then kept
          sparse (CSR), the solver is chosen from N and the density unless ``linalg_mode`` names
          one (``"sparseLU"``, ``"sparseMINRES"``, ...), and training is derivative-free
          (``method='mcmc'``, the default then, or ``'bo'``). With ``gp2Scale`` K is computed
          by blocks over the dask client. Example:
          :py:func:`gpnova.kernels.wendland_anisotropic_gp2Scale_cpu_sparse`.
        * :py:class:`SparseKernel <gpnova.kernels.SparseKernel>` **(sparse)**: a paired kernel,
          one value per pair of points, with its worst-case support. The GP builds the *mask*
          -- every pair of data points that can covary -- once from the support and evaluates
          the kernel only there, with or without ``gp2Scale``, which, with a ``dask_client``,
          decides only whether the evaluation is distributed. K is sparse, so solved and
          trained as above. The way to large GPs; how to write one: Notes, "Sparse kernels and
          the mask".
        * :py:class:`LowRankKernel <gpnova.kernels.LowRankKernel>` **(low rank)**: k(x, x') =
          phi(x) phi(x')^T from r basis functions phi. K is never formed: K + V is factored by
          the Woodbury identity and the determinant lemma, exactly, and the gradient and the
          posterior stay in factor form. Selects the low-rank mode by itself (another
          ``linalg_mode`` is ignored with a warning); the rank is the number of basis
          functions (2 ``n_frequencies`` for a ``FourierKernel``), and a rank given in the
          options or as ``"low_rank_<r>"`` is ignored with a warning; not with ``gp2Scale``. Basis functions
          returning phi as a scipy sparse matrix or array (localized bases) keep it sparse
          throughout, here and in a ``SparsePlusLowRankKernel``'s far field. Example:
          :py:class:`gpnova.kernels.FourierKernel`.
        * :py:class:`SparsePlusLowRankKernel <gpnova.kernels.SparsePlusLowRankKernel>`
          **(sparse plus low rank, SPARKLE)**: a ``SparseKernel`` near field plus a
          ``LowRankKernel`` far field. The near field is evaluated on its mask exactly as a
          ``SparseKernel`` alone; gpNova solves with it plus the noise and corrects for the far
          field exactly by the Woodbury identity and the determinant lemma; ``linalg_mode`` names
          the solver for the near field. With ``operator=True`` K + V is instead applied as an
          operator and solved by preconditioned conjugate gradients, one run per right-hand
          side whatever the rank (see Notes, "Sparse plus low rank"). Training is derivative-free.
        * :py:class:`KroneckerKernel <gpnova.kernels.KroneckerKernel>` **(separable)**:
          K = K_x ⊗ F_1 ⊗ ... ⊗ F_m from an input kernel and output factors, for
          ``multi_task_mode='kronecker'``, which requires it and which it requires. K is never
          formed. See ``multi_task_mode``.

        A plain function returning a ``LowRank``, a ``SparsePlusLowRank`` or a list raises,
        naming the class to use. The input ``x1`` is an N1 x D array of positions and ``x2`` an
        N2 x D array (N x D+1 with ``multi_task_mode='cartesian'``, the output index last; lists
        of objects on a non-Euclidean input space). The hyperparameters are the full vector,
        shared with the mean and noise functions; the kernel must only read the indices reserved
        for it. ``args`` makes :py:attr:`gpnova.GP.args` available.

        The default depends on the mode: a stationary anisotropic Matern kernel of first-order
        differentiability with one length scale per dimension (ARD), D + 1 hyperparameters; with
        ``'cartesian'`` the output index is simply one more dimension, fit only for tests and the
        simplest cases; with ``'kronecker'`` the coregionalization kernel
        :py:class:`gpnova.kernels.CoregionalizationKernel` (see ``multi_task_mode``). With
        ``gp2Scale`` it is the compactly supported anisotropic Wendland kernel, evaluated by blocks:
        :py:func:`gpnova.kernels.wendland_anisotropic_gp2Scale_cpu` or
        :py:func:`gpnova.kernels.wendland_anisotropic_gp2Scale_gpu`, following
        ``compute_device``, with a warning: the same kernel on its mask,
        ``kernel_function=gpnova.kernels.wendland_sparse_kernel(radius)``, is usually much faster.
    kernel_function_grad : Callable, optional
        The derivative of a **plain** ``kernel_function`` with respect to the hyperparameters,
        for the likelihood gradient (:py:meth:`neg_log_likelihood_gradient`) and so for
        gradient-based training (``method='local'``, ``'hgdl'``, ``'adam'``). Its form is set by
        ``gradient_per_direction``:

        * ``f(x1, x2, hyperparameters)`` returns the derivatives with respect to all H
          hyperparameters at once, an (H, N1, N2) array (``gradient_per_direction=False``, the
          default);
        * ``f(x1, x2, hyperparameters, direction)`` returns the derivative with respect to
          hyperparameter ``direction`` alone, an (N1, N2) array (``gradient_per_direction=True``),
          one call per hyperparameter, which needs less memory.

        It is called with the data on both sides (``x1`` and ``x2`` are ``x_data``) and the full
        hyperparameter vector, and is asked about every hyperparameter, the mean's and the
        noise's included: a hyperparameter the kernel does not use gets zeros. It receives no
        ``args``. The noise has its own ``noise_function_grad``. Without it, the default kernel's
        gradient is analytic and any other plain kernel is differentiated by finite differences.
        The same holds for ``linalg_mode="low_rank_<r>"``, whose K is dense.

        The kernel classes take their own derivatives, and passing ``kernel_function_grad`` with
        one raises:

        * :py:class:`LowRankKernel <gpnova.kernels.LowRankKernel>`: ``basis_functions_grad(x,
          hyperparameters, direction)``, dPhi/dh, (len(x), r) or None; gpNova forms
          dK = dPhi Phi^T + Phi dPhi^T in factor form. Without it, central differences of Phi.
          :py:class:`gpnova.kernels.FourierKernel` has it analytically.
        * :py:class:`KroneckerKernel <gpnova.kernels.KroneckerKernel>`: ``input_kernel_grad`` and
          ``output_factor_grads``, the derivatives of the factors, from which the gradient
          follows by the product rule; without them, central differences of each factor.
          :py:class:`gpnova.kernels.CoregionalizationKernel` maps the factors' gradients to its
          hyperparameters exactly.
        * :py:class:`SparseKernel <gpnova.kernels.SparseKernel>` and
          :py:class:`SparsePlusLowRankKernel <gpnova.kernels.SparsePlusLowRankKernel>`: none. A
          sparse K is trained derivative-free, and :py:meth:`neg_log_likelihood_gradient` raises.
    prior_mean_function : Callable, optional
        A function f(x, hyperparameters, [args]) that evaluates the prior mean at a set of input position.
        It accepts as input
        an array of positions (of shape N1 x D) and hyperparameters (a 1d array of length D+1 for the default kernel).
        Optionally, the third argument ``args`` can be defined.
        The return value is a 1d array of length N1, one value per point of ``x`` -- the
        function is called with the data, with prediction points and during training, so it must
        not return a fixed, precomputed array. With ``multi_task_mode`` ``'independent'`` or
        ``'kronecker'`` it may instead be of shape (N1, No), one mean per output; a 1d mean is
        shared by all of them. With ``'cartesian'`` the positions are the (N1 x D+1)
        [x, output] points and the return value is 1d. Any other shape, and any NaN or inf,
        raises a ``ValueError`` wherever the mean is evaluated.
        If prior_mean_function is not provided, :py:meth:`gpnova.GP._default_mean_function` is used,
        which is each output's average of ``y_data``: shape (N1, No) with ``'independent'`` and
        ``'kronecker'``; with ``'cartesian'`` every (point, output) pair gets the average of its
        output (the overall average for an output without observations).
        This callable receives the full hyperparameter vector but must only use
        the indices reserved for the mean function (disjoint from kernel and noise indices).
    prior_mean_function_grad : Callable, optional
        A function that evaluates the gradient of the ``prior_mean_function`` at
        a set of input positions with respect to the hyperparameters.
        It accepts as input an array of positions (of size N1 x D) and hyperparameters
        (a 1d array of length D+1 for the default kernel).
        The return value is a 2d array of
        shape (len(hyperparameters) x N1), or (len(hyperparameters) x N1 x No) for a mean of shape
        (N1, No). If None is provided, either
        zeros are returned since the default mean function does not depend on hyperparameters,
        or a finite-difference approximation
        is used if ``prior_mean_function`` is provided.
    noise_function : Callable, optional
        The noise function is a callable f(x,hyperparameters, [args]) that returns the noise
        variances as a vector, a np.ndarray of shape (len(x),): gpNova models noise as
        independent per point. Correlated noise belongs in ``kernel_function``; anything but
        that vector, a matrix included, raises a ``ValueError``.
        The third argument ``args`` is optional.
        The input ``x`` is a numpy array of shape (N x D), (N x D+1) [x, output] points with
        ``multi_task_mode='cartesian'``. With ``'independent'`` and ``'kronecker'`` it returns one
        variance per input point, the same for every output.
        The hyperparameter array is the same that is communicated to mean and kernel functions.
        Only provide a noise function OR a noise variance vector, not both.
        This callable receives the full hyperparameter vector but must only use
        the indices reserved for the noise function (disjoint from kernel and mean indices).
    noise_function_grad : Callable, optional
        A function that evaluates the gradient of the ``noise_function``
        at an input position with respect to the hyperparameters.
        It is ``f(x, hyperparameters)``, or ``f(x, hyperparameters, direction)`` with
        ``gradient_per_direction=True``, x an array of positions (N x D).
        The return value is a np.ndarray of shape (len(hyperparameters), N), the derivatives
        of the noise variances; with ``gradient_per_direction=True`` one of shape (N,) for
        that direction. Any other shape raises a ``ValueError``.
        If None is provided, either
        zeros are returned since the default noise function does not depend on
        hyperparameters, or, if ``noise_function`` is provided but no noise function gradient,
        a finite-difference approximation will be used.
        That means the function will have an additional ``direction`` parameter.
    gp2Scale: bool, optional
        Turns on gp2Scale: K computed across the workers of a ``dask_client``, for HPC GPs up to
        tens of millions of data points (tested to 18.8 million). How depends on the kernel:

        * A :py:class:`SparseKernel <gpnova.kernels.SparseKernel>` (or the near field of a
          :py:class:`SparsePlusLowRankKernel <gpnova.kernels.SparsePlusLowRankKernel>`) is
          evaluated on its mask, distributed by parts of the mask's pairs when there is a client
          and more pairs than one part holds (``gp2Scale_batch_size``); otherwise on the host.
          No local client is created for it. Without ``gp2Scale`` the mask is computed on the
          host, the same way.
        * A plain kernel function is evaluated by blocks or row strips
          (``gp2Scale_distribution``) and must return dense or sparse matrices. A local client is
          created when none is given.
        * Without a kernel it is the anisotropic Wendland kernel by blocks (signal variance,
          then one length scale per dimension, the semi-axes of its support),
          :py:func:`gpnova.kernels.wendland_anisotropic_gp2Scale_cpu` or ``_gpu`` following
          ``compute_device``, with a warning pointing to the same kernel on its mask,
          :py:func:`gpnova.kernels.wendland_sparse_kernel`, usually much faster.

        A ``LowRankKernel`` or ``KroneckerKernel`` never forms K, so it cannot be combined with
        gp2Scale. The linear algebra follows K's structure, not this flag: a sparse K is solved
        sparsely with or without it. The default is False.
    gp2Scale_batch_size : int, optional
        How finely the covariance is cut up for distributed computing in gp2Scale.
        The default is 10000. It is a **maximum, not a target**: every chunk is exactly
        this size except the last along each axis, which carries the remainder -- 100000
        points at 15000 give six chunks of 15000 and one of 10000.

        What it sizes depends on ``gp2Scale_distribution``. For ``"blockwise"`` it is the
        side of a square block, so a worker evaluates
        ``gp2Scale_batch_size x gp2Scale_batch_size``. For ``"rowwise"`` it is the
        **strip width**: a worker evaluates ``gp2Scale_batch_size x N``, the whole row at
        once. With a dense kernel that allocation is what bounds worker memory, so pick
        it against the memory a worker has -- at N=100000 a strip width of 10000 is 8 GB
        in float64. Compactly supported kernels that return a sparse block
        (:py:func:`gpnova.kernels.wendland_anisotropic_gp2Scale_cpu_sparse`) never
        materialize it.

        **For a** ``SparseKernel``'s **mask** it means something simpler: the **length of the
        value vector one worker computes**. The mask's upper-triangle pairs are one long array, cut into
        contiguous parts of ``gp2Scale_batch_size`` pairs; each part is a task, scattered once
        with the mask and kept on its worker. A mask of at most ``gp2Scale_batch_size`` pairs,
        and an append adding at most that many, are computed on the host. The default of 10 000
        is small for this meaning: at N = 1e6 and 25 upper-triangle pairs per point it makes
        2 500 tasks; parts of 1e6 to 1e7 pairs (8 to 80 MB of values) are a better start.
        ``gp2Scale_distribution`` does not apply to the mask.

        Row-wise also produces far fewer tasks -- ``N / gp2Scale_batch_size`` against
        roughly ``(N / gp2Scale_batch_size)^2 / 2`` for block-wise -- so on a large
        cluster it usually wants a smaller value than block-wise would.

        These two meanings are **not comparable numbers**. At ``gp2Scale_batch_size=10000``
        and N=1e6, block-wise sanctions 0.8 GB per task and row-wise 80 GB, so the same
        setting can leave a computation local under one distribution and distribute it
        under the other. That is deliberate -- each mode gets the memory its own user
        actually declared.

        The budget also decides **whether to distribute at all**: anything that fits in one
        task is computed in a single kernel call instead, because scheduling costs more
        than the work. A 10 000 x 2 cross-covariance takes 0.83 ms directly against 1.8 s
        spread over 1000 dask tasks. That local call happens on the client, so it can hold
        up to one task's budget in client memory -- worth remembering under ``"rowwise"``,
        where the budget grows with N.

        Cross-covariances -- the posterior's ``k(x_data, x_pred)`` and the ``k(x_old,
        x_new)`` block of an append -- are **always cut into strips**, whatever
        ``gp2Scale_distribution`` says, with the strip width taken from the budget above.
        Blocking a tall thin matrix multiplies the task count without reducing per-task
        memory, since the long axis has to be traversed either way.
    gp2Scale_distribution : str, optional
        How the covariance computation is cut across the workers in gp2Scale.
        ``"blockwise"`` (default) sends (row block, column block) pairs and, for the
        symmetric prior covariance, schedules only the upper triangle, so the cluster
        performs half the kernel evaluations and the host mirrors the result.
        ``"rowwise"`` sends whole row strips -- one kernel call per strip against every
        column, ``gp2Scale_batch_size`` rows wide -- and has each worker return a
        finished sparse strip, so the assembly is a concatenation rather than a global
        re-sort on the host. Row-wise cannot exploit symmetry and so doubles the kernel evaluations, but
        it removes the host as a bottleneck and lowers its peak memory considerably; it is
        the better choice when assembly, not kernel evaluation, dominates the run time.
    dask_client : dask.distributed.Client, optional
        A dask client for gp2Scale, asynchronous training, and certain linear algebra operations.
        On HPC architecture, this client is provided by the job script. Please have a look at the examples.
        A local client is used as the default.
    linalg_mode : str, optional
        Controls the linear-algebra backend used to solve (K+V)x=b and compute log|K+V|.
        The default is ``None``, which selects ``"Chol"`` for standard GPs and automatically
        picks the best sparse mode for gp2Scale GPs.

        **Recommended for standard (non-gp2Scale) GPs:**

        * ``"Chol"`` *(default)* — Cholesky factorization; numerically stable and memory-efficient.
        * ``"CholInv"`` — Cholesky factorization, then explicitly stores the inverse; speeds up posterior
          covariance evaluation 3–10×. Avoid for datasets larger than ~5 000 points due to memory
          and numerical cost. Training always uses the Cholesky factor for stability.
        * ``"Inv"`` — computes and stores the explicit inverse directly (no Cholesky) even during training. Only suitable for
          very small datasets where posterior covariance is computed many times.

        **Specialized for gp2Scale (sparse covariance matrices):**

        * ``"sparseLU"`` — sparse LU factorization; good default for sparse systems up to ~50 000 points.
        * ``"sparseCG"`` — sparse conjugate-gradient iterative solver.
        * ``"sparseMINRES"`` — sparse MINRES iterative solver.
        * ``"sparseSolve"`` — direct sparse solve via scipy.
        * ``"low_rank_<r>"`` — for a kernel of known rank r (finite-feature kernels: linear,
          polynomial, truncated bases). K is computed as usual (dense, or sparse under gp2Scale)
          and factored by a rank-r pivoted Cholesky, K = L L^T, at O(N r^2). Solves then use
          the Woodbury identity and the log-determinant the matrix determinant lemma: both
          exact and deterministic, so under gp2Scale this replaces the stochastic
          log-determinant. The likelihood gradient's solves cost O(N^2 r) instead of O(N^3).
          Requires vector (diagonal), strictly positive noise. If K has a lower rank, the factor
          stops there and stays exact; if a higher one, a warning reports the trace left out,
          and the mode approximates K by its rank-r factor. Equivalent to ``"low_rank"`` with
          ``options.low_rank.rank = r``. A kernel that knows its basis functions does better
          as a :py:class:`LowRankKernel <gpnova.kernels.LowRankKernel>`: K is then never formed,
          and this mode is selected without a ``linalg_mode`` (see ``kernel_function``).
        * ``"sparseCGpre"`` — preconditioned conjugate-gradient. The preconditioner type
          is selected by ``options.preconditioner.type`` (default: compiled incomplete
          Cholesky ``"ichol"``/``"ic"``/``"incomplete_cholesky"`` when ilupp is installed, else ``"ilu"``; also
          zero-fill ``"ichol0"``, legacy Python IC(0) ``"native_ic"``/``"native_ichol"``,
          ``"block_jacobi"``, ``"schwarz"``/``"additive_schwarz"``, or ``"amg"``
          (requires pyamg). The compiled IC options require the optional ``ilupp`` package.
        * ``"sparseMINRESpre"`` — preconditioned MINRES; same preconditioner choices.
          In both preconditioned modes, training builds a preconditioner only once it is
          likely to be reused (see ``options.preconditioner.lazy``): until the
          hyperparameters settle, and whenever building fails, a training evaluation is
          solved with unpreconditioned MINRES instead. A preconditioner containing NaN or
          inf -- an incomplete factorization can break down without raising -- counts as
          failed, and any CG solve that fails is redone with unpreconditioned MINRES. A
          failed build is not retried while K+V stays within
          ``options.preconditioner.max_matrix_drift`` of the matrix it failed for.
        * ``"sparseCGpre_<type>"`` / ``"sparseMINRESpre_<type>"`` — shortcut that sets
          ``options.preconditioner.type`` to ``<type>`` (e.g. ``"sparseCGpre_amg"``).

        **Preconditioner aliases (incomplete Cholesky):**

        The IC family has a compiled fast path and a pure-Python legacy path. The
        names in this list are the canonical backends that ``options.preconditioner.type``
        resolves to internally; the items after "aliases:" all map to the same backend.

        * ``"ichol"`` — thresholded incomplete Cholesky via the optional
          ``ilupp`` package (fast). **Aliases:** ``"ic"``, ``"incomplete_cholesky"``.
          Tunable through ``options.preconditioner.ichol_fill_in`` and
          ``ichol_threshold``.
        * ``"ichol0"`` — zero-fill incomplete Cholesky via ``ilupp`` (cheap to build,
          weaker as a preconditioner). No aliases.
        * ``"native_incomplete_cholesky"`` — pure-Python IC(0); slower, intended as
          a legacy/debugging fallback that always works without optional deps.
          **Aliases:** ``"native_ic"``, ``"native_ichol"``,
          ``"legacy_ic"``, ``"legacy_ichol"``,
          ``"legacy_incomplete_cholesky"``. (``"native_"`` and ``"legacy_"`` are
          interchangeable — "native" means built-in to gpNova, "legacy" reminds you
          this is the original pre-``ilupp`` path.)

        The two ``ilupp`` backends (``"ichol"``/``"ichol0"``) raise a clear
        ``ImportError`` with install instructions if ``ilupp`` is missing
        (``pip install ilupp``). All three IC backends honor the shared
        ``options.preconditioner.shift`` / ``shift_growth`` / ``shift_attempts``
        diagonal-shift retries (see ``options`` below).

        **Custom solver (any GP):**

        Pass an iterable of three callables ``[f_factor, f_solve, f_logdet]``:

        * ``f_factor(K)`` — receives the covariance matrix and returns a factorization object
          (or the matrix itself if no factorization is needed).
        * ``f_solve(obj, b)`` — solves the linear system and returns the solution vector.
        * ``f_logdet(obj)`` — returns the log-determinant as a scalar.
    gradient_per_direction : bool, optional
        Only of interest if the gradient of the log marginal likelihood is used for training.
        If True, its components are computed one hyperparameter at a time, slower but with
        much less memory, and a user-supplied ``kernel_function_grad`` or
        ``noise_function_grad`` is called once per hyperparameter, with a fourth (kernel) or
        third (noise) argument ``direction``. If False (the default), they are called once and
        return the derivatives for all H hyperparameters, for a dense kernel an
        (H, N1, N2) array, which is stored and can be very large. The return types for each
        are described with ``kernel_function_grad`` and ``noise_function_grad``.
    args : dict, optional
        User data, handed unchanged to kernel, mean and noise functions that take a fourth
        (kernel) or third (mean, noise) argument, and available as :py:attr:`GP.args`.
        gpNova reads none of it: its own settings are ``options``. A key that used to be a
        gpNova setting (e.g. ``"sparse_cg_tol"``) raises a ``ValueError`` naming its new
        place in ``options``, so that it is never silently ignored.
    multi_task_mode : str, optional
        How the outputs of a multi-task GP, a ``y_data`` of shape (V, No) with No > 1, are
        modeled; a single-task GP ignores it. One of:

        ``'independent'`` (default) -- No GPs that share kernel, noise and hyperparameters but are
        otherwise unrelated: the outputs are No right-hand sides of one GP over the inputs,
        so only one V x V covariance is factored. ``y_data`` (V, No) is used as given, with no
        NaN, and the kernel, mean and noise functions receive the inputs only. The noise is one
        variance per input point, the same for every output (``noise_variances`` of shape
        (V)). The default mean is each output's average; a ``prior_mean_function`` may return
        (len(x),), shared, or (len(x), No), one mean per output. The likelihood is the average
        of the outputs' likelihoods, and so is its gradient. ``x_out`` in the posterior
        selects outputs by index; the outputs share one posterior covariance over the inputs
        and are uncorrelated, so ``"S"`` is block-diagonal in them (see Notes).

        ``'cartesian'`` -- full multi-task learning. Every (input, output) pair
        becomes one point of a single-task GP over the Cartesian product of input and output
        space, and the kernel, mean and noise functions see those points, with the output
        index as the last coordinate (see the class description). Any kernel, and missing
        outputs (NaN in ``y_data``), are allowed; the cost is that of a GP over V * No points.

        ``'kronecker'`` -- for data on a full grid -- every output observed at every input --
        with a separable kernel, K = K_x kron F_1 kron ... kron F_m. K is then never formed: each
        factor is eigendecomposed on its own, and the likelihood, its gradient and the posterior
        are exact at O(sum n_f^3) plus O(N sum n_f) per solve, N = V * No. This makes, e.g.,
        1000 inputs with a 100 x 100 image each (N = 1e7) tractable on one node, where K itself
        would be full rank and dense.

        * ``x_data`` and ``y_data`` (V, No) are given as always, but no Cartesian product of
          inputs and outputs is built, and ``y_data`` must not contain NaN.
        * The noise is one variance per input point, the same for every output, as for a GP
          with several right-hand sides: ``noise_variances`` has shape (V), and a
          ``noise_function`` returns a vector of len(x) (its gradient, as usual, one
          derivative per point). The default is a constant.
        * The kernel is a :py:class:`KroneckerKernel <gpnova.kernels.KroneckerKernel>`, and
          only here: ``KroneckerKernel(input_kernel, output_factors)``. The input kernel
          ``k(x1, x2, hyperparameters)`` receives the inputs only (N1 x D) and returns K_x
          (N1 x N2); each output factor is a function of the hyperparameters returning a matrix
          square over its whole output axis, or a fixed matrix, with sizes multiplying to No.
          Output o is the row-major index over the output axes, as in ``np.kron(F_1, F_2)``. The
          kernel creates the output geometry itself; for a 100 x 100 image (No = 10000), two
          100 x 100 factors (rows, columns) keep every eigendecomposition small.
        * Without a kernel, the default is the coregionalization kernel
          :py:class:`gpnova.kernels.CoregionalizationKernel`, K_x kron B with B = W W^T + diag(kappa):
          a Matern kernel on the inputs (unit variance), and a learned covariance between the
          outputs, through ``rank`` latent processes shared by all outputs (W, No x rank) and
          one independent process per output (kappa). Its D + No * (rank + 1) hyperparameters
          are ``[length scales, W (row-major), kappa]``; their defaults and bounds come from the
          data, and its likelihood gradient is exact. ``options.kronecker.coregionalization_rank``
          sets the rank (default 1).
        * Above ``options.kronecker.coregionalization_max_outputs`` outputs (default 500),
          where B and the No * (rank + 1) hyperparameters cost more than they are worth, the
          default is instead a Matern kernel on the inputs times a Matern kernel on the flat
          output index 0 ... No-1, D + 2 hyperparameters, with a warning: it respects no
          output geometry but a 1-d sequence.
        * ``prior_mean_function`` receives the inputs only and returns an array of shape
          (len(x), No), or (len(x)) for a mean shared by all outputs.
        * ``x_out`` in the posterior selects outputs by index (0 ... No-1).
        * The gradient comes from the factors' derivatives (``input_kernel_grad``,
          ``output_factor_grads`` of the ``KroneckerKernel``) by the product rule; without them
          each factor is differentiated by central differences. ``kernel_function_grad`` does
          not apply.
        * ``linalg_mode`` is ignored, and ``gp2Scale`` cannot be combined with it.
        * Not supported: ``posterior_mean_grad``, ``posterior_covariance_grad``, the joint
          priors, and the entropy, mutual information and total correlation methods.
    options : gpnova.options.GPOptions or dict, optional
        gpNova's own settings, grouped by subsystem; the default, None, is all defaults.
        A :py:class:`gpnova.options.GPOptions` or the same structure as a nested dict, e.g.
        ``GPOptions(preconditioner=PreconditionerOptions(type="amg"))`` or
        ``{"preconditioner": {"type": "amg"}}``. An unknown group or field raises, as does
        an invalid value, when the GP is created. All settings, each with its type, default
        and meaning, are listed on the :doc:`Options page </api/options>`, one class per group:

        * ``logdet`` (:py:class:`gpnova.options.LogdetOptions`) -- the stochastic
          log-determinant of the sparse modes: Lanczos degree, accuracy targets, probe counts.
        * ``krylov`` (:py:class:`gpnova.options.KrylovOptions`) -- CG and MINRES: tolerances,
          iteration caps, block CG, and ``warm_start`` (honored only for ``method='mcmc'``).
        * ``preconditioner`` (:py:class:`gpnova.options.PreconditionerOptions`) -- the type
          of ``sparseCGpre``/``sparseMINRESpre`` and its tuning; reuse across nearby K+V
          (``max_matrix_drift``, ``refresh_interval``) and lazy building in training
          (``lazy``, ``settle_steps``).
        * ``low_rank`` (:py:class:`gpnova.options.LowRankOptions`) -- the rank and
          tolerances of ``linalg_mode="low_rank_<r>"``.
        * ``kronecker`` (:py:class:`gpnova.options.KroneckerOptions`) -- the rank and the
          output threshold of the default coregionalization kernel.
        * ``gpu`` (:py:class:`gpnova.options.GPUOptions`) -- the GPU engine and device, and
          per-operation devices for the dense Cholesky path.

        Practical sparse-solver guidance:

        - Keep compact-support covariance matrices genuinely sparse before using global
          factor-based preconditioners. If the kernel support is too broad, ILU/IC
          failures are usually memory/fill failures, not proof that Krylov solvers are bad.
        - Prefer ``sparseCGpre_*`` as the primary path for covariance systems, which are
          symmetric positive definite in the usual case. ``MINRES`` meets the same
          relative residual (``options.krylov.minres_tol``, like ``cg_tol``), restarting
          where its own stopping test would end early.
        - Sweep preconditioner parameters at the target scale. For ILU,
          ``options.preconditioner.ilu_drop_tol`` and ``ilu_fill_factor`` control a
          memory/solve-time tradeoff; a slightly more expressive factor can cost only
          marginally more to build but reduce solve time substantially.
        - Preconditioner reuse across nearby K+V updates is automatic and needs no tuning:
          the cached factor is kept until K+V has actually drifted past
          ``options.preconditioner.max_matrix_drift``. Reach for ``refresh_interval`` only
          to impose an extra hard cap.
        - During training a preconditioner is built lazily: while the hyperparameters
          still jump (an MCMC burn-in, or any method other than ``mcmc``, which cannot
          reuse one), evaluations are solved with unpreconditioned MINRES and nothing is
          built. Once ``options.preconditioner.settle_steps`` evaluations in a row stay
          close, one is built and reused for as long as the drift test allows.
          ``options.krylov.warm_start`` is a separate opt-in and is honored only for
          ``train(method='mcmc')``, whose steps are small enough for the previous solution
          to be a good starting guess; the other methods sample non-locally, where a warm
          start is worse than a cold one.

    Attributes
    ----------
    x_data : np.ndarray or list
        Datapoint positions, stored per ``multi_task_mode`` (see the class description).
    y_data : np.ndarray
        Datapoint values, 2-d: (V, 1), (V, No), or (V * No, 1) for ``'cartesian'``.
    noise_variances : np.ndarray
        Datapoint observation variances.
    output_num : int
        The number of outputs, No; 1 for a single-task GP.
    multi_task_mode : str or None
        The multi-task mode in use; None for a single-task GP.
    input_set_dim : int
        D, the dimension of the input points; 1 on a non-Euclidean input space.
    index_set_dim : int
        The dimension of the points the GP computes on: D + 1 with ``'cartesian'`` (the
        points [x, output]), D otherwise.
    args : dict
        The user data handed to the kernel, mean and noise functions.
    hyperparameters : np.ndarray
        Current hyperparameters in use.
    K : np.ndarray, scipy.sparse.csr_matrix, LowRank, SparsePlusLowRank or list
        Current prior covariance of the data, as the kernel returned it (see
        ``kernel_function``): a dense array, a CSR matrix, the Kronecker factors, or, from a
        ``LowRankKernel`` or ``SparsePlusLowRankKernel``, an object that keeps the parts
        without multiplying them out (``gpnova.LowRank``, ``gpnova.SparsePlusLowRank``);
        its ``toarray()`` is the dense matrix.
    m : np.ndarray
        Current prior mean vector.
    V : np.ndarray
        Current noise variances, one per point (gpNova has no noise covariance matrix).
    mcmc_info : dict or None
        Diagnostics of the last ``train(method='mcmc')`` run (the chain, acceptance rate,
        convergence summaries); None before one.
    gp2Scale : bool
        Whether gp2Scale is on.
    dask_client : dask.distributed.Client or None
        The dask client in use.

    Notes
    -----
    **Posterior results.** The posterior and information methods return dicts whose keys
    and shapes are the same in every ``multi_task_mode``. V is the number of prediction
    points, n the number of requested outputs (``x_out``, all by default) and D the input
    dimension. The shape follows ``y_data``: a single-task result has no output axis, a
    multi-task result has one.

    * ``x``: ``x_pred`` as given. ``x_out``: the requested outputs as output indices, or
      None for a single-task GP, for which passing ``x_out`` raises.
    * ``m(x)``, ``v(x)``: (V), or (V, n), the value for x_i and output t at ``[i, t]``.
    * ``m(x)_flat``, ``v_flat``: (V), or (V * n), **task-major**: pair (i, t) at i + V * t.
    * ``S``: (V, V), or (V, V, n, n) with ``S[i, j, t, u]`` = Cov(f(x_i, t), f(x_j, u)).
      ``S_flat``: (V, V), or (V * n, V * n), task-major. Both are None with
      ``variance_only=True``, which never forms S.
    * ``dm/dx``, ``dv/dx``: (V, D), or (V, D, n); with a ``direction``, (V), or (V, n).
      ``dS/dx``: shaped like ``S`` with a ``direction``, else None. ``direction``: as passed.
    * The information methods return their quantity with ``x`` and ``x_out``, over the
      requested (point, output) pairs. Their ``comp_mean`` and ``comp_cov`` take the flat
      layout of ``m(x)_flat`` and ``S_flat``.

    ``'independent'`` outputs give exactly the results of a ``'cartesian'`` GP whose kernel
    is zero between different outputs: ``S`` is block-diagonal in the outputs, and the
    entropy, mutual information and total correlation add up over them.

    **Sparse kernels and the mask.** A compactly supported kernel is zero for most pairs of
    points. A GP whose kernel is a :py:class:`SparseKernel <gpnova.kernels.SparseKernel>`
    computes, once, the *mask*: every pair of data points that can covary at all, from the
    kernel's worst-case support, with a KD-tree and without evaluating the kernel. From then on
    the kernel is evaluated only on the mask, for the likelihood in training as for the
    posterior; appended points extend it. A sparse K is full rank; for a sparse near field
    plus a low-rank far field, see the end of this section.

    A ``SparseKernel`` is a **paired** kernel together with its worst-case support. Paired
    means ``kernel(x1, x2, hyperparameters)`` (or with ``args`` fourth) gets two arrays of
    equal length, the rows of the pairs gpNova found in the support, and returns one value
    per row, k(x1[k], x2[k]), never a matrix. The two point sets themselves may differ in size
    (data and prediction points, old and appended points); gpNova finds the pairs between
    them, evaluates the kernel only there, and assembles the sparse matrix. It is called
    from several threads at once, so it must not keep state between calls. The support is
    given in one of four ways:

    * ``support_radius=r``, a number: the pairs within distance r.
    * ``support_radius=[r_1, ..., r_D]``, one radius per dimension: the pairs within the
      axis-aligned ellipsoid with these semi-axes, for anisotropic kernels; usually the upper
      bounds of the length scales.
    * ``support_radius=r_fun``, a function ``r_fun(x)`` returning one radius per point, for
      non-stationary kernels whose support changes over the domain: a pair is in the support
      when its distance is at most the larger of its two radii.
    * ``support=s_fun``, a function ``s_fun(x1, x2)`` returning two integer arrays ``(i, j)``,
      every pair of rows of x1 and x2 that can covary, for supports that are not balls
      (periodic domains, landmarks, graphs) and for non-Euclidean inputs. It is called with
      the data on both sides (each pair may come once, in either order; the diagonal is
      added), and with the data and prediction or appended points (all pairs).
      :py:func:`distance_support <gpnova.kernels.distance_support>` is the radius search,
      usable inside it.

    The support must be the **worst case**, the largest at any hyperparameters the GP will
    see, and it is your responsibility: the kernel is never evaluated outside it, so a support
    too small drops covariances silently. A kernel whose support grows monotonically with its
    hyperparameters has such a worst case; it may be non-stationary. The ``SparseKernel``
    documentation has an example of each kind of support.

    The anisotropic Wendland kernel comes ready-made:
    :py:func:`wendland_sparse_kernel(radius) <gpnova.kernels.wendland_sparse_kernel>`,
    hyperparameters [signal variance, one length scale per dimension], whose support around
    each point is the ellipsoid with the length scales as semi-axes, and whose radius is the
    upper bounds of the length scales. It follows the bounds :py:meth:`train` gets: other
    upper bounds rebuild the mask, and length scales beyond the radius grow it, with a warning::

        from gpnova.kernels import wendland_sparse_kernel
        bounds = np.array([[0.01, 10.], [0.001, 0.1], [0.001, 0.1]])
        gp = GP(x, y, init_hyperparameters=np.array([1.0, 0.05, 0.05]),
                kernel_function=wendland_sparse_kernel(bounds[1:, 1]))
        gp.train(hyperparameter_bounds=bounds)

    Your own kernel, the same one written out::

        from gpnova import SparseKernel
        from gpnova.kernels import wendland_anisotropic_paired

        def kernel(x1, x2, hps):          # paired: one value per row
            return wendland_anisotropic_paired(x1, x2, hps)

        sk = SparseKernel(kernel, support_radius=np.array([0.1, 0.1]))   # the length-scale bounds
        gp = GP(x, y, init_hyperparameters=np.array([1.0, 0.05, 0.05]), kernel_function=sk)

    **Where it runs.** The mask is computed on the host, in threads. With ``gp2Scale=True``
    and a ``dask_client`` its pairs are distributed in parts of ``gp2Scale_batch_size`` (a
    small mask stays on the host); that is the only difference gp2Scale makes, and it then
    trains synchronously. Training on the mask is derivative-free (``method='mcmc'``, the
    default then, or ``'bo'``). ``compute_device='gpu'`` moves the iterative solves and the
    stochastic log-determinant to the GPU (see ``compute_device``).

    **Sparse plus low rank.** A
    :py:class:`SparsePlusLowRankKernel <gpnova.kernels.SparsePlusLowRankKernel>` adds a
    low-rank far field to a ``SparseKernel``: ``SparsePlusLowRankKernel(SparseKernel(...),
    LowRankKernel(basis_functions))``, k = k_near + phi(x1) phi(x2)^T (SPARKLE). The near
    field is evaluated on its mask exactly as above; the far field carries the long-range
    correlation, so the near field can keep a much shorter support. The gp2Scale notebook
    shows each kind of support and SPARKLE.

    Two ways to solve with K + V = (S + V) + Phi Phi^T, the same model either way:

    * ``operator=False`` (the default), the Woodbury identity: one solve with S + V per basis
      function for every new set of hyperparameters, then one per right-hand side.
      ``linalg_mode`` names the solver for S + V; with ``"sparseLU"`` the likelihood is exact.
    * ``SparsePlusLowRankKernel(..., operator=True)``: K + V is applied as an operator (one
      sparse product and two products with Phi) and solved by preconditioned conjugate
      gradients, one run per right-hand side whatever the rank. The preconditioner is the far
      field plus the diagonal of S + V, exact in the far field, so the iteration count follows
      the near field alone. The log-determinant is the preconditioner's, exact, plus a
      stochastic estimate of the rest (``options.logdet``; with a ``seed`` the likelihood is a
      deterministic function of the hyperparameters). ``linalg_mode`` names the solver for
      K + V: ``"sparseCGpre"`` (the default), ``"sparseCG"``, ``"sparseMINRESpre"`` or
      ``"sparseMINRES"``. With ``compute_device='gpu'`` the conjugate gradients and the
      log-determinant run on the GPUs. ``options.preconditioner.type`` ``"ichol"`` or
      ``"ichol0"`` (the ilupp package) puts the incomplete Cholesky factor of S + V in the
      place of its diagonal, on the CPU only; no other type applies.

    Choose the operator form for training with hundreds of basis functions or a dense near
    field, where the Woodbury form's solves with S + V per basis function dominate. Its
    default preconditioner does nothing for the near field, so a solve takes as many
    iterations as conjugate gradients without a preconditioner on S + V: tens when the noise
    is comparable to the signal, hundreds when it is much smaller. With ``"ichol"`` the near
    field is preconditioned too, and the log-determinant's estimate has little left to
    estimate. Measured at N = 20,000, rank 200, a solve to 1e-5 and the spread (standard
    deviation) of the log-determinant's probes, default and ``"ichol"``:

    ===============  ==============  ==========  ==========  ============  ==========
    entries per row  noise / signal  iterations  with ichol  probe spread  with ichol
    ===============  ==============  ==========  ==========  ============  ==========
    27               1               18          2           108           0.06
    27               1/50            124         4           291           1.2
    136              1               30          3           124           1.1
    136              1/50            225         17          351           36
    439              1               49          3           108           2.4
    439              1/50            374         broke down  303           --
    ===============  ==============  ==========  ==========  ============  ==========

    The factorization is redone for every set of hyperparameters (0.4 s, 1.8 s and 6.6 s for
    the three densities, against 0.1 s) and each application costs more than the default's, so
    for a single solve at noise comparable to the signal the default is as fast; what
    ``"ichol"`` buys is the solves at small noise and a log-determinant that is 10 to 2000
    times more precise per probe and needs 5 to 10 Lanczos steps
    (``options.logdet.lanczos_degree``) where the default needs 20 to 50. Where the
    factorization breaks down, as in the last row, the default preconditioner is used, with a
    warning. Several right-hand sides (posterior covariances) are
    solved in blocks of ``options.krylov.block_size`` (32 when not set). The Woodbury form is
    the choice when S + V factors or preconditions well, when the noise is small, and with
    ``"sparseLU"`` when an exact likelihood matters; once it is set up, each further
    right-hand side costs it one solve with S + V.
    """

    def __init__(
        self,
        x_data,
        y_data,
        init_hyperparameters=None,
        noise_variances=None,
        compute_device="cpu",
        kernel_function=None,
        kernel_function_grad=None,
        noise_function=None,
        noise_function_grad=None,
        prior_mean_function=None,
        prior_mean_function_grad=None,
        gp2Scale=False,
        dask_client=None,
        gp2Scale_batch_size=10000,
        gp2Scale_distribution="blockwise",
        linalg_mode=None,
        gradient_per_direction=False,
        args=None,
        multi_task_mode="independent",
        options=None,
    ):

        assert isinstance(noise_variances, np.ndarray) or noise_variances is None, "wrong format in noise_variances"
        assert init_hyperparameters is None or isinstance(init_hyperparameters,
                                                          np.ndarray), "wrong init_hyperparameters"
        assert isinstance(compute_device, str), "wrong format in compute_device"
        assert callable(kernel_function) or kernel_function is None, "wrong format in kernel_function"
        assert callable(kernel_function_grad) or kernel_function_grad is None, "wrong format in kernel_function_grad"
        assert callable(noise_function) or noise_function is None, "wrong format in noise_function"
        assert callable(noise_function_grad) or noise_function_grad is None, "wrong format in noise_function"
        assert callable(prior_mean_function) or prior_mean_function is None, "wrong format in prior_mean_function"
        assert callable(prior_mean_function_grad) or prior_mean_function_grad is None, \
            "wrong format in prior_mean_function"
        assert len(x_data) == len(y_data), "x_data and y_data do not have the same lengths."

        if args is None: args = {}
        check_user_args(args)
        options = GPOptions.coerce(options)
        # one output is a single-task GP, whatever the mode (GPdata resolves it the same way)
        kronecker = multi_task_mode == "kronecker" and np.ndim(y_data) == 2 and y_data.shape[1] > 1
        self._check_kernel_class(kernel_function, kronecker, multi_task_mode, gp2Scale)
        if kronecker:
            if gp2Scale:
                raise ValueError("multi_task_mode='kronecker' and gp2Scale=True cannot be combined: Kronecker "
                                 "mode never forms K, so there is nothing to distribute.")
            if linalg_mode is not None:
                warnings.warn(f"multi_task_mode='kronecker' brings its own linear algebra; "
                              f"linalg_mode={linalg_mode!r} is ignored.")
                linalg_mode = None
        # Check gp2Scale. A mask is computed on the host without a client, so none is created for it.
        masked = isinstance(kernel_function, (SparseKernel, SparsePlusLowRankKernel))
        dask_client = self.initialize_gp2Scale_dask_client(gp2Scale, dask_client, create_client=not masked)

        # Race-condition guard: in gp2Scale mode, only one GP can be alive per dask
        # client.  Sharing a client between live GPs causes the new GP's init scatter
        # to race against the previous GP's pending `_dec_ref` callbacks, surfacing as
        # `FutureCancelledError` or `KeyError` from the scheduler.
        distributed = gp2Scale and dask_client is not None
        if distributed:
            existing = _GP_INSTANCES_PER_CLIENT.get(dask_client.id)
            if existing is not None and existing is not self:
                raise Exception(
                    f"Another GP instance is already active on this dask client "
                    f"(client.id={dask_client.id!r}). Sharing a dask client between "
                    f"multiple live GPs in gp2Scale mode triggers race conditions "
                    f"in the scheduler's scatter reference counting.\n"
                    f"To reuse the same client for a sequence of GPs, destroy the "
                    f"previous one first:\n"
                    f"    import gc\n"
                    f"    del previous_gp\n"
                    f"    gc.collect()\n"
                    f"    client.run(lambda: None)  # flush pending releases\n"
                    f"Or use a fresh dask client per GP."
                )

        ########################################
        ###init data instance [tier 1]##########
        ########################################
        self.data = GPdata(x_data, y_data,
                           args=args,
                           options=options,
                           noise_variances=noise_variances,
                           gradient_per_direction=gradient_per_direction,
                           gp2Scale=gp2Scale,
                           compute_device=compute_device,
                           dask_client=dask_client,
                           multi_task_mode=multi_task_mode)
        user_kernel = kernel_function is not None
        if self._kronecker and kernel_function is None and self._Euclidean:
            kernel_function = self._default_kronecker_kernel(options)
            if isinstance(kernel_function, CoregionalizationKernel):
                if init_hyperparameters is None and prior_mean_function is None and noise_function is None:
                    init_hyperparameters = kernel_function.default_hyperparameters(x_data, y_data)
                if init_hyperparameters is not None and \
                        len(init_hyperparameters) < kernel_function.n_hyperparameters:
                    raise ValueError(
                        f"The default Kronecker kernel, the coregionalization kernel of rank "
                        f"{kernel_function.rank}, needs {kernel_function.n_hyperparameters} "
                        f"hyperparameters: [length scales (D), W (n_out * rank, row-major), kappa (n_out)], "
                        f"then any of the mean and noise functions. Got {len(init_hyperparameters)}.")
        hyperparameters = init_hyperparameters
        ########################################
        # prepare initial hyperparameters and bounds
        if self._Euclidean:
            if user_kernel or callable(prior_mean_function) or callable(noise_function):
                if init_hyperparameters is None: raise Exception(
                    "You have provided callables for kernel, mean, or noise functions but no "
                    "initial hyperparameters.")
            else:
                if init_hyperparameters is None:
                    hyperparameters = np.ones(self._default_hyperparameter_count)
                    warnings.warn("Hyperparameters initialized to a vector of ones.")
        else:
            if not callable(kernel_function) or init_hyperparameters is None:
                raise Exception("For GPs on non-Euclidean input spaces you need a user-defined kernel_function "
                                "and init_hyperparameters.")
            hyperparameters = init_hyperparameters

        if compute_device == 'gpu':
            # A blanket check only: whether a *specific* engine request can be honored is
            # decided where that engine is actually used (gp_lin_alg.get_gpu_engine and
            # the GPU kernels), because not every GPU path goes through pytorch or cupy --
            # imate's stochastic log-determinant has its own CUDA backend.
            if not importlib.util.find_spec("torch") and not importlib.util.find_spec("cupy"):
                warnings.warn("You have specified the 'gpu' as your compute device. You need to install pytorch or cupy"
                              " manually for this to work.")

        ##########################################
        #######prepare training [tier 2]##########
        ##########################################
        self.trainer = GPtraining(self.data, hyperparameters)
        ########################################
        ###init prior instance [tier 3]#########
        ########################################
        self.prior = GPprior(self.data,
                             self.trainer,
                             kernel=kernel_function,
                             prior_mean_function=prior_mean_function,
                             kernel_grad=kernel_function_grad,
                             prior_mean_function_grad=prior_mean_function_grad,
                             gp2Scale_batch_size=gp2Scale_batch_size,
                             gp2Scale_distribution=gp2Scale_distribution,
                             )
        ########################################
        ###init likelihood instance [tier 3]####
        ########################################
        self.likelihood = GPlikelihood(self.data,
                                       self.trainer,
                                       noise_function=noise_function,
                                       noise_function_grad=noise_function_grad,
                                       )

        ##########################################
        #######prepare KV object [tier 4]#########
        ##########################################
        self.kv = GPkv(
            self.data,
            self.prior,
            self.likelihood,
            linalg_mode=linalg_mode,
        )
        ##########################################
        #######prepare marg. likelihood [tier 4]##
        ##########################################
        self.marginal_likelihood = GPMarginalLikelihood(
            self.data,
            self.prior,
            self.likelihood,
            self.trainer,
            self.kv)

        ##########################################
        #######prepare posterior [tier 4]#########
        ##########################################
        self.posterior = GPposterior(self.data,
                                     self.prior,
                                     self.trainer,
                                     self.kv,
                                     self.likelihood)

        # Register this instance for the cross-instance race-condition guard above.
        # Entry is removed automatically when self is garbage-collected.
        if distributed:
            _GP_INSTANCES_PER_CLIENT[dask_client.id] = self

    #########PROPERTIES#########################################
    @property
    def x_data(self):
        return self.data.x_data

    @property
    def y_data(self):
        return self.data.y_data

    @property
    def noise_variances(self):
        return self.data.noise_variances

    @property
    def index_set_dim(self):
        return self.data.index_set_dim

    @property
    def output_num(self):
        return self.data.output_num

    @property
    def multi_task_mode(self):
        return self.data.multi_task

    @property
    def input_set_dim(self):
        return self.data.input_set_dim

    @property
    def mcmc_info(self):
        return self.trainer.mcmc_info

    @property
    def bo_info(self):
        """Diagnostics from the last synchronous ``method='bo'`` training run, or None.

        Keys: ``x``, ``f(x)``, ``trace x``, ``trace f(x)``, ``trace u``,
        ``n_evaluations``, ``ei history``, ``surrogate hyperparameters``,
        ``ard length scales``, ``sensitivity``, ``posterior covariance``,
        ``curvature``, ``log-transformed dimensions``, ``stopped early``, and the
        fitted ``surrogate`` GP itself.

        ``sensitivity`` and ``posterior covariance`` are the payoff of the run: a
        curvature-based ranking of which hyperparameters matter, and an approximate
        theta-posterior (Laplace at the mode, in the searched coordinates), both
        obtained without any further likelihood evaluations.
        """
        return self.trainer.bo_info

    @property
    def args(self):
        return self.data.args

    @args.setter
    def args(self, args):
        check_user_args(args)
        self.data.args = args

    @property
    def options(self):
        """gpNova's settings, a frozen :py:class:`gpnova.options.GPOptions` (see ``GP(options=...)``)."""
        return self.data.options

    @property
    def K(self):
        return self.prior.K

    @property
    def m(self):
        return self.prior.m

    @property
    def V(self):
        return self.likelihood.V

    @property
    def hyperparameters(self):
        return self.trainer.hyperparameters

    @property
    def gp2Scale(self):
        return self.data.gp2Scale
    
    @property
    def dask_client(self):
        return self.data.dask_client

    @property
    def _Euclidean(self):
        return self.data.Euclidean

    @property
    def _kronecker(self):
        return self.data.kronecker

    @property
    def _multi_task(self):
        return self.data.multi_task

    @property
    def _kernel(self):
        return self.prior.kernel

    @property
    def _batch_size(self):
        return self.prior.batch_size

    def _task_index(self, x):
        return self.data.task_index(x)

    def _update_mask_bounds(self, bounds):
        return self.prior.update_mask_bounds(bounds)

    # the marginal likelihood's functions, the defaults train() hands the trainer
    @property
    def _log_likelihood_function(self):
        return self.marginal_likelihood.log_likelihood

    @property
    def _neg_log_likelihood_function(self):
        return self.marginal_likelihood.neg_log_likelihood

    @property
    def _neg_log_likelihood_gradient_function(self):
        return self.marginal_likelihood.neg_log_likelihood_gradient

    @property
    def _neg_log_likelihood_hessian_function(self):
        return self.marginal_likelihood.neg_log_likelihood_hessian

    def _log_likelihood_variance(self):
        return self.marginal_likelihood.log_likelihood_variance()

    ###############################################################
    def set_args(self, new_args):
        """
        Use this function to change the user data handed to the kernel, mean and noise functions.

        Note
        ----
        New ``args`` do not invalidate cached state (``K``, ``m``, ``V``, factorizations,
        ``KVinvY``). If your ``kernel``, ``prior_mean_function``, or ``noise_function``
        consumes ``args``, the new values will only be picked up the next time those
        callables are invoked: a call to :py:meth:`set_hyperparameters`,
        :py:meth:`update_gp_data` with ``append=False``, a fresh :py:meth:`train`,
        or a posterior call with an explicit ``hyperparameters`` argument.
        For an explicit flush, call ``set_hyperparameters(self.hyperparameters)``.

        Parameters
        ----------
        new_args : dict
            The new user data. gpNova's own settings are ``options``, not ``args``; a former
            settings key raises a ``ValueError``.
        """
        self.args = new_args

    ##################################################################################
    def set_hyperparameters(self, hps):
        """
        Function to set hyperparameters.


        Parameters
        ----------
        hps : np.ndarray
            A 1-d numpy array of hyperparameters.
        """
        assert isinstance(hps, np.ndarray), "wrong format in hyperparameters"
        assert np.ndim(hps) == 1, "wrong format in hyperparameters"
        self.trainer.hyperparameters = hps
        self.prior.update_state_hyperparameters()
        self.likelihood.update_state()
        self.kv.update_state_hyperparameters()

    def update_gp_data(
        self,
        x_new,
        y_new,
        noise_variances_new=None,
        append=True,
        rank_n_update=None
    ):
        """
        This function updates the data in the gp object instance.
        The data will only be overwritten if ``append=False``, otherwise
        the data will be appended. This is a change from earlier versions.
        Now, the default is not to overwrite the existing data.


        Parameters
        ----------
        x_new : np.ndarray or list
            The point positions. Shape (V x D), where D is the :py:attr:`gpnova.GP.input_set_dim`,
            in every mode: ``multi_task_mode='cartesian'`` transforms them, as at initialization.
            If dealing with non-Euclidean inputs
            ``x_new`` should be a list, not a numpy array.
        y_new : np.ndarray
            The values of the data points. Shape (V) or (V, 1) for a single-task GP, (V, No)
            with the No outputs of ``y_data`` for a multi-task GP; np.nan entries only with
            ``multi_task_mode='cartesian'``.
        noise_variances_new : np.ndarray, optional
            A numpy array defining the uncertainties in the data ``y_data`` in form of a point-wise variance.
            Shape (V); (V, No) with ``multi_task_mode='cartesian'``, np.nan where ``y_new`` is.
            Note: if no variances are provided here, the noise_covariance
            callable will be used; if the callable is not provided the noise variances
            will be set to ``(np.mean(np.abs(y_data)) / 100.0) ** 2``. If you provided a noise function at initialization,
            the ``noise_variances_new`` will be ignored.
        append : bool, optional
            Indication whether to append to or overwrite the existing dataset. Default=True.
            In the default case, data will be appended.
        rank_n_update : bool, optional
            Indicates whether the GP marginal likelihood should be rank-n updated or recomputed. The default
            is ``rank_n_update=append``, meaning if data is only appended, the rank_n_update will
            be performed.
        """
        assert isinstance(x_new, list) or isinstance(x_new, np.ndarray), "wrong format in x_new"
        assert isinstance(y_new, np.ndarray) and (np.ndim(y_new) == 1 or np.ndim(y_new) == 2), "wrong format in y_new"
        assert isinstance(noise_variances_new, np.ndarray) or noise_variances_new is None, \
            "wrong format in noise_variances_new"
        assert len(x_new) == len(y_new), "updated x and y do not have the same lengths."
        if rank_n_update is None: rank_n_update = append
        if not append and rank_n_update:
            warnings.warn("`rank_n_update=True` is invalid when `append=False` "
                          "(the previous factorization belongs to data that no longer "
                          "exists). Forcing `rank_n_update=False`.")
            rank_n_update = False
        # update data
        self.data.update(x_new, y_new, noise_variances_new, append=append)

        # update prior
        if append: self.prior.augment_state_data()
        else:self.prior.update_state_data()

        # update likelihood
        self.likelihood.update_state()

        # update kv state
        self.kv.update_state_data(rank_n_update)
        ##########################################

    @staticmethod
    def _check_kernel_class(kernel, kronecker, multi_task_mode, gp2Scale):
        """A KroneckerKernel and Kronecker mode go together; a LowRankKernel never forms K, so
        gp2Scale has nothing to distribute."""
        if kronecker and kernel is not None and not isinstance(kernel, KroneckerKernel):
            raise ValueError("multi_task_mode='kronecker' needs a gpnova.kernels.KroneckerKernel as "
                             "kernel_function (or none, for the default): KroneckerKernel(input_kernel, "
                             "output_factors), K = K_x kron F_1 kron ... kron F_m.")
        if isinstance(kernel, KroneckerKernel) and not kronecker:
            raise ValueError(f"A KroneckerKernel needs multi_task_mode='kronecker' and multi-task data, y_data of "
                             f"shape (V, No) with No > 1 (got multi_task_mode={multi_task_mode!r}).")
        if gp2Scale and isinstance(kernel, LowRankKernel):
            raise ValueError("A LowRankKernel with gp2Scale=True: the low-rank mode never forms K, so there is "
                             "nothing for gp2Scale to distribute. Use it without gp2Scale; for a sparse near "
                             "field plus a low-rank far field under gp2Scale, a SparsePlusLowRankKernel.")

    def _default_kronecker_kernel(self, options):
        """The Kronecker default kernel: the coregionalization kernel up to the output threshold,
        the flat Matern kernel above it (with a warning)."""
        if self.output_num <= options.kronecker.coregionalization_max_outputs:
            return CoregionalizationKernel(self.output_num, self.input_set_dim,
                                           rank=options.kronecker.coregionalization_rank)
        warnings.warn(f"GP(multi_task_mode='kronecker') without a kernel_function and with {self.output_num} "
                      f"outputs, more than options.kronecker.coregionalization_max_outputs "
                      f"({options.kronecker.coregionalization_max_outputs}), "
                      "for which the coregionalization default would need an n_out x n_out factor and "
                      "n_out * (rank + 1) hyperparameters. The default kernel is instead a Matern kernel "
                      "on the inputs times a Matern kernel on the flattened output index 0 ... n_out-1. "
                      "It treats the outputs as a 1-d sequence and respects no other output geometry "
                      "(e.g. image rows x columns); for that, pass a KroneckerKernel with one output factor "
                      "per axis.", stacklevel=3)
        return FlatOutputKernel(self.output_num, self.input_set_dim)

    @property
    def _default_hyperparameter_count(self):
        """The default Matern kernel's hyperparameters: a signal variance and one length scale
        per index dimension; in Kronecker mode (above the coregionalization threshold) one more,
        for the flat output index of its output factor (gpnova.kernels.FlatOutputKernel)."""
        return self.index_set_dim + 1 + int(self._kronecker)

    def _get_default_hyperparameter_bounds(self):
        """
        This function will create hyperparameter bounds for the default kernel based
        on the data only.


        Returns
        -------
        hyperparameter bounds for the default kernel : np.ndarray
        """
        if not self._Euclidean: raise Exception("Please provide custom hyperparameter bounds to "
                                               "the training in the non-Euclidean setting")
        # the coregionalization kernel knows its own layout
        kernel = self._kernel
        if isinstance(kernel, CoregionalizationKernel) and \
                len(self.hyperparameters) == kernel.n_hyperparameters:
            return kernel.default_bounds(self.x_data, self.y_data)
        n = self._default_hyperparameter_count
        if len(self.hyperparameters) != n:
            raise Exception("Please provide custom hyperparameter_bounds when kernel, mean or noise"
                            " functions are customized")
        hyperparameter_bounds = np.zeros((n, 2))
        hyperparameter_bounds[0] = np.array([np.var(self.y_data) / 100., np.var(self.y_data) * 10.])
        for i in range(n - 1):
            # Kronecker mode: the last length scale is the flat output index's, not a column of x_data
            if self._kronecker and i == self.input_set_dim: range_xi = self.y_data.shape[1] - 1
            else: range_xi = np.max(self.x_data[:, i]) - np.min(self.x_data[:, i])
            hyperparameter_bounds[i + 1] = np.array([range_xi / 100., range_xi * 10.])
        assert isinstance(hyperparameter_bounds, np.ndarray) and np.ndim(hyperparameter_bounds) == 2, \
            "hyperparameter_bounds must be a 2-d np.ndarray"
        return hyperparameter_bounds

    ###################################################################################
    ###################################################################################
    ###################################################################################
    #################TRAINING##########################################################
    ###################################################################################
    def train(self,
              hyperparameter_bounds=None,
              objective_function=None,
              objective_function_gradient=None,
              objective_function_hessian=None,
              init_hyperparameters=None,
              method=None,
              pop_size=20,
              tolerance=None,
              max_iter=10000,
              mcmc_args=None,
              n_restarts=5,
              bo_args=None,
              local_optimizer="L-BFGS-B",
              global_optimizer="genetic",
              constraints=(),
              dask_client=None,
              info=False,
              asynchronous=False,
              accept_only_if_improved=True):

        """
        This function finds the maximum of the log marginal likelihood and therefore trains the GP (synchronously or asynchronously).
        This can be done on a remote cluster/computer by specifying the method to be ``hgdl`` and
        providing a dask client. Methods ``hgdl``, ``mcmc``, ``adam``, and ``bo`` can also be run
        asynchronously.
        The GP prior will automatically be updated with the new hyperparameters after the training or when
        the :py:meth:`update_hyperparameters` method is called.


        Parameters
        ----------
        hyperparameter_bounds : np.ndarray, optional
            A 2d numpy array of shape (N x 2), where N is the number of hyperparameters.
            The default means inferring the bounds from the communicated dataset or using bounds provided at initialization.
            Inferring bounds from dataset only works for the default kernel.
        objective_function : callable, optional
            The function that will be MINIMIZED for training the GP. The form of the function is f(hyperparameters=hps)
            and returns a scalar. This function can be used to train via non-standard user-defined objectives.
            The default is the negative log marginal likelihood.
        objective_function_gradient : callable, optional
            The gradient of the function that will be MINIMIZED for training the GP.
            The form of the function is f(hyperparameters=hps)
            and returns a vector of len(hps). This function can be used to train
            via non-standard user-defined objectives.
            The default is the gradient of the negative log marginal likelihood.
        objective_function_hessian : callable, optional
            The Hessian of the function that will be MINIMIZED for training the GP.
            The form of the function is f(hyperparameters=hps)
            and returns a matrix of shape(len(hps),len(hps)). This function can be used to train
            via non-standard user-defined objectives.
            The default is the Hessian of the negative log marginal likelihood.
        init_hyperparameters : np.ndarray, optional
            Initial hyperparameters used as starting location for all optimizers.
            The default is a random draw from a uniform distribution within the ``hyperparameter_bounds``.
        method : str or Callable, optional
            The method used to train the hyperparameters.
            The options are ``global``, ``local``, ``hgdl``, ``mcmc``, ``adam``, ``bo``, and a callable.
            The callable gets a :py:class:`gpnova.GP` instance and has to return a 1d np.ndarray of hyperparameters.
            The default, None, is ``local`` -- a gradient-based optimization from ``n_restarts``
            starting points, keeping the best, also with ``asynchronous=True`` -- or ``mcmc``
            for a sparse K (gp2Scale, or a kernel returning a sparse matrix), where training is
            derivative-free and any method but ``'bo'`` is switched to ``'mcmc'`` with a warning.
            Use ``mcmc`` when the uncertainty of the hyperparameters is
            of interest, not just a point estimate.
            If method = ``mcmc``,
            the attribute :py:attr:`gpnova.GP.mcmc_info` is updated and contains convergence and distribution information
            (see :py:func:`gpnova.gp_mcmc.summarize`). The trained hyperparameters are the median of the chain
            after burn-in (``mcmc_args['burn_in']``); the proposal adapts toward a 23% acceptance rate.
            For ``hgdl``, please provide a :py:class:`distributed.Client`.
            ``bo`` runs Bayesian optimization over the hyperparameters, using a small
            :py:class:`gpnova.GP` as its own surrogate. It is the method to reach for when the
            marginal likelihood is expensive, noisy, and effectively gradient-free -- for
            instance when the log-determinant comes from stochastic Lanczos quadrature and
            the solve from truncated CG, so that repeated evaluations of the same
            hyperparameters do not agree. Unlike the other methods it treats ``max_iter`` as a
            budget in *likelihood evaluations*, and it sets :py:attr:`gpnova.GP.bo_info`.
            Configure it through ``bo_args``.
            ``adam`` is unconstrained: it starts inside ``hyperparameter_bounds`` but does not
            enforce them. Trained hyperparameters outside the bounds, from ``adam``, a
            callable, or a ``local_optimizer`` that ignores bounds, are kept and a
            ``UserWarning`` names them, here and in :py:meth:`update_hyperparameters`.
        pop_size : int, optional
            A number of individuals used for any optimizer with a global component. Default = 20.
        n_restarts : int, optional
            For ``method='local'``: the number of starting points. The first is
            ``init_hyperparameters`` (or the current hyperparameters); the others are drawn at
            random within the bounds -- log-uniformly where the bounds are positive and span at
            least a decade, uniformly elsewhere -- and the best result is kept. Default 5. A
            single local run regularly stops on a poor plateau: on an 11-hyperparameter GP, 17
            of 20 runs from uniform random starts did, with test errors 6-10 times too large.
            ``n_restarts=1`` runs once from the starting point.
        tolerance : float, optional
            Termination criterion: scipy's ``tol`` for ``method='local'`` and for
            ``differential_evolution`` with ``method='global'``. The default, None, means
            scipy's own stopping rules for ``local`` and 1e-4 for ``global``. For L-BFGS-B,
            ``tol`` sets both ``ftol``, relative to the objective, and ``gtol``, an absolute
            gradient norm; since the negative log likelihood grows with the number of points,
            a fixed ``tol`` such as 1e-4 stops ever earlier in absolute terms as the data
            grows (0.5 nats short of the optimum at N=200).
            For ``local``, a start that raises (e.g. a failed factorization) is skipped with a
            warning and the best of the others kept; only if every start fails does the error
            propagate.
        max_iter : int, optional
            Maximum number of iterations for global and local optimizers. Default = 10000.
            For ``method='mcmc'`` it is the maximum length of the chain, reached exactly with
            ``mcmc_args['break_condition']=None``.
            For ``method='bo'`` this is instead a *cap* on the number of objective-function
            evaluations, including the initial design, because each one is an expensive
            likelihood. It is a ceiling rather than a target: the search stops on its own
            once the best value found and its location have both stopped moving, which
            typically takes a few dozen evaluations. See ``patience`` in ``bo_args``.
        mcmc_args : dict, optional
            Settings for ``method='mcmc'``; ignored otherwise. A key not listed here raises a
            ``ValueError``, so a misspelled setting is never silently ignored. Recognized keys:

            - ``prior`` : callable ``f(hps, bounds, prior_args) -> float``, the log prior
              density. The default, None, is uniform within ``hyperparameter_bounds``.
            - ``prior_args`` : passed to ``prior`` as its third argument, for any data the
              prior needs. Default None.
            - ``proposal_distributions`` : ``"normal"`` (default), an adaptive Gaussian random
              walk over all hyperparameters, or a list of
              :py:class:`gpnova.gp_mcmc.ProposalDistribution`, each proposing a block of them
              with a function ``f(x, para, obj)`` returning a vector of the shape of ``x``.
            - ``burn_in`` : fraction of the chain, from its start, left out of the summaries
              -- among them ``median(x)``, which becomes the trained hyperparameters. A float
              in [0, 1); default 0.5.
            - ``break_condition`` : when the chain ends before ``max_iter``. The default,
              ``"default"``, is a single-chain convergence heuristic: from 400 states on,
              checked every 100, it ends the chain after two passing checks in a row --
              every hyperparameter with an effective sample size of at least 50 and a
              Geweke z-score below 2 on the post-burn-in chain, and some proposal accepted
              since the last check. None runs exactly ``max_iter`` steps; a callable gets
              the :py:class:`gpnova.gp_mcmc.gpMCMC` instance after every step and returns
              True to stop. To check convergence properly, run several chains and compare
              them with :py:func:`gpnova.gp_mcmc.split_rhat` and
              :py:func:`gpnova.gp_mcmc.ess`.
            - ``seed`` : int or ``np.random.Generator``; makes the chain reproducible. The
              default, None, uses the global ``np.random``.
            - ``log_scale`` : which hyperparameters are sampled in log space. The posterior
              is the same either way (the Jacobian is included), only the mixing speed
              differs. The default, ``"auto"``, logs a hyperparameter whose bounds are both
              positive and span at least a decade (upper/lower >= 10), and none with custom
              ``proposal_distributions``. Scale-like hyperparameters such as variances and
              length scales mix several times faster in log space; one that enters
              additively, such as a location, can mix slower, which is what the decade
              threshold guards against. True logs all, False or None none, and a boolean
              mask chooses per hyperparameter.

            For example ``mcmc_args={"burn_in": 0.2, "seed": 3, "break_condition": None}``.
        bo_args : dict, optional
            Settings for ``method='bo'``; ignored otherwise. Recognized keys:

            - ``noise_function`` : callable ``f(hps) -> float or None`` giving the *known*
              variance of the objective at that point, and ``noise_variance`` : a single
              float for the same thing when it is constant. **Neither is usually needed.**
              With the default objective the observation noise is supplied automatically:
              in the sparse modes the log-determinant is a stochastic-Lanczos estimate that
              reports its own precision, which gpNova passes on by itself.
              Set these only to override that, or when passing a custom
              ``objective_function`` whose noise you can characterize. Returning ``None``
              means "unknown" and falls back to learning the level.
            - If no noise is known -- an exact linalg mode, or a user objective that cannot
              report its precision -- the surrogate **learns a single homoscedastic noise
              level** as an extra hyperparameter, whose lower bound doubles as a nugget. A
              deterministic objective simply drives it to that bound and the surrogate
              interpolates, so ``method='bo'`` is usable with any objective.
            - ``log_scale`` : which hyperparameters are searched in log space. The
              default, ``"auto"``, guesses from the bounds -- log wherever both are strictly positive,
              linear otherwise -- because length scales, variances and noise are
              scale-like and a log makes the likelihood far more stationary in them.
              Positivity is only a proxy for that, though. A hyperparameter that is
              positive but enters the likelihood *additively* -- a position or center in
              a non-stationary or Gibbs kernel, a mixing weight, a correlation -- is hurt
              by the log, the more so the more decades its bounds span. Pass ``False`` or
              None to search everything linearly, ``True`` for everything logarithmically,
              or a per-dimension sequence of booleans -- the values ``mcmc_args['log_scale']``
              takes, though the two ``"auto"`` rules differ. This is the setting to reach for when a
              custom kernel's hyperparameters are not all scale-like.
            - ``n_init`` : size of the space-filling (Sobol) initial design.
              Default ``2*(d+1)`` clipped into ``[5, 10*d]``, where ``d = len(hyperparameters)``.
            - ``patience`` : stop once the best value found, and where it was found, have
              both stopped changing for this many consecutive iterations. Default 10; set
              0 to disable and spend the whole budget. This is what makes ``max_iter`` a
              cap rather than a target -- a typical run converges in a few dozen
              evaluations regardless of the number given.
            - ``f_rtol`` : improvement below this fraction of the observed spread counts
              as no improvement. Default 1e-3. Judged against the spread rather than the
              value so it stays meaningful for a likelihood that may be large, negative
              or near zero.
            - ``x_tol`` : movement of the best point below this distance, in the unit cube
              the search works in, counts as no movement. Default 1e-3.
            - ``ei_tolerance`` : also stop once the expected improvement falls below this
              absolute value. Calibrate it to what changes the GP's predictions, not to
              likelihood digits that make no downstream difference. Default 0.0 (off, in
              favor of the ``patience`` test above).
            - ``refit_every`` : refit the surrogate every k evaluations. Default 1.
            - ``n_restarts``, ``n_raw`` : multi-start count and random pre-screen size for
              the acquisition optimizer. Defaults 3 and 512.
            - ``n_incumbent_samples`` : Monte-Carlo samples of the noisy incumbent used by
              the noisy-EI acquisition. Default 64.
            - ``surrogate_train_max_iter`` : L-BFGS-B iterations for the surrogate's own
              hyperparameters. Default 100.
            - ``seed`` : seed for the design and the acquisition sampling. Default 0.
        local_optimizer : str, optional
            Defining the local optimizer. Default = ``L-BFGS-B``, most :py:func:`scipy.optimize.minimize`
            functions are permissible.
        global_optimizer : str, optional
            Defining the global optimizer. Only applicable to ``hgdl``. Default = ``genetic``
        constraints : tuple of object instances, optional
            Equality and inequality constraints for the optimization.
            If the optimizer is ``hgdl``, see the hgdl documentation.
            If the optimizer is a ``scipy`` optimizer, see the scipy documentation.
        dask_client : distributed.client.Client, optional
            A Dask Distributed Client instance for asynchronous training. This can also be provided at initialization, but
            this will be used if not provided.
        info : bool, optional
            Print progress during training. The default is False. What gets printed
            depends on the method, because their iterations mean different things:

            - ``bo`` : one line per objective evaluation, giving the value reached, the
              best so far and the expected improvement that selected the point, plus the
              size of the initial design and the reason the run ended. Every evaluation
              is reported because each one is a full, expensive objective call.
            - ``mcmc`` : the likelihood every 10 updates.
            - ``adam`` : the objective and gradient norm every 10 iterations.
            - ``local`` : the objective at every iteration.
            - ``global`` : ``scipy``'s own ``differential_evolution`` progress line per
              step.
            - ``hgdl`` : one line per walker whose result is accepted as a new point,
              with the walkers finished out of the total, the number of points found and
              the current best point, plus a final line when the run ends.

            This prints. It is separate from the ``logger``, which gpNova disables at
            import (``logger.disable('gpnova')``) and which you can re-enable for the much
            more detailed debug stream, as described in the online documentation
            (separately for HGDL and gpnova if needed).
        asynchronous : bool, optional
            When True, submit the training job and return immediately with an optimizer
            proxy object. Supported for ``method='local'``, ``'hgdl'``, ``'mcmc'``, ``'adam'``,
            and ``'bo'``.
            Call ``get_latest()`` on the returned object to poll intermediate results,
            or call :py:meth:`update_hyperparameters` directly to apply them.
            ``local`` runs its ``n_restarts`` starts one after another in a background thread
            on a single worker (``hgdl`` is the variant that spreads local runs over the
            cluster); the polled state is the best point evaluated so far, over all starts.
            For ``bo`` the polled state is the best hyperparameters found so far, so the GP
            stays usable while the remaining expensive likelihood evaluations continue on a
            worker.
        accept_only_if_improved : bool, optional
            Keep the current hyperparameters when training returns worse ones. Default True.
            Applies to synchronous training with ``method`` in ``'local'``, ``'hgdl'``,
            ``'adam'``, or a user callable -- optimizers that can, and for ``'local'``
            routinely do, return a point worse than the one they started from, since a
            failed :py:func:`scipy.optimize.minimize` run is accepted regardless of its
            ``success`` flag. On rejection the GP is restored to its previous
            hyperparameters, those are returned, and a warning says by how much the
            proposal fell short.

            Deliberately inactive elsewhere. ``'global'`` needs no guard --
            ``differential_evolution`` is elitist and is given the incumbent as ``x0``.
            ``'mcmc'`` returns a posterior median, a summary rather than an optimum, and
            guarding gpNova's default method would quietly turn repeated ``train()`` calls
            into no-ops. ``'bo'`` returns a noise-aware recommendation that can be worse in
            observed value on purpose. A user-supplied ``objective_function`` is exempt too,
            because the marginal likelihood is then the wrong thing to judge by. Asynchronous
            training is unaffected; see :py:meth:`update_hyperparameters`.

        Returns
        -------
        optimized hyperparameters (only fyi, gp is already updated) : np.ndarray
        """
        # validated whatever the method, so a misspelled key fails here, before any work
        mcmc_args = resolve_mcmc_args(mcmc_args)
        # The default: local optimization with restarts -- measured, as accurate as MCMC on
        # held-out data and 2-4x faster -- synchronous or asynchronous, except for a sparse K
        # (gp2Scale, or a kernel returning a sparse matrix): training is then derivative-free,
        # and its stochastic log-determinant needs a method that tolerates noise.
        sparse_K = issparse(self.K) or isinstance(self.K, SparsePlusLowRank)
        if method is None:
            method = "mcmc" if sparse_K else "local"

        #gp2Scale checks
        # This must stay ahead of the method checks below: gp2Scale already owns the Dask
        # client to distribute the covariance, so handing the same client an optimizer
        # actor would contend for the workers doing the linear algebra. It applies to
        # `bo` as much as to the rest -- gp2Scale trains synchronously, whatever the method.
        if self.gp2Scale and asynchronous:
            asynchronous = False
            warnings.warn(f"gp2Scale does not allow asynchronous training (method=`{method}`)! "
                          "`asynchronous` set to False.")
        # `bo` is allowed here alongside `mcmc`: gp2Scale's stochastic log-determinant and
        # truncated solve are precisely the expensive, noisy, gradient-free regime that
        # Bayesian optimization of the hyperparameters is meant for, so forcing it to MCMC
        # would rule the method out exactly where it is most useful.
        if sparse_K and method not in ('mcmc', 'bo'):
            warnings.warn(f"With a sparse K (gp2Scale, or a kernel returning a sparse matrix) training is "
                          f"derivative-free, with method 'mcmc' or 'bo'; method={method!r} switched to 'mcmc'.")
            method = 'mcmc'

        #async checks
        _async_methods = {"local", "hgdl", "mcmc", "adam", "bo"}
        if asynchronous and method not in _async_methods:  # pragma: no cover
            warnings.warn(f"Asynchronous execution is not supported for method=`{method}`. "
                          f"Supported async methods: {sorted(_async_methods)}. `asynchronous` set to False.")
            asynchronous = False

        if method in _async_methods and asynchronous and dask_client is None:
            dask_client = self.dask_client
            if dask_client is None: raise Exception("Please provide a dask_client for asynchronous training")   # pragma: no cover
        
        #hyperparameter bounds and init checks
        if hyperparameter_bounds is None:
            hyperparameter_bounds = self._get_default_hyperparameter_bounds()
            warnings.warn("Default hyperparameter_bounds initialized because none were provided. "
                          "This will fail for custom kernel,"
                          " mean, or noise functions")
        hyperparameter_bounds = np.asarray(hyperparameter_bounds, dtype=float)
        if hyperparameter_bounds.ndim != 2 or hyperparameter_bounds.shape[1] != 2 or \
                np.any(hyperparameter_bounds[:, 0] > hyperparameter_bounds[:, 1]):
            raise ValueError(f"hyperparameter_bounds must be an (H, 2) array of [lower, upper] pairs, "
                             f"got shape {hyperparameter_bounds.shape}.")
        # a wendland_sparse_kernel takes its mask's radius from the bounds
        self._update_mask_bounds(hyperparameter_bounds)
        if init_hyperparameters is None:
            if out_of_bounds(self.hyperparameters, hyperparameter_bounds):
                init_hyperparameters = np.random.uniform(low=hyperparameter_bounds[:, 0],
                                                         high=hyperparameter_bounds[:, 1],
                                                         size=len(hyperparameter_bounds))
            else:
                init_hyperparameters = self.hyperparameters
        else:
            if out_of_bounds(init_hyperparameters, hyperparameter_bounds):
                warnings.warn("Your init_hyperparameters are out of bounds. They will be over-written")
                init_hyperparameters = np.random.uniform(low=hyperparameter_bounds[:, 0],
                                                         high=hyperparameter_bounds[:, 1],
                                                         size=len(hyperparameter_bounds))

        #objective function checks
        user_provided_obj = objective_function is not None
        if method == 'mcmc':
            if user_provided_obj:
                warnings.warn("MCMC always optimizes the log marginal likelihood; "
                              "the user-defined objective_function is ignored.")
            objective_function = self._log_likelihood_function
        elif objective_function is None:
            objective_function = self._neg_log_likelihood_function
        if user_provided_obj and objective_function_gradient is None and method in ('local', 'hgdl'):
            raise Exception("A gradient (and Hessian) of the objective function must be provided "
                            "for method='local' or method='hgdl'.")
        if objective_function_gradient is None:
            objective_function_gradient = self._neg_log_likelihood_gradient_function
        if objective_function_hessian is None:
            objective_function_hessian = self._neg_log_likelihood_hessian_function

        # For `bo`, hand the optimizer the likelihood's own precision when it has one.
        # In the sparse modes the log-determinant is a stochastic-Lanczos estimate, so
        # the marginal likelihood really is a noisy observation and imate already reports
        # how noisy. Feeding that in beats spending scarce evaluations fitting a noise
        # term, and it means the user does not have to characterize the estimator by hand.
        # This is safe to read after the fact: the BO loop queries the noise immediately
        # after evaluating the objective at that point, so it describes that evaluation.
        # Exact modes return None, which the optimizer reads as "unknown" and responds to
        # by learning a single noise level instead.
        if method == "bo" and not user_provided_obj:
            bo_args = dict(bo_args or {})
            if "noise_function" not in bo_args and "noise_variance" not in bo_args:
                _ml = self.marginal_likelihood

                def _estimator_noise(hps, _ml=_ml):
                    return _ml.log_likelihood_variance()

                bo_args["noise_function"] = _estimator_noise

        if method == "bo":
            self._warn_about_bo_suitability(hyperparameter_bounds, max_iter, bo_args)

        logger.debug("objective function: {}", objective_function)
        logger.debug("method: {}", method)

        # Warm starts and preconditioner reuse are only sound when successive
        # evaluations are close, which is true for mcmc and nothing else here.
        # Guard only the methods that can actually hand back a worse point than they were
        # given. See the `accept_only_if_improved` docstring entry for why the others are
        # left alone. Reading the likelihood here is free -- with no argument it reports the
        # cached KVinvY/logdet_KV of the hyperparameters already in force.
        guarded = (accept_only_if_improved and not asynchronous and not user_provided_obj and
                   (callable(method) or method in ("local", "hgdl", "adam")))
        incumbent = self.hyperparameters.copy() if guarded else None
        ll_incumbent = self.log_likelihood() if guarded else None

        if not asynchronous:
          with sequential_linalg_state(self.data, method):
            hyperparameters = self.trainer.train(
                objective_function=objective_function,
                objective_function_gradient=objective_function_gradient,
                objective_function_hessian=objective_function_hessian,
                hyperparameter_bounds=hyperparameter_bounds,
                init_hyperparameters=init_hyperparameters,
                # a training callable gets the GP, as documented, not the trainer
                method=(lambda trainer: method(self)) if callable(method) else method,
                pop_size=pop_size,
                tolerance=tolerance,
                max_iter=max_iter,
                mcmc_args=mcmc_args,
                n_restarts=n_restarts,
                bo_args=bo_args,
                local_optimizer=local_optimizer,
                global_optimizer=global_optimizer,
                constraints=constraints,
                dask_client=dask_client,
                info=info)
            self._warn_if_out_of_bounds(hyperparameters, hyperparameter_bounds, method)
            self.set_hyperparameters(hyperparameters)
            if guarded:
                hyperparameters = self._reject_if_not_improved(
                    method, hyperparameters, incumbent, ll_incumbent)
            return hyperparameters
        else:
          # in force while the objective is serialized, since that freezes the
          # settings the worker will use
          with sequential_linalg_state(self.data, method):
            opt_obj = self.trainer.train_async(
                dask_client,
                objective_function=objective_function,
                objective_function_gradient=objective_function_gradient,
                objective_function_hessian=objective_function_hessian,
                hyperparameter_bounds=hyperparameter_bounds,
                init_hyperparameters=init_hyperparameters,
                method=method,
                pop_size=pop_size,
                tolerance=tolerance,
                max_iter=max_iter,
                mcmc_args=mcmc_args,
                n_restarts=n_restarts,
                bo_args=bo_args,
                local_optimizer=local_optimizer,
                global_optimizer=global_optimizer,
                constraints=constraints,
                info=info,
            )
            return opt_obj

    ##################################################################################
    @staticmethod
    def _warn_if_out_of_bounds(hyperparameters, hyperparameter_bounds, method):
        """Warn when trained hyperparameters lie outside ``hyperparameter_bounds``.

        ``adam`` is unconstrained by design, and a callable method or a ``local_optimizer``
        that ignores bounds (``"BFGS"``, ``"CG"``) can leave the box too. The result is
        kept -- the bounds are a search region, not a constraint of the model -- but the
        user should know, since the bounds usually encode where the model makes sense.
        """
        if hyperparameter_bounds is None:
            return
        hps = np.asarray(hyperparameters, dtype=float)
        bounds = np.asarray(hyperparameter_bounds, dtype=float)
        outside = np.flatnonzero((hps < bounds[:, 0]) | (hps > bounds[:, 1]))
        if outside.size == 0:
            return
        details = ", ".join(f"[{i}] = {hps[i]:.6g} not in [{bounds[i, 0]:.6g}, {bounds[i, 1]:.6g}]"
                            for i in outside)
        name = "a callable" if callable(method) else f"`{method}`"
        warnings.warn(
            f"Training with method={name} returned hyperparameters outside the "
            f"hyperparameter_bounds: {details}. They are used as returned. "
            + ("`adam` does not enforce bounds; " if method == "adam" else "")
            + "check that these values are sensible for your kernel, mean and noise "
            "functions, or use a method that respects bounds ('local' with L-BFGS-B, "
            "'global', 'hgdl', 'mcmc', 'bo').",
            UserWarning, stacklevel=3)

    ##################################################################################
    def _reject_if_not_improved(self, method, hyperparameters, incumbent, ll_incumbent):
        """Roll back to `incumbent` when training moved the likelihood the wrong way.

        Called with the trained hyperparameters already in force, so `log_likelihood()`
        reads their cached factorization rather than recomputing one. Only the rollback
        costs anything: one further `set_hyperparameters`.
        """
        ll_new = self.log_likelihood()
        # In the sparse modes the log-determinant is a stochastic-Lanczos estimate, so the
        # likelihood is a noisy observation and a strict `<` near the optimum would reject
        # good proposals about as often as bad ones. Both evaluations carry that noise;
        # the variance of the difference is taken as twice the one we can measure, which
        # is the reading for the point currently in force. Exact modes report None and the
        # comparison stays strict.
        variance = self._log_likelihood_variance()
        tolerance = 0.0 if variance is None else 3.0 * np.sqrt(2.0 * variance)
        if ll_new >= ll_incumbent - tolerance:
            return hyperparameters
        warnings.warn(
            f"Training with method=`{method}` returned hyperparameters with a lower log "
            f"marginal likelihood ({ll_new} vs. {ll_incumbent}); they were rejected and the "
            "previous hyperparameters kept. Pass `accept_only_if_improved=False` to "
            "accept them anyway.")
        self.set_hyperparameters(incumbent)
        return incumbent

    ##################################################################################
    @staticmethod
    def _warn_about_bo_suitability(hyperparameter_bounds, max_iter, bo_args):
        """Flag the ways ``method='bo'`` quietly stops working, before the run starts.

        Bayesian optimization is built for a handful of hyperparameters, which is what
        the default kernel gives (a signal variance plus one length scale per input
        dimension). A user-supplied kernel, prior mean or noise function can produce a
        far longer hyperparameter vector -- a deep kernel runs to hundreds -- and the
        method degrades badly there without complaining. Measured on a smooth quadratic,
        the friendliest possible surface, with a budget of 60 evaluations:

            dim   2  ->  distance to optimum 0.00
            dim   5  ->  0.67
            dim  10  ->  3.22
            dim  20  ->  5.20     (the polynomial mean can no longer be fitted)
            dim  40  ->  15.03    (no Bayesian optimization happens at all)

        None of this raises, so it is worth saying out loud.
        """
        from .gp_bo import default_initial_design_size

        n_hps = len(hyperparameter_bounds)
        n_init = int((bo_args or {}).get("n_init", default_initial_design_size(n_hps, max_iter)))
        n_init = max(2, min(n_init, max_iter))

        # No warning about a large max_iter: for this method it is a cap on an expensive
        # objective, not a target, and the search stops on its own once the answer stops
        # moving (see `patience` in bo_args). Inheriting GP.train's 10000 is therefore
        # harmless -- typical runs converge in a few dozen evaluations.

        # the design swallowing the budget is the quiet one: the run completes, returns
        # hyperparameters, and never fits a surrogate at all
        if n_init >= max_iter:
            warnings.warn(
                f"method='bo' has a budget of {max_iter} evaluations but its space-filling "
                f"initial design alone needs {n_init} for {n_hps} hyperparameters, so the "
                f"entire budget goes to that design and no Bayesian optimization is "
                f"performed -- this is random search. Raise max_iter well above {n_init}, "
                f"or lower bo_args['n_init'].")

        # Deliberately no warning about the log transform. It is applied wherever the
        # bounds are strictly positive, which is right for scale-like hyperparameters and
        # wrong for positive ones that enter additively -- but the bounds alone cannot
        # tell those apart. A check on "positive and spanning several decades" fires on
        # [1e-2, 1e1] length-scale bounds, the single most common correct usage, and a
        # warning that cries wolf on correct usage is worse than none. The override lives
        # in bo_args['log_scale'] and is documented there and on the module.

        if n_hps > 20:
            warnings.warn(
                f"method='bo' is being asked to tune {n_hps} hyperparameters. Bayesian "
                f"optimization is intended for a handful up to roughly 20; beyond that the "
                f"surrogate cannot model the likelihood from the few dozen evaluations a "
                f"budget allows, and the result degrades without any error being raised. A "
                f"long hyperparameter vector usually means a custom kernel, prior mean or "
                f"noise function -- a deep kernel especially. Consider 'mcmc' or 'global', "
                f"or reduce the number of trained hyperparameters.")
        elif n_hps > 10:
            warnings.warn(
                f"method='bo' is being asked to tune {n_hps} hyperparameters, which is at "
                f"the edge of what it does well. Expect a noticeably less precise optimum "
                f"than at 2-5, and give it a correspondingly larger max_iter.")

    ##################################################################################
    def stop_training(self, opt_obj):
        """
        Function to stop an asynchronous ``hgdl`` training.
        This leaves the :py:class:`distributed.client.Client` alive.

        Parameters
        ----------
        opt_obj : object instance
            Object returned by ``train(asynchronous=True)``.
        """
        self.trainer.stop_training(opt_obj)

    ###################################################################################
    def kill_client(self, opt_obj):
        """
        Function to kill an asynchronous training client. This shuts down the
        associated :py:class:`distributed.client.Client`.

        Parameters
        ----------
        opt_obj : object instance
            Object returned by ``train(asynchronous=True)``.
        """
        self.trainer.kill_client(opt_obj)

    ##################################################################################
    def update_hyperparameters(self, opt_obj):
        """
        Function to update the Gaussian Process hyperparameters if an asynchronous training is running.

        Parameters
        ----------
        opt_obj : object instance
            Object created by :py:meth:`train(asynchronous=True)`.

        Returns
        -------
        hyperparameters : np.ndarray
            The latest hyperparameter vector pulled from the running optimizer.
        """

        hps = self.trainer.update_hyperparameters(opt_obj)
        self._warn_if_out_of_bounds(hps, getattr(opt_obj, "hyperparameter_bounds", None),
                                    getattr(opt_obj, "method", "asynchronous training"))
        self.set_hyperparameters(hps)
        return hps

    ##################################################################################
    def get_prior_pdf(self):
        """
        Return the current GP prior covariance matrix and mean vector.

        Returns
        -------
        prior : dict
            Keys: ``"prior covariance (K)"`` (ndarray) and ``"prior mean"`` (ndarray).
        """

        return {"prior covariance (K)": self.prior.K,
                "prior mean": self.prior.m}

    def log_likelihood(self, hyperparameters=None):
        """
        Function that computes the marginal log-likelihood


        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).
            If not provided, the covariance will not be recomputed.


        Returns
        -------
        log_likelihood : float
            Log marginal likelihood of the data.
        """
        if hyperparameters is not None:
            assert isinstance(hyperparameters, np.ndarray), "wrong format in hyperparameters"
            assert np.ndim(hyperparameters) == 1, "wrong format in hyperparameters"
        return self.marginal_likelihood.log_likelihood(hyperparameters=hyperparameters)

    def neg_log_likelihood_gradient(self, hyperparameters=None, component=None):
        """
        Function that computes the gradient of the marginal log-likelihood.

        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).
            If not provided, the covariance will not be recomputed.
        component : int, optional
            In case many GPs are computed in parallel (2-d ``y_data``), the one whose
            likelihood is differentiated. The default, None, differentiates the likelihood
            itself, the average over all of them.

        Returns
        -------
        gradient : np.ndarray
            Gradient of the negative log marginal likelihood, shape (N,).
        """
        return self.marginal_likelihood.neg_log_likelihood_gradient(hyperparameters=hyperparameters, component=component)

    def test_log_likelihood_gradient(self, hyperparameters, epsilon=1e-6):
        """
        Function to test your gradient of the log-likelihood and therefore of the kernel function.

        Parameters
        ----------
        hyperparameters : np.ndarray, optional
            Vector of hyperparameters of shape (N).

        Returns
        -------
        fd_gradient : np.ndarray
            Finite-difference gradient of the log-likelihood, shape (N,).
        analytical_gradient : np.ndarray
            Analytical gradient of the log-likelihood, shape (N,).
        """
        assert isinstance(hyperparameters, np.ndarray), "wrong format in hyperparameters"
        assert np.ndim(hyperparameters) == 1, "wrong format in hyperparameters"
        return self.marginal_likelihood.test_log_likelihood_gradient(hyperparameters, epsilon=epsilon)

    ##################################################################################
    ##################################################################################
    ##################################################################################
    ##################################################################################
    ##################################################################################
    def posterior_mean(self, x_pred, hyperparameters=None, x_out=None):
        """
        This function calculates the posterior mean for a set of input points.

        Parameters
        ----------
        x_pred : np.ndarray or list
            A numpy array of shape (V x D), interpreted as an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        hyperparameters : np.ndarray, optional
            A numpy array of the correct size depending on the kernel. This is optional in case the posterior mean
            has to be computed with given hyperparameters, which is, for instance, the case if the posterior mean is
            a constraint during training. The default is None which means the initialized or trained hyperparameters
            are used.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``m(x)``, ``m(x)_flat``; shapes in the class Notes.
        """
        return self.posterior.posterior_mean(x_pred, hyperparameters=hyperparameters, x_out=x_out)

    def posterior_mean_grad(self, x_pred, hyperparameters=None, x_out=None, direction=None):
        """
        This function calculates the gradient of the posterior mean for a set of input points.

        Parameters
        ----------
        x_pred : np.ndarray or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        hyperparameters : np.ndarray, optional
            A numpy array of the correct size depending on the kernel. This is optional in case the posterior mean
            has to be computed with given hyperparameters, which is, for instance, the case if the posterior mean is
            a constraint during training. The default is None which means the initialized or trained hyperparameters
            are used.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        direction : int, optional
            Direction of derivative, If None (default) the whole gradient will be computed.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``direction``, ``dm/dx``; shapes in the class Notes.
        """
        return self.posterior.posterior_mean_grad(x_pred, hyperparameters=hyperparameters,
                                                  x_out=x_out, direction=direction)

    ###########################################################################
    def posterior_covariance(self, x_pred, x_out=None, variance_only=False, add_noise=False):
        """
        Function to compute the posterior covariance.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        variance_only : bool, optional
            If True only the posterior variances are computed, never the covariance matrix, and
            ``S`` and ``S_flat`` are None. Default = False.
        add_noise : bool, optional
            If True the noise variances will be added to the posterior variances. Default = False.
            With a ``noise_function`` that is its value at ``x_pred``. With measured ``noise_variances``
            it is the measured variance at the data points themselves and ``mean(noise_variances)``
            anywhere else; the mean is exact for constant noise and an estimate (with a warning) otherwise.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``v(x)``, ``S``, ``S_flat``, ``v_flat``; shapes in the
            class Notes. For a multi-task GP ``v(x)[i, t]`` is the variance of f(x_i, t) and
            ``S[i, j, t, u]`` is Cov(f(x_i, t), f(x_j, u)); the flat arrays are task-major,
            pair (i, t) at i + V * t.
        """
        return self.posterior.posterior_covariance(x_pred, x_out=x_out, variance_only=variance_only,
                                                   add_noise=add_noise)

    def posterior_covariance_grad(self, x_pred, x_out=None, direction=None):
        """
        Function to compute the gradient of the posterior covariance.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        direction : int, optional
            Direction of derivative, If None (default) the whole gradient will be computed.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``direction``, ``dv/dx``, ``dS/dx`` (None without a
            ``direction``); shapes in the class Notes.
        """
        return self.posterior.posterior_covariance_grad(x_pred, x_out=x_out, direction=direction)

    ###########################################################################
    def joint_gp_prior(self, x_pred, x_out=None):
        """
        Function to compute the joint prior over f (at measured locations) and f_pred at x_pred.

        Parameters
        ----------
        x_pred : np.ndarray or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``K``, ``k``, ``kappa``, ``prior mean``, ``S``: the
            joint prior of the data and the requested (point, output) pairs, data first, both
            task-major.
        """
        return self.posterior.joint_gp_prior(x_pred, x_out=x_out)

    ###########################################################################
    def joint_gp_prior_grad(self, x_pred, direction, x_out=None):
        """
        Function to compute the gradient of the data-informed prior.

        Parameters
        ------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        direction : int
            Direction of derivative.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``K``, ``dk/dx``, ``d kappa/dx``, ``d prior mean/x``,
            ``dS/dx``, laid out as in :py:meth:`joint_gp_prior`.
        """
        return self.posterior.joint_gp_prior_grad(x_pred, direction, x_out=x_out)

    ###########################################################################
    def gp_entropy(self, x_pred, x_out=None):
        """
        Function to compute the entropy of the joint prior distribution of the observations
        y(x_data) = f(x_data) + noise and f(x_pred).

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``entropy`` (float).
        """
        return self.posterior.gp_entropy(x_pred, x_out=x_out)

    ###########################################################################
    def gp_entropy_grad(self, x_pred, direction, x_out=None):
        """
        Function to compute the gradient of :py:meth:`gp_entropy` for moving all points of
        x_pred together in a given direction.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        direction : int
            Direction of the derivative.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``direction``, ``dH/dx`` (float).
        """
        return self.posterior.gp_entropy_grad(x_pred, direction, x_out=x_out)

    ###########################################################################
    def gp_kl_div(self, x_pred, comp_mean, comp_cov, x_out=None):
        """
        Function to compute the kl divergence of a posterior at given points
        and a given normal distribution.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        comp_mean : np.ndarray
            Comparison mean vector for KL divergence, in the layout of ``m(x)_flat``: (V), or (V * n).
        comp_cov : np.ndarray
            Comparison covariance matrix for KL divergence, in the layout of ``S_flat``.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``gp posterior mean``, ``gp posterior covariance``,
            ``given mean``, ``given covariance``, ``kl-div``.
        """
        return self.posterior.gp_kl_div(x_pred, comp_mean, comp_cov, x_out=x_out)

    ###########################################################################
    def gp_mutual_information(self, x_pred, x_out=None, add_noise=False):
        """
        Function to calculate the mutual information between
        the observations y(x_data) = f(x_data) + noise and the random variables f(x_pred).
        For one prediction point it is 0.5 * log(prior variance / posterior variance).
        The mutual information is always positive, as it is a KL divergence, and is bounded
        from below by 0. The maxima are expected at the data points. Zero is expected far from the
        data support.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the prior over the prediction points. Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``mutual information``.
        """
        return self.posterior.gp_mutual_information(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def gp_total_correlation(self, x_pred, x_out=None, add_noise=False):
        """
        Function to calculate the interaction information between
        the observations y(x_data) = f(x_data) + noise and the random variables f(x_pred).
        This is the mutual information of each f(x_pred) with y(x_data). It is also called the Multi-information.
        It is best used when several prediction points are supposed to be mutually aware.
        The total correlation is always positive, as it is a KL divergence, and is bounded
        from below by 0. The maxima are expected at the data points. Zero is expected far from the
        data support.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the prior over the prediction points. Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``total correlation``: the total correlation between
            prediction points, as a collective.
        """
        return self.posterior.gp_total_correlation(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def gp_relative_information_entropy(self, x_pred, x_out=None, add_noise=False):
        """
        Function to compute the KL divergence and therefore the relative information entropy
        of the prior distribution defined over predicted function values and the posterior distribution.
        The value is a reflection of how much information is predicted to be gained
        through observing a set of data points at x_pred.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the prior and the posterior covariance,
            which then describe measurements y(x_pred) instead of f(x_pred). Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``RIE``: the relative information entropy of the
            prediction points, as a collective.
        """
        return self.posterior.gp_relative_information_entropy(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def gp_relative_information_entropy_set(self, x_pred, x_out=None, add_noise=False):
        """
        Function to compute the KL divergence and therefore the relative information entropy
        of the prior distribution over predicted function values and the posterior distribution.
        The value is a reflection of how much information is predicted to be gained
        through observing each data point in x_pred separately, not all
        at once as in :py:meth:`gp_relative_information_entropy`.


        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        add_noise : bool, optional
            If True the noise variances will be added to the prior and the posterior covariance,
            which then describe measurements y(x_pred) instead of f(x_pred). Default = False.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``RIE`` (V): the relative information entropy of each
            prediction point, not as a collective.
        """
        return self.posterior.gp_relative_information_entropy_set(x_pred, x_out=x_out, add_noise=add_noise)

    ###########################################################################
    def posterior_probability(self, x_pred, comp_mean, comp_cov, x_out=None):
        """
        Function to compute probability of a probabilistic quantity of interest,
        given the GP posterior at given points.

        Parameters
        ----------
        x_pred : np.ndarray  or list
            A numpy array of shape (V x D), interpreted as  an array of input point positions, or a list for
            GPs on non-Euclidean input spaces.
        comp_mean: np.ndarray
            A vector of mean values, in the layout of ``m(x)_flat``: (V), or (V * n).
        comp_cov: np.ndarray
            Covariance matrix, in the layout of ``S_flat``.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Solution : dict
            With keys ``x``, ``x_out``, ``mu``, ``covariance``, ``probability``: the probability
            of a probabilistic quantity of interest, given the GP posterior at the given points.
        """
        return self.posterior.posterior_probability(x_pred, comp_mean, comp_cov, x_out=x_out)

    ####################################################################################
    ####################################################################################
    #######################VALIDATION###################################################
    ####################################################################################
    @staticmethod
    def _crps_s(x, mu, sigma):
        res = np.abs(x - mu).astype(float)  # sigma = 0 is a point mass at mu, where the CRPS is the absolute error
        p = sigma > 0
        z = (x[p] - mu[p]) / sigma[p]
        res[p] = sigma[p] * (z * (2. * norm.cdf(z) - 1.) + 2. * norm.pdf(z) - 1. / np.sqrt(np.pi))
        # a single value says nothing about the spread
        return np.mean(res), np.std(res, ddof=1) / np.sqrt(res.size) if res.size > 1 else np.nan

    @staticmethod
    def _nlpd_s(y, mu, v, metric="nlpd", variance="the posterior variance"):
        """Pointwise -log N(y | mu, v). A variance of zero has no density, so it raises."""
        if np.any(v <= 0):
            raise ValueError(f"{metric}: undefined because {variance} is zero at some points, where the "
                             "distribution has no density. With add_noise=False this happens at noise-free "
                             "data points.")
        return 0.5 * np.log(2 * np.pi * v) + 0.5 * ((y - mu) ** 2) / v

    @staticmethod
    def _interval_z(metric, interval):
        """The half width, in standard deviations, of a central prediction interval."""
        if not 0. < interval < 1.:
            raise ValueError(f"{metric}: the interval must be a coverage level between 0 and 1, got {interval}.")
        return norm.ppf(1 - (1 - interval) / 2)

    def _scoring_arrays(self, metric, x_test, y_test, add_noise=None, x_out=None):
        """The one place a test set meets the posterior, the same for every metric and mode: flat
        arrays over the scored (point, output) pairs, as y, posterior mean, posterior variance
        (None if ``add_noise`` is None) and the output of each pair (0 for a single-task GP). A
        score is therefore an average over those pairs of marginal scores, so independent and
        Kronecker outputs score like the Cartesian GP they are equal to. y_test follows the
        shape of the posterior mean for the requested outputs, and when one output is scored
        (V) and (V, 1) both do. Only the Cartesian mode can have unobserved outputs, in the test
        data as in the training data; elsewhere a NaN raises, since it would turn a score into
        NaN or, in a comparison, count as a miss. A score that is undefined for a test set raises
        too, in the metric, rather than returning a number that looks like a result."""
        if len(x_test) == 0: raise ValueError(f"{metric}: x_test is empty.")
        result = self.posterior_mean(x_test, x_out=x_out)
        mean = result["m(x)"][:, None] if np.ndim(result["m(x)"]) == 1 else result["m(x)"]
        try:
            y = np.asarray(y_test, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{metric}: y_test must be a numeric array ({error}).") from error
        if y.ndim == 1 and mean.shape[1] == 1: y = y[:, None]
        if y.shape != mean.shape:
            expected = f"({len(mean)},) or ({len(mean)}, 1)" if mean.shape[1] == 1 else f"{mean.shape}"
            raise ValueError(f"{metric}: y_test has shape {np.shape(y_test)}; "
                             f"for these x_test and outputs the GP expects {expected}.")
        observed = ~np.isnan(y)
        if not np.all(observed) and self._multi_task != "cartesian":
            raise ValueError(f"{metric}: y_test contains NaN, which marks an unobserved output "
                             "only in multi_task_mode='cartesian'.")
        if not np.any(observed): raise ValueError(f"{metric}: y_test has no observed values.")
        if np.any(np.isinf(y)): raise ValueError(f"{metric}: y_test contains infinite values.")
        outputs = np.broadcast_to(0 if result["x_out"] is None else result["x_out"], y.shape)
        v = None
        if add_noise is not None:
            v = self.posterior_covariance(x_test, x_out=x_out, variance_only=True, add_noise=add_noise)["v(x)"]
            v = (v[:, None] if np.ndim(v) == 1 else v)[observed]
        return y[observed], mean[observed], v, outputs[observed]

    def _output_baseline(self, outputs):
        """Mean and variance of the training targets of each of ``outputs``. An output with no
        variance of its own (at most one observation, or a constant) uses the overall variance;
        one without observations (all NaN) also the overall mean."""
        if self._multi_task == "cartesian":
            y, tasks = self.y_data[:, 0], self._task_index(self.x_data)
        else:
            y = self.y_data.ravel(order='F')
            tasks = np.repeat(np.arange(self.y_data.shape[1]), self.y_data.shape[0])
        counts = np.bincount(tasks, minlength=self.output_num)
        means = np.bincount(tasks, weights=y, minlength=self.output_num) / np.maximum(counts, 1)
        variances = np.bincount(tasks, weights=(y - means[tasks]) ** 2, minlength=self.output_num) / np.maximum(counts, 1)
        return np.where(counts > 0, means, np.mean(y))[outputs], np.where(variances > 0, variances, np.var(y))[outputs]

    def crps(self, x_test, y_test, x_out=None, add_noise=True):
        """
        This function calculates the continuous rank probability score.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        add_noise : bool, optional
            If True (default) the score uses the predictive variance, including the noise, which is right for
            noisy test data. Set it to False for noise-free targets, such as a known latent function.

        Returns
        -------
        CRPS, standard error of the CRPS : (float, float)
            The mean over the scored pairs and the standard error of that mean, s / sqrt(n) with the
            sample standard deviation s, np.nan for a single pair. It treats the pairs as independent;
            the errors at closely spaced test points are not, which makes it too small there.
        """
        y, mean, v, _ = self._scoring_arrays("crps", x_test, y_test, add_noise, x_out)
        return self._crps_s(y, mean, np.sqrt(v))

    def rmse(self, x_test, y_test, x_out=None):
        """
        This function calculates the root mean squared error.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        RMSE : float
        """
        y, mean, _, _ = self._scoring_arrays("rmse", x_test, y_test, x_out=x_out)
        return np.sqrt(np.mean((y - mean) ** 2))

    def nrmse(self, x_test, y_test, x_out=None):
        """
        This function calculates the root mean squared error normalized by the range of y_test,
        which for a multi-task GP is the range over all outputs. A range of zero raises a ValueError.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        NRMSE : float
        """
        y, mean, _, _ = self._scoring_arrays("nrmse", x_test, y_test, x_out=x_out)
        y_range = np.max(y) - np.min(y)
        if y_range == 0:
            raise ValueError("nrmse: undefined because y_test has a range of zero (a constant, or a single value).")
        return np.sqrt(np.mean((y - mean) ** 2)) / y_range

    def nlpd(self, x_test, y_test, x_out=None, add_noise=True):
        """
        This function calculates the Negative log predictive density. A variance of zero, which
        ``add_noise=False`` can give at noise-free data points, has no density and raises a ValueError.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        add_noise : bool, optional
            If True (default) the score uses the predictive variance, including the noise, which is right for
            noisy test data. Set it to False for noise-free targets, such as a known latent function.

        Returns
        -------
        NLPD : float
        """
        y, mean, v, _ = self._scoring_arrays("nlpd", x_test, y_test, add_noise, x_out)
        return np.mean(self._nlpd_s(y, mean, v))

    def r2(self, x_test, y_test, x_out=None):
        """
        This function calculates the R2 prediction score. For a multi-task GP the total sum of
        squares is taken around each output's own average, so that predicting the differences
        between the outputs' levels alone does not earn a high score. If y_test does not vary
        within any output (a constant, or a single test point) R2 is undefined and a ValueError raised.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        R2 : float
        """
        y, mean, _, outputs = self._scoring_arrays("r2", x_test, y_test, x_out=x_out)
        _, groups = np.unique(outputs, return_inverse=True)
        levels = np.bincount(groups, weights=y) / np.bincount(groups)
        total = np.sum((y - levels[groups]) ** 2)
        if total == 0:
            raise ValueError("r2: undefined because y_test does not vary within any output "
                             "(a constant, or a single test point).")
        return 1. - np.sum((y - mean) ** 2) / total

    def picp(self, x_test, y_true, interval=0.95, x_out=None):
        """
        Computes the Prediction Interval Coverage Probability (PICP) for a Gaussian Process
        posterior. The interval is for a new observation, so it always includes the noise.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_true : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        interval : float, optional
            Coverage level of the prediction interval, between 0 and 1 exclusive. Default = 0.95.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        picp : float
            Prediction Interval Coverage Probability
        """
        y, mean, v, _ = self._scoring_arrays("picp", x_test, y_true, add_noise=True, x_out=x_out)
        half_width = self._interval_z("picp", interval) * np.sqrt(v)
        return np.mean((y >= mean - half_width) & (y <= mean + half_width))

    def coverage_curve(self, x_test, y_test, intervals=None, x_out=None):
        """
        This function computes the coverage curve (calibration curve) of the GP posterior
        by evaluating :py:meth:`picp` across a range of target coverage levels.
        Plotting ``target_coverage`` against ``measured_coverage`` reveals whether the
        posterior is well-calibrated (diagonal), overconfident (below diagonal),
        or underconfident (above diagonal).

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        intervals : np.ndarray, optional
            A 1d array of target coverage levels in (0, 1). Default is np.linspace(0.05, 0.95, 19).
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        dict with keys ``target_coverage`` and ``measured_coverage``, each a list of floats.
        """
        if intervals is None:
            intervals = np.linspace(0.05, 0.95, 19)
        target_coverage = list(intervals)
        measured_coverage = [self.picp(x_test, y_test, interval=q, x_out=x_out) for q in intervals]
        return {"target_coverage": target_coverage, "measured_coverage": measured_coverage}

    def mpiw(self, x_test, interval=0.95, x_out=None):
        """
        This function calculates the Mean Prediction Interval Width (MPIW), the average width of
        the intervals of :py:meth:`picp` over all test points, and for a multi-task GP over all
        (point, output) pairs. Like those intervals they are for a new observation, so they always
        include the noise. It is best interpreted alongside :py:meth:`picp`: a narrow interval with
        high coverage indicates a well-calibrated, sharp model.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        interval : float, optional
            Coverage level of the prediction interval, between 0 and 1 exclusive. Default = 0.95.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        MPIW : float
        """
        z = self._interval_z("mpiw", interval)
        if len(x_test) == 0: raise ValueError("mpiw: x_test is empty.")
        v = self.posterior_covariance(x_test, x_out=x_out, variance_only=True, add_noise=True)["v(x)"]
        return np.mean(2 * z * np.sqrt(v))

    def interval_score(self, x_test, y_test, interval=0.95, x_out=None):
        """
        This function calculates the Interval Score (also known as the Winkler Score).
        It penalizes both missed coverage and unnecessarily wide prediction intervals,
        combining the concerns of :py:meth:`picp` and :py:meth:`mpiw` into a single
        scalar, and uses their intervals, which always include the noise. Lower is better.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        interval : float, optional
            Coverage level of the prediction interval, between 0 and 1 exclusive. Default = 0.95.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        Interval Score : float
        """
        y, mean, v, _ = self._scoring_arrays("interval_score", x_test, y_test, add_noise=True, x_out=x_out)
        alpha = 1 - interval
        half_width = self._interval_z("interval_score", interval) * np.sqrt(v)
        lower = mean - half_width
        upper = mean + half_width
        penalty_low = (2 / alpha) * np.maximum(lower - y, 0)
        penalty_high = (2 / alpha) * np.maximum(y - upper, 0)
        return np.mean(upper - lower + penalty_low + penalty_high)

    def mae(self, x_test, y_test, x_out=None):
        """
        This function calculates the Mean Absolute Error (MAE).

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        MAE : float
        """
        y, mean, _, _ = self._scoring_arrays("mae", x_test, y_test, x_out=x_out)
        return np.mean(np.abs(y - mean))

    def mape(self, x_test, y_test, x_out=None):
        """
        This function calculates the Mean Absolute Percentage Error (MAPE).
        Avoid using this metric when ``y_test`` contains values close to zero, as the
        percentage error becomes unstable; a value of exactly zero raises a ValueError.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        MAPE : float
        """
        y, mean, _, _ = self._scoring_arrays("mape", x_test, y_test, x_out=x_out)
        if np.any(y == 0):
            raise ValueError("mape: undefined because y_test contains zeros; use mae or rmse instead.")
        return np.mean(np.abs((y - mean) / y))

    def msll(self, x_test, y_test, x_out=None, add_noise=True):
        """
        This function calculates the Mean Standardized Log Loss (MSLL).
        It is the :py:meth:`nlpd` of the GP posterior minus the NLPD of a
        trivial baseline model (a Gaussian with the empirical mean and variance
        of the training targets, per output for a multi-task GP). Negative values
        indicate that the GP predicts better than the baseline; zero means it matches it.
        A variance of zero, of the posterior or of the training targets, raises a ValueError.

        Parameters
        ----------
        x_test : np.ndarray
            A numpy array of shape (V x D), interpreted as an array of input point positions.
        y_test : np.ndarray
            The y data to compare against: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            with one column per output in output order, or per requested output in the order of ``x_out``
            (one requested output can also be (V)). A multi-task score covers all (point, output) pairs.
            np.nan marks an unobserved output, which is skipped, in ``'cartesian'`` mode only.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.
        add_noise : bool, optional
            If True (default) the GP's score uses the predictive variance, including the noise, which is right
            for noisy test data. Set it to False for noise-free targets, such as a known latent function. The
            baseline is unaffected: its variance is that of the training targets, noise included.

        Returns
        -------
        MSLL : float
        """
        y, mean, v, outputs = self._scoring_arrays("msll", x_test, y_test, add_noise, x_out)
        baseline_mean, baseline_var = self._output_baseline(outputs)
        return (np.mean(self._nlpd_s(y, mean, v, "msll"))
                - np.mean(self._nlpd_s(y, baseline_mean, baseline_var, "msll", "the variance of the training targets")))

    def plot_observed_vs_predicted(self, x_test, y_test, title=None, ax=None, x_out=None):
        """
        Scatter plot of observed vs. predicted values with a reference diagonal
        and 1-sigma predictive error bars (noise-inflated posterior variance).
        Useful for a quick visual check of model fit on a held-out test set.

        Parameters
        ----------
        x_test : np.ndarray
            Test input positions, shape (V, D).
        y_test : np.ndarray
            Observed test values: (V) or (V x 1) for a single-task GP, (V x No) for a multi-task GP,
            or one column per requested output with ``x_out``; np.nan marking an unobserved output in
            ``'cartesian'`` mode only.
        title : str, optional
            Plot title.
        ax : matplotlib.axes.Axes, optional
            Existing axes to draw on; if ``None``, a fresh figure + axes is created.
        x_out : np.ndarray, optional
            The requested outputs of a multi-task GP as output indices, integers in 0 ... No - 1, all by
            default. Must be None for a single-task GP.

        Returns
        -------
        None
            If matplotlib is not installed a ``UserWarning`` is emitted; otherwise
            the plot is drawn on the supplied or freshly-created axes.
        """
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            warnings.warn(
                "matplotlib is not installed; cannot create observed-vs-predicted plot. "
                "Install with `pip install matplotlib` (or `pip install -e .[plotting]`) "
                "to enable plotting."
            )
            return

        y_obs_flat, y_pred_flat, y_var, _ = self._scoring_arrays("plot_observed_vs_predicted", x_test, y_test,
                                                                 add_noise=True, x_out=x_out)
        y_sigma_flat = np.sqrt(np.clip(y_var, 0.0, None))

        if ax is None:
            _, ax = plt.subplots(figsize=(6, 6))
        ax.errorbar(y_obs_flat, y_pred_flat, yerr=y_sigma_flat,
                    fmt="o", alpha=0.6, markersize=4, capsize=2,
                    elinewidth=0.8, label="prediction ± 1σ")

        lo = float(min(y_obs_flat.min(), (y_pred_flat - y_sigma_flat).min()))
        hi = float(max(y_obs_flat.max(), (y_pred_flat + y_sigma_flat).max()))
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, label="y = x")

        ax.set_xlabel("Observed")
        ax.set_ylabel("Predicted")
        if title is not None:
            ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.legend(loc="best")

    @staticmethod
    def gaussian_1d(x, mu, sigma):
        """
        Evaluates a 1D Gaussian (Normal) distribution at a point x.

        Parameters
        ----------
        x : np.ndarray
            The points where you want to evaluate the Gaussian.
        mu : np.ndarray
            The mean of the Gaussian (default 0.0).
        sigma : np.ndarray
            The standard deviation of the Gaussians.

        Returns
        -------
        Evaluations of the Gaussian : np.ndarray
        """
        # Gaussian function formula
        coefficient = 1.0 / (np.sqrt(2 * np.pi) * sigma)
        exponent = -((x - mu) ** 2) / (2 * sigma ** 2)
        return coefficient * np.exp(exponent)

    @staticmethod
    def make_2d_x_pred(bx, by, resx=100, resy=100):
        """
        This is a purely convenience-driven function calculating prediction points
        on a grid.
        Parameters
        ----------
        bx : iterable
            A numpy array or list of shape (2) defining lower and upper bounds in x direction.
        by : iterable
            A numpy array of shape (2) defining lower and upper bounds in y direction.
        resx : int, optional
            Resolution in x direction. Default = 100.
        resy : int, optional
            Resolution in y direction. Default = 100.
        Returns
        -------
        prediction points : np.ndarray
        """

        x = np.linspace(bx[0], bx[1], resx)
        y = np.linspace(by[0], by[1], resy)
        from itertools import product
        x_pred = np.array(list(product(x, y)))
        return x_pred

    @staticmethod
    def make_1d_x_pred(b, res=100):
        """
        This is a purely convenience-driven function calculating prediction points
        on a 1d grid.

        Parameters
        ----------
        b : iterable
            A numpy array or list of shape (2) defining lower and upper bounds
        res : int, optional
            Resolution. Default = 100

        Returns
        -------
        prediction points : np.ndarray
        """

        x_pred = np.linspace(b[0], b[1], res).reshape(res, -1)
        return x_pred

    def get_gp2Scale_exec_time(self, time_per_worker_execution, number_of_workers):
        """
        This function calculates the estimated time gp2Scale takes to calculate the covariance matrix
        as a function of the number of workers and their speed calculating a block.

        Parameters
        ----------
        time_per_worker_execution : float
            The time one worker takes to compute a block of the covariance matrix.
        number_of_workers : int
            The number of dask workers the covariance matrix calculation is distributed over.

        Returns
        -------
        estimated execution time : float
        """
        b = self._batch_size
        D = len(self.x_data)
        tb = time_per_worker_execution
        n = number_of_workers
        return (D ** 2 * tb) / (2. * n * b ** 2)

    def initialize_gp2Scale_dask_client(self, gp2Scale, dask_client, create_client=True):
        """
        Ensure a Dask client exists when ``gp2Scale=True``, creating a local one if needed.

        Parameters
        ----------
        gp2Scale : bool
            Whether the sparse gp2Scale mode is active.
        dask_client : distributed.Client or None
            An existing Dask client, or None to auto-create a local one.
        create_client : bool
            Whether to create a local client when none is given (not for a ``SparseKernel``,
            which computes on the host).

        Returns
        -------
        client : distributed.Client or None
            A valid Dask client, or None when ``gp2Scale=False``.
        """
        if gp2Scale:
            try:
                from .gp_lin_alg import _import_imate_logdet
                _import_imate_logdet()
            except:
                raise Exception(
                    "You have activated `gp2Scale`. You need to install imate"
                    " manually for this to work.")
            if dask_client is None and create_client:
                logger.debug("Creating my own local client.")
                try:
                    dask_client = Client()
                except:
                    logger.debug("no client available")
        return dask_client

    def __getstate__(self):
        state = dict(
            data=self.data,
            prior=self.prior,
            likelihood=self.likelihood,
            kv=self.kv,
            marginal_likelihood=self.marginal_likelihood,
            trainer=self.trainer,
            posterior=self.posterior,
        )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)


####################################################################################
####################################################################################
####################################################################################
####################################################################################
####################################################################################
def out_of_bounds(x, bounds):
    assert isinstance(x, np.ndarray), "x must be np.ndarray for bounds check"
    assert isinstance(bounds, np.ndarray), "bounds must be np.ndarray"
    assert np.ndim(bounds) == 2, "bounds must be 2-d (n_params × 2)"
    for i in range(len(x)):
        if x[i] < bounds[i, 0] or x[i] > bounds[i, 1]:
            return True
    return False
