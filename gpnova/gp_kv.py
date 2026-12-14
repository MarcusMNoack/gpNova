import contextlib
import warnings

import numpy as np
import scipy.sparse as sparse
from loguru import logger
from scipy.sparse import issparse

from .gp_lin_alg import *
from .options import GPOptions
from .covariances import LowRank, SparsePlusLowRank, _dense


##################################################################
# Policy for linear-algebra state that persists between likelihood
# evaluations. Lives here with the per-evaluation staleness checks on GPkv
# rather than with any one training method: the rule is that everything
# deciding whether cached linalg state may be reused belongs in this module.
##################################################################
#: linalg settings, as (options group, field), that carry state from one likelihood
#: evaluation to the next, and the value each must take for the evaluations to be
#: independent of the order they run in
_SEQUENTIAL_STATE_DEFAULTS = {
    ("krylov", "warm_start"): False,
    ("preconditioner", "refresh_interval"): 1,
}

#: the only training method whose steps are small enough for that state to be sound
_SEQUENTIAL_STATE_METHODS = {"mcmc"}


@contextlib.contextmanager
def sequential_linalg_state(holder, method):
    """Allow Krylov warm starts and preconditioner reuse only for ``method='mcmc'``.

    Both mechanisms carry state from one likelihood evaluation to the next, which is
    sound exactly when successive evaluations are close. MCMC proposes local steps, so
    the previous solve is an excellent starting guess and a preconditioner built one
    step ago is still apt: measured on a truncated CG solve, a warm start from nearby
    hyperparameters cuts the error 25x and a reused nearby preconditioner is as good as
    a fresh one.

    Every other method moves non-locally. A Bayesian optimizer's space-filling design
    spans the box and its acquisition then jumps wherever it likes; a global optimizer's
    population samples the box outright. The same measurements show that in that regime
    a warm start is *worse than a cold start* and a reused preconditioner is worth no
    more than none at all.

    The cost is not the lost speed but what the leftover residual does to the objective.
    A truncated solve seeded with stale state has an error that depends on which
    hyperparameters ran *before* it, making the likelihood order-dependent: the same
    point can return different values at different stages of a run. A Bayesian optimizer
    assumes its observations are noisy but unbiased, so an order-dependent bias is
    precisely what its noise model cannot absorb -- unlike the variance of the stochastic
    log-determinant, which is genuinely zero-mean and is fed in deliberately.

    This is the coarse, per-training-run gate. The fine, per-evaluation one lives in
    :py:meth:`GPkv._validated_warm_start` and
    :py:meth:`GPkv._can_reuse_sparse_preconditioner`, which discard cached state
    whenever K+V has actually drifted, whatever the method. Both settings also
    default to the safe value, so this only changes anything for a user who turned them
    on for MCMC -- which gpNova's own preconditioner-failure guidance suggests -- and then
    switched method. Overriding an explicit setting is warned about, not done silently.

    ``holder`` is the object whose ``options`` (a frozen :py:class:`gpnova.options.GPOptions`)
    the linear algebra reads -- the GP's ``GPdata``. It is swapped for a copy with the safe
    values for the duration and restored afterwards.
    """
    if method in _SEQUENTIAL_STATE_METHODS:
        yield
        return
    options = holder.options
    defaults = GPOptions()
    overridden = {}
    for (group, name), safe in _SEQUENTIAL_STATE_DEFAULTS.items():
        value = getattr(getattr(options, group), name)
        if value != safe and value != getattr(getattr(defaults, group), name):
            overridden[f"options.{group}.{name}"] = value
    if overridden:
        warnings.warn(
            f"method={method!r} disables sequential linear-algebra state for the duration "
            f"of the run: {overridden}. Warm starts and preconditioner reuse assume "
            f"successive evaluations are close, which holds for 'mcmc' but not for a "
            f"method that samples the space non-locally, where they leave an "
            f"order-dependent bias in the objective. The original settings are restored "
            f"afterwards."
        )
    changes = {}
    for (group, name), safe in _SEQUENTIAL_STATE_DEFAULTS.items():
        changes.setdefault(group, {})[name] = safe
    try:
        holder.options = options.replace(**changes)
        yield
    finally:
        holder.options = options


class GPkv:
    def __init__(self, 
                 data, 
                 prior, 
                 likelihood, 
                 linalg_mode=None):
        """
        Initialize the GPkv object. This class keeps track of the current state of the K+V matrix 
        and its inverse, as well as the current mode of linear algebra being used. It also provides 
        methods for updating the state when new data is added or when hyperparameters changed. 
        The KVlinalg object is used to compute and update the K+V matrix and its inverse efficiently, depending on the chosen mode.
        """

        self.data = data
        self.prior = prior
        self.likelihood = likelihood
        # variance of the most recent stochastic log-determinant estimate; stays None
        # for the exact modes, where log|KV| carries no estimator noise
        self.last_logdet_variance = None
        self.last_logdet_info = {}
        # fingerprints of the K+V that the cached preconditioner, and the solution most
        # recently reused as a warm start, were computed for
        self.Preconditioner_fingerprint = None
        self.Warm_start_fingerprint = None
        # consecutive training evaluations whose K+V stayed within the drift threshold of the
        # previous one; a preconditioner is only built once these show it would be reused
        self.Settled_steps = 0

        # Resolve aliases like "sparseCGpre_amg" → mode "sparseCGpre" with
        # options.preconditioner.type="amg", and "low_rank_<r>" → options.low_rank.rank.
        # Written back to data.options so downstream calls see the canonical setting.
        # A LowRankKernel needs no rank, so a bare "low_rank" is not resolved for it (that asks for one).
        if isinstance(linalg_mode, str) and not (isinstance(self.K, LowRank) and linalg_mode.lower() == "low_rank"):
            linalg_mode, self.options = resolve_gp2scale_linalg_mode(linalg_mode, self.options)

        self.linalg_mode = linalg_mode  ###there should only be one mode
        self.KVinv = None
        self.KV = None
        self.Chol_factor = None
        self.LU_factor = None
        self.logdet_KV = None
        self.custom_obj = None
        self.cached_solve = None
        self.cached_precond = None
        # Sparse preconditioner cache (used by sparseMINRESpre / sparseCGpre).
        # `Preconditioner_KV_shape` validates that the cached operator is
        # dimensionally compatible with whichever KV the next caller submits.
        self.Preconditioner_factor = None
        self.Preconditioner_operator = None
        self.Preconditioner_signature = None
        self.Preconditioner_KV_shape = None
        self.Preconditioner_reuse_counter = 0
        self.Last_preconditioner_error = None
        # (fingerprint, settings, shape) of the K+V a build last failed for; see _build_preconditioner
        self.Preconditioner_failure = None
        # linalg_mode "low_rank": the LowRankPlusDiagonal factorization of the current K + V
        self.low_rank_factor = None
        # GP(multi_task_mode='kronecker'): the KroneckerFactorization of the current K + V
        self.kronecker_factor = None
        # a SparsePlusLowRankKernel: the SparsePlusLowRankFactorization of the current
        # K + V; None after unpickling (it holds solver closures), rebuilt on first use
        self.sparse_plus_low_rank_factor = None
        # SPARKLE: the sparse mode of A = S + V (the preconditioner cache checks it), and the last
        # (A^-1 U, A^-1 y), the warm starts of the next factorization's iterative solves
        self.sparse_mode = None
        self.Sparkle_solutions = None
        self.allowed_modes = ["Chol", "CholInv", "Inv", "sparseMINRES", "sparseCG",
                              "sparseLU", "sparseMINRESpre", "sparseCGpre", "low_rank_<r>",
                              "sparseMINRESpre_<type>", "sparseCGpre_<type>",
                              "sparseSolve", "a set of callables"]
        K, V, m = self._get_KVm()

        # K's structure selects the linear algebra, linalg_mode only a solver within it
        # (dev/kernel_return_types.md). The structure comes from the kernel class: a
        # KroneckerKernel's K is a list of factors, a LowRankKernel's a LowRank -- its own
        # factor, the low-rank mode without a rank to set and without forming K
        self.factor_kernel = isinstance(K, LowRank)
        # a sparse K -- from a SparseKernel's mask, gp2Scale's blocks, or any kernel function
        # returning a scipy sparse matrix -- selects the sparse linear algebra; the solver is
        # chosen per evaluation from N and the density, unless linalg_mode names one
        self.sparse_K = issparse(K)
        # a SparsePlusLowRankKernel's K selects SPARKLE: sparse linear algebra for S + V, whose
        # solver linalg_mode or the size heuristic picks per evaluation, plus a Woodbury
        # correction for the low-rank term
        self.sparse_plus_low_rank_K = isinstance(K, SparsePlusLowRank)
        if self.sparse_plus_low_rank_K and K.operator: self._check_operator_settings()
        if self.kronecker: self.mode = "kronecker"
        elif self.sparse_plus_low_rank_K: self.mode = "sparse_plus_low_rank"
        elif self.factor_kernel:
            if linalg_mode is not None and linalg_mode != "low_rank":
                warnings.warn(f"A LowRankKernel selects the low-rank mode; linalg_mode={linalg_mode!r} is "
                              f"ignored.")
            if self.low_rank_options.rank is not None:
                warnings.warn(f"The rank of a LowRankKernel is the number of its basis functions, here {K.rank} "
                              f"(for a FourierKernel, 2 * n_frequencies); the rank "
                              f"{self.low_rank_options.rank} given by linalg_mode='low_rank_<r>' or "
                              f"options.low_rank.rank is ignored. It applies only to a plain kernel function, "
                              f"whose K is then approximated by a rank-r pivoted Cholesky factor.")
            self.mode = "low_rank"
        elif self.sparse_K: self.mode = self._select_sparse_mode(K)
        elif linalg_mode is not None: self.mode = linalg_mode
        else: self.mode = "Chol"
        self._refresh(rank_n_update=False)

    @property
    def options(self):
        return self.data.options

    @options.setter
    def options(self, value):
        self.data.options = value

    @property
    def preconditioner_options(self):
        return self.options.preconditioner

    @property
    def krylov_options(self):
        return self.options.krylov

    @property
    def logdet_options(self):
        return self.options.logdet

    @property
    def low_rank_options(self):
        return self.options.low_rank
    
    @property
    def x_data(self):
        return self.data.x_data

    @property
    def y_data(self):
        return self.data.y_data
    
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
    def compute_device(self):
        return self.data.compute_device

    @property
    def kronecker(self):
        return self.data.kronecker

    def mean_columns(self, m):
        return self.prior.mean_columns(m)
    
    ##################################################################
    def _select_sparse_mode(self, KV):
        """The solver for a sparse K + V: ``linalg_mode`` if given, else from N and the density."""
        Ksparsity = float(KV.nnz) / float(len(self.x_data) ** 2)
        if self.linalg_mode is not None: mode = self.linalg_mode
        elif len(self.x_data) < 50001 and Ksparsity < 0.0001: mode = "sparseLU"
        elif len(self.x_data) < 2001 and Ksparsity >= 0.0001: mode = "Chol"
        else: mode = "sparseMINRES"
        return mode

    ##################################################################
    ##############Sparse-preconditioner cache##########################
    ##################################################################
    _PRECONDITIONED_MODES = {"sparseMINRESpre", "sparseCGpre"}

    def _preconditioner_refresh_interval(self):
        """Hard cap on consecutive reuses. ``None``/absent means no cap.

        This used to be the *only* thing standing between a preconditioner and
        unlimited reuse, which is the wrong control: a fixed count knows nothing about
        whether the matrix has actually moved. Staleness is now decided by
        :py:meth:`_matrix_drift`, and this remains only as an optional belt-and-braces
        cap for callers who want one.
        """
        return self.preconditioner_options.refresh_interval

    def _preconditioner_signature(self):
        """The preconditioner settings the cached operator was built with (compared by equality)."""
        return self.preconditioner_options

    @staticmethod
    def matrix_fingerprint(KV):
        """Cheap O(nnz) summary of K+V, used to detect that it has moved.

        Trace and Frobenius norm together capture both a change of scale (signal
        variance, noise) and a change of shape (length scales redistributing mass off
        the diagonal). Both are one pass over the stored values -- the cost of a single
        matvec, negligible beside the solve this protects.
        """
        if KV is None:
            return None
        try:
            if issparse(KV):
                data = KV.data
                trace = float(KV.diagonal().sum())
                fro = float(np.sqrt(np.dot(data, data)))
                nnz = int(KV.nnz)
            else:
                arr = np.asarray(KV)
                trace = float(np.trace(arr))
                fro = float(np.linalg.norm(arr))
                nnz = int(arr.size)
            return (tuple(KV.shape), nnz, trace, fro)
        except Exception:  # pragma: no cover
            return None

    @staticmethod
    def _fingerprint_drift(old, new):
        """Relative distance between two fingerprints; ``inf`` when incomparable."""
        if old is None or new is None:
            return np.inf
        if old[0] != new[0]:
            return np.inf
        drift = 0.0
        for old_value, new_value in ((old[2], new[2]), (old[3], new[3])):
            scale = max(abs(old_value), abs(new_value), 1e-300)
            drift = max(drift, abs(new_value - old_value) / scale)
        return drift

    def _matrix_drift(self, KV):
        """How far K+V has moved since the cached state was built."""
        return self._fingerprint_drift(self.Preconditioner_fingerprint,
                                       self.matrix_fingerprint(KV))

    def _max_matrix_drift(self):
        """Relative change in K+V beyond which cached state is considered stale.

        The default is calibrated against how much benefit a preconditioner actually
        retains as the matrix moves away from the one it was built for. Measured on a
        truncated CG solve, as a percentage of the speed-up a freshly built
        preconditioner buys over none at all:

            drift  0.0007 -> 101%    drift  0.154 ->  88%
            drift  0.007  -> 100%    drift  0.268 ->  90%
            drift  0.035  -> 102%    drift  0.423 ->  71%
            drift  0.068  ->  96%    drift  0.595 ->  49%

        So the cached operator is essentially free of charge out to a drift of a few
        percent and only starts to fade beyond ~0.15. A threshold of 0.1 keeps nearly
        all of the benefit while refusing reuse once the operator has genuinely changed.

        In hyperparameter terms on a 300-point GP this admits steps of a few percent --
        comfortably covering MCMC proposals and local optimizer steps -- while a
        doubling of the hyperparameters drifts 0.58 and a tenfold change 0.92, both far
        outside. That is the intended split, and it is reached by measuring the operator
        rather than by asking which optimizer is running.

        Shared with the warm-start check, whose benefit falls off over a comparable
        range.
        """
        return float(self.preconditioner_options.max_matrix_drift)

    def _validated_warm_start(self, KV, x0, fingerprint=None):
        """Drop a warm start that was computed for a materially different K+V.

        The previous solution is only a good starting guess while the operator is
        essentially unchanged -- true between MCMC or local steps, emphatically not true
        between the jumps a global or Bayesian optimizer makes. Measured on a truncated
        CG solve, a warm start from nearby hyperparameters cuts the error 25x while one
        from distant hyperparameters is worse than starting cold, because the truncation
        leaves a residual that depends on where the previous evaluation happened to be.

        Deciding by drift rather than by which optimizer is running keeps the guess
        exactly when it helps, with no method-specific configuration.
        """
        if x0 is None:
            return None
        if self.Warm_start_fingerprint is None:
            return x0
        if fingerprint is None:
            fingerprint = self.matrix_fingerprint(KV)
        if self._fingerprint_drift(self.Warm_start_fingerprint, fingerprint) > self._max_matrix_drift():
            logger.debug("Warm start dropped: K+V drifted beyond the reuse threshold.")
            return None
        return x0

    def _record_evaluation(self, KV, x0):
        """Bookkeeping at the start of a training evaluation; returns the usable warm start.

        Measures how far K+V moved from the previous evaluation, once, and uses it twice:
        to drop a stale warm start, and to count how many evaluations in a row have
        stayed close (``Settled_steps``) -- the evidence :py:meth:`_training_preconditioner`
        needs before a new preconditioner is worth building.
        """
        fingerprint = self.matrix_fingerprint(KV)
        x0 = self._validated_warm_start(KV, x0, fingerprint)
        step = self._fingerprint_drift(self.Warm_start_fingerprint, fingerprint)
        self.Settled_steps = self.Settled_steps + 1 if step <= self._max_matrix_drift() else 0
        self.Warm_start_fingerprint = fingerprint
        return x0

    def _reset_sparse_preconditioner(self):
        self.Preconditioner_factor = None
        self.Preconditioner_operator = None
        self.Preconditioner_signature = None
        self.Preconditioner_KV_shape = None
        self.Preconditioner_fingerprint = None
        self.Preconditioner_reuse_counter = 0
        self.Last_preconditioner_error = None

    def _can_reuse_sparse_preconditioner(self, KV):
        if self._solver_mode() not in self._PRECONDITIONED_MODES:
            return False
        if self.Preconditioner_operator is None:
            return False
        if self.Preconditioner_KV_shape != KV.shape:
            return False
        if self.Preconditioner_signature != self._preconditioner_signature():
            return False
        interval = self._preconditioner_refresh_interval()
        if interval is not None and self.Preconditioner_reuse_counter >= interval - 1:
            return False
        # The decisive test: reuse only while K+V is still substantially the matrix the
        # preconditioner was built for. A counter cannot know this -- k steps of MCMC
        # barely move the operator, while one step of a global search can replace it.
        if self._matrix_drift(KV) > self._max_matrix_drift():
            logger.debug("Preconditioner refreshed: K+V drifted beyond the reuse threshold.")
            return False
        return True

    def _build_sparse_preconditioner_or_none(self, KV):
        """Construct a fresh preconditioner for ``KV``; ``None`` on failure (with warning)."""
        try:
            factor, operator = calculate_sparse_preconditioner(KV, options=self.options)
        except Exception as exc:
            self.Last_preconditioner_error = f"{type(exc).__name__}: {exc}"
            warnings.warn(
                f"Failed to build sparse preconditioner for mode {self._solver_mode()}; "
                f"falling back to unpreconditioned MINRES. "
                f"Reason: {self.Last_preconditioner_error}. "
                f"{sparse_preconditioner_failure_guidance(self.options)}"
            )
            logger.warning("Sparse preconditioner construction failed for {}: {}", self.mode, exc)
            return None, None
        return factor, operator

    def _get_or_refresh_preconditioner(self, KV, force_refresh=False):
        """Return a cached or freshly-built ``LinearOperator`` for ``KV``.

        Caching honors the drift test and ``options.preconditioner.refresh_interval``
        (default None, no cap), and validates the shape and the preconditioner settings.
        ``force_refresh=True`` bypasses reuse — used by ``set_KV`` after a state
        change so the new factorization isn't based on the old KV's preconditioner.
        Returns ``None`` if construction fails; the caller falls back to an
        unpreconditioned iterative solve.
        """
        if self._solver_mode() not in self._PRECONDITIONED_MODES:
            return None
        if not force_refresh and self._can_reuse_sparse_preconditioner(KV):
            return self._reuse_preconditioner()
        return self._build_preconditioner(KV)

    def _training_preconditioner(self, KV):
        """The preconditioner for one training evaluation, or ``None`` to solve with plain MINRES.

        A preconditioner only pays for its construction once it is reused: rebuilt for every
        evaluation, even a good one leaves CG slower than unpreconditioned MINRES. So a
        cached one is reused while it is valid (the drift test in
        :py:meth:`_can_reuse_sparse_preconditioner`), and a new one is built only when it is
        likely to be reused -- after ``options.preconditioner.settle_steps`` (default
        3) consecutive evaluations each stayed within the drift threshold of the previous
        one. Until then, during an MCMC burn-in or the jumps of a non-local method, the
        evaluation is solved without one. Under ``refresh_interval=1``, which
        :py:func:`sequential_linalg_state` imposes on every method but MCMC, a build could
        never be reused and so never happens.

        ``options.preconditioner.lazy=False`` restores building on every evaluation
        the cache cannot serve.
        """
        if self._can_reuse_sparse_preconditioner(KV):
            return self._reuse_preconditioner()
        if not self.preconditioner_options.lazy:
            return self._build_preconditioner(KV)
        settle_steps = self.preconditioner_options.settle_steps
        if self._preconditioner_refresh_interval() == 1:
            reason = "refresh interval 1, it could not be reused"
        elif self.Settled_steps < settle_steps:
            reason = f"K+V still moving: {self.Settled_steps}/{settle_steps} settled steps"
        else:
            return self._build_preconditioner(KV)
        # phrased like the construction and reuse lines so all three grep together
        logger.debug("{} preconditioner skipped ({}), solving with MINRES.",
                     self._preconditioner_type_name(), reason)
        return None

    def _preconditioner_type_name(self):
        return self.preconditioner_options.resolved_type

    def _reuse_preconditioner(self):
        self.Preconditioner_reuse_counter += 1
        # Say so explicitly: otherwise a reuse is indistinguishable in the log from a
        # build that never happened, and the missing construction time reads as a gap.
        # Phrased like the construction line in gp_lin_alg so both grep together.
        logger.debug("{} preconditioner reused ({} consecutive reuses), no construction cost.",
                     self._preconditioner_type_name(), self.Preconditioner_reuse_counter)
        return self.Preconditioner_operator

    def _build_failed_recently(self, KV):
        """Whether a build already failed for this K+V, or one within the drift threshold of it.

        A failed build is remembered like a successful one is cached: for the same settings
        and shape, a matrix that has barely moved will break the factorization the same way,
        and an incomplete factorization of a large K+V can take minutes to fail.
        """
        failure = self.Preconditioner_failure
        return (failure is not None and failure[1] == self._preconditioner_signature()
                and failure[2] == KV.shape
                and self._fingerprint_drift(failure[0], self.matrix_fingerprint(KV)) <= self._max_matrix_drift())

    def _build_preconditioner(self, KV):
        if self._build_failed_recently(KV):
            # phrased like the construction, reuse and skip lines so all of them grep together
            logger.debug("{} preconditioner skipped (a build failed for this K+V, or one within "
                         "the drift threshold), solving with MINRES.", self._preconditioner_type_name())
            error = self.Last_preconditioner_error
            self._reset_sparse_preconditioner()
            self.Last_preconditioner_error = error
            return None
        factor, operator = self._build_sparse_preconditioner_or_none(KV)
        if operator is None:
            error = self.Last_preconditioner_error
            self._reset_sparse_preconditioner()
            self.Last_preconditioner_error = error   # the reset would otherwise erase why it failed
            self.Preconditioner_failure = (self.matrix_fingerprint(KV), self._preconditioner_signature(), KV.shape)
            return None
        self.Preconditioner_factor = factor
        self.Preconditioner_operator = operator
        self.Preconditioner_signature = self._preconditioner_signature()
        self.Preconditioner_KV_shape = KV.shape
        self.Preconditioner_fingerprint = self.matrix_fingerprint(KV)
        self.Preconditioner_reuse_counter = 0
        self.Last_preconditioner_error = None
        self.Preconditioner_failure = None
        return operator

    ##################################################################
    #####################UPDATE THE OBJ STATE#########################
    ##################################################################
    def update_state_hyperparameters(self):
        """Hyperparameters changed: full KV recompute, then KVinvY."""
        logger.debug("Updating marginal density after hyperparameters were updated.")
        self._refresh(rank_n_update=False)

    def update_state_data(self, append):
        """Data changed: rank-n KV update if appending, full recompute otherwise, then KVinvY."""
        logger.debug("Updating marginal density after new data was %s.",
                     "appended" if append else "overwritten")
        self._refresh(rank_n_update=append)

    def _refresh(self, rank_n_update):
        """Refresh both the KV factorization (Chol_factor / KVinv / LU_factor / ...) and KVinvY.

        rank_n_update=True   reuse the current factorization (rank-n update via update_KV)
                             and warm-start the solve from the previous KVinvY.  Used after
                             appending data.
        rank_n_update=False  full recompute via set_KV with no warm-start.  Used after
                             hyperparameter changes or data overwrite.
        """
        K, V, m = self._get_KVm()
        if self.mode == "kronecker":
            # K is the list of factors and V one noise variance per input; K is never expanded
            self.kronecker_factor = self.kronecker_factorization(K, V)
        elif self.mode == "low_rank":
            # factors K itself and keeps V as a vector, so K + V is never formed; an append
            # refactors, at O(N r^2) as cheap as any update would be
            self.low_rank_factor = self.low_rank_factorization(K, V)
        elif self.mode == "sparse_plus_low_rank":
            # an append refactors too: the r solves with the new S + V are the update, warm-started
            # from the previous ones (zero-padded) as the sparse modes' KVinvY is; new hyperparameters
            # rebuild the cached preconditioner, as set_KV does, and an append may reuse it
            warm = self.Sparkle_solutions if rank_n_update else None
            factor = self.sparse_plus_low_rank_factorization(K, V, warm_start=warm, training=False,
                                                             force_refresh=not rank_n_update)
            self.sparse_plus_low_rank_factor = factor
            y_mean = self.y_data - self.mean_columns(m)
            self.KVinvY = factor.solve(y_mean, x0=None if warm is None else warm[1]).reshape(y_mean.shape)
            self.Sparkle_solutions = (factor.AinvU, factor.last_A_solution)
            self.logdet_KV = factor.logdet()
            return
        else:
            KV = self.addKV(K, V)
            logger.debug("K+V computed")
            if rank_n_update: self.update_KV(KV)
            else: self.set_KV(KV)
        logger.debug("KV factorization set")
        logger.debug("Solve in progress")
        y_mean = self.y_data - self.mean_columns(m)
        x0 = self.KVinvY if rank_n_update else None
        self.KVinvY = self.solve(y_mean, x0=x0).reshape(y_mean.shape)
        self.logdet_KV = self.logdet()

    def set_KV(self, KV):
        if self.mode == "Chol":
            if issparse(KV): KV = KV.toarray()
            self.Chol_factor = calculate_Chol_factor(KV, compute_device=self.compute_device, options=self.options)
        elif self.mode == "CholInv":
            if issparse(KV): KV = KV.toarray()
            self.Chol_factor = calculate_Chol_factor(KV, compute_device=self.compute_device, options=self.options)
            self.KVinv = calculate_inv_from_chol(self.Chol_factor, compute_device=self.compute_device, options=self.options)
        elif self.mode == "Inv":
            if issparse(KV): KV = KV.toarray()
            self.KV = KV
            self.KVinv = calculate_inv(KV, compute_device=self.compute_device, options=self.options)
        elif self.mode == "sparseMINRES":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
        elif self.mode == "sparseCG":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
        elif self.mode == "sparseLU":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV   # kept so that the factor, which does not pickle, can be rebuilt on load
            self.LU_factor = calculate_sparse_LU_factor(KV, options=self.options)
        elif self.mode == "sparseMINRESpre":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
            self._get_or_refresh_preconditioner(KV, force_refresh=True)
        elif self.mode == "sparseCGpre":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
            self._get_or_refresh_preconditioner(KV, force_refresh=True)
        elif self.mode == "sparseSolve":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
        elif callable(self.mode[0]):
            self.custom_obj = self.mode[0](KV)
        else:
            raise Exception(f"No Mode. Choose from: {self.allowed_modes}")

    def update_KV(self, KV):
        if self.mode == "Chol":
            if issparse(KV): KV = KV.toarray()
            if len(KV) <= len(self.Chol_factor):
                res = calculate_Chol_factor(KV, compute_device=self.compute_device, options=self.options)
            else:
                res = update_Chol_factor(self.Chol_factor, KV, compute_device="cpu", options=self.options)
            self.Chol_factor = res
        elif self.mode == "CholInv":
            if issparse(KV): KV = KV.toarray()
            if len(KV) <= len(self.Chol_factor):
                res = calculate_Chol_factor(KV, compute_device=self.compute_device, options=self.options)
            else:
                res = update_Chol_factor(self.Chol_factor, KV, compute_device="cpu", options=self.options)
            self.Chol_factor = res
            self.KVinv = calculate_inv_from_chol(self.Chol_factor, compute_device=self.compute_device, options=self.options)
        elif self.mode == "Inv":
            if issparse(KV): KV = KV.toarray()
            self.KV = KV
            if len(KV) <= len(self.KVinv):
                self.KVinv = calculate_inv(KV, compute_device=self.compute_device, options=self.options)
            else:
                self.KVinv = update_inv(self.KVinv, KV, self.compute_device, options=self.options)
        elif self.mode == "sparseMINRES":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
        elif self.mode == "sparseCG":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
        elif self.mode == "sparseLU":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV   # kept so that the factor, which does not pickle, can be rebuilt on load
            self.LU_factor = calculate_sparse_LU_factor(KV, options=self.options)
        elif self.mode == "sparseMINRESpre":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
            self._get_or_refresh_preconditioner(KV)
        elif self.mode == "sparseCGpre":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
            self._get_or_refresh_preconditioner(KV)
        elif self.mode == "sparseSolve":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            self.KV = KV
        elif callable(self.mode[0]):
            self.custom_obj = self.mode[0](KV)
        else:
            raise Exception(f"No Mode. Choose from: {self.allowed_modes}")

    def low_rank_factorization(self, K, V):
        """The ``"low_rank"`` factorization of K + V; K and the noise vector V kept apart."""
        return calculate_low_rank_factorization(K, V, self.low_rank_options.rank, options=self.options)

    def sparse_plus_low_rank_factorization(self, K, V, warm_start=None, training=True, force_refresh=False):
        """The SPARKLE factorization of K + V = (S + V) + U U^T: A = S + V in the sparse mode
        that ``linalg_mode`` or the size heuristic picks for it, and the Woodbury correction.

        A's iterative solves take the paths of the sparse modes: ``warm_start`` is the previous
        (A^-1 U, A^-1 y), and the preconditioner comes from the same cache -- the lazy training
        preconditioner when ``training``, else the state's, rebuilt when ``force_refresh``.
        One preconditioner serves all solves of the factorization, the posterior's included.
        K comes from a SparsePlusLowRankKernel, whose far field has the same factor on both sides.

        A kernel with ``operator=True`` gets the operator form instead (``_operator_operations``):
        nothing is solved here, and every later solve is one with K + V itself."""
        A = self.addKV(K.sparse, V)
        if K.operator:
            return SparsePlusLowRankOperatorFactorization(*self._operator_operations(A, K.low_rank.left),
                                                          K.low_rank.left)
        solve_A, logdet_A = self._sparse_operations(A, self._select_sparse_mode(A), training, force_refresh)
        return SparsePlusLowRankFactorization(solve_A, logdet_A, K.low_rank.left,
                                              x0=None if warm_start is None else warm_start[0])

    def _sparse_operations(self, A, mode, training=True, force_refresh=False):
        """(solve, logdet) for a sparse A in a given mode: solve(b, x0) -> A^-1 b, logdet() -> log|A|.
        The direct solvers ignore x0; the iterative ones start from it."""
        o, device = self.options, self.compute_device
        self.sparse_mode = mode
        if mode in ("Chol", "CholInv"):
            F = calculate_Chol_factor(A.toarray(), compute_device=device, options=o)
            return (lambda b, x0=None: calculate_Chol_solve(F, b, compute_device=device, options=o),
                    lambda: calculate_Chol_logdet(F, compute_device=device, options=o))
        if mode == "Inv":
            Ainv = calculate_inv(A.toarray(), compute_device=device, options=o)
            return lambda b, x0=None: Ainv @ b, lambda: calculate_logdet(A.toarray(), compute_device=device, options=o)
        if mode == "sparseLU":
            F = calculate_sparse_LU_factor(A, options=o)
            return lambda b, x0=None: calculate_LU_solve(F, b, options=o), lambda: calculate_LU_logdet(F, options=o)
        logdet = lambda: self._random_logdet(A)  # noqa: E731
        if mode == "sparseCG":
            return lambda b, x0=None: calculate_sparse_conj_grad(A, b, x0=x0, options=o, compute_device=device), logdet
        if mode == "sparseMINRES":
            return lambda b, x0=None: calculate_sparse_minres(A, b, x0=x0, options=o, compute_device=device), logdet
        if mode in self._PRECONDITIONED_MODES:
            # once per factorization, from the cache, as for KV in the sparse modes: CG only with
            # a preconditioner, MINRES without one (skipped by the lazy rule, or failed to build)
            M = self._training_preconditioner(A) if training else self._get_or_refresh_preconditioner(A, force_refresh)
            if mode == "sparseCGpre" and M is not None:
                return lambda b, x0=None: calculate_sparse_conj_grad(A, b, M=M, x0=x0, options=o,
                                                                     compute_device=device), logdet
            return lambda b, x0=None: calculate_sparse_minres(A, b, M=M, x0=x0, options=o, compute_device=device), logdet
        if mode == "sparseSolve":
            return lambda b, x0=None: calculate_sparse_solve(A, b, options=o), logdet
        if isinstance(mode, tuple) and len(mode) == 3 and all(callable(f) for f in mode):
            F = mode[0](A)
            return lambda b, x0=None: mode[1](F, b), lambda: mode[2](F)
        raise Exception(f"No mode: {mode}")

    #: the solvers of SPARKLE's operator mode, for K + V itself; the first is the default
    _OPERATOR_MODES = ("sparseCGpre", "sparseCG", "sparseMINRESpre", "sparseMINRES")
    #: right-hand sides per block CG run in operator mode, unless options.krylov.block_size says otherwise
    _OPERATOR_BLOCK_SIZE = 32
    #: options.preconditioner.type values that operator mode combines with the far field
    _OPERATOR_FACTOR_TYPES = ("ichol", "ichol0")

    def _check_operator_settings(self):
        """Operator mode has iterative solvers only and its own preconditioner: say what is ignored."""
        if self.linalg_mode is not None and self.linalg_mode not in self._OPERATOR_MODES:
            warnings.warn(f"A SparsePlusLowRankKernel with operator=True solves with K + V by an iterative "
                          f"method; linalg_mode={self.linalg_mode!r} is ignored in favor of "
                          f"{self._OPERATOR_MODES[0]!r}. Choose one of {', '.join(self._OPERATOR_MODES)}, or "
                          f"operator=False for a factorization of the sparse part.")
            self.linalg_mode = None
        chosen = self.preconditioner_options.type
        if chosen is not None and chosen not in self._OPERATOR_FACTOR_TYPES:
            warnings.warn(f"A SparsePlusLowRankKernel with operator=True has its own preconditioners, the far "
                          f"field plus the diagonal of the near field or, for options.preconditioner.type "
                          f"'ichol' or 'ichol0', plus that incomplete Cholesky factor of it; "
                          f"options.preconditioner.type={chosen!r} is ignored.")
        if chosen in self._OPERATOR_FACTOR_TYPES and self.compute_device == "gpu":
            warnings.warn(f"options.preconditioner.type={chosen!r} is applied on the CPU: the solves and the "
                          f"log-determinant of a SparsePlusLowRankKernel with operator=True run there, not "
                          f"on the GPU. The default preconditioner (type=None) runs on the GPU.")

    def _operator_preconditioner(self, A, U):
        """The preconditioner of K + V = A + U U^T in operator mode, a ``FactoredPreconditioner``
        that holds the far field exactly: Jacobi + low rank, or, for
        ``options.preconditioner.type`` ``"ichol"``/``"ichol0"``, incomplete Cholesky + low rank.

        Rebuilt for every K + V and not cached: the far field's part (r applications of the
        factor, an r x r eigendecomposition) has to follow U anyway. An incomplete Cholesky
        factorization that fails or breaks down gives Jacobi + low rank, with a warning, and
        is not attempted again while A stays within the drift threshold of that matrix (the
        memory of failed builds the sparse modes use)."""
        if self.preconditioner_options.type in self._OPERATOR_FACTOR_TYPES and not self._build_failed_recently(A):
            try:
                return ichol_low_rank_preconditioner(calculate_sparse_preconditioner(A, options=self.options)[0], U)
            except Exception as error:
                self.Last_preconditioner_error = f"{type(error).__name__}: {error}"
                self.Preconditioner_failure = (self.matrix_fingerprint(A), self._preconditioner_signature(), A.shape)
                warnings.warn(f"Failed to build the {self.preconditioner_options.type} + low-rank preconditioner; "
                              f"using the diagonal of the near field + low rank instead. "
                              f"Reason: {self.Last_preconditioner_error}.")
        return jacobi_low_rank_preconditioner(A.diagonal(), U)

    def _operator_operations(self, A, U):
        """(solve, logdet) for K + V = A + U U^T applied as an operator (SPARKLE, operator mode):
        solve(b, x0) -> (K + V)^-1 b by CG or MINRES, logdet() -> log|K + V|.

        The preconditioner P = diag(A) + U U^T holds the far field exactly, so the solver is
        left with the off-diagonal part of the near field; it is rebuilt here for every K + V,
        O(N r^2), and needs no cache. The log-determinant is log|P|, exact, plus the stochastic
        estimate of the rest, whatever the solver. With ``compute_device="gpu"`` both run on
        the GPUs; MINRES with the preconditioner stays on the CPU. With
        ``options.preconditioner.type`` ``"ichol"`` or ``"ichol0"``, P = L L^T + U U^T instead
        (``_operator_preconditioner``), which leaves the solver what the incomplete factor
        misses of the near field; applied on the CPU.

        Several right-hand sides -- the posterior's -- go through block CG, in blocks of
        ``options.krylov.block_size`` (32 when not set): the far field's products are dense,
        O(N r) per column, and a block turns them into one matrix product. Measured for 200
        columns at N = 20,000, rank 200: 108 s -> 12 s on the CPU, 4.4 s -> 1.3 s on two GPUs."""
        o, device = self.options, self.compute_device
        if not self.krylov_options.block:
            o = o.replace(krylov={"block": True,
                                  "block_size": self.krylov_options.block_size or self._OPERATOR_BLOCK_SIZE})
        mode = self._OPERATOR_MODES[0] if self.linalg_mode is None else self.linalg_mode
        self.sparse_mode = mode
        U = _dense(U)
        KV = sparse_plus_low_rank_operator(A, U)
        preconditioner = self._operator_preconditioner(A, U)
        M = preconditioner.solve if mode in self._PRECONDITIONED_MODES else None
        logdet = lambda: self._random_logdet(KV, preconditioner)  # noqa: E731
        if mode in ("sparseCGpre", "sparseCG"):
            return lambda b, x0=None: calculate_sparse_conj_grad(KV, b, x0=x0, M=M, options=o,
                                                                 compute_device=device), logdet
        return lambda b, x0=None: calculate_sparse_minres(KV, b, x0=x0, M=M, options=o, compute_device=device), logdet

    def _sparkle_evaluation(self, K, V, m, x0):
        """One SPARKLE training evaluation: (factor, KVinvY). ``x0`` from the likelihood only says
        whether warm starts are on (options.krylov.warm_start); the guesses themselves are the
        previous A^-1 U and A^-1 y, kept here, and go through the same drift check as the
        sparse modes' -- which also counts the settled steps the lazy preconditioner needs."""
        warm = self._record_evaluation(self.addKV(K.sparse, V), self.Sparkle_solutions if x0 is not None else None)
        factor = self.sparse_plus_low_rank_factorization(K, V, warm_start=warm, training=True)
        y_mean = self.y_data - self.mean_columns(m)
        KVinvY = factor.solve(y_mean, x0=None if warm is None else warm[1]).reshape(y_mean.shape)
        self.Sparkle_solutions = (factor.AinvU, factor.last_A_solution)
        return factor, KVinvY

    def _sparkle_factor(self):
        if self.sparse_plus_low_rank_factor is None:
            self.sparse_plus_low_rank_factor = self.sparse_plus_low_rank_factorization(self.K, self.V, training=False)
        return self.sparse_plus_low_rank_factor

    def _solver_mode(self):
        """The mode whose solver runs: A's sparse mode under SPARKLE, else the mode itself."""
        return self.sparse_mode if self.mode == "sparse_plus_low_rank" else self.mode

    def kronecker_factorization(self, K, V):
        """The ``"kronecker"`` factorization of K + V; K the list of factors, V the noise vector (one per input)."""
        return calculate_kronecker_factorization(K, V)

    def compute_new_KVinvY(self, KV, m, x0=None, K=None, V=None):
        """Recompute KVinvY for a given KV and m without updating state (used during training).

        ``x0`` (optional) is forwarded to iterative solvers as a warm-start; passing
        the previous iteration's KVinvY can substantially cut iteration counts when
        successive hyperparameters are close. In ``"low_rank"`` mode pass ``K`` and the noise
        vector ``V`` instead; ``KV`` may then be None. Kronecker mode likewise takes the factor
        list ``K`` and the noise ``V``.
        """
        if self.mode == "kronecker":
            return self.kronecker_factorization(K, V).solve(self.y_data - self.mean_columns(m))
        y_mean = self.y_data - self.mean_columns(m)
        if self.mode in ("low_rank", "sparse_plus_low_rank"):
            if K is None or V is None:
                raise ValueError(f"linalg_mode {self.mode!r} needs K and the noise vector V separately.")
            if self.mode == "sparse_plus_low_rank": return self._sparkle_evaluation(K, V, m, x0)[1]
            return self.low_rank_factorization(K, V).solve(y_mean).reshape(y_mean.shape)
        x0 = self._record_evaluation(KV, x0)
        if self.sparse_K:
            mode = self._select_sparse_mode(KV)
        else:
            mode = self.mode
        if mode in ("Chol", "CholInv"):
            if issparse(KV): KV = KV.toarray()
            Chol_factor = calculate_Chol_factor(KV, compute_device=self.compute_device, options=self.options)
            KVinvY = calculate_Chol_solve(Chol_factor, y_mean, compute_device=self.compute_device, options=self.options)
        elif mode == "Inv":
            if issparse(KV): KV = KV.toarray()
            KVinvY = calculate_inv(KV, compute_device=self.compute_device, options=self.options) @ y_mean
        elif mode == "sparseLU":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            LU_factor = calculate_sparse_LU_factor(KV, options=self.options)
            KVinvY = calculate_LU_solve(LU_factor, y_mean, options=self.options)
        elif mode == "sparseCG":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            KVinvY = calculate_sparse_conj_grad(KV, y_mean, x0=x0, options=self.options,
                                                compute_device=self.compute_device)
        elif mode == "sparseMINRES":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            KVinvY = calculate_sparse_minres(KV, y_mean, x0=x0, options=self.options,
                                             compute_device=self.compute_device)
        elif mode in self._PRECONDITIONED_MODES:
            KVinvY = self._preconditioned_training_solve(KV, y_mean, x0)
        elif mode == "sparseSolve":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            KVinvY = calculate_sparse_solve(KV, y_mean, options=self.options)
        elif callable(mode[0]) and callable(mode[1]):
            factor = mode[0](KV)
            KVinvY = mode[1](factor, y_mean)
        else:
            raise Exception(f"No mode: {mode}")
        return KVinvY.reshape(y_mean.shape)

    def _preconditioned_training_solve(self, KV, y_mean, x0):
        """Solve for one training evaluation in a preconditioned mode.

        CG only with a preconditioner; without one -- skipped by
        :py:meth:`_training_preconditioner` or failed to build -- both modes use MINRES,
        the unpreconditioned default, which is the faster choice there.
        """
        if not issparse(KV): KV = sparse.csr_matrix(KV)
        M = self._training_preconditioner(KV)
        if self.mode == "sparseCGpre" and M is not None:
            return calculate_sparse_conj_grad(KV, y_mean, M=M, x0=x0, options=self.options,
                                              compute_device=self.compute_device)
        return calculate_sparse_minres(KV, y_mean, M=M, x0=x0, options=self.options,
                                       compute_device=self.compute_device)

    def _random_logdet(self, KV, preconditioner=None):
        """Stochastic-Lanczos log-determinant, recording the estimator's own variance.

        The sparse modes estimate log|KV| from a finite number of Hutchinson probes, so
        the value is a random variable. Capturing its variance here is what lets a
        noise-aware consumer -- ``train(method='bo')`` -- treat the marginal likelihood
        as the noisy observation it actually is, instead of asking the user to supply a
        noise level by hand. ``None`` when the estimate is exact or unavailable, and with
        ``options.logdet.seed``: the same probes at every evaluation make the likelihood a
        deterministic function of the hyperparameters, whose error is a fixed offset surface
        and not noise (``last_logdet_info["variance"]`` still says how large).
        ``preconditioner`` (a ``FactoredPreconditioner``, operator mode) splits off its own
        log-determinant exactly and leaves the estimate the rest.
        """
        info = {}
        logdet = calculate_random_logdet(KV, self.compute_device, options=self.options, info_out=info,
                                         preconditioner=preconditioner)
        self.last_logdet_variance = None if self.logdet_options.seed is not None else info.get("variance", None)
        self.last_logdet_info = info
        return logdet

    def compute_new_KVlogdet_KVinvY(self, K, V, m, x0=None):
        """
        Compute KVinvY and log|KV| jointly in one factorization pass (used during training).
        No state is updated.

        ``x0`` (optional) is forwarded to iterative solvers as a warm-start.
        """
        if self.mode == "kronecker":   # exact and deterministic: the factors' eigendecompositions
            factor = self.kronecker_factorization(K, V)
            return factor.solve(self.y_data - self.mean_columns(m)), factor.logdet()
        if self.mode == "sparse_plus_low_rank":   # A's solver, plus Woodbury and the determinant lemma
            factor, KVinvY = self._sparkle_evaluation(K, V, m, x0)
            return KVinvY, factor.logdet()
        if self.mode == "low_rank":   # exact and deterministic: Woodbury and the determinant lemma
            factor = self.low_rank_factorization(K, V)
            y_mean = self.y_data - self.mean_columns(m)
            return factor.solve(y_mean).reshape(y_mean.shape), factor.logdet()
        KV = self.addKV(K, V)
        x0 = self._record_evaluation(KV, x0)
        y_mean = self.y_data - self.mean_columns(m)
        if self.sparse_K:
            mode = self._select_sparse_mode(KV)
        else:
            mode = self.mode
        if mode in ("Chol", "CholInv"):
            if issparse(KV): KV = KV.toarray()
            Chol_factor = calculate_Chol_factor(KV, compute_device=self.compute_device, options=self.options)
            KVinvY = calculate_Chol_solve(Chol_factor, y_mean, compute_device=self.compute_device, options=self.options)
            KVlogdet = calculate_Chol_logdet(Chol_factor, compute_device=self.compute_device, options=self.options)
        elif mode == "Inv":
            if issparse(KV): KV = KV.toarray()
            KVinvY = calculate_inv(KV, compute_device=self.compute_device, options=self.options) @ y_mean
            KVlogdet = calculate_logdet(KV, compute_device=self.compute_device, options=self.options)
        elif mode == "sparseLU":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            LU_factor = calculate_sparse_LU_factor(KV, options=self.options)
            KVinvY = calculate_LU_solve(LU_factor, y_mean, options=self.options)
            KVlogdet = calculate_LU_logdet(LU_factor, options=self.options)
        elif mode == "sparseCG":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            KVinvY = calculate_sparse_conj_grad(KV, y_mean, x0=x0, options=self.options,
                                                compute_device=self.compute_device)
            KVlogdet = self._random_logdet(KV)
        elif mode == "sparseMINRES":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            KVinvY = calculate_sparse_minres(KV, y_mean, x0=x0, options=self.options,
                                             compute_device=self.compute_device)
            KVlogdet = self._random_logdet(KV)
        elif mode in self._PRECONDITIONED_MODES:
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            KVinvY = self._preconditioned_training_solve(KV, y_mean, x0)
            KVlogdet = self._random_logdet(KV)
        elif mode == "sparseSolve":
            if not issparse(KV): KV = sparse.csr_matrix(KV)
            KVinvY = calculate_sparse_solve(KV, y_mean, options=self.options)
            KVlogdet = self._random_logdet(KV)
        elif callable(mode[0]) and callable(mode[1]) and callable(mode[2]):
            factor = mode[0](KV)
            KVinvY = mode[1](factor, y_mean)
            KVlogdet = mode[2](factor)
        else:
            raise Exception(f"No mode: {mode}")
        return KVinvY.reshape(y_mean.shape), KVlogdet

    ##################################################################
    ##################################################################
    ##################################################################
    def _get_KVm(self):
        return self.K, self.V, self.m

    @staticmethod
    def addKV(K, V):
        """K + diag(V): the noise variances ``V``, a vector, added to the diagonal of K, which
        is dense or (gp2Scale) sparse. gpNova has no matrix noise; see ``GPlikelihood``."""
        assert np.ndim(K) == 2 and K.shape[0] == K.shape[1], "K must be a square matrix"
        if not (issparse(K) or isinstance(K, np.ndarray)):
            raise Exception(f"K+V not possible with K of type {type(K).__name__}: "
                            "K must be a np.ndarray or a scipy sparse matrix")
        assert isinstance(V, np.ndarray) and V.shape == (K.shape[0],), \
            "V must be the noise variances, a vector with one entry per row of K"
        KV = K.copy()
        if issparse(K):
            KV.setdiag(K.diagonal() + V)
        else:
            np.fill_diagonal(KV, np.diag(K) + V)
        return KV

    def solve(self, b, x0=None):
        # x0 shape normalization (zero-pad / column-broadcast) is handled inside
        # the sparse iterative solvers in gp_lin_alg, so no shaping is needed here.
        if self.mode == "kronecker":
            return self.kronecker_factor.solve(b)
        if self.mode == "low_rank":
            return self.low_rank_factor.solve(b)
        if self.mode == "sparse_plus_low_rank":
            return self._sparkle_factor().solve(b)
        if self.mode == "Chol":
            return calculate_Chol_solve(self.Chol_factor, b, compute_device=self.compute_device, options=self.options)
        elif self.mode == "CholInv":
            # CholInv mode pre-computes and caches the explicit inverse in set_KV/update_KV;
            # using it here turns every downstream solve (posterior mean, covariance, gradients,
            # state-update KVinvY) into a single GEMM/GEMV instead of two triangular solves.
            return self.KVinv @ b
        elif self.mode == "Inv":
            return self.KVinv @ b
        elif self.mode == "sparseCG":
            return calculate_sparse_conj_grad(self.KV, b, x0=x0, options=self.options,
                                              compute_device=self.compute_device)
        elif self.mode == "sparseMINRES":
            return calculate_sparse_minres(self.KV, b, x0=x0, options=self.options,
                                           compute_device=self.compute_device)
        elif self.mode == "sparseLU":
            return calculate_LU_solve(self.LU_factor, b, options=self.options)
        elif self.mode == "sparseMINRESpre":
            M = self._get_or_refresh_preconditioner(self.KV)
            return calculate_sparse_minres(self.KV, b, M=M, x0=x0, options=self.options,
                                           compute_device=self.compute_device)
        elif self.mode == "sparseCGpre":
            M = self._get_or_refresh_preconditioner(self.KV)
            if M is None:   # the build failed: unpreconditioned MINRES, as in training
                return calculate_sparse_minres(self.KV, b, x0=x0, options=self.options,
                                               compute_device=self.compute_device)
            return calculate_sparse_conj_grad(self.KV, b, M=M, x0=x0, options=self.options,
                                              compute_device=self.compute_device)
        elif self.mode == "sparseSolve":
            return calculate_sparse_solve(self.KV, b, options=self.options)
        elif callable(self.mode[1]):
            return self.mode[1](self.custom_obj, b)
        else:
            raise Exception(f"No Mode. Choose from: {self.allowed_modes}")

    def logdet(self):
        """
        Compute log|KV| in the current mode without updating state. Used during training for the log-likelihood.
        """
        if self.mode == "kronecker": return self.kronecker_factor.logdet()
        if self.mode == "low_rank": return self.low_rank_factor.logdet()
        if self.mode == "sparse_plus_low_rank": return self._sparkle_factor().logdet()
        if self.mode == "Chol": return calculate_Chol_logdet(self.Chol_factor, compute_device=self.compute_device, options=self.options)
        elif self.mode == "CholInv": return calculate_Chol_logdet(self.Chol_factor, compute_device=self.compute_device, options=self.options)
        elif self.mode == "sparseLU": return calculate_LU_logdet(self.LU_factor, options=self.options)
        elif self.mode == "Inv": return calculate_logdet(self.KV, options=self.options)
        elif self.mode == "sparseCG": return self._random_logdet(self.KV)
        elif self.mode == "sparseMINRES": return self._random_logdet(self.KV)
        elif self.mode == "sparseMINRESpre": return self._random_logdet(self.KV)
        elif self.mode == "sparseCGpre": return self._random_logdet(self.KV)
        elif self.mode == "sparseSolve": return self._random_logdet(self.KV)
        elif callable(self.mode[2]): return self.mode[2](self.custom_obj)
        else: raise Exception(f"No Mode. Choose from: {self.allowed_modes}")

    def __getstate__(self):
        state = dict(
            mode=self.mode,
            linalg_mode=self.linalg_mode,
            data=self.data,
            prior=self.prior,
            likelihood=self.likelihood,
            KVinv=self.KVinv,
            KV=self.KV,
            Chol_factor=self.Chol_factor,
            # scipy's SuperLU does not pickle; __setstate__ refactors self.KV instead
            LU_factor=None,
            KVinvY=self.KVinvY,
            cached_solve=self.cached_solve,
            cached_precond=self.cached_precond,
            # Preconditioner factor/operator are not picklable in the general
            # case (LinearOperator closures, spilu factors); the next call will
            # rebuild from KV via the cache helpers.
            Preconditioner_factor=None,
            Preconditioner_operator=None,
            Preconditioner_signature=self.Preconditioner_signature,
            Preconditioner_KV_shape=self.Preconditioner_KV_shape,
            Preconditioner_reuse_counter=self.Preconditioner_reuse_counter,
            Last_preconditioner_error=self.Last_preconditioner_error,
            Preconditioner_failure=self.Preconditioner_failure,
            low_rank_factor=self.low_rank_factor,
            sparse_plus_low_rank_factor=None,  # solver closures do not pickle; rebuilt on first use
            sparse_plus_low_rank_K=self.sparse_plus_low_rank_K,
            sparse_mode=self.sparse_mode,
            Sparkle_solutions=None,  # N x (r + outputs); only warm starts
            factor_kernel=self.factor_kernel,
            sparse_K=self.sparse_K,
            kronecker_factor=self.kronecker_factor,
            custom_obj=self.custom_obj,
            allowed_modes=self.allowed_modes,
            last_logdet_variance=self.last_logdet_variance,
            last_logdet_info=self.last_logdet_info,
            Preconditioner_fingerprint=self.Preconditioner_fingerprint,
            Warm_start_fingerprint=self.Warm_start_fingerprint,
            Settled_steps=self.Settled_steps,
            logdet_KV=self.logdet_KV
        )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if self.mode == "sparseLU" and self.KV is not None:
            self.LU_factor = calculate_sparse_LU_factor(self.KV, options=self.options)
        # Defensive defaults for unpickling older saved states.
        for attr, default in (
            ("Preconditioner_factor", None),
            ("Preconditioner_operator", None),
            ("Preconditioner_signature", None),
            ("Preconditioner_KV_shape", None),
            ("Preconditioner_reuse_counter", 0),
            ("Last_preconditioner_error", None),
            ("Preconditioner_failure", None),
            ("low_rank_factor", None),
            ("kronecker_factor", None),
            ("Preconditioner_fingerprint", None),
            ("Warm_start_fingerprint", None),
            ("Settled_steps", 0),
        ):
            if attr not in self.__dict__:
                setattr(self, attr, default)
