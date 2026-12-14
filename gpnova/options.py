"""Typed settings for :py:class:`gpnova.GP`.

gpNova's own settings are grouped into frozen dataclasses, one per subsystem, collected in
:py:class:`GPOptions` and passed as ``GP(..., options=...)``:

=====================  =====================================================================
``logdet``             :py:class:`LogdetOptions`: the stochastic log-determinant (gp2Scale)
``krylov``             :py:class:`KrylovOptions`: the iterative sparse solvers (CG, MINRES)
``preconditioner``     :py:class:`PreconditionerOptions`: the sparse preconditioners
``low_rank``           :py:class:`LowRankOptions`: ``linalg_mode="low_rank_<r>"``
``kronecker``          :py:class:`KroneckerOptions`: ``multi_task_mode="kronecker"``
``gpu``                :py:class:`GPUOptions`: the GPU backend and per-operation devices
=====================  =====================================================================

``options`` is a :py:class:`GPOptions` or the same structure as a nested dict::

    GP(x, y, options=GPOptions(preconditioner=PreconditionerOptions(type="amg")))
    GP(x, y, options={"preconditioner": {"type": "amg"}})

Either way, an unknown group or field raises (a ``TypeError`` from the dataclass, a
``ValueError`` naming the known fields from the dict form), and values are checked when
the options are built, not when they are first used. They replace the settings that
used to be keys of ``GP(..., args=...)``; ``args`` is now only user data for the kernel,
mean and noise callables, and a former settings key in it raises.

The dataclasses are frozen. Derive a variant with :py:func:`dataclasses.replace`.
"""
import dataclasses
import difflib
import importlib.util
import numbers
from dataclasses import dataclass, field
from typing import Any, Optional, Union

__all__ = ["GPOptions", "LogdetOptions", "KrylovOptions", "PreconditionerOptions",
           "LowRankOptions", "KroneckerOptions", "GPUOptions", "check_user_args"]


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _is_int(value):
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _positive_int(owner, name, value, allow_none=False):
    if value is None and allow_none:
        return
    _require(_is_int(value) and value >= 1,
             f"{owner}.{name} must be a positive integer{' or None' if allow_none else ''}, got {value!r}.")


def _non_negative_int(owner, name, value):
    _require(_is_int(value) and value >= 0, f"{owner}.{name} must be a non-negative integer, got {value!r}.")


def _positive_number(owner, name, value, allow_none=False):
    if value is None and allow_none:
        return
    _require(_is_number(value) and value > 0,
             f"{owner}.{name} must be a positive number{' or None' if allow_none else ''}, got {value!r}.")


def _non_negative_number(owner, name, value):
    _require(_is_number(value) and value >= 0, f"{owner}.{name} must be a non-negative number, got {value!r}.")


def _boolean(owner, name, value):
    _require(isinstance(value, bool), f"{owner}.{name} must be True or False, got {value!r}.")


_DEVICES = ("cpu", "gpu")


@dataclass(frozen=True)
class LogdetOptions:
    """Stochastic-Lanczos log-determinant of a sparse K + V, for the iterative sparse modes.

    Attributes
    ----------
    lanczos_degree : int
        Lanczos steps per probe. Default 50: at 20 the quadrature's bias was several probe
        standard deviations in every case measured at N = 20,000, at 50 within one, and 100
        bought nothing more at twice the cost (roadmap 3.2.10).
    error_rtol : float or None
        Target error relative to ``|log|K+V||``. Sampling stops once it is reached or at
        ``max_num_samples``. The log marginal likelihood contains -1/2 log|K+V|, so 0.01
        means a likelihood error of about 0.005 * ``|log|K+V||``. None (the default) means
        0.01 unless ``error_atol`` is given.
    error_atol : float or None
        Target absolute error of log|K+V|. Given alone, it replaces the relative default;
        with both given, the looser of the two applies. Default None.
    min_num_samples, max_num_samples : int
        Fewest and most Hutchinson probes (defaults 10 and 5000). The probe count is the
        fidelity dial of this estimator: its variance falls as 1/t while its cost grows as
        t. ``train(method='bo')`` reads the variance achieved as its observation noise.
    jacobi : bool
        Jacobi-scale K+V before the estimate: imate estimates log|A| for A = D^-1/2 (K+V) D^-1/2,
        D = diag(K+V), whose diagonal is one, and the exact sum(log D) is added back. The
        identity is exact; what changes is the Lanczos quadrature's systematic error, which
        grows with the spread of the diagonal (heteroscedastic noise, a signal variance that
        varies over the inputs) and is not in the estimator's reported variance. Costs one
        array of K+V's values and O(nnz). Default True.
    estimator : str or None
        Whose implementation: ``"imate"`` (the imate package) or ``"gpnova"`` (gpNova's own,
        which also runs on the GPU engine and takes a ``seed``). None (the default) means
        imate for a stored K + V, unless a ``seed`` is given; where K + V is applied as an
        operator, never stored, it is always gpNova's.
    seed : int or None
        A seed for the probes of gpNova's estimator: every evaluation then uses the same
        probes (common random numbers) and exactly ``min_num_samples`` of them, so the
        log-determinant is a deterministic, smooth function of the hyperparameters. Its
        error stays, but nearly the same at nearby hyperparameters, so differences are far
        more accurate than values (measured, N = 4000, 10 probes, a 1% length-scale step:
        0.28 against 33 with fresh probes). The stopping rule is off: it would change the
        probe count between evaluations and make the objective jump. Probe i is drawn from
        its own generator, so the result does not depend on threads or devices. The
        likelihood then counts as exact, like a factorization's: ``train(method='bo')``
        gets no observation noise from it, and ``accept_only_if_improved`` compares without
        a tolerance. Default None: fresh probes at every evaluation.
    verbose, print_info : bool
        imate's own progress output, and its info dict in the debug log. Default False.
    """
    lanczos_degree: int = 50
    error_rtol: Optional[float] = None
    error_atol: Optional[float] = None
    min_num_samples: int = 10
    max_num_samples: int = 5000
    jacobi: bool = True
    estimator: Optional[str] = None
    seed: Optional[int] = None
    verbose: bool = False
    print_info: bool = False

    def __post_init__(self):
        owner = "LogdetOptions"
        _require(self.estimator in (None, "imate", "gpnova"),
                 f"{owner}.estimator must be 'imate', 'gpnova' or None, got {self.estimator!r}.")
        _require(self.seed is None or (_is_int(self.seed) and self.seed >= 0),
                 f"{owner}.seed must be a non-negative integer or None, got {self.seed!r}.")
        _require(self.seed is None or self.estimator != "imate",
                 f"{owner}.seed needs gpNova's estimator (imate is not reproducible with a seed on several "
                 f"threads): leave estimator at None or set it to 'gpnova'.")
        _positive_int(owner, "lanczos_degree", self.lanczos_degree)
        _positive_number(owner, "error_rtol", self.error_rtol, allow_none=True)
        _positive_number(owner, "error_atol", self.error_atol, allow_none=True)
        _positive_int(owner, "min_num_samples", self.min_num_samples)
        _positive_int(owner, "max_num_samples", self.max_num_samples)
        _require(self.max_num_samples >= self.min_num_samples,
                 f"{owner}.max_num_samples ({self.max_num_samples}) must be at least "
                 f"min_num_samples ({self.min_num_samples}).")
        _boolean(owner, "jacobi", self.jacobi)
        _boolean(owner, "verbose", self.verbose)
        _boolean(owner, "print_info", self.print_info)

    @property
    def resolved_estimator(self):
        """The estimator for a stored K + V: ``estimator``, or, when it is None, imate without a seed."""
        if self.estimator is not None: return self.estimator
        return "imate" if self.seed is None else "gpnova"


@dataclass(frozen=True)
class KrylovOptions:
    """Iterative sparse solvers: ``sparseCG``, ``sparseMINRES`` and their ``*pre`` variants.

    Attributes
    ----------
    cg_tol, minres_tol : float
        Relative residual tolerances, ``||b - (K+V) x|| / ||b||``. Default 1e-5 each.
        MINRES's own stopping test is looser (relative to ``||K+V|| ||x||``), so it
        restarts until the relative residual is within ``minres_tol``.
    cg_maxiter : int, None or "auto"
        CG iteration cap. ``"auto"`` (the default) is 5000 for plain CG and 500 with a
        preconditioner (a working one converges in tens of iterations); None is scipy's
        default (10 N). A CG solve that does not converge within it, or produces a
        non-finite iterate (a broken preconditioner), is redone with unpreconditioned
        MINRES, with a warning.
    minres_maxiter : int or None
        MINRES iteration cap, per run (see ``minres_tol``). None (the default) is scipy's
        default.
    block : bool
        Solve several right-hand sides with block CG instead of one by one. Default False.
    block_size : int or None
        Right-hand sides per block-CG block. None (the default) is all of them.
    warm_start : bool
        Feed the previous training evaluation's ``KVinvY`` as ``x0`` to the next solve.
        Default False. Honored only for ``train(method='mcmc')``, whose steps are small
        enough for the previous solution to be a good guess, and only while K+V has not
        drifted (see :py:attr:`PreconditionerOptions.max_matrix_drift`): a warm start from
        distant hyperparameters is worse than a cold one, and on a truncated solve it
        leaves an error that depends on which hyperparameters ran before it.
    """
    cg_tol: float = 1e-5
    minres_tol: float = 1e-5
    cg_maxiter: Union[int, None, str] = "auto"
    minres_maxiter: Optional[int] = None
    block: bool = False
    block_size: Optional[int] = None
    warm_start: bool = False

    def __post_init__(self):
        owner = "KrylovOptions"
        _positive_number(owner, "cg_tol", self.cg_tol)
        _positive_number(owner, "minres_tol", self.minres_tol)
        if self.cg_maxiter != "auto":
            _positive_int(owner, "cg_maxiter", self.cg_maxiter, allow_none=True)
        _positive_int(owner, "minres_maxiter", self.minres_maxiter, allow_none=True)
        _boolean(owner, "block", self.block)
        _positive_int(owner, "block_size", self.block_size, allow_none=True)
        _boolean(owner, "warm_start", self.warm_start)


#: canonical sparse preconditioner names and the aliases accepted for them
PRECONDITIONER_TYPES = {
    "ilu": "ilu",
    "ic": "ichol",
    "ichol": "ichol",
    "incomplete_cholesky": "ichol",
    "ichol0": "ichol0",
    "native_ic": "native_incomplete_cholesky",
    "native_ichol": "native_incomplete_cholesky",
    "legacy_ic": "native_incomplete_cholesky",
    "legacy_ichol": "native_incomplete_cholesky",
    "native_incomplete_cholesky": "native_incomplete_cholesky",
    "legacy_incomplete_cholesky": "native_incomplete_cholesky",
    "block_jacobi": "block_jacobi",
    "blockjacobi": "block_jacobi",
    "schwarz": "additive_schwarz",
    "additive_schwarz": "additive_schwarz",
    "amg": "amg",
}


def normalize_preconditioner_type(preconditioner_type):
    """Resolve a preconditioner name or alias to its canonical name; ``ValueError`` if unknown."""
    name = str(preconditioner_type).lower()
    if name not in PRECONDITIONER_TYPES:
        raise ValueError(
            f"Unknown sparse preconditioner type {name!r}. Expected one of "
            f"{sorted(PRECONDITIONER_TYPES)}.")
    return PRECONDITIONER_TYPES[name]


@dataclass(frozen=True)
class PreconditionerOptions:
    """Sparse preconditioners for ``sparseCGpre`` and ``sparseMINRESpre``.

    Attributes
    ----------
    type : str or None
        ``"ilu"``; ``"ichol"`` (aliases ``"ic"``, ``"incomplete_cholesky"``) and ``"ichol0"``,
        both requiring the optional ``ilupp`` package; ``"native_incomplete_cholesky"``
        (aliases ``"native_ic"``, ``"native_ichol"``, ``"legacy_ic"``, ``"legacy_ichol"``,
        ``"legacy_incomplete_cholesky"``), a slow pure-Python IC(0); ``"block_jacobi"``;
        ``"additive_schwarz"`` (alias ``"schwarz"``); ``"amg"``, requiring pyamg. Aliases
        are resolved to the canonical name. None (the default) means ``"ichol"`` when ilupp
        is installed and ``"ilu"`` otherwise, unless ``linalg_mode="sparseCGpre_<type>"`` or
        ``"sparseMINRESpre_<type>"`` names one. Measured on a 2-D Wendland K + V, N = 20,000
        with 98 entries per row: ``"ichol"`` builds in 0.4 s and CG takes 5 iterations,
        ``"ilu"`` builds in 5.3 s for 2 iterations, and the gap widens with N and density.
        For a :py:class:`SparsePlusLowRankKernel <gpnova.kernels.SparsePlusLowRankKernel>` with
        ``operator=True`` only ``"ichol"`` and ``"ichol0"`` apply, combined with the far field
        (see there); None then means the diagonal of the near field combined with it.
    max_matrix_drift : float
        Relative change in K+V, measured by trace and Frobenius norm, beyond which the
        cached preconditioner and any warm start are stale and rebuilt. Default 0.1. This,
        rather than a count of reuses, decides reuse: a count cannot tell many tiny MCMC
        steps from one jump across the domain.
    refresh_interval : int or None
        Optional hard cap on consecutive reuses, on top of the drift test. Default None
        (no cap). Building after a hyperparameter or data change always refreshes.
    lazy : bool
        During training, build a new preconditioner only when it is likely to be reused
        (see ``settle_steps``), and otherwise solve that evaluation with plain MINRES.
        Rebuilt for every evaluation, even a good preconditioner is slower than MINRES
        without one. False builds whenever the cached one is stale. Default True.
    settle_steps : int
        Consecutive training evaluations, each within ``max_matrix_drift`` of the previous
        one, required before a new preconditioner is built. Default 3.
    shift, shift_growth, shift_attempts : float, float, int
        Diagonal-shift retries (defaults 0.0, 10.0, 5) when a local factorization meets a
        non-positive pivot: ``"ichol"``, ``"ichol0"``, the native IC(0), ``"block_jacobi"``
        and ``"additive_schwarz"``.
    block_size : int
        Block size of the ``"block_jacobi"`` and ``"additive_schwarz"`` partitions. Default 64.
    schwarz_overlap : int
        Overlap layers of ``"additive_schwarz"``. Default 1.
    ilu_drop_tol, ilu_fill_factor : float
        Passed to :py:func:`scipy.sparse.linalg.spilu` (defaults 1e-8 and 10). Together they
        trade memory against solve time.
    ilu_drop_rule, ilu_permc_spec, ilu_diag_pivot_thresh : optional
        Passed to ``spilu`` when given. Default None (scipy's defaults).
    ichol_fill_in, ichol_threshold : int, float
        Passed to ilupp's thresholded IC for ``"ichol"`` (defaults 16 and 1e-4).
    amg_max_levels, amg_max_coarse : int
        Passed to :py:func:`pyamg.smoothed_aggregation_solver` (defaults 10 and 500).
    amg_strength, amg_symmetry, amg_presmoother, amg_postsmoother : optional
        Passed to ``smoothed_aggregation_solver`` when given. Default None (pyamg's defaults).
    amg_cycle : str
        The multigrid cycle, ``"V"`` (default), ``"W"``, ``"F"`` or ``"AMLI"``.
    """
    type: Optional[str] = None
    max_matrix_drift: float = 0.1
    refresh_interval: Optional[int] = None
    lazy: bool = True
    settle_steps: int = 3
    shift: float = 0.0
    shift_growth: float = 10.0
    shift_attempts: int = 5
    block_size: int = 64
    schwarz_overlap: int = 1
    ilu_drop_tol: float = 1e-8
    ilu_fill_factor: float = 10
    ilu_drop_rule: Optional[str] = None
    ilu_permc_spec: Optional[str] = None
    ilu_diag_pivot_thresh: Optional[float] = None
    ichol_fill_in: int = 16
    ichol_threshold: float = 1e-4
    amg_max_levels: int = 10
    amg_max_coarse: int = 500
    amg_strength: Any = None
    amg_symmetry: Optional[str] = None
    amg_presmoother: Any = None
    amg_postsmoother: Any = None
    amg_cycle: str = "V"

    def __post_init__(self):
        owner = "PreconditionerOptions"
        if self.type is not None:
            object.__setattr__(self, "type", normalize_preconditioner_type(self.type))
        _positive_number(owner, "max_matrix_drift", self.max_matrix_drift)
        _positive_int(owner, "refresh_interval", self.refresh_interval, allow_none=True)
        _boolean(owner, "lazy", self.lazy)
        _positive_int(owner, "settle_steps", self.settle_steps)
        _non_negative_number(owner, "shift", self.shift)
        _positive_number(owner, "shift_growth", self.shift_growth)
        _positive_int(owner, "shift_attempts", self.shift_attempts)
        _positive_int(owner, "block_size", self.block_size)
        _non_negative_int(owner, "schwarz_overlap", self.schwarz_overlap)
        _non_negative_number(owner, "ilu_drop_tol", self.ilu_drop_tol)
        _positive_number(owner, "ilu_fill_factor", self.ilu_fill_factor)
        _non_negative_int(owner, "ichol_fill_in", self.ichol_fill_in)
        _non_negative_number(owner, "ichol_threshold", self.ichol_threshold)
        _positive_int(owner, "amg_max_levels", self.amg_max_levels)
        _positive_int(owner, "amg_max_coarse", self.amg_max_coarse)
        _require(self.amg_cycle in ("V", "W", "F", "AMLI"),
                 f"{owner}.amg_cycle must be 'V', 'W', 'F' or 'AMLI', got {self.amg_cycle!r}.")

    @property
    def resolved_type(self):
        """The preconditioner actually built: ``type``, or the default when it is None,
        ``"ichol"`` if ilupp is installed and ``"ilu"`` otherwise."""
        if self.type is not None: return self.type
        return "ichol" if importlib.util.find_spec("ilupp") is not None else "ilu"


@dataclass(frozen=True)
class LowRankOptions:
    """``linalg_mode="low_rank_<r>"``: a rank-r pivoted Cholesky of K.

    Attributes
    ----------
    rank : int or None
        The rank r. Set by ``linalg_mode="low_rank_<r>"``; required for ``"low_rank"``. Not
        for a :py:class:`LowRankKernel <gpnova.kernels.LowRankKernel>`, whose rank is the
        number of its basis functions: a rank given there is ignored with a warning.
    residual_tol : float
        Warn when the rank-r factor leaves out more than this fraction of trace(K).
        Default 1e-8.
    tol : float
        The factorization stops early, exactly, once the remaining diagonal is below this
        fraction of max(diag(K)). Default 1e-12.
    """
    rank: Optional[int] = None
    residual_tol: float = 1e-8
    tol: float = 1e-12

    def __post_init__(self):
        owner = "LowRankOptions"
        _positive_int(owner, "rank", self.rank, allow_none=True)
        _non_negative_number(owner, "residual_tol", self.residual_tol)
        _non_negative_number(owner, "tol", self.tol)


@dataclass(frozen=True)
class KroneckerOptions:
    """``multi_task_mode="kronecker"``: its default coregionalization kernel.

    Attributes
    ----------
    coregionalization_rank : int
        The rank of :py:class:`gpnova.kernels.CoregionalizationKernel`. Default 1.
    coregionalization_max_outputs : int
        Up to this many outputs the default kernel is the coregionalization kernel; above
        it, a Matern kernel on the flat output index. Default 500.
    """
    coregionalization_rank: int = 1
    coregionalization_max_outputs: int = 500

    def __post_init__(self):
        owner = "KroneckerOptions"
        _positive_int(owner, "coregionalization_rank", self.coregionalization_rank)
        _positive_int(owner, "coregionalization_max_outputs", self.coregionalization_max_outputs)


@dataclass(frozen=True)
class GPUOptions:
    """The GPU backend (``compute_device="gpu"``) and per-operation devices.

    Attributes
    ----------
    engine : str or None
        ``"torch"`` (or ``"pytorch"``) or ``"cupy"``. None (the default) is the first one
        available. An unsatisfiable request warns and computes on the CPU.
    device : str or None
        A torch device, e.g. ``"cuda:1"`` or ``"mps"``. Default None.
    device_index : int or None
        The CUDA device index when ``device`` is not given. Default None: the current one
        for the dense linear algebra and the kernels; every CUDA device for the iterative
        solves and gpNova's log-determinant, which give each device a share of the right-hand
        sides or probes and its own copy of K + V. Name a device to use only that one.
    chol_factor_device, chol_solve_device, chol_logdet_device : str or None
        ``"cpu"`` or ``"gpu"`` for the dense Cholesky factorization, solve and
        log-determinant, overriding ``compute_device`` for that operation. Default None.

    The engine serves the dense linear algebra, the GPU Wendland kernels, the iterative
    solves (MINRES, conjugate gradients) and gpNova's own stochastic log-determinant
    (``options.logdet.estimator``). imate's has its own CUDA backend and follows
    ``compute_device`` alone.
    """
    engine: Optional[str] = None
    device: Optional[str] = None
    device_index: Optional[int] = None
    chol_factor_device: Optional[str] = None
    chol_solve_device: Optional[str] = None
    chol_logdet_device: Optional[str] = None

    def __post_init__(self):
        owner = "GPUOptions"
        _require(self.engine is None or isinstance(self.engine, str),
                 f"{owner}.engine must be a string or None, got {self.engine!r}.")
        _require(self.device is None or isinstance(self.device, str),
                 f"{owner}.device must be a string or None, got {self.device!r}.")
        if self.device_index is not None:
            _non_negative_int(owner, "device_index", self.device_index)
        for name in ("chol_factor_device", "chol_solve_device", "chol_logdet_device"):
            value = getattr(self, name)
            _require(value is None or value in _DEVICES,
                     f"{owner}.{name} must be 'cpu', 'gpu' or None, got {value!r}.")


def _from_mapping(cls, values, where):
    """Build ``cls`` from a dict, with an error naming the known fields for an unknown one."""
    if not isinstance(values, dict):
        raise TypeError(f"{where} must be a {cls.__name__} or a dict, got {type(values).__name__}.")
    known = [f.name for f in dataclasses.fields(cls)]
    for key in values:
        if key not in known:
            close = difflib.get_close_matches(str(key), known, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(f"Unknown option {key!r} in {where} ({cls.__name__}).{hint} "
                             f"Known: {', '.join(known)}.")
    return cls(**values)


@dataclass(frozen=True)
class GPOptions:
    """All of gpNova's settings, passed as ``GP(..., options=...)``. See :py:mod:`gpnova.options`."""
    logdet: LogdetOptions = field(default_factory=LogdetOptions)
    krylov: KrylovOptions = field(default_factory=KrylovOptions)
    preconditioner: PreconditionerOptions = field(default_factory=PreconditionerOptions)
    low_rank: LowRankOptions = field(default_factory=LowRankOptions)
    kronecker: KroneckerOptions = field(default_factory=KroneckerOptions)
    gpu: GPUOptions = field(default_factory=GPUOptions)

    def __post_init__(self):
        for f in dataclasses.fields(self):
            cls = _GROUPS[f.name]
            value = getattr(self, f.name)
            if not isinstance(value, cls):
                object.__setattr__(self, f.name, _from_mapping(cls, value, f"options[{f.name!r}]"))

    @classmethod
    def coerce(cls, options):
        """``None`` → the defaults, a :py:class:`GPOptions` → itself, a nested dict → validated."""
        if options is None:
            return cls()
        if isinstance(options, cls):
            return options
        if not isinstance(options, dict):
            raise TypeError(f"options must be a GPOptions or a dict, got {type(options).__name__}.")
        return _from_mapping(cls, options, "options")

    def replace(self, **groups):
        """A copy with fields of some groups changed: ``options.replace(krylov={"warm_start": False})``."""
        changes = {}
        for name, values in groups.items():
            if name not in _GROUPS:
                raise ValueError(f"Unknown option group {name!r}. Known: {', '.join(_GROUPS)}.")
            group = getattr(self, name)
            changes[name] = values if isinstance(values, _GROUPS[name]) else dataclasses.replace(group, **values)
        return dataclasses.replace(self, **changes)


_GROUPS = {"logdet": LogdetOptions, "krylov": KrylovOptions, "preconditioner": PreconditionerOptions,
           "low_rank": LowRankOptions, "kronecker": KroneckerOptions, "gpu": GPUOptions}


#: former ``GP(args=...)`` settings and where they live now; None for a setting that is gone
_MOVED_ARGS = {
    "random_logdet_lanczos_degree": "logdet.lanczos_degree",
    "random_logdet_error_rtol": "logdet.error_rtol",
    "random_logdet_error_atol": "logdet.error_atol",
    "random_logdet_min_num_samples": "logdet.min_num_samples",
    "random_logdet_max_num_samples": "logdet.max_num_samples",
    "random_logdet_verbose": "logdet.verbose",
    "random_logdet_print_info": "logdet.print_info",
    "random_logdet_lanczos_compute_device": None,
    "sparse_cg_tol": "krylov.cg_tol",
    "cg_minres_tol": "krylov.cg_tol",
    "sparse_minres_tol": "krylov.minres_tol",
    "sparse_cg_maxiter": "krylov.cg_maxiter",
    "sparse_minres_maxiter": "krylov.minres_maxiter",
    "sparse_krylov_maxiter": "krylov.cg_maxiter and krylov.minres_maxiter",
    "sparse_block_krylov": "krylov.block",
    "sparse_krylov_mode": "krylov.block",
    "sparse_krylov_block_size": "krylov.block_size",
    "sparse_krylov_warm_start": "krylov.warm_start",
    "sparse_preconditioner_type": "preconditioner.type",
    "sparse_preconditioner_max_matrix_drift": "preconditioner.max_matrix_drift",
    "sparse_preconditioner_refresh_interval": "preconditioner.refresh_interval",
    "sparse_preconditioner_lazy": "preconditioner.lazy",
    "sparse_preconditioner_settle_steps": "preconditioner.settle_steps",
    "sparse_preconditioner_shift": "preconditioner.shift",
    "sparse_preconditioner_shift_growth": "preconditioner.shift_growth",
    "sparse_preconditioner_shift_attempts": "preconditioner.shift_attempts",
    "sparse_preconditioner_ic_shift": "preconditioner.shift",
    "sparse_preconditioner_ic_shift_growth": "preconditioner.shift_growth",
    "sparse_preconditioner_ic_shift_attempts": "preconditioner.shift_attempts",
    "sparse_preconditioner_block_size": "preconditioner.block_size",
    "sparse_preconditioner_schwarz_overlap": "preconditioner.schwarz_overlap",
    "sparse_preconditioner_drop_tol": "preconditioner.ilu_drop_tol",
    "sparse_preconditioner_fill_factor": "preconditioner.ilu_fill_factor",
    "sparse_preconditioner_drop_rule": "preconditioner.ilu_drop_rule",
    "sparse_preconditioner_permc_spec": "preconditioner.ilu_permc_spec",
    "sparse_preconditioner_diag_pivot_thresh": "preconditioner.ilu_diag_pivot_thresh",
    "sparse_preconditioner_ichol_fill_in": "preconditioner.ichol_fill_in",
    "sparse_preconditioner_ichol_threshold": "preconditioner.ichol_threshold",
    "sparse_preconditioner_amg_max_levels": "preconditioner.amg_max_levels",
    "sparse_preconditioner_amg_max_coarse": "preconditioner.amg_max_coarse",
    "sparse_preconditioner_amg_strength": "preconditioner.amg_strength",
    "sparse_preconditioner_amg_symmetry": "preconditioner.amg_symmetry",
    "sparse_preconditioner_amg_presmoother": "preconditioner.amg_presmoother",
    "sparse_preconditioner_amg_postsmoother": "preconditioner.amg_postsmoother",
    "sparse_preconditioner_amg_cycle": "preconditioner.amg_cycle",
    "low_rank_rank": "low_rank.rank",
    "low_rank_residual_tol": "low_rank.residual_tol",
    "low_rank_tol": "low_rank.tol",
    "kronecker_coregionalization_rank": "kronecker.coregionalization_rank",
    "kronecker_coregionalization_max_outputs": "kronecker.coregionalization_max_outputs",
    "GPU_engine": "gpu.engine",
    "GPU_device": "gpu.device",
    "GPU_device_index": "gpu.device_index",
    "Chol_factor_compute_device": "gpu.chol_factor_device",
    "Chol_solve_compute_device": "gpu.chol_solve_device",
    "Chol_logdet_compute_device": "gpu.chol_logdet_device",
    "update_Chol_factor_compute_device": None,
}

#: prefixes that only gpNova's own settings ever used, so a key with one is a misspelled setting
_SETTINGS_PREFIXES = ("random_logdet_", "sparse_preconditioner_", "sparse_krylov_", "sparse_cg_",
                      "sparse_minres_", "low_rank_", "kronecker_coregionalization_", "GPU_")


def check_user_args(args):
    """Raise ``ValueError`` if ``args`` carries one of gpNova's former settings keys.

    ``args`` is user data for the kernel, mean and noise callables, and gpNova no longer
    reads settings from it; a settings key there would otherwise be silently ignored.
    """
    if not isinstance(args, dict):
        return
    for key in args:
        if not isinstance(key, str):
            continue
        if key in _MOVED_ARGS:
            target = _MOVED_ARGS[key]
            if target is None:
                raise ValueError(f"args[{key!r}] was a gpNova setting and has been removed; it had "
                                 f"no effect. Drop it from args.")
            raise ValueError(
                f"args[{key!r}] is no longer read: gpNova's settings moved from args to options. "
                f"Use options.{target}, e.g. GP(..., options={{{target.split('.')[0]!r}: "
                f"{{{target.split('.')[1].split(' ')[0]!r}: ...}}}}). args is now only user data for "
                f"the kernel, mean and noise functions.")
        if key.startswith(_SETTINGS_PREFIXES):
            raise ValueError(
                f"args[{key!r}] looks like a gpNova setting, but gpNova reads its settings from "
                f"options, not args, and there is no such setting. See gpnova.options for the "
                f"known ones.")
