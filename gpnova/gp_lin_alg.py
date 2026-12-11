"""CPU/GPU linear algebra backend for gpNova.

Provides Cholesky, LU, and sparse solvers with optional dispatch to PyTorch
(CUDA / MPS) or CuPy GPU backends.  All public functions accept a
``compute_device`` argument (``"cpu"`` or ``"gpu"``) and ``options``, a
:py:class:`gpnova.options.GPOptions` or the same structure as a nested dict (None for the
defaults), for fine-grained settings such as ``options.gpu.engine``.

Also exposes a sparse preconditioner framework (``calculate_sparse_preconditioner``)
with ILU, incomplete Cholesky, block Jacobi, additive Schwarz, and AMG
backends, along with a block conjugate-gradient solver for multi-RHS systems.
"""
import importlib
import time
import warnings
from collections import deque
from functools import partial

import numpy as np
from loguru import logger
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.sparse import identity
from scipy.sparse.linalg import cg, minres, onenormest, splu, spsolve, spsolve_triangular

from .options import GPOptions, normalize_preconditioner_type
from .covariances import LowRank, _dense, _factor

warnings.simplefilter("once", UserWarning)


class NonPositiveDefiniteError(np.linalg.LinAlgError):
    """Covariance matrix is not positive definite."""
    pass


def _non_pd_message(M, original_error):
    n = M.shape[0]
    diag_min = float(np.min(np.diag(M)))
    sym_err = float(np.max(np.abs(M - M.T)))
    return (
        f"Cholesky factorization failed: the {n}x{n} prior covariance matrix "
        f"is not positive definite.\n"
        f"Most common causes in gpNova:\n"
        f"  1. A user-defined kernel that is not positive definite for all inputs.\n"
        f"     (The kernel must produce a symmetric PD matrix for every set of points.)\n"
        f"  2. Duplicate or near-duplicate rows in x_data causing a rank-deficient K.\n"
        f"  3. Noise/jitter on the diagonal is too small for the conditioning of K.\n"
        f"Diagnostics: min(diag(M)) = {diag_min:.3e}, "
        f"max|M - M.T| = {sym_err:.3e} (should be ~0).\n"
        f"Try: (a) verify the kernel is PD, (b) add jitter to the diagonal, "
        f"(c) deduplicate x_data.\n"
        f"Original linear-algebra error: {original_error}"
    )


def _rank1_update_non_pd_message(disc):
    return (
        f"Cholesky rank-1 update failed: Schur complement {float(disc):.3e} <= 0, "
        f"the augmented matrix is not positive definite. "
        f"This usually indicates the new data row is linearly dependent on old rows "
        f"or the kernel is not PD on the augmented set."
    )


# --------------------------------------------------------------------------
# GPU engine / device detection
# --------------------------------------------------------------------------

def _options(options):
    """A :py:class:`GPOptions` from ``None`` (the defaults), a ``GPOptions`` or a nested dict."""
    return GPOptions.coerce(options)


def _torch_gpu_device(options=None):
    """Return a usable torch device (CUDA or MPS) or ``None``.

    Honors ``options.gpu.device`` (e.g. ``"cuda:1"``, ``"mps"``) and
    ``options.gpu.device_index`` when picking the default CUDA device.
    """
    gpu = _options(options).gpu
    if importlib.util.find_spec("torch") is None:
        return None
    import torch

    if gpu.device is not None:
        try:
            requested_device = torch.device(str(gpu.device))
        except Exception:
            return None
        if requested_device.type == "cuda":
            return requested_device if torch.cuda.is_available() else None
        if requested_device.type == "mps":
            mps_backend = getattr(torch.backends, "mps", None)
            return requested_device if mps_backend is not None and torch.backends.mps.is_available() else None
        return requested_device

    if torch.cuda.is_available():  # pragma: no cover - needs a GPU
        device_index = gpu.device_index
        if device_index is None:
            device_index = torch.cuda.current_device() if torch.cuda.device_count() > 0 else 0
        return torch.device(f"cuda:{device_index}")

    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and torch.backends.mps.is_available():  # pragma: no cover - needs a GPU
        return torch.device("mps")

    return None


def _cupy_gpu_available():
    """Return ``True`` if cupy is importable and a CUDA device is visible."""
    if importlib.util.find_spec("cupy") is None:
        return False
    return _cupy_device_count_positive()  # pragma: no cover - needs cupy installed


def _cupy_device_count_positive():  # pragma: no cover - needs cupy installed
    """Split out so the cupy-only body can be excluded without hiding the guard above."""
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


#: accepted spellings of the two supported GPU engines
_GPU_ENGINE_ALIASES = {"torch": "torch", "pytorch": "torch", "cupy": "cupy"}


def gpu_engine_unavailable_reason(engine, options=None):
    """Why ``engine`` cannot be used right now, or ``None`` if it can.

    Separates the two failure modes a user needs to tell apart: the package is not
    installed at all, versus it is installed but exposes no usable device.
    """
    canonical = _GPU_ENGINE_ALIASES.get(str(engine).lower())
    if canonical is None:
        return (f"`{engine}` is not a supported GPU engine; "
                f"choose `torch` (pytorch) or `cupy`")
    if canonical == "torch":
        if importlib.util.find_spec("torch") is None:
            return "pytorch is not installed"
        if _torch_gpu_device(options) is None:
            return "pytorch is installed but exposes no usable CUDA or MPS device"
        return None  # pragma: no cover - needs a GPU
    if importlib.util.find_spec("cupy") is None:
        return "cupy is not installed"
    if not _cupy_gpu_available():  # pragma: no cover - needs cupy installed
        return "cupy is installed but exposes no usable CUDA device"
    return None  # pragma: no cover - needs a GPU


def get_gpu_engine(options):
    """Return the active GPU engine name (``"torch"``, ``"cupy"``, or ``None``).

    Unlike a simple package-presence check, this also verifies that the selected
    backend has a usable GPU available; otherwise returns ``None``.

    Every GPU code path in gpNova resolves its backend here, so reaching this function
    already means a GPU was asked for. A ``None`` result is therefore always a request
    that could not be honored, and always warrants a warning saying why -- silently
    computing on the CPU after the user asked for a GPU is the one outcome that helps
    nobody. ``options.gpu.engine`` accepts ``"torch"`` (or ``"pytorch"``) and ``"cupy"``.
    """
    options = _options(options)
    if options.gpu.engine is not None:
        requested = options.gpu.engine
        reason = gpu_engine_unavailable_reason(requested, options)
        if reason is None:  # pragma: no cover - needs a GPU
            return _GPU_ENGINE_ALIASES[str(requested).lower()]
        warnings.warn(
            f"You requested the `{requested}` GPU engine, but {reason}. "
            f"Falling back to the CPU.",
            stacklevel=2)
        return None

    if _torch_gpu_device(options) is not None:  # pragma: no cover - needs a GPU
        return "torch"
    if _cupy_gpu_available():  # pragma: no cover - needs a GPU
        return "cupy"
    warnings.warn(
        "A GPU was requested (compute_device='gpu') but no usable GPU backend was "
        "found. Install pytorch (with CUDA or MPS) or cupy, or select one explicitly "
        "with options.gpu.engine. Falling back to the CPU.",
        stacklevel=2)
    return None


def _imate_gpu_unavailable_reason():
    """Why imate cannot use a GPU for the stochastic log-determinant, or None if it can.

    imate ships its own CUDA backend. It does not go through pytorch or cupy, so neither
    ``options.gpu.engine`` nor whether those packages are installed has any bearing here
    -- gating on them would disable imate's GPU on a machine that has a perfectly good
    one. Ask imate itself, and ask the right question: ``imate.device`` counts the
    machine's GPUs whether or not imate was compiled for them, and the PyPI wheels are
    CPU-only, so a device count alone sent such an imate into ``gpu=True`` and an
    ImportError. Only a CUDA build has the compiled ``imate._cu_trace_estimator``, and
    having it is not enough: a build against other CUDA libraries than the installed ones
    is there and does not load (an undefined symbol), so the backend is imported here.
    """
    try:
        if importlib.util.find_spec("imate._cu_trace_estimator") is None:
            return "imate was built without CUDA support (rebuild it from source with USE_CUDA=1)"
        try:
            importlib.import_module("imate._cu_trace_estimator")
        except ImportError as error:
            return (f"imate's CUDA backend does not load ({error}); rebuild imate from source "
                    f"with USE_CUDA=1")
        from imate.device import get_num_gpu_devices
        if int(get_num_gpu_devices()) > 0:  # pragma: no cover - needs a CUDA build of imate and a GPU
            return None
    except Exception:  # pragma: no cover - a broken imate installation
        pass
    return "imate reports no usable GPU device"  # pragma: no cover - needs a CUDA build of imate


def _imate_gpu_enabled():
    """Whether imate can use a GPU for the stochastic log-determinant."""
    return _imate_gpu_unavailable_reason() is None


# --------------------------------------------------------------------------
# LU
# --------------------------------------------------------------------------

def calculate_sparse_LU_factor(M, options=None):
    """Sparse LU factorization of the symmetric positive definite ``M`` (K + V) via SuperLU.

    A symmetric fill-reducing ordering (minimum degree on M + M^T) and no pivoting, which a
    positive definite matrix never needs: measured on a 2-D Wendland K + V, N = 40,000 with 50
    entries per row, the factorization took 2.3 s instead of 11.8 s with SuperLU's defaults
    (column ordering, partial pivoting), half the fill-in (617 against 1126 entries per row) and
    less than half the time per solve. Without pivoting, every pivot of a positive definite
    matrix is positive, so a non-positive one means M is not positive definite -- raised as
    such, where pivoting would have produced a factorization and the log-determinant read
    off |diag(U)| would have hidden it.
    """
    assert sparse.issparse(M), "M must be a sparse matrix for LU factorization"
    logger.debug("calculate_sparse_LU_factor")
    try:
        LU = splu(M.tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options={"SymmetricMode": True})
    except RuntimeError as e:
        raise NonPositiveDefiniteError(f"The sparse LU factorization of K + V failed: {e}. K + V is "
                                       f"singular, so the kernel is not positive definite on these "
                                       f"points or the noise is too small.") from e
    if np.any(LU.U.diagonal() <= 0.0):
        raise NonPositiveDefiniteError(
            f"K + V is not positive definite: its sparse LU factorization without pivoting has "
            f"{int(np.sum(LU.U.diagonal() <= 0.0))} non-positive pivot(s). Check that the kernel is "
            f"positive definite (compact support alone does not make it so) and that the noise is "
            f"positive.")
    return LU


def calculate_LU_solve(LU, vec, options=None):
    """Solve ``M x = vec`` given a pre-computed SuperLU factorization."""
    assert isinstance(vec, np.ndarray), "vec must be np.ndarray for LU solve"
    if np.ndim(vec) == 1: vec = vec.reshape(len(vec), 1)
    if vec.dtype != LU.L.dtype:
        vec = vec.astype(LU.L.dtype, copy=False)
    logger.debug("calculate_LU_solve")
    res = LU.solve(vec)
    if np.ndim(res) == 1: res = res.reshape(len(res), 1)
    assert np.ndim(res) == 2, "LU solve result must be 2-d"
    return res


def calculate_LU_logdet(LU, options=None):
    """Return log|det M| from a SuperLU factorization via the U diagonal."""
    logger.debug("calculate_LU_logdet")
    upper_diag = abs(LU.U.diagonal())
    logdet = np.sum(np.log(upper_diag))
    assert np.isscalar(logdet), "LU logdet result must be scalar"
    return logdet


# --------------------------------------------------------------------------
# Dense Cholesky
# --------------------------------------------------------------------------

def calculate_Chol_factor(M, compute_device="cpu", options=None):
    """Return the lower-triangular Cholesky factor of the symmetric PD matrix ``M``."""
    assert isinstance(M, np.ndarray), "M must be np.ndarray for Cholesky factorization"
    options = _options(options)
    if options.gpu.chol_factor_device is not None: compute_device = options.gpu.chol_factor_device
    logger.debug(f"calculate_Chol_factor on {compute_device}")
    try:
        if compute_device == "cpu":
            c, _ = cho_factor(M, lower=True)
        elif compute_device == "gpu":
            engine = get_gpu_engine(options)
            if engine == "torch":  # pragma: no cover
                import torch
                device = _torch_gpu_device(options)
                A = torch.as_tensor(M, device=device)
                L = torch.linalg.cholesky(A)
                c = L.detach().cpu().numpy()
            elif engine == "cupy":  # pragma: no cover
                import cupy as cp
                A = cp.asarray(M)
                L = cp.linalg.cholesky(A)
                c = cp.asnumpy(L)
            else:
                warnings.warn(
                    "No usable GPU backend found for Cholesky factorization. Falling back to CPU.",
                    stacklevel=2,
                )
                c, _ = cho_factor(M, lower=True)
        else:
            raise Exception("No valid compute device found. ")
    except (np.linalg.LinAlgError, RuntimeError) as e:
        raise NonPositiveDefiniteError(_non_pd_message(M, e)) from e
    return c


def update_Chol_factor(old_chol_factor, new_matrix, compute_device="cpu", options=None):
    """Extend an existing Cholesky factor to cover ``new_matrix`` via rank-n update.

    Note: ``compute_device`` is currently fixed to ``"cpu"`` regardless of the
    argument; GPU support is not yet wired up for this wrapper.
    """
    assert isinstance(new_matrix, np.ndarray), "new_matrix must be np.ndarray for Cholesky update"
    compute_device = "cpu"
    logger.debug(f"update_Chol_factor on {compute_device}")
    size = len(old_chol_factor)
    KV = new_matrix
    kk = KV[size:, size:]
    k = KV[size:, 0:size]
    return cholesky_update_rank_n(old_chol_factor, k.T, kk, compute_device=compute_device, options=options)


def calculate_Chol_solve(factor, vec, compute_device="cpu", options=None):
    """Solve ``A x = vec`` given the lower-triangular Cholesky factor of ``A``."""
    assert isinstance(vec, np.ndarray), "vec must be np.ndarray for Cholesky solve"
    if np.ndim(vec) == 1: vec = vec.reshape(len(vec), 1)
    if vec.dtype != factor.dtype:
        vec = vec.astype(factor.dtype, copy=False)
    options = _options(options)
    if options.gpu.chol_solve_device is not None: compute_device = options.gpu.chol_solve_device
    logger.debug(f"calculate_Chol_solve on {compute_device}")
    if compute_device == "cpu":
        res = cho_solve((factor, True), vec)
    elif compute_device == "gpu":
        engine = get_gpu_engine(options)
        if engine == "torch":  # pragma: no cover
            import torch
            device = _torch_gpu_device(options)
            L = torch.as_tensor(factor, device=device)
            b = torch.as_tensor(vec, device=device)
            y = torch.linalg.solve_triangular(L, b, upper=False)
            x = torch.linalg.solve_triangular(L.T, y, upper=True)
            res = x.detach().cpu().numpy()
        elif engine == "cupy":  # pragma: no cover
            import cupy as cp
            from cupyx.scipy.linalg import solve_triangular as cp_solve_triangular
            L = cp.asarray(factor)
            b = cp.asarray(vec)
            y = cp_solve_triangular(L, b, lower=True)
            x = cp_solve_triangular(L.T, y, lower=False)
            res = cp.asnumpy(x)
        else:
            warnings.warn(
                "No usable GPU backend found for Cholesky solve. Falling back to CPU.",
                stacklevel=2,
            )
            res = cho_solve((factor, True), vec)
    else:
        raise Exception("NO valid compute device found. ")

    if np.ndim(res) == 1: res = res.reshape(len(res), 1)
    return res


def calculate_Chol_logdet(factor, compute_device="cpu", options=None):
    """Return log|det A| = 2 * sum(log(diag(L))) from the Cholesky factor ``L``."""
    options = _options(options)
    if options.gpu.chol_logdet_device is not None: compute_device = options.gpu.chol_logdet_device
    logger.debug(f"calculate_Chol_logdet on {compute_device}")
    if compute_device == "cpu":
        upper_diag = abs(factor.diagonal())
        logdet = 2.0 * np.sum(np.log(upper_diag))
    elif compute_device == "gpu":
        engine = get_gpu_engine(options)
        if engine == "torch":  # pragma: no cover
            import torch
            device = _torch_gpu_device(options)
            L = torch.as_tensor(factor, device=device)
            logdet = 2.0 * torch.sum(torch.log(torch.diag(L))).cpu().item()
        elif engine == "cupy":  # pragma: no cover
            import cupy as cp
            L = cp.asarray(factor)
            logdet = 2.0 * cp.sum(cp.log(cp.diag(L))).get()
        else:
            warnings.warn(
                "No usable GPU backend found for Cholesky logdet. Falling back to CPU.",
                stacklevel=2,
            )
            upper_diag = abs(factor.diagonal())
            logdet = 2.0 * np.sum(np.log(upper_diag))
    else:
        raise Exception("No valid compute device found. ")
    assert np.isscalar(logdet), "Cholesky logdet result must be scalar"
    return logdet


def spai(A, m, options=None):
    """Sparse Approximate Inverse preconditioner via m-step SPAI iteration."""
    assert sparse.issparse(A), "A must be sparse for SPAI"
    assert isinstance(m, int), "m must be int (SPAI iteration count)"
    logger.debug("spai preconditioning")
    n = A.shape[0]

    ident = identity(n, format='csr')
    alpha = 2 / onenormest(A @ A.T)
    M = alpha * A

    for index in range(m):
        C = A @ M
        G = ident - C
        AG = A @ G
        trace = (G.T @ AG).diagonal().sum()
        alpha = trace / np.linalg.norm(AG.data) ** 2
        M = M + alpha * G

    assert sparse.issparse(M), "SPAI result must remain sparse"
    return M


# --------------------------------------------------------------------------
# Sparse preconditioner framework
#
# `calculate_sparse_preconditioner(KV, options)` dispatches on
# options.preconditioner.type (default "ilu") and returns
# (factor, operator). The factor is implementation-specific; the operator
# is a scipy.sparse.linalg.LinearOperator suitable for passing as M to
# cg/minres. `resolve_gp2scale_linalg_mode` lets a mode string like
# "sparseCGpre_amg" set options.preconditioner.type.
# --------------------------------------------------------------------------

def normalize_sparse_preconditioner_type(preconditioner_type):
    """Resolve user-facing preconditioner aliases to canonical names (``ValueError`` if unknown)."""
    return normalize_preconditioner_type(preconditioner_type)


def _raise_missing_ilupp(preconditioner_type, exc):
    raise ImportError(
        "The sparse incomplete-Cholesky preconditioners (`ichol`, `ic`, "
        "`incomplete_cholesky`, and `ichol0`) require the optional `ilupp` "
        "package. Install it in the Python environment running gpNova with:\n\n"
        "    pip install ilupp\n\n"
        f"Requested sparse preconditioner resolved to backend={preconditioner_type!r}."
    ) from exc


def sparse_preconditioner_failure_guidance(options=None):
    preconditioner_type = _options(options).preconditioner.resolved_type

    guidance = [
        "Practical guidance: preconditioner failures often mean the covariance graph is too dense or the factor is too expressive for available memory.",
        "First check the compact-support kernel length scale/support radius and keep matrix density low before tuning solver parameters.",
        "Run a small preconditioner build sweep before a full solve run; a buildable preconditioner can still be slow to apply.",
    ]
    if preconditioner_type == "ilu":
        guidance.append(
            "For ILU, sweep `options.preconditioner.ilu_drop_tol` and `ilu_fill_factor`; looser drop tolerances and smaller fill factors are more likely to fit, while stronger factors may reduce solve time."
        )
    elif preconditioner_type in {"ichol", "ichol0"}:
        guidance.append(
            "For IC/IChol, install the optional backend with `pip install ilupp`; if thresholded IC does not fit, try softer fill/threshold settings or `ichol0`, then verify actual solve time."
        )
    elif preconditioner_type in {"block_jacobi", "additive_schwarz"}:
        guidance.append(
            "For block/local preconditioners, sweep block size and overlap; these may fit easily but can be weaker than ILU on large covariance systems."
        )
    guidance.append(
        "Preconditioner reuse across nearby K+V updates is automatic: the cached factor is kept until K+V drifts past `options.preconditioner.max_matrix_drift`, so no refresh interval needs setting."
    )
    return " ".join(guidance)


def resolve_gp2scale_linalg_mode(mode, options=None):
    """Split a mode string like ``"sparseCGpre_amg"`` into ``("sparseCGpre", options)``.

    Returns the canonical mode and a :py:class:`GPOptions` carrying what the mode string
    implied: ``options.preconditioner.type`` for ``"sparseCGpre_<type>"`` /
    ``"sparseMINRESpre_<type>"``, ``options.low_rank.rank`` for ``"low_rank_<r>"``. Raises
    ``ValueError`` if that conflicts with an explicit setting.
    """
    options = _options(options)
    if not isinstance(mode, str):
        return mode, options

    mode_lower = mode.lower()
    if mode_lower == "low_rank" or mode_lower.startswith("low_rank_"):
        suffix = mode_lower[len("low_rank_"):]
        explicit = options.low_rank.rank
        if suffix:
            if not suffix.isdigit() or int(suffix) < 1:
                raise ValueError(f"linalg_mode {mode!r}: the rank after 'low_rank_' must be a positive integer.")
            if explicit is not None and explicit != int(suffix):
                raise ValueError(f"Conflicting low-rank specifications: mode {mode!r} implies rank "
                                 f"{int(suffix)}, but options.low_rank.rank is {explicit}.")
            options = options.replace(low_rank={"rank": int(suffix)})
        elif explicit is None:
            raise ValueError("linalg_mode 'low_rank' needs the rank: use 'low_rank_<r>' or "
                             "options.low_rank.rank.")
        return "low_rank", options
    alias_prefixes = {
        "sparsecgpre_": "sparseCGpre",
        "sparseminrespre_": "sparseMINRESpre",
    }
    for prefix, canonical_mode in alias_prefixes.items():
        if not mode_lower.startswith(prefix):
            continue
        inferred_type = normalize_sparse_preconditioner_type(mode_lower[len(prefix):])
        explicit_type = options.preconditioner.type
        if explicit_type is not None and explicit_type != inferred_type:
            raise ValueError(
                f"Conflicting sparse preconditioner specifications: mode {mode!r} "
                f"implies {inferred_type!r}, but options.preconditioner.type "
                f"is {explicit_type!r}."
            )
        return canonical_mode, options.replace(preconditioner={"type": inferred_type})

    return mode, options


class LowRankPlusDiagonal:
    """K + diag(d) with K = L L^T of rank r, solved and log-determined in O(N r^2).

    With D = diag(d) and C = I_r + L^T D^-1 L (r x r, eigenvalues >= 1):

    * solve: (K + D)^-1 b = D^-1 b - D^-1 L C^-1 L^T D^-1 b   (Woodbury)
    * log|K + D| = sum(log d) + log|C|                        (matrix determinant lemma)

    Both are exact for K = L L^T; no eigenvalues and no stochastic estimate are needed.
    L may be a sparse matrix (localized basis functions): C then costs a sparse product, and
    every product with L stays sparse.
    """

    def __init__(self, L, d, relative_residual=0.0, chunk=100000):
        self.L = _factor(L)
        self.d = np.asarray(d, dtype=float)
        self.relative_residual = float(relative_residual)
        if sparse.issparse(self.L):
            # D^-1 L has L's nonzeros only, so the product needs no chunking
            C = np.eye(self.L.shape[1]) + _dense(self.L.T @ (sparse.diags(1.0 / self.d) @ self.L))
        else:
            # C accumulated in row chunks, so no second N x r array (D^-1 L) is ever formed --
            # at N = 1e6, r = 1000 that is 8 GB; solve() applies D^-1 on the fly instead
            C = np.eye(self.L.shape[1])
            for start in range(0, self.L.shape[0], chunk):
                block = self.L[start:start + chunk]
                C += block.T @ (block / self.d[start:start + chunk, None])
        self._C_factor = cho_factor(C, lower=True)
        self._projected_inverse = None

    @property
    def rank(self):
        return self.L.shape[1]

    def solve(self, b):
        if sparse.issparse(b): b = b.toarray()
        b = np.asarray(b, dtype=float)
        B = b.reshape(len(b), -1)
        X = B / self.d[:, None]
        X = X - np.asarray(self.L @ cho_solve(self._C_factor, np.asarray(self.L.T @ X))) / self.d[:, None]
        return X.reshape(b.shape)

    def logdet(self):
        return float(np.sum(np.log(self.d)) + 2.0 * np.sum(np.log(np.diag(self._C_factor[0]))))

    def projected_inverse(self):
        """L^T (K + D)^-1 L, (r, r), for the factor L itself: I - C^-1 by the Woodbury identity.

        With G = L^T D^-1 L = C - I, L^T (K + D)^-1 L = G - G C^-1 G = G C^-1 (C - G) = I - C^-1:
        O(r^3), no solve with N rows. It is what a posterior variance needs when the
        cross-covariance's data factor is this L (:py:class:`gpnova.covariances.LowRank`).
        """
        if self._projected_inverse is None:
            r = self.rank
            self._projected_inverse = np.eye(r) - cho_solve(self._C_factor, np.eye(r))
        return self._projected_inverse

    def diag_inverse(self, chunk=100000):
        """diag((K + D)^-1) = 1/d - rowsums((D^-1 L R^-T)^2), with C = R R^T: O(N r^2), no N x N array."""
        R = self._C_factor[0]
        out = np.empty(len(self.d))
        for start in range(0, len(self.d), chunk):
            block = _dense(self.L[start:start + chunk]) / self.d[start:start + chunk, None]
            G = solve_triangular(R, block.T, lower=True)          # R^-1 (D^-1 L)^T, (r, chunk)
            out[start:start + chunk] = 1.0 / self.d[start:start + chunk] - np.sum(G * G, axis=0)
        return out


class SparsePlusLowRankFactorization:
    """A + U U^T with A = S + V sparse, solved and log-determined over A's own solver (SPARKLE).

    With C = I_r + U^T A^-1 U (r x r, eigenvalues >= 1):

    * solve: (A + U U^T)^-1 b = z - A^-1 U C^-1 U^T z, z = A^-1 b   (Woodbury)
    * log|A + U U^T| = log|A| + log|C|                            (matrix determinant lemma)

    ``solve_A`` and ``logdet_A`` are whatever the sparse mode for A provides -- an exact LU, or
    MINRES/CG and a stochastic log-determinant -- so the low-rank term adds r solves with A
    once per factorization and r x r work per solve, and the result is exactly as exact as
    A's own linear algebra. ``logdet_A`` is a function, called only when a log-determinant
    is asked for, since a solve-only evaluation (the posterior) need not pay for it.

    ``solve_A(b, x0)`` takes an initial guess, used by the iterative solvers: ``x0`` warm-starts
    A^-1 U (typically the previous factorization's ``AinvU``), and ``solve(b, x0)`` the solve
    A^-1 b inside it, whose result is kept as ``last_A_solution`` to warm-start the next one.

    U may be a sparse matrix (localized basis functions); A^-1 U is dense either way.
    """

    def __init__(self, solve_A, logdet_A, U, x0=None):
        self.U = _factor(U)
        self._solve_A = solve_A
        self._logdet_A = logdet_A
        self._logdet = None
        self.last_A_solution = None
        r = self.U.shape[1]
        self.AinvU = np.asarray(solve_A(_dense(self.U), x0), dtype=float).reshape(self.U.shape)
        C = np.eye(r) + np.asarray(self.U.T @ self.AinvU)
        try:
            self._C_factor = cho_factor((C + C.T) / 2.0, lower=True)
        except np.linalg.LinAlgError as e:
            raise NonPositiveDefiniteError(
                f"The low-rank correction I + U^T (S+V)^-1 U is not positive definite ({e}): S + V is "
                f"not positive definite, or its solves are too inaccurate.") from e

    @property
    def rank(self):
        return self.U.shape[1]

    def solve(self, b, x0=None):
        if sparse.issparse(b): b = b.toarray()
        b = np.asarray(b, dtype=float)
        B = b.reshape(len(b), -1)
        Z = np.asarray(self._solve_A(B, x0), dtype=float).reshape(B.shape)
        self.last_A_solution = Z
        Z = Z - self.AinvU @ cho_solve(self._C_factor, np.asarray(self.U.T @ Z))
        return Z.reshape(b.shape)

    def logdet(self):
        if self._logdet is None:
            self._logdet = float(self._logdet_A() + 2.0 * np.sum(np.log(np.diag(self._C_factor[0]))))
        return self._logdet


def _pivoted_cholesky(K, rank, tol):
    """At most ``rank`` steps of a diagonally pivoted Cholesky factorization of the PSD ``K``.

    Needs only K's diagonal and one column per step, dense or sparse: O(N rank^2). Stops early
    once the largest remaining diagonal entry is below ``tol * max(diag(K))`` -- K then has a
    lower rank and the factor is exact. Returns ``(L, residual_trace)``.
    """
    n = K.shape[0]
    is_sparse = sparse.issparse(K)
    # K is symmetric, so column j is row j: rows of a CSR matrix -- gp2Scale's format -- need
    # no conversion (tocsc() copied every nonzero), and rows of a dense array are contiguous
    Kr = K.tocsr() if is_sparse else np.asarray(K)
    residual = np.array(K.diagonal(), dtype=float)
    threshold = tol * max(float(residual.max()), 0.0) if n else 0.0
    L = np.zeros((n, rank))
    k = 0
    while k < rank:
        j = int(np.argmax(residual))
        if residual[j] <= threshold or residual[j] <= 0.0:
            break
        if is_sparse:
            column = np.zeros(n)
            lo, hi = Kr.indptr[j], Kr.indptr[j + 1]
            column[Kr.indices[lo:hi]] = Kr.data[lo:hi]
        else:
            column = np.asarray(Kr[j], dtype=float)
        L[:, k] = (column - L[:, :k] @ L[j, :k]) / np.sqrt(residual[j])
        residual = np.maximum(residual - L[:, k] ** 2, 0.0)
        residual[j] = 0.0
        k += 1
    return L[:, :k], float(residual.sum())


def calculate_low_rank_factorization(K, V, rank, options=None):
    """Factor K + V in the low-rank mode.

    A :py:class:`gpnova.covariances.LowRank` K -- the kernel returned its factor -- is used as
    it is: K = L L^T with L its factor, exact, and ``rank`` is not needed. Otherwise K is a
    stored matrix (``linalg_mode="low_rank_<r>"``), factored by a rank-``rank`` pivoted Cholesky.

    ``V`` must be the noise variances as a vector, all positive -- the Woodbury identity needs
    V^-1, which for a full noise matrix would cost what this mode avoids. If K turns out to have
    a lower rank, the factor is exact with that lower rank. If it has a higher one, the trace
    left out after ``rank`` steps measures it: above ``options.low_rank.residual_tol`` (default
    1e-8) times trace(K) a warning says the result is then a rank-``rank`` (Nystrom-type)
    approximation of K.
    """
    options = _options(options)
    st = time.time()
    if sparse.issparse(V) or np.ndim(V) != 1:
        raise ValueError(
            "linalg_mode 'low_rank' needs diagonal noise: noise variances (or a noise function "
            "returning them) as a vector. Correlated noise belongs in the kernel function.")
    d = np.asarray(V, dtype=float)
    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        raise ValueError("linalg_mode 'low_rank' needs strictly positive, finite noise variances.")
    if isinstance(K, LowRank):
        if not K.is_symmetric():
            raise ValueError("The kernel returned a LowRank covariance of the data with two different "
                             "factors; K = phi(x) phi(x)^T needs the same factor on both sides.")
        factor = LowRankPlusDiagonal(K.left, d)
        logger.debug("low-rank factorization from the kernel's factor (rank {}) compute time: {} seconds. "
                     "(n = {})", factor.rank, time.time() - st, K.shape[0])
        return factor
    rank = max(1, min(int(rank), K.shape[0]))
    L, residual = _pivoted_cholesky(K, rank, tol=float(options.low_rank.tol))
    trace = float(np.sum(K.diagonal()))
    relative_residual = residual / trace if trace > 0.0 else 0.0
    if L.shape[1] < rank:
        logger.debug("low-rank factorization: K has rank {} < {}; the factor is exact.", L.shape[1], rank)
    if relative_residual > float(options.low_rank.residual_tol):
        warnings.warn(
            f"K appears to have a rank larger than {rank}: the rank-{rank} pivoted Cholesky factor "
            f"leaves out {relative_residual:.2e} of trace(K). linalg_mode 'low_rank' then "
            f"approximates K by that factor (a Nystrom-type approximation); raise the rank for an "
            f"exact result.", stacklevel=2)
    factor = LowRankPlusDiagonal(L, d, relative_residual)
    logger.debug("low-rank factorization (rank {}) compute time: {} seconds. (n = {})",
                 factor.rank, time.time() - st, K.shape[0])
    return factor


def kronecker_mode_product(T, matrices):
    """Multiply axis f of the tensor ``T`` by ``matrices[f]``; ``None`` leaves that axis alone.

    For a tensor of shape (n_0, ..., n_m) raveled row-major, this is
    (M_0 kron M_1 kron ... kron M_m) @ T.ravel() -- the 2-d case is vec(M_0 T M_1^T) -- at
    size(T) * sum(rows(M_f)) flops instead of size(T)^2. Rectangular matrices change that
    axis's length, which is how the posterior evaluates at new inputs.
    """
    for axis, M in enumerate(matrices):
        if M is None: continue
        T = np.moveaxis(np.tensordot(M, T, axes=(1, axis)), 0, axis)
    return T


def _outer(vectors):
    """The tensor v_0 x v_1 x ... x v_m: the diagonal of a Kronecker product of diagonals."""
    T = np.asarray(vectors[0], dtype=float)
    for v in vectors[1:]: T = np.multiply.outer(T, v)
    return T


class KroneckerFactorization:
    """K + V for K = F_0 kron F_1 kron ... kron F_m and noise V = D_0 kron ... kron D_m, never formed.

    F_0 is the input factor K_x, F_1 ... F_m the output factors, and D_f = diag(d_f). Each
    factor is *whitened*, F~_f = D_f^-1/2 F_f D_f^-1/2, and eigendecomposed, F~_f = Q_f L_f Q_f^T.
    Whitening is what makes non-constant noise exact: by the mixed-product property
    K + V = D^1/2 (kron F~_f + I) D^1/2, and the bracket has the eigenvectors kron Q_f and the
    eigenvalues lambda + 1, lambda running over all products of the factors' eigenvalues. So

    * solve: (K + V)^-1 y = D^-1/2 Q (Lambda + 1)^-1 Q^T D^-1/2 y, by mode products
    * log|K + V| = sum log(lambda + 1) + log|D|

    exactly, in O(sum n_f^3) for the eigendecompositions and O(N sum n_f) per solve.
    gpNova's noise is one variance per input, the same for every output, D = D_x kron I: only
    K_x is whitened (the output factors' d_f are ones). The class takes any per-axis noise.
    """

    def __init__(self, factors, noise_factors):
        self.sizes = tuple(len(F) for F in factors)
        self.noise_factors = [np.asarray(d, dtype=float) for d in noise_factors]
        self.eigenvalues, self.eigenvectors = [], []
        for f, F in enumerate(factors):
            lam, Q = np.linalg.eigh(self._whiten(f, F))
            # a PSD factor's eigenvalues come back down to about -1e-16 * max; anything
            # clearly negative means the kernel factor is not a covariance at all
            if lam[0] < -1e-8 * max(abs(lam[-1]), 1.0):
                raise NonPositiveDefiniteError(
                    f"Kronecker factor {f} (0 = inputs) is not positive semi-definite: smallest "
                    f"eigenvalue {lam[0]:.3e}, largest {lam[-1]:.3e}. Each matrix the kernel "
                    f"returns must be a covariance matrix.")
            self.eigenvalues.append(np.maximum(lam, 0.0))
            self.eigenvectors.append(Q)
        # (Lambda + 1)^-1 as a tensor: every solve, the trace terms and the posterior variance use it
        self.inv_spectrum = 1.0 / (_outer(self.eigenvalues) + 1.0)

    def _whiten(self, f, M):
        s = 1.0 / np.sqrt(self.noise_factors[f])
        return s[:, None] * np.asarray(M, dtype=float) * s[None, :]

    def _scale(self, T, power):
        """T times D^power, applied one axis at a time."""
        for axis, d in enumerate(self.noise_factors):
            shape = [1] * len(self.sizes)
            shape[axis] = -1
            T = T * (d ** power).reshape(shape)
        return T

    def solve(self, b):
        b = np.asarray(b, dtype=float)
        T = self._scale(b.reshape(self.sizes), -0.5)
        T = kronecker_mode_product(T, [Q.T for Q in self.eigenvectors]) * self.inv_spectrum
        T = kronecker_mode_product(T, self.eigenvectors)
        return self._scale(T, -0.5).reshape(b.shape)

    def logdet(self):
        n = int(np.prod(self.sizes))
        noise = sum(n / len(d) * np.sum(np.log(d)) for d in self.noise_factors)
        return float(-np.sum(np.log(self.inv_spectrum)) + noise)

    def diag_inverse(self):
        """diag((K + V)^-1) as a tensor, for the noise terms of the likelihood gradient."""
        T = kronecker_mode_product(self.inv_spectrum, [Q ** 2 for Q in self.eigenvectors])
        return self._scale(T, -1.0)

    def project(self, f, M):
        """Q_f^T D_f^-1/2 M: the columns of M (rows along axis f) in factor f's whitened eigenbasis."""
        return self.eigenvectors[f].T @ (np.asarray(M, dtype=float) / np.sqrt(self.noise_factors[f])[:, None])

    def trace_matrix(self, f):
        """T_f with tr((K + V)^-1 (F_0 kron ... dF ... kron F_m)) = <T_f, dF> for any dF of factor f.

        In the whitened eigenbasis every other factor is its diagonal of eigenvalues, so the
        trace only weights the eigenvectors of factor f: T_f = D_f^-1/2 Q_f diag(c) Q_f^T D_f^-1/2,
        with c the inverse spectrum summed against the other factors' eigenvalues. O(N + n_f^3).
        """
        others = [None if g == f else lam[None, :] for g, lam in enumerate(self.eigenvalues)]
        c = kronecker_mode_product(self.inv_spectrum, others).ravel()
        Q = self.eigenvectors[f]
        return self._whiten(f, (Q * c) @ Q.T)

    def factor_gradients(self, factors, KVinvY):
        """dL/dF_f for every factor: the gradient of the log marginal likelihood with respect
        to each factor matrix, at alpha = (K + V)^-1 (y - m) given as ``KVinvY``.

        dL = 1/2 alpha^T dK alpha - 1/2 tr((K + V)^-1 dK), and for dK = F_0 kron .. dF_f .. kron F_m
        both terms are inner products with dF_f: the data term with alpha contracted against
        all other factors (M_f), the trace term with :py:meth:`trace_matrix`. So
        G_f = (M_f - T_f) / 2, and any hyperparameter's derivative is sum_f <G_f, dF_f/dh>:
        O(sum n_f^2) per hyperparameter instead of O(N sum n_f).
        """
        alpha = np.asarray(KVinvY, dtype=float).reshape(self.sizes)
        gradients = []
        for f in range(len(self.sizes)):
            others = [g for g in range(len(self.sizes)) if g != f]
            T = kronecker_mode_product(alpha, [None if g == f else F for g, F in enumerate(factors)])
            M = np.tensordot(alpha, T, axes=(others, others))
            gradients.append(0.5 * (M - self.trace_matrix(f)))
        return gradients


def calculate_kronecker_factorization(factors, V):
    """Factor K + V for ``GP(multi_task_mode='kronecker')``: ``factors`` = [K_x, F_1, ..., F_m] and ``V``
    the noise variances, one per input, the same for every output."""
    st = time.time()
    sizes = [len(F) for F in factors]
    if sparse.issparse(V) or np.ndim(V) != 1 or len(V) != sizes[0]:
        raise ValueError(
            "Kronecker mode needs the noise as a vector of variances, one per input point and the "
            "same for every output. Correlated noise belongs in the kernel function.")
    d = np.asarray(V, dtype=float)
    if not np.all(np.isfinite(d)) or np.any(d <= 0.0):
        raise ValueError("Kronecker mode needs strictly positive, finite noise variances.")
    factor = KroneckerFactorization(factors, [d] + [np.ones(n) for n in sizes[1:]])
    logger.debug("Kronecker factorization compute time: {} seconds. (factor sizes {})",
                 time.time() - st, tuple(sizes))
    return factor


def _as_symmetric_csr(KV):
    assert sparse.issparse(KV)
    A = KV.tocsr().astype(np.float64)
    return ((A + A.T) * 0.5).tocsr()


def _shifted_dense_cholesky(matrix, options=None):
    settings = _options(options).preconditioner
    base_shift = float(settings.shift)
    growth = float(settings.shift_growth)
    attempts = int(settings.shift_attempts)
    eye = np.eye(matrix.shape[0], dtype=matrix.dtype)
    last_exc = None
    shift = base_shift

    for _ in range(max(attempts, 1)):
        try:
            local_matrix = matrix if shift == 0.0 else matrix + shift * eye
            return cho_factor(local_matrix, lower=True), shift
        except Exception as exc:
            last_exc = exc
            shift = 1e-10 if shift == 0.0 else shift * growth

    raise np.linalg.LinAlgError(f"Local Cholesky factorization failed after shifted retries: {last_exc}")


def _build_graph_blocks(KV, block_size):
    A = _as_symmetric_csr(KV)
    n = A.shape[0]
    block_size = max(int(block_size), 1)
    assigned = np.zeros(n, dtype=bool)
    blocks = []

    for seed in range(n):
        if assigned[seed]:
            continue
        queue = deque([seed])
        queued = {seed}
        block = []

        while queue and len(block) < block_size:
            node = queue.popleft()
            # a queued node can be claimed by an earlier block before it is popped;
            # BFS order makes that hard to force deterministically in a test
            if assigned[node]:  # pragma: no cover - depends on BFS ordering
                continue
            assigned[node] = True
            block.append(node)
            start, end = A.indptr[node], A.indptr[node + 1]
            for neighbor in A.indices[start:end]:
                neighbor = int(neighbor)
                if neighbor == node or assigned[neighbor] or neighbor in queued:
                    continue
                queued.add(neighbor)
                queue.append(neighbor)

        blocks.append(np.array(block, dtype=int))

    return blocks


def _expand_block_overlap(KV, block, overlap):
    A = _as_symmetric_csr(KV)
    overlap = max(int(overlap), 0)
    expanded = set(int(i) for i in block)
    frontier = set(expanded)

    for _ in range(overlap):
        if not frontier:
            break
        next_frontier = set()
        for node in frontier:
            start, end = A.indptr[node], A.indptr[node + 1]
            for neighbor in A.indices[start:end]:
                neighbor = int(neighbor)
                if neighbor not in expanded:
                    expanded.add(neighbor)
                    next_frontier.add(neighbor)
        frontier = next_frontier

    return np.array(sorted(expanded), dtype=int)


def _build_blockwise_operator(shape, local_models, dtype):
    def matvec(x):
        x = np.asarray(x, dtype=dtype)
        result = np.zeros(shape[0], dtype=dtype)
        for model in local_models:
            local_rhs = x[model["indices"]]
            local_solution = cho_solve(model["factor"], local_rhs)
            result[model["indices"]] += local_solution
        return result

    return sparse.linalg.LinearOperator(shape, matvec=matvec, rmatvec=matvec, dtype=dtype)


def _build_block_jacobi_preconditioner(KV, options=None):
    options = _options(options)
    A = _as_symmetric_csr(KV)
    block_size = options.preconditioner.block_size
    blocks = _build_graph_blocks(A, block_size)
    local_models = []
    for block in blocks:
        local_matrix = A[block][:, block].toarray()
        factor, shift = _shifted_dense_cholesky(local_matrix, options)
        local_models.append({"indices": block, "factor": factor, "shift": shift})

    factor = {
        "type": "block_jacobi",
        "blocks": blocks,
        "local_models": local_models,
    }
    operator = _build_blockwise_operator(A.shape, local_models, A.dtype)
    return factor, operator


def _build_additive_schwarz_preconditioner(KV, options=None):
    options = _options(options)
    A = _as_symmetric_csr(KV)
    block_size = options.preconditioner.block_size
    overlap = options.preconditioner.schwarz_overlap
    base_blocks = _build_graph_blocks(A, block_size)
    local_models = []

    for base_block in base_blocks:
        local_indices = _expand_block_overlap(A, base_block, overlap)
        local_matrix = A[local_indices][:, local_indices].toarray()
        factor, shift = _shifted_dense_cholesky(local_matrix, options)
        local_models.append(
            {
                "indices": local_indices,
                "core": base_block,
                "factor": factor,
                "shift": shift,
            }
        )

    factor = {
        "type": "additive_schwarz",
        "blocks": base_blocks,
        "overlap": overlap,
        "local_models": local_models,
    }
    operator = _build_blockwise_operator(A.shape, local_models, A.dtype)
    return factor, operator


def _build_ic0_factor(KV, options=None):
    """Pure-Python IC(0) preconditioner.

    Correct but slow; intended only as a legacy/debugging path. Falls back to
    increasing diagonal shifts if a non-positive pivot is encountered.
    """
    options = _options(options)
    A = _as_symmetric_csr(KV)
    n = A.shape[0]
    base_shift = float(options.preconditioner.shift)
    growth = float(options.preconditioner.shift_growth)
    attempts = int(options.preconditioner.shift_attempts)
    last_exc = None
    shift = base_shift

    for _ in range(max(attempts, 1)):
        try:
            A_shifted = A if shift == 0.0 else A + sparse.eye(n, format="csr", dtype=A.dtype) * shift
            lower = sparse.tril(A_shifted, format="csr")
            diag = np.zeros(n, dtype=np.float64)
            rows = []

            for i in range(n):
                start, end = lower.indptr[i], lower.indptr[i + 1]
                row_cols = lower.indices[start:end]
                row_vals = lower.data[start:end]
                diag_val = None
                original_entries = {}

                for col, value in zip(row_cols, row_vals):
                    col = int(col)
                    value = float(value)
                    if col < i:
                        original_entries[col] = value
                    elif col == i:
                        diag_val = value

                if diag_val is None:
                    raise np.linalg.LinAlgError(f"IC(0) encountered a missing diagonal at row {i}")

                computed_entries = {}
                for j in sorted(original_entries):
                    row_j = rows[j]
                    if len(computed_entries) < len(row_j):
                        coupling = sum(
                            value * row_j.get(k, 0.0)
                            for k, value in computed_entries.items()
                        )
                    else:
                        coupling = sum(
                            computed_entries.get(k, 0.0) * value
                            for k, value in row_j.items()
                        )
                    computed_entries[j] = (original_entries[j] - coupling) / diag[j]

                diag_sq = diag_val - sum(value * value for value in computed_entries.values())
                if diag_sq <= 0.0:
                    raise np.linalg.LinAlgError(f"IC(0) produced a non-positive pivot at row {i}")
                diag[i] = np.sqrt(diag_sq)
                rows.append(computed_entries)

            indptr = [0]
            indices = []
            data = []
            for i, row in enumerate(rows):
                for j, value in row.items():
                    indices.append(int(j))
                    data.append(float(value))
                indices.append(i)
                data.append(float(diag[i]))
                indptr.append(len(indices))

            L = sparse.csr_matrix(
                (
                    np.asarray(data, dtype=np.float64),
                    np.asarray(indices, dtype=np.int32),
                    np.asarray(indptr, dtype=np.int32),
                ),
                shape=A.shape,
            )
            LT = L.transpose().tocsr()

            def solve(vector):
                vector = np.asarray(vector, dtype=np.float64)
                y = spsolve_triangular(L, vector, lower=True)
                return spsolve_triangular(LT, y, lower=False)

            factor = {
                "type": "native_incomplete_cholesky",
                "diag": diag,
                "rows": rows,
                "L": L,
                "LT": LT,
                "shift": shift,
            }
            operator = _build_dtype_adapted_operator(A.shape, solve, factor_dtype=np.float64)
            return factor, operator
        except Exception as exc:
            last_exc = exc
            shift = 1e-10 if shift == 0.0 else shift * growth

    raise np.linalg.LinAlgError(f"IC(0) preconditioner construction failed after shifted retries: {last_exc}")


def _build_dtype_adapted_operator(shape, solve, factor_dtype, operator_dtype=np.float64):
    factor_dtype = np.dtype(factor_dtype)
    operator_dtype = np.dtype(operator_dtype)

    def _apply(vec):
        arr = np.asarray(vec, dtype=operator_dtype)
        if arr.ndim == 1:
            solved = solve(np.asarray(arr, dtype=factor_dtype))
            return np.asarray(solved, dtype=operator_dtype)
        columns = [
            np.asarray(solve(np.asarray(arr[:, i], dtype=factor_dtype)), dtype=operator_dtype)
            for i in range(arr.shape[1])
        ]
        return np.column_stack(columns)

    return sparse.linalg.LinearOperator(
        shape,
        matvec=_apply,
        rmatvec=_apply,
        matmat=_apply,
        dtype=operator_dtype,
    )


def _build_ilu_preconditioner(KV, options=None):
    options = _options(options)
    A = KV.tocsc()
    settings = options.preconditioner
    spilu_kwargs = {"drop_tol": settings.ilu_drop_tol, "fill_factor": settings.ilu_fill_factor}
    if settings.ilu_drop_rule is not None:
        spilu_kwargs["drop_rule"] = settings.ilu_drop_rule
    if settings.ilu_permc_spec is not None:
        spilu_kwargs["permc_spec"] = settings.ilu_permc_spec
    if settings.ilu_diag_pivot_thresh is not None:
        spilu_kwargs["diag_pivot_thresh"] = settings.ilu_diag_pivot_thresh

    factor = sparse.linalg.spilu(A, **spilu_kwargs)
    operator = _build_dtype_adapted_operator(A.shape, factor.solve, factor_dtype=A.dtype)
    return factor, operator


def _shift_retry_ilupp_factor(A, build_fn, label, options):
    """Try ``build_fn(A)`` with progressively larger diagonal shifts.

    Mirrors the shift-retry policy of the native IC(0) path
    (:func:`_build_ic0_factor`) using the shared ``options.preconditioner.shift`` /
    ``shift_growth`` / ``shift_attempts`` (defaults: 0.0 / 10.0 / 5). Useful when an
    ``ilupp`` factorization fails because of a non-PD or near-singular pivot in K+V.
    """
    settings = _options(options).preconditioner
    shift = float(settings.shift)
    growth = float(settings.shift_growth)
    attempts = int(settings.shift_attempts)
    n = A.shape[0]
    last_exc = None
    for _ in range(max(attempts, 1)):
        A_try = A if shift == 0.0 else (A + shift * sparse.eye(n, format="csr"))
        try:
            return build_fn(A_try)
        except Exception as exc:
            last_exc = exc
            shift = max(shift * growth, 1e-12)
    raise np.linalg.LinAlgError(
        f"{label} preconditioner construction failed after "
        f"{attempts} shifted retries: {last_exc}"
    )


def _build_ichol0_preconditioner(KV, options=None):
    try:
        import ilupp
    except ImportError as exc:
        _raise_missing_ilupp("ichol0", exc)

    A = _as_symmetric_csr(KV).astype(np.float64)
    factor = _shift_retry_ilupp_factor(A, ilupp.IChol0Preconditioner, "IChol0", options)
    operator = _build_dtype_adapted_operator(A.shape, factor.dot, factor_dtype=np.float64)
    return factor, operator


def _build_ichol_preconditioner(KV, options=None):
    options = _options(options)
    try:
        import ilupp
    except ImportError as exc:
        _raise_missing_ilupp("ichol", exc)

    A = _as_symmetric_csr(KV).astype(np.float64)
    add_fill_in = int(options.preconditioner.ichol_fill_in)
    threshold = float(options.preconditioner.ichol_threshold)

    def _build(A_try):
        return ilupp.ICholTPreconditioner(
            A_try, add_fill_in=add_fill_in, threshold=threshold
        )

    factor = _shift_retry_ilupp_factor(A, _build, "ICholT", options)
    operator = _build_dtype_adapted_operator(A.shape, factor.dot, factor_dtype=np.float64)
    return factor, operator


def _build_amg_preconditioner(KV, options=None):
    options = _options(options)
    try:
        import pyamg
    except ImportError as exc:  # pragma: no cover - pyamg is a declared test dependency
        raise ImportError("pyamg is required for options.preconditioner.type='amg'") from exc

    A = _as_symmetric_csr(KV)
    settings = options.preconditioner
    solver_kwargs = {"max_levels": settings.amg_max_levels, "max_coarse": settings.amg_max_coarse}
    for name in ("strength", "symmetry", "presmoother", "postsmoother"):
        value = getattr(settings, "amg_" + name)
        if value is not None:
            solver_kwargs[name] = value

    factor = pyamg.smoothed_aggregation_solver(A, **solver_kwargs)
    operator = factor.aspreconditioner(cycle=settings.amg_cycle)
    return factor, operator


def _preconditioner_is_finite(factor):
    """Whether every stored number of a preconditioner factor is finite.

    An incomplete factorization can break down without raising: ilupp's IC(0) on a smooth
    covariance matrix in random point order returns a factor full of NaN, and every CG
    iteration with it is NaN. Inspected per factor type -- sparse and dense arrays, the
    dicts of the native IC / block-Jacobi / Schwarz builders, SuperLU's L and U, ilupp's
    ``factors()``, and the matrices on every pyamg level; anything else counts as finite.
    """
    if factor is None or isinstance(factor, (str, bytes, bool)):
        return True
    if sparse.issparse(factor):
        return bool(np.all(np.isfinite(factor.data)))
    if isinstance(factor, np.ndarray):
        return not np.issubdtype(factor.dtype, np.number) or bool(np.all(np.isfinite(factor)))
    if isinstance(factor, (int, float, np.number)):
        return bool(np.isfinite(factor))
    if isinstance(factor, dict):
        return all(_preconditioner_is_finite(value) for value in factor.values())
    if isinstance(factor, (list, tuple)):
        return all(_preconditioner_is_finite(value) for value in factor)
    if callable(getattr(factor, "factors", None)):                      # ilupp
        return _preconditioner_is_finite(list(factor.factors()))
    if hasattr(factor, "L") and hasattr(factor, "U"):                   # scipy SuperLU (spilu)
        return _preconditioner_is_finite([factor.L, factor.U])
    if hasattr(factor, "levels"):                                       # pyamg multilevel solver
        return _preconditioner_is_finite([getattr(level, name) for level in factor.levels
                                          for name in ("A", "P", "R") if hasattr(level, name)])
    return True


def calculate_sparse_preconditioner(KV, options=None):
    """Return ``(factor, operator)`` for the requested sparse preconditioner.

    The ``operator`` is a ``scipy.sparse.linalg.LinearOperator`` ready to pass
    as the ``M=`` argument to ``cg`` / ``minres``.  The type is selected by
    ``options.preconditioner.type`` (default ``"ilu"``); supported values are listed in
    :py:class:`gpnova.options.PreconditionerOptions`.
    """
    options = _options(options)
    assert sparse.issparse(KV)
    preconditioner_type = options.preconditioner.resolved_type
    st = time.time()
    logger.debug("{} preconditioner construction in progress ...", preconditioner_type)

    builders = {
        "ilu": _build_ilu_preconditioner,
        "native_incomplete_cholesky": _build_ic0_factor,
        "ichol0": _build_ichol0_preconditioner,
        "ichol": _build_ichol_preconditioner,
        "block_jacobi": _build_block_jacobi_preconditioner,
        "additive_schwarz": _build_additive_schwarz_preconditioner,
        "amg": _build_amg_preconditioner,
    }

    # _normalize_sparse_preconditioner_type rejects unknown names before this point
    if preconditioner_type not in builders:  # pragma: no cover - defensive
        raise ValueError(
            "Unknown sparse preconditioner type "
            f"{preconditioner_type!r}. Expected one of {sorted(builders)}."
        )

    factor, operator = builders[preconditioner_type](KV, options=options)
    if not _preconditioner_is_finite(factor):
        # a factorization that broke down silently; callers treat this as a failed build
        # and solve without a preconditioner, with MINRES
        raise np.linalg.LinAlgError(
            f"{preconditioner_type} preconditioner contains non-finite values: the incomplete "
            f"factorization broke down (common for an incomplete Cholesky of a smooth, "
            f"non-diagonally-dominant K+V)")
    if isinstance(factor, dict):
        factor.setdefault("type", preconditioner_type)
    # Same shape of message as the solvers it feeds, so a gp2Scale debug log reads as one
    # timeline: how long the preconditioner cost, against how long the solve it bought.
    logger.debug("{} preconditioner compute time: {} seconds. (n = {}, K+V nnz = {})",
                 preconditioner_type, time.time() - st, KV.shape[0], KV.nnz)
    return factor, operator


# --------------------------------------------------------------------------
# Sparse iterative solvers
# --------------------------------------------------------------------------

def _normalize_rhs(vec):
    vec = np.asarray(vec, dtype=np.float64)
    if np.ndim(vec) == 1:
        vec = vec.reshape(len(vec), 1)
    return vec


def _normalize_initial_guess(x0, shape):
    """Reshape/zero-pad ``x0`` so it matches ``(n_rows, n_rhs_columns)``.

    Replaces the historic 1-d-only ``np.append`` zero-pad that silently
    flattened 2-d guesses.
    """
    if x0 is None:
        return None
    guess = np.asarray(x0, dtype=np.float64)
    if guess.ndim == 1:
        guess = guess.reshape(-1, 1)
    if guess.shape[1] == 1 and shape[1] > 1:
        guess = np.repeat(guess, shape[1], axis=1)
    if guess.shape[1] != shape[1]:
        raise ValueError(
            f"Initial guess has {guess.shape[1]} columns but the RHS has {shape[1]} columns."
        )
    if guess.shape[0] < shape[0]:
        padding = np.zeros((shape[0] - guess.shape[0], guess.shape[1]), dtype=guess.dtype)
        guess = np.vstack([guess, padding])
    elif guess.shape[0] > shape[0]:
        guess = guess[:shape[0], :]
    return guess


def _column_initial_guess(x0, column_index):
    if x0 is None:
        return None
    if x0.ndim == 1:
        return x0
    return x0[:, min(column_index, x0.shape[1] - 1)]


def _apply_linear_operator(operator, matrix):
    if matrix.size == 0:
        return np.zeros_like(matrix)
    if hasattr(operator, "matmat"):
        try:
            return np.asarray(operator.matmat(matrix), dtype=np.float64)
        except Exception:
            pass
    return np.column_stack([np.asarray(operator @ matrix[:, i], dtype=np.float64)
                            for i in range(matrix.shape[1])])


def _apply_preconditioner(M, residual):
    if M is None:
        return residual.copy()
    return _apply_linear_operator(M, residual)


def _block_conjugate_gradient(KV, vec, cg_tol, x0=None, M=None, maxiter=None):
    """Block conjugate gradient for symmetric PD systems with multiple RHS.

    Falls back to scipy's single-RHS ``cg`` when there is only one column.
    Returns ``(X, exit_code)`` where ``exit_code == 0`` means converged.
    """
    vec = _normalize_rhs(vec)
    x0 = _normalize_initial_guess(x0, vec.shape)
    n, rhs_count = vec.shape
    if rhs_count == 1:
        rhs = vec[:, 0]
        initial_guess = None if x0 is None else x0[:, 0]
        solution, exit_code = cg(KV, rhs, M=M, rtol=cg_tol, x0=initial_guess, maxiter=maxiter)
        return solution.reshape(n, 1), exit_code

    X = np.zeros((n, rhs_count), dtype=np.float64) if x0 is None else x0.copy()
    R = vec - _apply_linear_operator(KV, X)
    rhs_norm = np.linalg.norm(vec, axis=0)
    rhs_norm[rhs_norm == 0.0] = 1.0
    rel_residual = np.linalg.norm(R, axis=0) / rhs_norm
    if np.max(rel_residual) <= cg_tol:
        return X, 0

    Z = _apply_preconditioner(M, R)
    P = Z.copy()
    G = R.T @ Z
    if maxiter is None:
        maxiter = 10 * n
    last_exit_code = 1

    for _ in range(max(maxiter, 1)):
        AP = _apply_linear_operator(KV, P)
        H = P.T @ AP
        try:
            alpha = np.linalg.solve(H, G)
        except np.linalg.LinAlgError:
            last_exit_code = 2
            break

        X = X + P @ alpha
        R = R - AP @ alpha
        rel_residual = np.linalg.norm(R, axis=0) / rhs_norm
        if np.max(rel_residual) <= cg_tol:
            return X, 0

        Z = _apply_preconditioner(M, R)
        G_new = R.T @ Z
        try:
            beta = np.linalg.solve(G, G_new)
        # a rank-deficient block usually breaks down in the alpha solve above first
        except np.linalg.LinAlgError:  # pragma: no cover - numerical breakdown
            last_exit_code = 3
            break
        P = Z + P @ beta
        G = G_new

    return X, last_exit_code


def _import_imate_logdet():
    """Import imate's ``logdet``, undoing the global warning capture it installs.

    Importing imate calls ``logging.captureWarnings(True)``, which redirects every
    Python warning to the ``py.warnings`` logger -- and that logger gets a
    ``NullHandler``, so from that moment on warnings are silently discarded
    process-wide. Not just gpNova's: numpy's, scipy's, everything. Since gpNova imports
    imate on the first stochastic log-determinant, every gp2Scale training run would
    otherwise go quiet, including the GPU-request warnings right above.

    Only a change imate actually made is undone, and it is restored to whatever was in
    place before, so a caller who set up their own ``showwarning`` keeps it.

    imate is not a dependency of gpNova, so its absence is reported with what to do about it:
    a sparse K reaches this point without ``gp2Scale``, whose own check never ran then.
    """
    showwarning_before = warnings.showwarning
    try:
        from imate import logdet as imate_logdet
    except ImportError as error:
        raise ImportError("The stochastic log-determinant of a sparse K + V needs the imate package, which "
                          "gpNova does not install: `pip install imate`. Without it, linalg_mode='sparseLU' "
                          "computes the log-determinant exactly.") from error
    if warnings.showwarning is not showwarning_before:
        warnings.showwarning = showwarning_before
    return imate_logdet


def _jacobi_scaled(KV):
    """(D^-1/2 KV D^-1/2, sum(log d)) for D = diag(KV): log|KV| = log|A| + sum(log d), exactly.

    A shares KV's index arrays; only its values are new (one array of nnz). A diagonal that is
    not positive (KV not positive definite) is left to fail where it would without scaling:
    KV is returned unchanged, with shift 0.
    """
    KV = KV.tocsr()
    d = np.asarray(KV.diagonal(), dtype=float)
    if not np.all(d > 0): return KV, 0.0
    s = 1.0 / np.sqrt(d)
    data = KV.data * np.repeat(s, np.diff(KV.indptr))
    data *= s[KV.indices]
    A = sparse.csr_matrix((data, KV.indices, KV.indptr), shape=KV.shape)
    return A, float(np.sum(np.log(d)))


def calculate_random_logdet(KV, compute_device, options=None, info_out=None):
    """Estimate log|det KV| for a sparse matrix via stochastic Lanczos quadrature (imate).

    Parameters
    ----------
    KV : sparse matrix
        The matrix whose log-determinant is estimated.
    compute_device : str
        ``"cpu"`` or ``"gpu"``.
    options : GPOptions or dict, optional
        ``options.logdet`` (:py:class:`gpnova.options.LogdetOptions`): ``lanczos_degree``,
        the accuracy targets ``error_rtol`` (relative to |log|KV||; 0.01 when neither target
        is given) and ``error_atol`` (absolute; the looser of the two applies), and the
        probe-count bounds ``min_num_samples`` / ``max_num_samples``. The probe count is the
        fidelity dial of this estimator: its noise falls as 1/sqrt(t) while its cost grows
        as t.
    info_out : dict, optional
        If given, populated with ``variance`` (the variance of the returned estimate),
        ``num_samples_used``, ``absolute_error`` and ``relative_error``. This is how the
        stochastic estimator reports its own precision to a noise-aware caller.

    Returns
    -------
    logdet : float
    """
    options = _options(options)
    assert sparse.issparse(KV), "KV must be sparse for stochastic logdet"
    logger.debug("calculate_random_logdet")
    imate_logdet = _import_imate_logdet()
    st = time.time()
    reason = _imate_gpu_unavailable_reason() if compute_device == "gpu" else None
    gpu = compute_device == "gpu" and reason is None
    if compute_device == "gpu" and not gpu:
        warnings.warn(f"A GPU was requested for the stochastic log-determinant, but {reason}. "
                      f"Computing on the CPU.", stacklevel=2)

    settings = options.logdet
    lanczos_degree = settings.lanczos_degree
    verbose = settings.verbose
    print_info = settings.print_info
    min_num_samples = settings.min_num_samples
    max_num_samples = settings.max_num_samples
    error_atol = settings.error_atol
    error_rtol = settings.error_rtol
    # The default target is relative, 1%: the magnitude of log|KV|, and with it of the
    # likelihood, varies too strongly across problems for one absolute target to fit them all.
    if error_atol is None and error_rtol is None: error_rtol = 0.01
    error_atol = 0.0 if error_atol is None else float(error_atol)

    # Jacobi scaling: imate estimates log|A|, A = D^-1/2 KV D^-1/2 with a unit diagonal, and the
    # exact sum(log d) is added back. The identity is exact; the Lanczos quadrature's bias shrinks
    # with the spread of the diagonal it no longer sees (roadmap 3.2.10).
    KV, shift = _jacobi_scaled(KV) if settings.jacobi else (KV, 0.0)

    # A relative target is never passed to imate: it stops sampling once its error is below
    # max(error_atol, error_rtol * mean) -- the signed mean, not |mean| (imate <= 0.29.11,
    # convergence_tools.cpp) -- so for a negative log-determinant, the common case, a
    # relative target can never be met and every call ran all max_num_samples probes. A
    # short pilot run estimates |log det| instead and converts the relative target into an
    # absolute one. The pilot only sets the stopping threshold; the returned value comes
    # from the full run. Unnecessary when the probe count is fixed.
    if error_rtol and max_num_samples > min_num_samples:
        pilot = imate_logdet(KV, method='slq', min_num_samples=min_num_samples,
                             max_num_samples=min_num_samples, lanczos_degree=lanczos_degree,
                             gpu=gpu, plot=False, verbose=False, orthogonalize=0)
        # relative to log|KV| itself, not to the smaller log|A|, which would tighten the target
        error_atol = max(error_atol, float(error_rtol) * abs(float(pilot) + shift))

    logdet, info_slq = imate_logdet(KV, method='slq', min_num_samples=min_num_samples,
                                    max_num_samples=max_num_samples,
                                    lanczos_degree=lanczos_degree, error_atol=error_atol,
                                    error_rtol=0.0, gpu=gpu,
                                    return_info=True, plot=False, verbose=verbose, orthogonalize=0)
    logdet = logdet + shift
    logger.debug("Stochastic Lanczos logdet() compute time: {} seconds", time.time() - st)
    if print_info: logger.debug(info_slq)
    assert np.isscalar(logdet), "stochastic logdet result must be scalar"
    # The estimator knows its own precision: SLQ averages `t` independent Hutchinson
    # probes, so the variance of the returned mean is the sample variance over probes
    # divided by t. It used to be discarded, but it is exactly what a noise-aware
    # consumer needs -- `method='bo'` feeds it in as the observation noise of the
    # marginal likelihood rather than making the user estimate it. Reported through an
    # optional out-parameter so the return type stays a bare scalar for every existing
    # caller.
    if info_out is not None:
        try:
            conv = info_slq["convergence"]
            n_used = int(conv["num_samples_used"])
            samples = np.asarray(conv["samples"], dtype=float)[:n_used]
            samples = samples[np.isfinite(samples)]
            variance = float(np.var(samples, ddof=1) / len(samples)) if len(samples) > 1 else None
            info_out.update({
                "variance": variance,
                "num_samples_used": n_used,
                "absolute_error": float(info_slq["error"]["absolute_error"]),
                "relative_error": float(info_slq["error"]["relative_error"]),
                "jacobi_shift": shift,   # sum(log diag(KV)), exact; 0.0 without scaling
            })
        except Exception:  # pragma: no cover
            info_out.update({"variance": None})
    return logdet


def calculate_sparse_minres(KV, vec, x0=None, M=None, options=None, compute_device="cpu"):
    """Solve the sparse symmetric system ``KV x = vec`` with MINRES.

    Honors ``options.krylov.minres_tol`` and ``options.krylov.minres_maxiter``.  ``x0`` is reshaped /
    zero-padded to match ``vec`` before each per-column solve. ``minres_tol`` bounds the
    relative residual ``||b - KV x|| / ||b||``, as ``cg_tol`` does for CG: MINRES's own
    stopping test is looser, so it restarts until that holds
    (:py:func:`_minres_to_tolerance`); ``minres_maxiter`` applies to each run.

    With ``compute_device="gpu"`` and no preconditioner, the solve runs on the GPU engine
    :py:func:`get_gpu_engine` selects (pytorch or cupy): KV is copied to the device once for
    all columns and released afterwards, so the device memory is free again for the next
    user (imate's log-determinant copies the matrix to every GPU). Both engines run
    :py:func:`_minres`, scipy's algorithm written with array operators only. A
    preconditioner is a CPU object, so with ``M`` the solve stays on the CPU; so does a
    matrix that does not fit on the device (a warning says so).
    """
    options = _options(options)
    assert sparse.issparse(KV), "KV must be sparse for MINRES"
    st = time.time()
    minres_tol = options.krylov.minres_tol
    maxiter = options.krylov.minres_maxiter

    vec = _normalize_rhs(vec)
    x0 = _normalize_initial_guess(x0, vec.shape)
    res = None
    if compute_device == "gpu" and M is None:
        engine = get_gpu_engine(options)  # warns itself when no engine is usable
        if engine is not None:  # pragma: no cover - needs a GPU
            logger.debug("MINRES solve in progress on the GPU ({}, {}) ...", engine,
                         "cold start" if x0 is None else "warm start")
            res = _gpu_minres(KV, vec, x0, minres_tol, maxiter, engine, options)
    if res is None:
        logger.debug("MINRES solve in progress ({}) ...", "cold start" if x0 is None else "warm start")
        res = np.zeros(vec.shape)
        for i in range(vec.shape[1]):
            b = vec[:, i]
            run = partial(_scipy_minres_run, KV, b, M, maxiter)
            res[:, i], exit_code = _minres_to_tolerance(run, KV.dot, np.dot, b, _column_initial_guess(x0, i),
                                                        minres_tol)
            if exit_code != 0: warnings.warn(f"MINRES not successful (exit_code={exit_code})")
    logger.debug("MINRES compute time: {} seconds.", time.time() - st)
    assert np.ndim(res) == 2, "MINRES result must be 2-d"
    return res


#: Restarts of :py:func:`_minres_to_tolerance` after the first MINRES run; one is usually enough.
_MINRES_RESTARTS = 4


def _scipy_minres_run(KV, b, M, maxiter, x, rtol):
    """One run of scipy's MINRES from ``x``: (x, info)."""
    return minres(KV, b, M=M, rtol=rtol, x0=x, maxiter=maxiter)


def _minres_to_tolerance(run, matvec, inner, b, x, rtol):
    """MINRES until ``||b - A x|| <= rtol ||b||``, the relative residual CG stops at.

    MINRES's own test (Paige and Saunders; scipy's and :py:func:`_minres`) is
    ``||r|| <= rtol ||A|| ||x||``, looser by the factor ``||A|| ||x|| / ||b||``, which can
    reach the condition number of A. Measured on sparse Wendland K+V (N = 8000), the
    default 1e-5 left relative residuals of 5e-4 to 3e-3 and solutions 6% to 89% off,
    where CG at the same tolerance was within 0.3%. So the true residual is checked after
    each run, and MINRES restarts from its result with its tolerance scaled down by the
    measured shortfall: the factor depends on A and the solution, both nearly settled.

    ``run(x, rtol)`` is one MINRES run from ``x`` (None: zero), returning ``(x, info)``;
    ``matvec`` and ``inner`` as in :py:func:`_minres`, so that this runs on the GPU too.
    Returns ``(x, info)``; info is the last run's, non-zero when it hit ``maxiter`` (then
    no restart). Warns when the restarts end above ``rtol``.
    """
    b_norm = np.sqrt(inner(b, b))
    run_rtol = rtol
    for _ in range(_MINRES_RESTARTS + 1):
        x, info = run(x, run_rtol)
        if info != 0 or b_norm == 0: return x, info
        r = b - matvec(x)
        residual = np.sqrt(inner(r, r)) / b_norm
        if residual <= rtol: return x, 0
        run_rtol *= 0.5 * rtol / residual
    warnings.warn(f"MINRES stopped at a relative residual of {residual:.1e}, above "
                  f"options.krylov.minres_tol={rtol:g}, after {_MINRES_RESTARTS} restarts. K+V may be "
                  f"too ill-conditioned for this tolerance in floating point.")
    return x, 0


def _minres(matvec, inner, b, x=None, rtol=1e-5, maxiter=None):
    """MINRES for a symmetric A, without preconditioner or shift: scipy's
    ``scipy.sparse.linalg.minres`` (Paige and Saunders), step for step, written with array
    operators and the two callables only, so that numpy, cupy and torch vectors all run it.

    ``matvec(v)`` is A v, ``inner(a, b)`` the dot product as a Python float. ``x`` is the
    initial guess (None: zero). Returns ``(x, info)``, info 0 on success and ``maxiter``
    when the iteration limit was reached, as scipy's.
    """
    n = b.shape[0]
    if maxiter is None: maxiter = 5 * n
    eps = float(np.finfo(np.float64).eps)
    r1 = b if x is None else b - matvec(x)
    x = 0.0 * b if x is None else x
    beta1 = inner(r1, r1)
    if beta1 == 0: return x, 0
    if inner(b, b) == 0: return b, 0
    beta1 = np.sqrt(beta1)
    y = r1
    oldb, beta, dbar, epsln, phibar, rhs1, rhs2 = 0.0, beta1, 0.0, 0.0, beta1, beta1, 0.0
    tnorm2, gmax, gmin, cs, sn = 0.0, 0.0, float(np.finfo(np.float64).max), -1.0, 0.0
    w = 0.0 * b
    w2 = w
    r2 = r1
    istop, itn = 0, 0
    while itn < maxiter:
        itn += 1
        v = (1.0 / beta) * y
        y = matvec(v)
        if itn >= 2: y = y - (beta / oldb) * r1
        alfa = inner(v, y)
        y = y - (alfa / beta) * r2
        r1, r2 = r2, y
        oldb = beta
        beta = inner(r2, y)
        if beta < 0: raise ValueError("non-symmetric matrix")  # pragma: no cover - A^T A has no negative norm
        beta = np.sqrt(beta)
        tnorm2 += alfa ** 2 + oldb ** 2 + beta ** 2
        if itn == 1 and beta / beta1 <= 10 * eps: istop = -1  # b is an eigenvector; terminate later
        oldeps = epsln
        delta = cs * dbar + sn * alfa
        gbar = sn * dbar - cs * alfa
        epsln = sn * beta
        dbar = -cs * beta
        root = np.hypot(gbar, dbar)
        gamma = max(np.hypot(gbar, beta), eps)
        cs, sn = gbar / gamma, beta / gamma
        phi = cs * phibar
        phibar = sn * phibar
        w1, w2 = w2, w
        w = (v - oldeps * w1 - delta * w2) * (1.0 / gamma)
        x = x + phi * w
        gmax, gmin = max(gmax, gamma), min(gmin, gamma)
        z = rhs1 / gamma
        rhs1, rhs2 = rhs2 - delta * z, -epsln * z
        Anorm = np.sqrt(tnorm2)
        ynorm = np.sqrt(inner(x, x))
        epsx = Anorm * ynorm * eps
        rnorm = phibar
        test1 = np.inf if ynorm == 0 or Anorm == 0 else rnorm / (Anorm * ynorm)
        test2 = np.inf if Anorm == 0 else root / Anorm
        Acond = gmax / gmin
        if istop == 0:
            if 1 + test2 <= 1: istop = 2
            if 1 + test1 <= 1: istop = 1
            if itn >= maxiter: istop = 6
            if Acond >= 0.1 / eps: istop = 4
            if epsx >= beta1: istop = 3
            if test2 <= rtol: istop = 2
            if test1 <= rtol: istop = 1
        if istop != 0: break
    return x, (maxiter if istop == 6 else 0)


def _gpu_minres(KV, vec, x0, rtol, maxiter, engine, options):  # pragma: no cover - needs a GPU
    """The columns of ``KV x = vec`` by :py:func:`_minres` on the GPU; None when KV does not
    fit on the device (warned), so that the caller solves on the CPU."""
    if engine == "torch" and _torch_gpu_device(options).type != "cuda":
        warnings.warn("GPU MINRES needs float64, which pytorch supports on CUDA devices only; solving on the CPU.")
        return None
    try:
        with _gpu_csr(KV, engine, options) as (matvec, inner, to_device, to_host):
            res = np.zeros(vec.shape)
            for i in range(vec.shape[1]):
                guess = _column_initial_guess(x0, i)
                b = to_device(vec[:, i])
                x, exit_code = _minres_to_tolerance(
                    lambda x, run_rtol: _minres(matvec, inner, b, x, rtol=run_rtol, maxiter=maxiter),
                    matvec, inner, b, None if guess is None else to_device(guess), rtol)
                res[:, i], x = to_host(x), None  # no device vector left when the memory is released
                if exit_code != 0: warnings.warn(f"MINRES not successful (exit_code={exit_code})")
            return res
    except (MemoryError, RuntimeError) as error:  # cupy's OutOfMemoryError, torch's
        if "out of memory" not in str(error).lower(): raise
        warnings.warn(f"K+V ({KV.nnz} stored entries) does not fit on the GPU for MINRES ({error}); "
                      f"solving on the CPU.")
        return None


class _gpu_csr:  # pragma: no cover - needs a GPU
    """A context manager: KV on the GPU as a CSR matrix, for pytorch or cupy, with the
    matrix-vector product, the dot product and the transfers :py:func:`_minres` needs.
    On exit the device memory is released, not only dereferenced: both engines keep
    freed blocks in a cache that another library (imate) cannot use."""

    def __init__(self, KV, engine, options):
        self.KV, self.engine, self.options = KV, engine, _options(options)

    def __enter__(self):
        try:
            return self._to_device()
        except BaseException:  # an allocation that failed half-way: release what was allocated
            self.__exit__(None, None, None)
            raise

    def _to_device(self):
        KV = self.KV
        self.device = None
        if self.engine == "torch":
            import torch
            device = _torch_gpu_device(self.options)
            # torch labels its CSR tensors "beta" with a UserWarning on first use; the one operation
            # used here, CSR @ dense vector, is mature, and the solver is checked against scipy's
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state",
                                        category=UserWarning)
                self.A = torch.sparse_csr_tensor(torch.from_numpy(KV.indptr), torch.from_numpy(KV.indices),
                                                 torch.from_numpy(np.asarray(KV.data, dtype=np.float64)),
                                                 size=KV.shape, device=device)
            # through self.A, never a captured A: __exit__ must drop the last reference
            return (lambda v: self.A @ v, lambda a, b: float(torch.dot(a, b)),
                    lambda x: torch.as_tensor(np.asarray(x, dtype=np.float64), device=device),
                    lambda t: t.cpu().numpy())
        import cupy as cp
        import cupyx.scipy.sparse as cusparse
        index = self.options.gpu.device_index
        device = cp.cuda.Device(cp.cuda.runtime.getDevice() if index is None else index)
        device.__enter__()
        self.device = device
        self.A = cusparse.csr_matrix((cp.asarray(KV.data, dtype=cp.float64), cp.asarray(KV.indices),
                                      cp.asarray(KV.indptr)), shape=KV.shape)
        return (lambda v: self.A @ v, lambda a, b: float(cp.dot(a, b)),
                lambda x: cp.asarray(x, dtype=cp.float64), cp.asnumpy)

    def __exit__(self, *exc):
        self.A = None
        if self.engine == "torch":
            import torch
            torch.cuda.empty_cache()
        else:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            if self.device is not None: self.device.__exit__(*exc)
        return False


#: CG iteration caps for ``options.krylov.cg_maxiter="auto"``, the default (scipy's
#: own default, 10 N, means a million iterations at N = 100 000). Plain CG on an
#: ill-conditioned K+V legitimately needs hundreds to a few thousand; a working
#: preconditioner gets there in tens (1-20 measured), so one that needs hundreds is not
#: working and CG gives up early, in favor of the MINRES fallback.
_DEFAULT_CG_MAXITER = 5000
_DEFAULT_PRECONDITIONED_CG_MAXITER = 500


class _NonFiniteIterate(Exception):
    pass


def _raise_if_not_finite(xk):
    if not np.all(np.isfinite(xk)):
        raise _NonFiniteIterate


def _cg_with_minres_fallback(KV, rhs, M, cg_tol, x0, maxiter, options, label="CG"):
    """One CG solve; on any failure, the same system with unpreconditioned MINRES.

    Failure is a non-zero exit code (not converged within ``maxiter``), or a non-finite
    iterate or result, which ends the CG run at the iteration it appears instead of
    letting it run on NaN to ``maxiter``.
    """
    try:
        x, exit_code = cg(KV, rhs, M=M, rtol=cg_tol, x0=x0, maxiter=maxiter,
                          callback=_raise_if_not_finite)
        reason = None if exit_code == 0 else f"not converged within {maxiter} iterations (exit_code={exit_code})"
        if reason is None and not np.all(np.isfinite(x)):  # pragma: no cover - the callback sees every iterate
            reason = "non-finite solution"
    except _NonFiniteIterate:
        reason = "non-finite iterate"
    if reason is None:
        return x
    warnings.warn(f"{label}{' (preconditioned)' if M is not None else ''} failed: {reason}. "
                  f"Falling back to unpreconditioned MINRES.")
    return calculate_sparse_minres(KV, rhs, x0=x0, M=None, options=options)[:, 0]


def calculate_sparse_conj_grad(KV, vec, x0=None, M=None, options=None):
    """Solve the sparse SPD system ``KV x = vec`` with conjugate gradients.

    Honors ``options.krylov.cg_tol``, ``options.krylov.cg_maxiter``, and block CG for
    several right-hand sides, ``options.krylov.block`` / ``block_size``.  ``x0`` is
    reshaped / zero-padded to match ``vec`` before each per-column solve.

    Capped at 5000 iterations, or 500 with a preconditioner, for ``cg_maxiter="auto"``
    (the default); ``cg_maxiter=None`` is scipy's default. A CG solve that fails -- not
    converged, or a non-finite iterate, as a broken preconditioner produces -- is redone
    with unpreconditioned MINRES, with a warning.
    """
    options = _options(options)
    assert sparse.issparse(KV), "KV must be sparse for CG"
    st = time.time()
    logger.debug("CG solve in progress ({}) ...", "cold start" if x0 is None else "warm start")
    settings = options.krylov
    cg_tol = settings.cg_tol
    maxiter = settings.cg_maxiter
    if maxiter == "auto":
        maxiter = _DEFAULT_CG_MAXITER if M is None else _DEFAULT_PRECONDITIONED_CG_MAXITER
    vec = _normalize_rhs(vec)
    x0 = _normalize_initial_guess(x0, vec.shape)

    if settings.block and vec.shape[1] > 1:
        block_size = vec.shape[1] if settings.block_size is None else settings.block_size
        block_size = max(1, min(block_size, vec.shape[1]))
        res = np.zeros(vec.shape)
        for start in range(0, vec.shape[1], block_size):
            stop = min(start + block_size, vec.shape[1])
            block_x0 = None if x0 is None else x0[:, start:stop]
            try:
                block_solution, exit_code = _block_conjugate_gradient(
                    KV,
                    vec[:, start:stop],
                    cg_tol,
                    x0=block_x0,
                    M=M,
                    maxiter=maxiter,
                )
                reason = None if exit_code == 0 else f"exit_code={exit_code}"
                if reason is None and not np.all(np.isfinite(block_solution)):
                    reason = "non-finite solution"
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
            if reason is not None:
                warnings.warn(f"Block CG failed ({reason}); falling back to unpreconditioned "
                              f"MINRES for this RHS block.")
                block_solution = calculate_sparse_minres(KV, vec[:, start:stop], x0=block_x0,
                                                         M=None, options=options)
            res[:, start:stop] = block_solution
        logger.debug("CG compute time: {} seconds.", time.time() - st)
        assert np.ndim(res) == 2, "CG result must be 2-d"
        return res

    res = np.zeros(vec.shape)
    for i in range(vec.shape[1]):
        initial_guess = _column_initial_guess(x0, i)
        res[:, i] = _cg_with_minres_fallback(KV, vec[:, i], M, cg_tol, initial_guess, maxiter, options)
    logger.debug("CG compute time: {} seconds.", time.time() - st)
    assert np.ndim(res) == 2, "CG result must be 2-d"
    return res


def calculate_sparse_solve(KV, vec, options=None):
    """Solve the sparse system ``KV x = vec`` with a direct sparse solver."""
    assert sparse.issparse(KV), "KV must be sparse for sparse direct solve"
    if np.ndim(vec) == 1: vec = vec.reshape(len(vec), 1)
    st = time.time()
    logger.debug("Sparse solve in progress ...")
    res = sparse.linalg.spsolve(KV.tocsc(), vec)
    logger.debug("Sparse solve compute time: {} seconds.", time.time() - st)
    if np.ndim(res) == 1: res = res.reshape(len(res), 1)
    return res


# --------------------------------------------------------------------------
# Cholesky rank-1 / rank-n updates
# --------------------------------------------------------------------------

def cholesky_update_rank_1(L, b, c, compute_device="cpu", options=None):
    """
    Extend a Cholesky factor by one row/column in O(n²).

    Given the lower-triangular Cholesky factor ``L`` of ``A``, returns the
    Cholesky factor of ``[[A, b], [b.T, c]]``.

    Parameters
    ----------
    L : (n, n) ndarray
        Lower-triangular Cholesky factor.
    b : (n,) ndarray
        Cross-covariance vector between existing and new point.
    c : float
        Variance of the new point.
    compute_device : {"cpu", "gpu"}, optional
    options : GPOptions or dict, optional
        ``options.gpu.engine`` selects ``"torch"`` or ``"cupy"``.

    Returns
    -------
    L_prime : (n+1, n+1) ndarray
        Updated lower-triangular Cholesky factor.

    Raises
    ------
    NonPositiveDefiniteError
        If the augmented matrix is not positive definite.
    """
    if compute_device == "cpu": L_prime = cholesky_update_rank_1_numpy(L, b, c)
    elif compute_device == "gpu":
        engine = get_gpu_engine(options)
        if engine == "torch":  # pragma: no cover
            L_prime = cholesky_update_rank_1_torch(L, b, c, options=options)
        elif engine == "cupy":  # pragma: no cover
            L_prime = cholesky_update_rank_1_cupy(L, b, c)
        else: L_prime = cholesky_update_rank_1_numpy(L, b, c)  # get_gpu_engine has warned
    else: raise Exception("No valid compute device found.")
    return L_prime


def cholesky_update_rank_1_numpy(L, b, c, options=None):
    """
    CPU (NumPy) implementation of :func:`cholesky_update_rank_1`.

    Parameters
    ----------
    L : (n, n) ndarray
        Lower-triangular Cholesky factor.
    b : (n,) ndarray
        Cross-covariance vector.
    c : float
        New-point variance.

    Returns
    -------
    L_prime : (n+1, n+1) ndarray
    """
    # Solve Lv = b for v
    v = solve_triangular(L, b, lower=True, check_finite=False)

    # Compute d
    disc = c - np.dot(v, v)
    if disc <= 0:
        raise NonPositiveDefiniteError(_rank1_update_non_pd_message(disc))
    d = np.sqrt(disc)

    # Form the new L'
    L_prime = np.block([
        [L, np.zeros((len(L), 1), dtype=L.dtype)],
        [v.T, d]
    ])
    return L_prime


def cholesky_update_rank_1_torch(L, b, c, options=None):   # pragma: no cover
    """
    Rank-1 Cholesky update on GPU using PyTorch.

    Parameters
    ----------
    L : (n, n) lower-triangular Cholesky factor on GPU
    b : (n,) or (n,1) vector on GPU
    c : scalar

    Returns
    -------
    L_prime : (n+1, n+1) updated lower-triangular Cholesky factor on GPU
    """
    import torch
    device = _torch_gpu_device(options)
    # Match b/c to L's dtype.
    target = L.dtype if hasattr(L, "dtype") else np.float64
    L_t = torch.as_tensor(L, device=device)
    b_t = torch.as_tensor(np.asarray(b, dtype=target), device=device)
    c_val = np.asarray(c, dtype=target).item() if np.ndim(c) == 0 else np.asarray(c, dtype=target)

    v = torch.linalg.solve_triangular(L_t, b_t.unsqueeze(1), upper=False).squeeze(1)

    # Compute d = sqrt(c - v^T v) with PD check
    disc = c_val - torch.dot(v, v)
    if float(disc) <= 0:
        raise NonPositiveDefiniteError(_rank1_update_non_pd_message(disc))
    d = torch.sqrt(disc)

    # Form new L'
    n = L_t.shape[0]
    L_prime = torch.zeros((n+1, n+1), device=L_t.device, dtype=L_t.dtype)
    L_prime[:n, :n] = L_t
    L_prime[:n, n] = 0.0
    L_prime[n, :n] = v
    L_prime[n, n] = d

    return L_prime.cpu().numpy()


def cholesky_update_rank_1_cupy(L, b, c):   # pragma: no cover
    """
    Rank-1 Cholesky update on GPU using CuPy.

    Parameters
    ----------
    L : (n, n) lower-triangular Cholesky factor (cupy array)
    b : (n,) vector (cupy array)
    c : scalar

    Returns
    -------
    L_prime : (n+1, n+1) updated lower-triangular Cholesky factor
    """
    import cupy as cp
    from cupyx.scipy.linalg import solve_triangular as cp_solve_triangular
    target = L.dtype
    L = cp.asarray(L)
    b = cp.asarray(np.asarray(b, dtype=target))
    c = np.asarray(c, dtype=target).item() if np.ndim(c) == 0 else np.asarray(c, dtype=target)
    # Solve L v = b
    v = cp_solve_triangular(L, b[:, None], lower=True).squeeze(1)

    # Compute d
    disc = c - cp.dot(v, v)
    if float(disc) <= 0:
        raise NonPositiveDefiniteError(_rank1_update_non_pd_message(disc))
    d = cp.sqrt(disc)

    # Form new L'
    n = L.shape[0]
    L_prime = cp.zeros((n+1, n+1), dtype=L.dtype)
    L_prime[:n, :n] = L
    L_prime[:n, n] = 0
    L_prime[n, :n] = v
    L_prime[n, n] = d

    return cp.asnumpy(L_prime)


def cholesky_update_rank_n(L, b, c, compute_device="cpu", options=None):
    """Extend ``L`` by ``b.shape[1]`` columns via sequential rank-1 Cholesky updates."""
    L_prime = L.copy()
    for i in range(b.shape[1]):
        L_prime = cholesky_update_rank_1(
            L_prime,
            np.append(b[:, i], c[0:i, i]),
            c[i, i],
            compute_device=compute_device,
            options=options,
        )
    return L_prime


# --------------------------------------------------------------------------
# Dense logdet / inverse / solve
# --------------------------------------------------------------------------

def calculate_logdet(A, compute_device='cpu', options=None):
    """Return log|det A|; GPU path tries torch then cupy, falls back to numpy."""
    logger.debug("calculate_logdet")
    if compute_device == "cpu":
        s, logdet = np.linalg.slogdet(A)
        assert np.isscalar(logdet), "logdet must be scalar"
        return logdet
    elif compute_device == "gpu":
        try:
            engine = get_gpu_engine(options)
            if engine == "torch":  # pragma: no cover
                import torch
                device = _torch_gpu_device(options)
                A_dev = torch.as_tensor(A, device=device)
                sign, logdet = torch.slogdet(A_dev)
                logdet = np.nan_to_num(logdet.detach().cpu().numpy())
                assert np.isscalar(logdet), "logdet must be scalar"
                return logdet
            if engine == "cupy":  # pragma: no cover
                import cupy as cp
                A_dev = cp.asarray(A)
                sign, logdet = cp.linalg.slogdet(A_dev)
                logdet = np.nan_to_num(cp.asnumpy(logdet))
                assert np.isscalar(logdet), "logdet must be scalar"
                return logdet
            raise RuntimeError("No usable GPU backend available")
        except Exception:
            warnings.warn(
                "I encountered a problem using the GPU. Falling back to Numpy and the CPU.")
            s, logdet = np.linalg.slogdet(A)
            assert np.isscalar(logdet), "logdet must be scalar"
            return logdet
    else:
        sign, logdet = np.linalg.slogdet(A)
        assert np.isscalar(logdet), "logdet must be scalar"
        return logdet


def update_logdet(old_logdet, old_inv, new_matrix, compute_device="cpu", options=None):
    """Update log|det| after augmenting the matrix via the Schur complement identity."""
    logger.debug("update_logdet")
    size = len(old_inv)
    KV = new_matrix
    kk = KV[size:, size:]
    k = KV[size:, 0:size]
    res = old_logdet + calculate_logdet(kk - k @ old_inv @ k.T, compute_device=compute_device, options=options)
    assert np.isscalar(res), "updated logdet must be scalar"
    return res


def calculate_inv(A, compute_device='cpu', options=None):
    """Return the inverse of square matrix ``A``; GPU path supports torch and cupy."""
    assert isinstance(A, np.ndarray), "A must be np.ndarray for matrix inversion"
    assert np.ndim(A) == 2, "A must be 2-d for matrix inversion"
    logger.debug("calculate_inv")
    if compute_device == "cpu":
        return np.linalg.inv(A)
    elif compute_device == "gpu":
        engine = get_gpu_engine(options)
        if engine == "torch":  # pragma: no cover
            import torch
            device = _torch_gpu_device(options)
            A_dev = torch.as_tensor(A, device=device)
            B = torch.inverse(A_dev)
            return B.detach().cpu().numpy()
        if engine == "cupy":  # pragma: no cover
            import cupy as cp
            A_dev = cp.asarray(A)
            return cp.asnumpy(cp.linalg.inv(A_dev))
        return np.linalg.inv(A)
    else:
        return np.linalg.inv(A)


def calculate_inv_from_chol(L, compute_device="cpu", options=None):
    """Return A⁻¹ by solving A x = I using the pre-computed Cholesky factor ``L``."""
    logger.debug("calculate_inv_from_chol")
    if compute_device == "cpu": A_inv = cho_solve((L, True), np.eye(L.shape[0]))
    elif compute_device == "gpu": A_inv = calculate_Chol_solve(L, np.eye(L.shape[0]), compute_device="gpu", options=options)
    else: raise Exception("No valid compute device found.")
    return A_inv


def update_inv(old_inv, new_matrix, compute_device="cpu", options=None):
    """Update A⁻¹ after augmenting the matrix via the block-matrix inversion lemma."""
    logger.debug("update_inv")
    size = len(old_inv)
    KV = new_matrix
    kk = KV[size:, size:]
    k = KV[size:, 0:size]
    X = calculate_inv(kk - k @ old_inv @ k.T, compute_device=compute_device, options=options)
    F = -old_inv @ k.T @ X
    new_inv = np.block([[old_inv + old_inv @ k.T @ X @ k @ old_inv, F],
                        [F.T, X]])
    return new_inv


def solve(A, b, compute_device='cpu', options=None):
    """Solve ``A x = b``; falls back to least-squares if ``A`` is singular (cpu path)."""
    assert isinstance(A, np.ndarray), "A must be np.ndarray for solve"
    logger.debug("solve")
    if np.ndim(b) == 1: b = b.reshape(len(b), 1)
    if b.dtype != A.dtype:
        b = b.astype(A.dtype, copy=False)
    if compute_device == "cpu":
        try:
            x = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            x, res, rank, s = np.linalg.lstsq(A, b, rcond=None)
        if np.ndim(x) == 1: x = x.reshape(len(x), 1)
        assert np.ndim(x) == np.ndim(b), "solve result and rhs have mismatched dimensions"
        return x
    elif compute_device == "gpu":  # pragma: no cover
        engine = get_gpu_engine(options)
        if engine == "torch":  # pragma: no cover
            import torch
            device = _torch_gpu_device(options)
            At = torch.as_tensor(A, device=device)
            bt = torch.as_tensor(b, device=device)
            x = torch.linalg.solve(At, bt)
            x = x.detach().cpu().numpy()
            if np.ndim(x) == 1: x = x.reshape(len(x), 1)
            assert np.ndim(x) == np.ndim(b), "solve result and rhs have mismatched dimensions"
            return x
        elif engine == "cupy":  # pragma: no cover
            import cupy as cp
            Lt = cp.asarray(A)
            bt = cp.asarray(b)
            x = cp.linalg.solve(Lt, bt)
            x = cp.asnumpy(x)
            if np.ndim(x) == 1: x = x.reshape(len(x), 1)
            assert np.ndim(x) == np.ndim(b), "solve result and rhs have mismatched dimensions"
            return x
        else:
            try:
                x = np.linalg.solve(A, b)
            except np.linalg.LinAlgError:
                x, res, rank, s = np.linalg.lstsq(A, b, rcond=None)
            if np.ndim(x) == 1: x = x.reshape(len(x), 1)
            assert np.ndim(x) == np.ndim(b), "solve result and rhs have mismatched dimensions"
            return x
    else:
        raise Exception("No valid solve method specified")


def matmul(A, B, compute_device="cpu", options=None):
    """Return ``A @ B``; sparse inputs are always computed on CPU."""
    if sparse.issparse(A) or sparse.issparse(B): compute_device = "cpu"
    logger.debug("matrix multiplication")
    if compute_device == "cpu":
        res = A @ B
    elif compute_device == "gpu":
        engine = get_gpu_engine(options)
        target = np.result_type(A, B)
        if engine == "torch":  # pragma: no cover
            import torch
            device = _torch_gpu_device(options)
            A = torch.as_tensor(A.astype(target, copy=False), device=device)
            B = torch.as_tensor(B.astype(target, copy=False), device=device)
            res = A @ B
            res = res.detach().cpu().numpy()
        elif engine == "cupy":  # pragma: no cover
            import cupy as cp
            A = cp.asarray(A, dtype=target)
            B = cp.asarray(B, dtype=target)
            res = A @ B
            res = cp.asnumpy(res)
        else:
            warnings.warn(
                "No usable GPU backend found for matmul. Falling back to CPU.",
                stacklevel=2,
            )
            res = A @ B
    else:
        raise Exception("NO valid compute device found. ")
    return res


def matmul3(A, B, C, compute_device="cpu", options=None):
    """Return ``A @ B @ C``; sparse inputs are always computed on CPU."""
    if sparse.issparse(A) or sparse.issparse(B) or sparse.issparse(C): compute_device = "cpu"
    assert isinstance(A, np.ndarray), "A must be np.ndarray for matmul3"
    assert isinstance(B, np.ndarray), "B must be np.ndarray for matmul3"
    assert isinstance(C, np.ndarray), "C must be np.ndarray for matmul3"

    logger.debug("matrix multiplication on", compute_device)
    if compute_device == "cpu":
        res = A @ B @ C
    elif compute_device == "gpu":
        engine = get_gpu_engine(options)
        target = np.result_type(A, B, C)
        if engine == "torch":  # pragma: no cover
            import torch
            device = _torch_gpu_device(options)
            A = torch.as_tensor(A.astype(target, copy=False), device=device)
            B = torch.as_tensor(B.astype(target, copy=False), device=device)
            C = torch.as_tensor(C.astype(target, copy=False), device=device)
            res = A @ B @ C
            res = res.detach().cpu().numpy()
        elif engine == "cupy":  # pragma: no cover
            import cupy as cp
            A = cp.asarray(A, dtype=target)
            B = cp.asarray(B, dtype=target)
            C = cp.asarray(C, dtype=target)
            res = A @ B @ C
            res = cp.asnumpy(res)
        else:
            warnings.warn(
                "No usable GPU backend found for matmul3. Falling back to CPU.",
                stacklevel=2,
            )
            res = A @ B @ C
    else:
        raise Exception("NO valid compute device found. ")
    return res


##################################################################################
def is_sparse(A):
    """Return ``True`` if fewer than 1 % of elements in ``A`` are non-zero."""
    logger.debug("is_sparse")
    if float(np.count_nonzero(A)) / float(A.shape[0] * A.shape[1]) < 0.01:
        return True
    else:
        return False


def how_sparse_is(A):
    """Return the non-zero fraction of elements in ``A`` (0 = fully sparse, 1 = dense)."""
    logger.debug("how_sparse_is")
    return float(np.count_nonzero(A)) / float(A.shape[0] * A.shape[1])
