"""High-level front-end classes for gpNova: work in progress, not public.

Nothing imports this module (``gpnova/__init__.py`` does not), it is not in the docs, and it is
omitted from coverage. It is where the front-end is designed before any of it is released.

The idea: :py:class:`gpnova.GP` exposes every structure and solver, which leaves the user to
choose among many combinations. Each class here serves one user situation and chooses
the kernel class, the linear algebra, the training method and the defaults for it. The
situations are meant to sit side by side without mixing: a user should recognize their
problem in exactly one class. Each class builds and holds a ``GP``; nothing here re-implements
what ``GP`` does.

Every class below is a placeholder: its docstring states the situation, and its constructor
raises ``NotImplementedError``. The open questions, and what is decided, are collected in
``dev/frontend_design.md``.
"""

__all__ = []  # nothing exported until a class is designed and implemented


class gpSPARKLE:
    """Large data with local detail and global trends: a sparse near field plus a low-rank far field.

    Situation: many points (10^5 and more), a process with short-range structure the data
    resolves and long-range structure a compact kernel cannot reach.

    Builds on: :py:class:`gpnova.kernels.SparsePlusLowRankKernel` (a ``SparseKernel`` near
    field, a ``LowRankKernel`` far field), the SPARKLE linear algebra, derivative-free training,
    ``gp2Scale`` when a Dask client is given.

    To decide: the default near-field kernel and its radius from the data, the default basis
    functions of the far field (Fourier, or localized and sparse), the rank, and when to distribute.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("gpSPARKLE is being designed.")


class gpHENS:
    """GP weather forecasting.

    Named after what it competes with: HENS ("huge ensembles"), known in the climate
    community for getting forecast uncertainty from a large ensemble of neural networks.
    gpHENS is to give that uncertainty from a GP posterior instead, so it is judged against
    such an ensemble: the forecast skill, the calibration (spread against error, ``crps``,
    ``picp``), and the cost per forecast.

    Situation: gridded or station weather data in space and time, a forecast with
    calibrated uncertainty at future times.

    Builds on: to be decided; candidates are a space-time kernel (separable, or a
    ``KroneckerKernel`` on a grid), a sparse kernel for station data at scale, a mean function
    from a physical model or climatology, and the validation metrics (``crps``, ``picp``).

    To decide: the input conventions (longitude/latitude/time, units, the sphere), how
    forecasts are rolled forward as new data arrive (``update_gp_data``), and how ensembles enter.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("gpHENS is being designed.")


class gpCON:
    """A GP that learns fields obeying conservation laws.

    Situation: a vector field or density known to satisfy a physical constraint (mass,
    momentum, energy conservation; divergence- or curl-free), so that every posterior sample
    should obey it exactly, not only approximately from the data.

    Builds on: to be decided; candidates are kernels built by applying a linear operator to a
    base kernel (a divergence-free kernel as the curl of a potential's kernel), multi-output
    structure for the field components, and observations of linear functionals (fluxes,
    integrals).

    To decide: which constraints are supported, how the user states them, and whether
    derivative or integral observations are needed in the core ``GP``.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("gpCON is being designed.")


class gpKRON:
    """Multi-output data on a full grid: a separable kernel, never formed.

    Situation: every input observed at every output (images, spectra, time series sharing
    their inputs, outputs on a grid of their own), where K = K_x ⊗ F_1 ⊗ ... ⊗ F_m makes very
    large problems exact.

    Builds on: ``multi_task_mode="kronecker"``, :py:class:`gpnova.kernels.KroneckerKernel`,
    :py:class:`gpnova.kernels.CoregionalizationKernel` as the default, the Kronecker
    factorization and its exact gradient.

    To decide: how the user describes the output axes (shapes, coordinates), which output
    factors are offered (coregionalization, a kernel on output coordinates, a fixed
    matrix), and a convention for missing entries, which the Kronecker structure does not allow.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("gpKRON is being designed.")


class gpTASKS:
    """Several outputs that are not on a full grid: correlated tasks with missing values.

    Situation: a few to a few hundred outputs, each observed at its own inputs or with
    gaps, whose correlations should be learned (sensors measuring related quantities,
    properties of the same samples). The counterpart of :py:class:`gpKRON`: a full grid
    goes there, anything else here.

    Builds on: ``multi_task_mode="cartesian"`` (every observed (input, output) pair a point,
    NaN outputs skipped), a coregionalization kernel on the task index, and per-output
    noise through a noise function on the pairs.

    To decide: the input format (a (V, No) array with NaN, or a list of per-output data sets),
    the default task kernel and its rank, and when to suggest ``"independent"`` instead.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("gpTASKS is being designed.")


class gpSTREAM:
    """Data that keeps arriving: a GP updated as it goes.

    Situation: sensors, running experiments or simulations delivering new points
    continually, with predictions wanted between arrivals and the model kept current
    without refitting from scratch.

    Builds on: ``update_gp_data(append=True)`` with rank-n updates of the factorization,
    warm-started iterative solves, and asynchronous training on a Dask client
    (``train(asynchronous=True)``, ``update_hyperparameters``).

    To decide: when to retrain (a schedule, or a drop in the likelihood per point), whether
    to forget old data (a sliding window, which needs removal from the factorization), and
    how much the GP's cost may grow per arrival.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError("gpSTREAM is being designed.")
