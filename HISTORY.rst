=======
History
=======

Unreleased
----------

The gpNova code base. :py:class:`gpnova.GP` is its one GP class, for single- and multi-task GPs.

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
