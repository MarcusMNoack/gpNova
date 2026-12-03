# Front-end classes (`gpnova/gpnova.py`)

**Status:** design in progress, started 2026-12-03. The classes are placeholders that raise
`NotImplementedError`; the module is not imported by the package, not in the docs, and
omitted from coverage. Answered questions move to "Decided" with their date.

## Decided

- **One situation per class.** Each class serves one user situation and picks the kernel class,
  linear algebra, training method and defaults for it. A user should recognize their problem in
  exactly one class. Each class builds and holds a `GP` and re-implements nothing.
- **Two kinds of class.** Structure classes (`gpSPARKLE`, `gpKRON`, `gpTASKS`) are named after
  how K is built; workflow classes (`gpSTREAM`) after how the GP is used; application classes
  (`gpHENS`, `gpCON`) after a field. Application classes may use structure classes inside them.
- **`gpHENS` is named after what it competes with:** HENS ("huge ensembles"), known in the
  climate community for getting forecast uncertainty from a large ensemble of neural networks.
- **Keep a later split cheap.** Whatever `gpHENS`/`gpCON` need from the core goes into gpNova as
  a general feature; anything specific to weather or physics stays in the class.

## Open across classes

- Do `gpHENS` and `gpCON` stay in gpNova or become separate packages? (The user decides later.)
- What does "don't mix" mean exactly: does the user pick one class, while application classes
  combine structure classes internally?
- Is `gpSCALE` (large data with local structure only: `wendland_sparse_kernel` on the mask, a
  Dask client) its own situation, or `gpSPARKLE` without a far field?
- Which further classes? Candidates: `gpEMU` (emulating deterministic simulations: small
  noise floor, inputs scaled to the unit cube, ARD, leave-one-out validation), `gpGRAPH`
  (non-Euclidean inputs: checking and repairing a user's similarity), `gpHETERO` (noise that
  varies with the input, learned from the data). Bayesian optimization and autonomous
  experiments stay with gpCAM; `GGMP` already covers distributional regression.
- Does the front-end return the same result dicts as `GP`, or something simpler?
- How does a user reach the underlying `GP` when they outgrow the front-end?

## `gpSPARKLE`: large data, local detail plus global trends

- The default near-field kernel, and its radius chosen from the data.
- The default far-field basis functions: Fourier, or localized and sparse.
- How the rank is chosen.
- When to distribute (a Dask client given, the problem size).

## `gpKRON`: several outputs on a full grid

- How the user describes the output axes (shapes, coordinates).
- Which output factors are offered: coregionalization, a kernel on output coordinates, a fixed
  matrix.
- A convention for missing entries, which the Kronecker structure does not allow.

## `gpTASKS`: several outputs, not on a full grid

- The input format: a (V, No) array with NaN for missing values, or one data set per output.
- The default task kernel and its rank.
- When to suggest `"independent"` instead.

## `gpSTREAM`: data that keeps arriving

- When to retrain: on a schedule, or when the likelihood per point drops.
- Whether to forget old data with a sliding window. gpNova cannot remove points from a
  factorization yet, so this needs new core code.
- How much the cost may grow per arrival.

## `gpHENS`: GP weather forecasting

- The benchmark: the data, lead times and variables HENS is evaluated on. Settle these first,
  since the comparison only means something on the same ones. They also decide whether
  `gpHENS` builds on a `gpKRON`- or a `gpSPARKLE`-type structure.
- Data on a grid or at stations first?
- Input conventions: longitude/latitude/time, units, the sphere.
- How forecasts are rolled forward as new data arrive (`update_gp_data`).
- How ensembles enter (as data, as a prior mean, as a comparison only).
- What it is judged on: skill, calibration (spread against error, `crps`, `picp`), cost per
  forecast.

## `gpCON`: learning conservation laws

- Which constraints are supported (mass, momentum, energy; divergence- or curl-free).
- How the user states a constraint.
- Whether the core `GP` needs observations of derivatives or integrals (fluxes) for it.
