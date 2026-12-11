# gpNova

[![PyPI](https://img.shields.io/pypi/v/gpNova)](https://pypi.org/project/gpnova/)
[![Documentation Status](https://readthedocs.org/projects/gpnova/badge/?version=latest)](https://gpnova.readthedocs.io/en/latest/?badge=latest)
[![gpNova CI](https://github.com/MarcusMNoack/gpNova/actions/workflows/gpNova-CI.yml/badge.svg)](https://github.com/MarcusMNoack/gpNova/actions/workflows/gpNova-CI.yml)
[![codecov](https://codecov.io/github/MarcusMNoack/gpNova/graph/badge.svg?token=YZFC7Y6236)](https://codecov.io/github/MarcusMNoack/gpNova)
[![License](https://img.shields.io/badge/license-BSD--3--Clause--LBNL-lightgrey)](https://github.com/MarcusMNoack/gpNova/blob/master/LICENSE)
[<img src="https://img.shields.io/badge/slack-@gpCAM-purple.svg?logo=slack">](https://gpCAM.slack.com/)


**gpNova** stands for **N**onparametric **O**perator-**V**alued **A**pproximator: a Gaussian process (GP) engine for learning functions, and maps between functions, with their uncertainty.

- **Nonparametric:** a GP does not fix the form of the model in advance. The kernel states what you know, and the data does the rest.
- **Operator-valued:** inputs and outputs do not have to be numbers. Custom kernels accept function-valued or arbitrary inputs, and the multi-task modes handle function-valued outputs such as spectra and images, so a model can map functions to functions.
- **Approximator:** every prediction comes with its uncertainty, from a few data points up to millions.

gpNova handles the mathematics of GP training and prediction, and leaves kernels, mean functions, and noise models to you. For autonomous experiments and Bayesian optimization, see [gpCAM](https://gpcam.lbl.gov/), the optimization layer on top of this engine.

## Capabilities

**One class for single- and multi-task GPs.** The shape of `y_data` decides: (V) or (V, 1) is single-task, (V, No) is multi-task, modeled as `multi_task_mode` says:

| `multi_task_mode` | What it models | Use it when |
|---|---|---|
| `"independent"` (default) | Several outputs sharing one kernel and its hyperparameters | Outputs are unrelated and you want the cheapest option |
| `"cartesian"` | A single GP over input × output space; any kernel, missing outputs allowed | Outputs are correlated, or not all measured everywhere |
| `"kronecker"` | A separable kernel on a full grid, K = K_x ⊗ F_1 ⊗ … ⊗ F_m, never formed; by default it learns the output covariance | Every output is measured at every input, such as images: N = 10⁷ (1000 inputs × a 100 × 100 image) trains on one node |

**Extreme scale.**
- **gp2Scale:** distributed, exact GPs through sparse, compactly supported kernels on Dask, on CPUs or GPUs. It holds the world record for exact large-scale GPs: 5 million data points, in 2023.
- **Low-rank mode:** `linalg_mode="low_rank_<r>"` gives an exact likelihood at O(N r²) for kernels of known rank.
- **Linear algebra to match the problem:** Cholesky, sparse LU, and CG or MINRES with preconditioners (ILU, incomplete Cholesky, block Jacobi, additive Schwarz, AMG), or your own solver.

**Any input space.** Inputs can be arbitrary objects, such as strings, molecules, or graphs, in every multi-task mode, as long as your kernel can compare them.

**Your own model.** Kernels, prior means, and noise models are plain Python functions, with analytic gradients optional. Built-in kernels include Matérn, squared exponential, periodic, polynomial, non-stationary, Wendland, and coregionalization kernels.

**Training for every regime,** set with `train(method=...)`:

| `method` | What it does | Good for |
|---|---|---|
| `None` (default), `"local"` | Gradient-based, from several starting points | Most problems |
| `"global"` | Differential evolution | Rugged likelihoods, few hyperparameters |
| `"hgdl"` | Hybrid global-local optimization across a Dask cluster, using [HGDL](https://hgdl.readthedocs.io) | HPC |
| `"mcmc"` | Adaptive Metropolis-Hastings | The uncertainty of the hyperparameters |
| `"adam"` | First-order optimization with adaptive steps; does not yet respect the hyperparameter bounds | Poorly scaled gradients |
| `"bo"` | Bayesian optimization of the likelihood | Expensive, noisy likelihoods, as under gp2Scale |
| a function | Your own optimizer | Anything else |

With `asynchronous=True`, `local`, `hgdl`, `mcmc`, `adam`, and `bo` train in the background on a Dask cluster while you keep working with the GP.

**More than a mean and a variance.** Posterior results have the same keys and shapes in every mode. Beyond means, covariances, and their gradients, gpNova computes entropy, mutual information, total correlation, KL divergence, and validation metrics (RMSE, NLPD, CRPS, R², coverage, and more).

Coming soon: all those capabilities for stochastic manifold learning.

## Installation

With Python 3.10–3.14:

```bash
pip install gpnova
pip install imate                    # optional but needed for gp2Scale
pip install "gpnova[preconditioners]"   # optional: pyamg and ilupp
```

For development, from a checkout of this repository: `pip install -e ".[tests]"`.

For GPUs, install `torch` or `cupy` yourself and pass `compute_device="gpu"`.

## Quick start

```python
import numpy as np
from gpnova import GP

x = np.random.rand(50, 1)
y = np.sin(10. * x[:, 0]) + 0.05 * np.random.randn(50)

gp = GP(x, y, noise_variances=np.full(50, 0.0025))
gp.train()

x_new = np.linspace(0., 1., 100).reshape(-1, 1)
mean = gp.posterior_mean(x_new)["m(x)"]
variance = gp.posterior_covariance(x_new, variance_only=True)["v(x)"]
```

Several outputs take the same calls, with results of shape (100, No):

```python
y = np.column_stack([np.sin(10. * x[:, 0]), np.cos(10. * x[:, 0])])

gp = GP(x, y, noise_variances=np.full(50, 0.0025), multi_task_mode="kronecker")
gp.train()
mean = gp.posterior_mean(x_new)["m(x)"]
```

The [`examples`](examples) folder covers single-task and multi-task GPs, non-Euclidean inputs, gp2Scale, and low-rank kernels.

## Credits

This code was developed with help from Ron Pandolfi (LBNL), Mark Risser (LBNL), Hengrui Luo (Rice U.), and Vardaan Tekriwal (UCB).

Additional contributions and insights came from across the community, in particular, Kevin Yager, Masafumi Fukuto, and their teams (Brookhaven National Lab).

We acknowledge support from several DOE ASCR, BER, and BES projects, including CAMERA (James Sethian), SPECTRA (Sherry Li), and CASCADE (Bill Collins), as well as support directly from Lawrence Berkeley National Laboratory. 

This package uses the HGDL package of David Perryman and Marcus Noack, which
is based on the [HGDN](https://www.sciencedirect.com/science/article/pii/S037704271730225X) algorithm by Noack and Funke.

Funding: This work was supported by the Center for Advanced Mathematics for Energy Research Applications (CAMERA), 

which is jointly funded by the Advanced Scientific Computing Research (ASCR) and Basic Energy Sciences (BES) 

within the U.S. Department of Energy Office of Science (DOE SC); by the U.S. DOE SC ASCR Applied Mathematics 

and Competitive Portfolios programs; and by the U.S. DOE SC Early Career Research program; all under Contract No. DE-AC02-05CH11231.


## AI-Assisted Development Notice

This software contains components generated by Large Language Model (LLM) or machine intelligence platforms. This generated code may consist of entire code blocks, code reviews, or in some cases, entire applications.

The purpose of this document is to provide transparency regarding the use of artificial intelligence in the creation and maintenance of this project.

Scope of usage

AI tools have been used to assist in various stages of the development lifecycle. 

Human oversight and verification

AI tools were employed to accelerate development and identify potential issues, and a human reviewed AI-generated content. 

Reliability

Code generated by LLMs may occasionally contain subtle logical errors or inefficiencies that were not detected during review.
