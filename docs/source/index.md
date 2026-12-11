```{toctree}
:hidden:
:maxdepth: 1

api/overview.md
examples/index.md
```

```{image} ../../logo/gpNova_logo_light-background.png
:alt: gpNova
:width: 700px
:align: center
```

# gpNova — A Nonparametric Operator-Valued Approximator

gpNova is a next-generation Gaussian (and Gaussian-related) process engine for flexible,
domain-informed and HPC-ready stochastic function approximation.
It is the backbone of the [gpCAM](https://gpcam.readthedocs.io) API.

The objective of gpNova is to handle the mathematics behind GP training and predictions
while giving the user maximum flexibility in defining kernels, mean functions, and noise models.
gpNova stands for *Nonparametric Operator-Valued Approximator* — an extension of multi-task GPs by the notion
of an output space with its own topology, whose metric can be learned via hyperparameter
optimization. [HGDL](https://hgdl.readthedocs.io) provides distributed multi-node asynchronous
constrained optimization for training.

The gpNova package holds the world record for scaling up exact GPs!

## Installation

```bash
pip install gpnova
pip install imate                       # optional but needed for gp2Scale
pip install "gpnova[preconditioners]"   # optional: pyamg and ilupp
```

gpNova runs on Python 3.10–3.14. For GPUs, install `torch` or `cupy` yourself and pass `compute_device="gpu"`.

## See Also

* [gpCAM](https://gpcam.readthedocs.io)
* [HGDL](https://hgdl.readthedocs.io)
