# API Reference

```{toctree}
:hidden:
:maxdepth: 1

GP.md
options.md
ggmp.md
kernels.md
covariances.md
sparse_kernel.md
gpMCMC.md
logging.md
```

gpNova is an API for flexible HPC single and multi-task Gaussian processes over Euclidean and non-Euclidean (strings, molecules, materials) spaces.

The [GP](GP.md) class presents the core functionality of gpNova
and therefore [gpCAM](https://gpcam.readthedocs.io), for single- and multi-task GPs alike:
the shape of `y_data` decides, and `multi_task_mode` how several outputs are modeled.

gpNova can use [HGDL](https://hgdl.readthedocs.io) optimization on supercomputers for advanced GP use cases.

The gpNova package holds the world-record for exact scalable GPs. It was run on 5 million data points in 2023.
