# Examples

```{toctree}
:hidden:
:maxdepth: 1

SingleTaskTest
MultiTaskTest
gp2ScaleTest
NonEuclideanInputSpaces
ggmp_1d_demo
```

The notebooks below walk through common gpNova use cases.
Each can be downloaded and run locally after `pip install gpnova`.

- **[Single-task GP](SingleTaskTest.ipynb)** — basic GP regression with the `GP` class, training options, and low-rank GPs (`low_rank_<r>`, kernels returning `LowRank`, random Fourier features)
- **[Multi-task GP](MultiTaskTest.ipynb)** — multi-output regression with the `GP` class and its three multi-task modes
- **[gp2Scale](gp2ScaleTest.ipynb)** — large-scale sparse GPs: distributed computation, the mask (`gp2Scale_mask`, `SparseKernel`), sparse kernels without gp2Scale, and SPARKLE (sparse plus low-rank)
- **[Non-Euclidean inputs](NonEuclideanInputSpaces.ipynb)** — GPs over strings, graphs, and other non-Euclidean spaces
- **[GGMP — distributional regression](ggmp_1d_demo.ipynb)** — GP over Gaussian mixture data with a 1D synthetic example
