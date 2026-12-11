# Kernels

Everything in `gpnova.kernels` that you pass to a {py:class}`gpnova.GP` as `kernel_function`, or build your
own kernel from. A kernel is a function `kernel(x1, x2, hyperparameters)` returning the covariance matrix, or
one of the kernel classes, which declare the structure of the covariance and select the linear algebra with it.

```{eval-rst}
.. automodule:: gpnova.kernels
```

## Kernel classes

```{eval-rst}
.. autoclass:: gpnova.kernels.SparseKernel

.. autoclass:: gpnova.kernels.LowRankKernel

.. autoclass:: gpnova.kernels.FourierKernel
    :members: basis_functions, basis_functions_grad

.. autoclass:: gpnova.kernels.SparsePlusLowRankKernel

.. autoclass:: gpnova.kernels.KroneckerKernel

.. autoclass:: gpnova.kernels.CoregionalizationKernel
    :members: default_hyperparameters, default_bounds
```

## Ready-made kernels

Kernels of two point sets, usable as `kernel_function` directly or inside your own.

```{eval-rst}
.. autofunction:: gpnova.kernels.wendland_sparse_kernel

.. autofunction:: gpnova.kernels.wendland_anisotropic_paired

.. autofunction:: gpnova.kernels.wendland_anisotropic

.. autofunction:: gpnova.kernels.wendland_anisotropic_gp2Scale_cpu

.. autofunction:: gpnova.kernels.wendland_anisotropic_gp2Scale_cpu_sparse

.. autofunction:: gpnova.kernels.wendland_anisotropic_gp2Scale_gpu

.. autofunction:: gpnova.kernels.wendland_anisotropic_gp2Scale_gpu_sparse

.. autofunction:: gpnova.kernels.sle_kernel

.. autofunction:: gpnova.kernels.linear_kernel

.. autofunction:: gpnova.kernels.dot_product_kernel

.. autofunction:: gpnova.kernels.polynomial_kernel

.. autofunction:: gpnova.kernels.non_stat_kernel

.. autofunction:: gpnova.kernels.non_stat_kernel_gradient
```

## Building blocks

Distances between point sets and kernels of a distance, for writing your own kernel.

```{eval-rst}
.. autofunction:: gpnova.kernels.get_distance_matrix

.. autofunction:: gpnova.kernels.get_anisotropic_distance_matrix

.. autofunction:: gpnova.kernels.squared_exponential_kernel

.. autofunction:: gpnova.kernels.squared_exponential_kernel_robust

.. autofunction:: gpnova.kernels.exponential_kernel

.. autofunction:: gpnova.kernels.exponential_kernel_robust

.. autofunction:: gpnova.kernels.matern_kernel_diff1

.. autofunction:: gpnova.kernels.matern_kernel_diff1_grad

.. autofunction:: gpnova.kernels.matern_kernel_diff1_robust

.. autofunction:: gpnova.kernels.matern_kernel_diff2

.. autofunction:: gpnova.kernels.matern_kernel_diff2_robust

.. autofunction:: gpnova.kernels.periodic_kernel

.. autofunction:: gpnova.kernels.sparse_kernel

.. autofunction:: gpnova.kernels.wendland_kernel

.. autofunction:: gpnova.kernels.bump

.. autofunction:: gpnova.kernels.wasserstein_1d

.. autofunction:: gpnova.kernels.wasserstein_1d_outer_vec
```

## Support search

For the `support` function of a `SparseKernel`.

```{eval-rst}
.. autofunction:: gpnova.kernels.distance_support
```
