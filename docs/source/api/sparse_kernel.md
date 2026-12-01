# Sparse kernels on a mask

With `GP(..., gp2Scale=True, gp2Scale_mask=True)`, gpNova computes the sparsity pattern of K once from the
kernel's worst-case support -- the *mask* -- and from then on evaluates the kernel only at the mask's entries.
The kernel is paired: it returns one value per pair of points and never sees the mask. Without a kernel, the
default is the anisotropic Wendland kernel, whose support radius is the upper bound of its length scales.

```{eval-rst}
.. automodule:: gpnova.sparse_kernel
    :no-members:

.. autoclass:: gpnova.SparseKernel
    :members: has_support, pairs, values, evaluate

.. autofunction:: gpnova.distance_support
```
