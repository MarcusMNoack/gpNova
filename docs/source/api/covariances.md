# Covariance structures

A kernel may return a structure instead of a dense array; the structure selects the linear algebra.

```{eval-rst}
.. autoclass:: gpnova.LowRank
    :members: shape, rank, T, is_symmetric, toarray, diagonal

.. autoclass:: gpnova.SparsePlusLowRank
    :members: shape, rank, T, is_symmetric, toarray, diagonal
```
