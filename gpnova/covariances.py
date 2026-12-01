"""Structured covariance matrices a kernel can return instead of a dense array.

The kernel's return type selects the linear algebra (``dev/kernel_return_types.md``): a
dense array the dense modes, a sparse matrix the sparse modes, a list of factors the Kronecker
mode, and a :py:class:`LowRank` the low-rank mode, which then never forms the N x N matrix.

Also here: operations on these structures that the rest of gpNova shares, such as
assembling a sparse K grown by an append (:py:func:`stack_augmented_covariance`).
"""
import numpy as np
import scipy.sparse as sparse

__all__ = ["LowRank"]


class LowRank:
    """The matrix ``left @ right.T``, kept as its two factors and never formed.

    A kernel of finite rank r returns ``LowRank(phi(x1), phi(x2))``, with ``phi(x)`` its
    (len(x), r) feature matrix, so that k(x1, x2) = phi(x1) phi(x2)^T. For the GP's own
    covariance, x1 and x2 are the same points and the two factors are equal; ``right=None``
    says so directly. gpNova then factors K + V by the Woodbury identity and the determinant
    lemma from ``phi`` itself, at O(N r^2), with O(N r) memory.

    The class supports what gpNova needs and no more: the shape, the transpose, products with
    arrays, the diagonal, differences of two low-rank matrices and scaling. It is converted to
    a dense array only explicitly, with :py:meth:`toarray`; ``np.asarray`` raises, so a code
    path that would densify K by accident fails instead of costing O(N^2) memory.

    Parameters
    ----------
    left : np.ndarray
        The left factor, (n1, r).
    right : np.ndarray, optional
        The right factor, (n2, r). The default, None, is ``left``: the symmetric matrix
        ``left @ left.T``.
    """
    ndim = 2
    # no numpy ufuncs on a LowRank: ndarray @ LowRank then defers to __rmatmul__, and
    # np.add(K, ...) and the like raise instead of building an object array
    __array_ufunc__ = None

    def __init__(self, left, right=None):
        self.left = np.asarray(left, dtype=float)
        self.right = self.left if right is None else np.asarray(right, dtype=float)
        if self.left.ndim != 2 or self.right.ndim != 2 or self.left.shape[1] != self.right.shape[1]:
            raise ValueError(f"LowRank needs two 2-d factors with the same number of columns, got shapes "
                             f"{self.left.shape} and {self.right.shape}.")

    @property
    def shape(self):
        return self.left.shape[0], self.right.shape[0]

    @property
    def rank(self):
        """The number of columns of the factors, an upper bound on the matrix's rank."""
        return self.left.shape[1]

    @property
    def T(self):
        return LowRank(self.right, self.left)

    def is_symmetric(self):
        """Whether the two factors are the same, so that the matrix is symmetric by construction."""
        return self.right is self.left or (self.left.shape == self.right.shape
                                            and np.array_equal(self.left, self.right))

    def toarray(self):
        """The dense matrix, (n1, n2): O(n1 n2 r) work and O(n1 n2) memory."""
        return self.left @ self.right.T

    def diagonal(self):
        """The diagonal of a square low-rank matrix, without forming it."""
        if self.shape[0] != self.shape[1]:
            raise ValueError(f"diagonal() needs a square matrix, got shape {self.shape}.")
        return np.einsum("ij,ij->i", self.left, self.right)

    def __matmul__(self, other):
        return self.left @ (self.right.T @ np.asarray(other, dtype=float))

    def __rmatmul__(self, other):
        return (np.asarray(other, dtype=float) @ self.left) @ self.right.T

    def __mul__(self, scalar):
        if not np.isscalar(scalar):
            return NotImplemented
        return LowRank(self.left * scalar, self.right)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        if not np.isscalar(scalar):
            return NotImplemented
        return LowRank(self.left / scalar, self.right)

    def __neg__(self):
        return LowRank(-self.left, self.right)

    def __sub__(self, other):
        """``self - other`` for another LowRank of the same shape, exactly and still low-rank.

        When one factor is shared -- the usual case for a finite difference in one argument,
        k(x + e, x') - k(x, x') -- the other factors are subtracted entrywise, which keeps the
        rank and is as accurate as differencing dense matrices. Otherwise the factors are
        stacked, [L1, L2] [R1, -R2]^T, of twice the rank.
        """
        if not isinstance(other, LowRank):
            return NotImplemented
        if self.shape != other.shape:
            raise ValueError(f"Cannot subtract LowRank matrices of shapes {self.shape} and {other.shape}.")
        if self.right.shape == other.right.shape and np.array_equal(self.right, other.right):
            return LowRank(self.left - other.left, self.right)
        if self.left.shape == other.left.shape and np.array_equal(self.left, other.left):
            return LowRank(self.left, self.right - other.right)
        return LowRank(np.hstack([self.left, other.left]), np.hstack([self.right, -other.right]))

    def __array__(self, *args, **kwargs):
        raise TypeError(
            "A LowRank covariance is not converted to an array implicitly, since that forms the "
            "full matrix the low-rank mode exists to avoid. Use .toarray() where the dense matrix "
            "is really wanted. (gp2Scale does not support kernels returning LowRank.)")

    def __repr__(self):
        return f"LowRank(shape={self.shape}, rank={self.rank})"


def stack_augmented_covariance(K, B, D):
    """Assemble ``[[K, B], [B.T, D]]`` the way scipy can do fastest.

    ``scipy.sparse`` has a fast path for block assembly when *every* block is already
    CSR: it concatenates along each axis instead of converting the lot to COO and
    rebuilding.  ``B.T`` is CSC and a freshly built block is COO, so without the explicit
    conversions here the whole augmented matrix takes the slow path.
    """
    K, B, D = _as_csr(K), _as_csr(B), _as_csr(D)
    return sparse.block_array([[K, B], [_as_csr(B.transpose()), D]], format="csr")


def _reject_low_rank(matrix):
    if isinstance(matrix, LowRank):
        raise ValueError("gp2Scale does not support kernels returning LowRank: gp2Scale assembles a "
                         "sparse K. Use the kernel without gp2Scale, where it selects the exact "
                         "low-rank mode; sparse plus low-rank kernels are planned (SPARKLE).")


def _as_csr(matrix):
    _reject_low_rank(matrix)
    return matrix.tocsr() if sparse.issparse(matrix) else sparse.csr_matrix(matrix)
