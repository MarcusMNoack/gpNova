import numpy as np
import inspect
import warnings
from .kernels import *
from .gp2Scale import GP2Scale
from loguru import logger
from scipy.sparse import issparse
from .covariances import LowRank, SparsePlusLowRank, stack_augmented_covariance
warnings.simplefilter("once", UserWarning)


class GPprior:
    def __init__(self,
                 data,
                 trainer,
                 kernel=None,
                 prior_mean_function=None,
                 kernel_grad=None,
                 prior_mean_function_grad=None,
                 gp2Scale_batch_size=10000,
                 gp2Scale_distribution="blockwise",
                 ):

        self.kernel_function = kernel
        self.prior_mean_function = prior_mean_function
        # also the posterior's chunk size over prediction points, for any sparse K
        self.batch_size = gp2Scale_batch_size
        self.data = data
        self.trainer = trainer

        assert callable(kernel) or kernel is None, "kernel must be callable or None"
        assert callable(prior_mean_function) or prior_mean_function is None, \
            "prior_mean_function must be callable or None"
        assert isinstance(self.hyperparameters, np.ndarray), "hyperparameters must be np.ndarray"
        assert np.ndim(self.hyperparameters) == 1, "hyperparameters must be 1-d"

        if self.gp2Scale:
            if not callable(kernel):
                warnings.warn("gp2Scale without a kernel_function: the anisotropic Wendland kernel, evaluated "
                              "on whole blocks of K, every entry including the zeros. A SparseKernel is "
                              "evaluated only where K can be nonzero (its mask), usually much faster: "
                              "kernel_function=gpnova.kernels.wendland_sparse_kernel(radius) is the same kernel, "
                              "the radius being the upper bounds of the length scales. See the SparseKernel "
                              "documentation and the GP's Notes, 'Sparse kernels and the mask'.",
                              stacklevel=2)
                if self.compute_device == "cpu":
                    kernel = wendland_anisotropic_gp2Scale_cpu
                elif self.compute_device == "gpu":
                    kernel = wendland_anisotropic_gp2Scale_gpu
            if not self.compute_workers:  # pragma: no cover - needs a worker-less client
                logger.debug("No workers available")

        # gpNova's GPU kernels read the GP's options (the GPU engine and device), not args
        if any(kernel is gpu_kernel for gpu_kernel in GPU_KERNELS):
            kernel = WithGPOptions(kernel, self.options)

        # kernel
        self.k_n_params = 3
        if callable(kernel):
            self.kernel = kernel
            self.k_n_params = len(inspect.signature(kernel).parameters)
        elif kernel is None:
            self.kernel = self._default_kernel
        else:  # pragma: no cover - GP assert a callable-or-None kernel first
            raise Exception("No valid kernel function specified")
        # a kernel class declares K's structure; a plain kernel function returns a dense or sparse matrix
        self.masked = isinstance(kernel, (SparseKernel, SparsePlusLowRankKernel))
        self.structured = isinstance(kernel, KERNEL_CLASSES)
        if self.structured and callable(kernel_grad):
            raise ValueError(f"kernel_function_grad is for plain kernel functions. A {type(kernel).__name__} "
                             f"takes its own derivatives: LowRankKernel(basis_functions_grad=...), "
                             f"KroneckerKernel(input_kernel_grad=..., output_factor_grads=...); a sparse K is "
                             f"trained derivative-free.")
        self.d_kernel_dx = self._d_kernel_dx
        if callable(kernel_grad):
            self._dk_dh = kernel_grad
        elif not callable(kernel):
            self._dk_dh = self._default_kernel_analytical_gradient
            self.gradient_per_direction = False
        else:
            if self.gradient_per_direction is True:
                self._dk_dh = self._kernel_derivative
            else:
                self._dk_dh = self._kernel_gradient

        # prior-mean
        self.m_n_params = 2
        if callable(prior_mean_function):
            self._default_mean = False
            self.mean_function = prior_mean_function
            self.m_n_params = len(inspect.signature(prior_mean_function).parameters)
        else:
            self.mean_function = self._default_mean_function
            self._default_mean = True

        if callable(prior_mean_function_grad):
            self._dm_dh = prior_mean_function_grad
        elif callable(prior_mean_function):
            self._dm_dh = self._finitediff_dm_dh
        else:
            self._dm_dh = self._default_dm_dh

        # how K is computed when not by calling the kernel: on a SparseKernel's mask (gpnova.mask,
        # with or without gp2Scale), or by gp2Scale's blocks (gpnova.gp2Scale). Each holds the state
        # that takes and gets every covariance with the data.
        self.covariance_engine = None
        if self.masked: self.covariance_engine = kernel.bind(self, gp2Scale_batch_size)
        elif self.gp2Scale:
            self.covariance_engine = GP2Scale(self, batch_size=gp2Scale_batch_size, distribution=gp2Scale_distribution)

        self.m, self.K = self._compute_prior(self.x_data, self.hyperparameters)
        logger.debug("Prior successfully initialized.")

    ##############################################################
    @property
    def args(self):
        return self.data.args

    @property
    def options(self):
        return self.data.options

    @property
    def hyperparameters(self):
        return self.trainer.hyperparameters

    @property
    def x_data(self):
        return self.data.x_data
    
    @property
    def x_old(self):
        return self.data.x_old
    
    @property
    def x_new(self):
        return self.data.x_new

    @property
    def y_data(self):
        return self.data.y_data

    @property
    def gradient_per_direction(self):
        return self.data.gradient_per_direction

    @gradient_per_direction.setter
    def gradient_per_direction(self, value):
        self.data.gradient_per_direction = value

    @property
    def gp2Scale(self):
        return self.data.gp2Scale

    @property
    def Euclidean(self):
        return self.data.Euclidean

    @property
    def kronecker(self):
        return self.data.kronecker

    @property
    def multi_task(self):
        return self.data.multi_task

    @property
    def compute_device(self):
        return self.data.compute_device

    @property
    def client(self):
        return self.data.dask_client

    @property
    def compute_workers(self):
        return self.data.compute_workers

    ################################################################
    #START: FUNCTIONS THAT ALLOW INTERACTING WITH THE CLASS#########
    ################################################################
    def augment_state_data(self):
        self.m, self.K = self._update_prior(self.x_old, self.x_new, self.hyperparameters)
        logger.debug("Prior mean and covariance updated after data augmentation.")

    def update_state_data(self):
        """
        This is for the case that the data has changed, but not just been augmented. 
        For example, in an online learning setting where old data points are replaced by new ones.
        """
        if self.covariance_engine is not None: self.covariance_engine.data_replaced()
        self.m, self.K = self._compute_prior(self.x_data, self.hyperparameters)
        logger.debug("Prior mean and covariance updated after data change.")

    def update_state_hyperparameters(self):
        self.m, self.K = self._compute_prior(self.x_data, self.hyperparameters)
        logger.debug("Prior mean and covariance updated after hyperparameter change.")

    def compute_prior_covariance_matrix(self, x, hyperparameters):
        """computes the prior covariance matrix from the kernel"""
        if self.covariance_engine is not None: return self.covariance_engine.prior_covariance(x, hyperparameters)
        return self.compute_covariances(x, x, hyperparameters)

    def compute_data_cross_covariance(self, x_pred, hyperparameters):
        """computes k(x_data, x_pred), the cross-covariance the posterior needs.

        On a mask or under gp2Scale this is the one covariance the posterior cannot simply
        evaluate: it has as many rows as there are data points, so the engine computes it and
        it comes back sparse; a posterior mean never materializes an (N x n_pred) array.
        """
        if self.covariance_engine is not None:
            return self.covariance_engine.data_cross_covariance(x_pred, hyperparameters)
        return self.compute_covariances(self.x_data, x_pred, hyperparameters)

    def compute_covariances(self, x1, x2, hps):
        """computes the covariances via k(x,x'); a sparse result in any format comes back as CSR"""
        # on the mask, every covariance comes from the support (prediction points included)
        if self.masked: return self.covariance_engine.covariances(x1, x2, hps)
        if self.k_n_params == 3:
            k = self.kernel(x1, x2, hps)
        elif self.k_n_params == 4:
            k = self.kernel(x1, x2, hps, self.args)
        else:
            raise Exception("No valid kernel function signature")
        if not self.structured: self._check_plain_kernel_output(k)
        # CSR is what the sparse linear algebra, row slicing and the posterior's chunking work on
        if issparse(k) and k.format != "csr": k = k.tocsr()
        return k

    @staticmethod
    def _check_plain_kernel_output(k):
        """A plain kernel function returns a dense or sparse matrix; a structure comes from a kernel class."""
        if isinstance(k, SparsePlusLowRank):
            raise ValueError("A kernel function returned a SparsePlusLowRank. A sparse near field plus a low-rank "
                             "far field is a gpnova.kernels.SparsePlusLowRankKernel(SparseKernel(...), "
                             "LowRankKernel(...)); a plain kernel function returns a dense or sparse matrix.")
        if isinstance(k, LowRank):
            raise ValueError("A kernel function returned a LowRank. A low-rank kernel is a "
                             "gpnova.kernels.LowRankKernel(basis_functions), given by its basis functions; a "
                             "plain kernel function returns a dense or sparse matrix.")
        if isinstance(k, (list, tuple)):
            raise ValueError("A kernel function returned a list. Kronecker factors come from a "
                             "gpnova.kernels.KroneckerKernel(input_kernel, output_factors), with "
                             "multi_task_mode='kronecker'; a plain kernel function returns a dense or sparse matrix.")

    def compute_mean(self, x, hyperparameters):
        """The prior mean at the points ``x``, checked: every caller -- the prior, training at
        trial hyperparameters, the posterior at prediction points, finite differences -- gets
        the same clear error for a malformed mean instead of a broadcasting error far away."""
        if self.m_n_params == 2:
            m = self.mean_function(x, hyperparameters)
        elif self.m_n_params == 3:
            m = self.mean_function(x, hyperparameters, self.args)
        else:
            raise Exception("No valid mean function signature")
        return self._check_mean(m, len(x))

    def dk_dh(self, x1, x2, hyperparameters, direction=None):
        if self.gradient_per_direction:
            return self._dk_dh(x1, x2, hyperparameters, direction)
        else:
            return self._dk_dh(x1, x2, hyperparameters)

    def dm_dh(self, x_data, hyperparameters):
        return self._dm_dh(x_data, hyperparameters)

    def mean_columns(self, m):
        """A prior mean (or a mean derivative) as one column per output, (len(m), k).

        y_data always has k columns -- one for a single-task GP, one per right-hand side, or
        one per output in Kronecker mode -- and the mean may give one value per point, shared
        by all k (1-d), or one per point and column (2-d). This is the one place that decides
        how the two meet; a read-only broadcast view, so sharing costs no copy.
        """
        return np.broadcast_to(m[:, None] if np.ndim(m) == 1 else m, (len(m), self.y_data.shape[1]))

    def kronecker_hyperparameter_gradient(self, x, hyperparameters, factor_gradients):
        """The kernel part of dL/dh for every hyperparameter, from G_f = dL/dF_f: the
        :py:class:`gpnova.kernels.KroneckerKernel`'s own map (exact for the coregionalization
        kernel, the product rule over its factors' derivatives otherwise)."""
        return np.asarray(self.kernel.hyperparameter_gradient(x, hyperparameters, factor_gradients, self.args),
                          dtype=float)

    def low_rank_dk_dh(self, x, hyperparameters, direction):
        """dK/dh in factor form for a :py:class:`gpnova.kernels.LowRankKernel`: a LowRank of rank
        2r from the basis functions' derivative, or None for a hyperparameter they do not use."""
        return self.kernel.gradient(x, x, hyperparameters, direction, self.args)

    #################################################################
    #END: FUNCTIONS THAT ALLOW INTERACTING WITH THE CLASS############
    #################################################################

    def _compute_prior(self, x_data, hyperparameters):
        m = self.compute_mean(x_data, hyperparameters)
        K = self.compute_prior_covariance_matrix(x_data, hyperparameters)
        if self.kronecker: return m, self._check_kronecker_prior(K, len(x_data))
        assert np.ndim(K) == 2, "prior covariance K must be 2-d"
        logger.debug("Prior mean and covariance matrix successfully computed.")
        return m, K

    def _check_mean(self, m, n):
        """The prior mean at n points as a float array: (n,), shared by all columns of y_data,
        or (n, k), one per column, and finite. Anything else raises a ValueError."""
        try:
            m = np.asarray(m, dtype=float)
        except (TypeError, ValueError) as e:
            raise ValueError(f"The prior mean function must return numbers, got {type(m).__name__}: {e}") from e
        k = self.y_data.shape[1]
        if m.shape not in ((n,), (n, k)):
            if self.kronecker: columns = f"the {k} outputs (Kronecker mode: the mean function receives the inputs only)"
            elif k > 1: columns = f"the {k} columns of y_data (right-hand sides)"
            else: columns = "the single column of y_data"
            raise ValueError(f"The prior mean function returned an array of shape {m.shape} for {n} points. "
                             f"Expected ({n},) -- one value per point of x, shared by {columns} -- or ({n}, {k}), "
                             f"one value per point of x and column.")
        if not np.all(np.isfinite(m)):
            raise ValueError(f"The prior mean function returned {np.count_nonzero(~np.isfinite(m))} non-finite "
                             f"value(s) (NaN or inf) for {n} points.")
        return m

    def _check_kronecker_prior(self, K, n):
        """The KroneckerKernel's factor list, validated: their shapes and the number of outputs."""
        n_out = self.y_data.shape[1]
        K = [np.asarray(F) for F in K]
        if K[0].shape != (n, n):
            raise ValueError(f"The input factor K_x has shape {K[0].shape}, expected {(n, n)}.")
        sizes = [F.shape[0] for F in K[1:]]
        if any(F.shape != (k, k) for F, k in zip(K[1:], sizes)):
            raise ValueError("Each output factor must be a square matrix over its output axis.")
        if int(np.prod(sizes)) != n_out:
            raise ValueError(f"The output factors have sizes {sizes}, whose product {int(np.prod(sizes))} "
                             f"is not the number of outputs, {n_out}.")
        return K

    def _update_prior(self, x_old, x_new, hyperparameters):
        # Kronecker: only the K_x factor grows, and recomputing it costs O(n_x^2), less than
        # the eigendecomposition that follows anyway
        if self.kronecker: return self._compute_prior(self.x_data, hyperparameters)
        # self.x_data is already the appended dataset here -- GPdata.update runs before
        # augment_state_data -- so use it rather than rebuilding it. np.vstack cannot
        # concatenate the plain lists a non-Euclidean input space is made of.
        if self._default_mean: m = self.compute_mean(self.x_data, hyperparameters)
        else: m = self._update_mean(x_new, hyperparameters)
        K = self._update_prior_covariance_matrix(x_old, x_new, hyperparameters)
        assert np.ndim(K) == 2, "updated covariance K must be 2-d"
        return m, K

    def _update_prior_covariance_matrix(self, x_old, x_new, hyperparameters):
        """This updated K based on new data"""
        if self.covariance_engine is not None:
            K = self.covariance_engine.append(x_old, x_new, hyperparameters)
        elif issparse(self.K):
            K = stack_augmented_covariance(self.K, self.compute_covariances(x_old, x_new, hyperparameters),
                                           self.compute_covariances(x_new, x_new, hyperparameters))
        elif isinstance(self.K, LowRank):
            # the kernel's factor for all points: O(N r), less than the refactorization that follows
            K = self.compute_covariances(self.x_data, self.x_data, hyperparameters)
        else:
            k = self.compute_covariances(x_old, x_new, hyperparameters)
            kk = self.compute_covariances(x_new, x_new, hyperparameters)
            K = np.block([
                [self.K, k],
                [k.T, kk]
            ])
        return K

    def _update_mean(self, x_new, hyperparameters):
        # along the points, for a 1-d mean and a 2-d one (one column per output) alike
        return np.concatenate([self.m, self.compute_mean(x_new, hyperparameters)])

    def update_mask_bounds(self, bounds):
        """New training bounds: a kernel from wendland_sparse_kernel takes its mask's radius from them."""
        if self.masked: self.covariance_engine.update_bounds(bounds)


    ####################################################
    ####################################################
    ####################################################
    ####################################################
    @staticmethod
    def _default_kernel(x1, x2, hyperparameters):
        """
        Function for the default kernel, a Matern kernel of first-order differentiability.

        Parameters
        ----------
        x1 : np.ndarray
            Numpy array of shape (U x D).
        x2 : np.ndarray
            Numpy array of shape (V x D).
        hyperparameters : np.ndarray
            Array of hyperparameters. For this kernel we need D + 1 hyperparameters.

        Return
        ------
        Covariance matrix : np.ndarray
        """
        logger.debug("Default kernel in use.")
        hps = hyperparameters
        distance_matrix = np.zeros((len(x1), len(x2)))
        for i in range(len(x1[0])):
            distance_matrix += abs(np.subtract.outer(x1[:, i], x2[:, i]) / hps[1 + i]) ** 2
        distance_matrix = np.sqrt(distance_matrix)
        return hps[0] * matern_kernel_diff1(distance_matrix, 1)

    def _d_kernel_dx(self, x1, x2, direction, hyperparameters):
        new_points = np.array(x1)
        epsilon = 1e-8
        new_points[:, direction] += epsilon
        a = self.compute_covariances(new_points, x2, hyperparameters)
        b = self.compute_covariances(x1, x2, hyperparameters)
        derivative = (a - b) / epsilon
        return derivative

    def _kernel_gradient(self, x1, x2, hyperparameters):
        gradient = np.empty((len(hyperparameters), len(x1), len(x2)))
        for direction in range(len(hyperparameters)):
            gradient[direction] = self._dkernel_dh(x1, x2, direction, hyperparameters)
        return gradient

    def _kernel_derivative(self, x1, x2, hyperparameters, direction):
        derivative = self._dkernel_dh(x1, x2, direction, hyperparameters)
        return derivative

    @staticmethod
    def _default_kernel_analytical_gradient(x1, x2, hyperparameters):
        gradient = np.zeros((len(hyperparameters), len(x1), len(x2)))
        hps = hyperparameters
        dm = np.zeros((len(x1), len(x2)))
        for i in range(len(x1[0])): dm += abs(np.subtract.outer(x1[:, i], x2[:, i]) / hps[1 + i]) ** 2
        dm = np.sqrt(dm)

        non_zero_ind = np.where(dm != 0.0)
        for direction in range(len(x1[0])):
            dddh = np.zeros(dm.shape)
            dddh[non_zero_ind] = -abs(np.subtract.outer(x1[:, direction], x2[:, direction]))[non_zero_ind] ** 2 / (
                    hps[direction + 1] ** 3 * dm[non_zero_ind])
            gradient[direction + 1] = hps[0] * matern_kernel_diff1_grad(dm, dddh)
        gradient[0] = matern_kernel_diff1(dm, 1)
        return gradient

    def _dkernel_dh(self, x1, x2, direction, hyperparameters):
        new_hyperparameters1 = np.array(hyperparameters)
        new_hyperparameters2 = np.array(hyperparameters)
        epsilon = 1e-8
        new_hyperparameters1[direction] += epsilon
        new_hyperparameters2[direction] -= epsilon
        a = self.compute_covariances(x1, x2, new_hyperparameters1)
        b = self.compute_covariances(x1, x2, new_hyperparameters2)
        derivative = (a - b) / (2.0 * epsilon)
        return derivative

    def _default_mean_function(self, x, hyperparameters):
        """The average of y_data per task: per column -- per GP, or per output in Kronecker
        mode -- when y_data has several, as (len(x), k); for the Cartesian mode's (point, task)
        pairs, each point gets its task's average; otherwise a 1-d constant."""
        if np.ndim(self.y_data) == 1:
            raise Exception("y_data wrong format")
        elif np.ndim(self.y_data) == 2 and self.y_data.shape[1] > 1:
            mean = np.tile(np.mean(self.y_data, axis=0), (len(x), 1))
        elif np.ndim(self.y_data) == 2 and self.multi_task == "cartesian":
            mean = self._task_means(x)
        elif np.ndim(self.y_data) == 2:
            mean = np.zeros((len(x)))
            mean[:] = np.mean(self.y_data)
        else:
            raise Exception("Wrong dim in default mean function")
        return mean

    @staticmethod
    def _task_index(x):
        """The task of each Cartesian point: its last coordinate, or the second element of a
        non-Euclidean [point, task] pair -- read per point, never by asking numpy about x."""
        if isinstance(x, np.ndarray): return x[:, -1].astype(int)
        return np.array([p[1] for p in x], dtype=int)

    def _task_means(self, x):
        """Each point's task average of y_data; a task without observations (all NaN in the
        data given) gets the overall average."""
        tasks, y = self._task_index(self.x_data), self.y_data[:, 0]
        wanted = self._task_index(x)
        n_tasks = max(tasks.max(), wanted.max(initial=0)) + 1
        counts = np.bincount(tasks, minlength=n_tasks)
        sums = np.bincount(tasks, weights=y, minlength=n_tasks)
        means = np.where(counts > 0, sums / np.maximum(counts, 1), np.mean(y))
        return means[wanted]

    def _finitediff_dm_dh(self, x, hps):
        # stacked, so each derivative keeps the mean's own shape: (len(x),) or (len(x), k)
        gr = []
        for i in range(len(hps)):
            temp_hps1 = np.array(hps)
            temp_hps1[i] = temp_hps1[i] + 1e-6
            temp_hps2 = np.array(hps)
            temp_hps2[i] = temp_hps2[i] - 1e-6
            a = self.compute_mean(x, temp_hps1)
            b = self.compute_mean(x, temp_hps2)
            gr.append((a - b) / 2e-6)
        return np.array(gr)

    @staticmethod
    def _default_dm_dh(x, hps):
        gr = np.zeros((len(hps), len(x)))
        return gr

    def __getstate__(self):
        state = dict(
            kernel_function=self.kernel_function,
            prior_mean_function=self.prior_mean_function,
            m_n_params=self.m_n_params,
            k_n_params=self.k_n_params,
            batch_size=self.batch_size,
            covariance_engine=self.covariance_engine,  # without futures or mask (their __getstate__)
            masked=self.masked,
            structured=self.structured,
            data=self.data,
            trainer=self.trainer,
            kernel=self.kernel,
            d_kernel_dx=self.d_kernel_dx,
            _dk_dh=self._dk_dh,
            mean_function=self.mean_function,
            _dm_dh=self._dm_dh,
            m=self.m,
            K=self.K,
            _default_mean=self._default_mean,
        )
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
