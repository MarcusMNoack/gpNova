"""Top-level package for gpNova."""

__author__ = """Marcus Michael Noack"""
__email__ = 'MarcusNoack@lbl.gov'

try:
    from ._version import __version__
except (ImportError, ModuleNotFoundError) as ex:  # pragma: no cover - needs an uninstalled source tree
    raise RuntimeError('Running gpnova from source code requires installation. If you would like an editable source '
                       'install, use "pip install -e ." to perform and editable installation.') from ex

from loguru import logger
import sys
from .gp import GP
from .gp_mcmc import gpMCMC, ProposalDistribution
from .options import (GPOptions, LogdetOptions, KrylovOptions, PreconditionerOptions,
                      LowRankOptions, KroneckerOptions, GPUOptions)
from .covariances import LowRank, SparsePlusLowRank
from .kernels import (SparseKernel, LowRankKernel, SparsePlusLowRankKernel, KroneckerKernel,
                      distance_support, support_tree)
from . import ggmp


__all__ = ['GP', 'gpMCMC', 'ProposalDistribution', 'ggmp',
           'GPOptions', 'LogdetOptions', 'KrylovOptions', 'PreconditionerOptions',
           'LowRankOptions', 'KroneckerOptions', 'GPUOptions', 'LowRank', 'SparsePlusLowRank',
           'SparseKernel', 'LowRankKernel', 'SparsePlusLowRankKernel', 'KroneckerKernel',
           'distance_support', 'support_tree']

logger.disable('gpnova')
