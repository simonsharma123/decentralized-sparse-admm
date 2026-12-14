"""dsopt: decentralized sparse optimization from scratch in NumPy.

Trains one elastic-net model across servers that never share data rows, using
decentralized consensus ADMM with a proximal (L1) local solver. Also includes
centralized baselines (proximal gradient, FISTA, genetic algorithm), a
decentralized gradient baseline (DGD), finite-difference gradient checks, and
a perturbed-Adam optimizer for saddle points in multi-layer models.
"""
from .data import (load_uae, Featurizer, emirate_split, community_split,
                   make_partitions, global_scaling, design)
from .objectives import ElasticNet, LocalData, soft_threshold, penalty_mask
from .optimizers import genetic_algorithm, proximal_gd, fista
from .decentralized import ring, ring_mixing_matrix, prox_dgd, run_dadmm, consensus_error
from .gradcheck import numerical_grad, relative_error, check_gradient
from .pipeline import build_problem, evaluate

__version__ = "1.0.0"
