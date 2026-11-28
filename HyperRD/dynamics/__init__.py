"""Stochastic and deterministic dynamical processes on hypergraphs."""

from .consensus import ConsensusResult, nonlinear_consensus
from .contagion import (
    EpidemicResult,
    epidemic_ensemble,
    mean_field_sir,
    mean_field_sis,
    simulate_sir,
    simulate_sis,
    sis_epidemic_threshold,
)
from .random_walks import (
    entropy_rate,
    mean_first_passage_times,
    relaxation_time,
    simulate_random_walk,
    spectral_gap,
    stationary_distribution,
    transition_matrix,
)
from .schelling import SchellingModel, SchellingResult
from .synchronization import SyncResult, higher_order_kuramoto, kuramoto_sweep, order_parameter

__all__ = [
    "ConsensusResult",
    "nonlinear_consensus",
    "EpidemicResult",
    "epidemic_ensemble",
    "mean_field_sir",
    "mean_field_sis",
    "simulate_sir",
    "simulate_sis",
    "sis_epidemic_threshold",
    "entropy_rate",
    "mean_first_passage_times",
    "relaxation_time",
    "simulate_random_walk",
    "spectral_gap",
    "stationary_distribution",
    "transition_matrix",
    "SchellingModel",
    "SchellingResult",
    "SyncResult",
    "higher_order_kuramoto",
    "kuramoto_sweep",
    "order_parameter",
]
