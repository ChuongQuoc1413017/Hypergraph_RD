"""Time-series analysis of dynamics on hypergraphs: information theory and early-warning signals."""

from .early_warning import EWSResult, detrend, early_warning_signals, rolling_indicators
from .information import (
    discretize,
    entropy,
    lagged_mutual_information,
    mutual_information,
    transfer_entropy,
)

__all__ = [
    "EWSResult",
    "detrend",
    "early_warning_signals",
    "rolling_indicators",
    "discretize",
    "entropy",
    "lagged_mutual_information",
    "mutual_information",
    "transfer_entropy",
]
