"""HyperRD: random and dynamical hypergraph computation.

Quick start
-----------
>>> import HyperRD as hrd
>>> H = hrd.generators.simplicial(200, k1=20, k2=6, seed=1)
>>> res = hrd.contagion.sis(H, beta={2: 0.02, 3: 0.08}, mu=0.05, infection="collective",
...                         method="discrete", t_max=200, seed=1)

Modules (call functions as ``hrd.<module>.<function>``)
-------------------------------------------------------
``hrd.generators``   random models and null models (``simplicial``, ``uniform``, ``configuration`` ...)
``hrd.linalg``       incidence/adjacency matrices, Laplacians, spectra
``hrd.algorithms``   connectivity, s-walks, distances, reductions, expansions
``hrd.metrics``      descriptive statistics
``hrd.centrality``   spectral and nonlinear centralities
``hrd.walks``        random walks (``stationary``, ``mfpt``, ``entropy_rate`` ...)
``hrd.contagion``    SIS/SIR: ``sis``, ``sir``, ``mean_field_sis``, ``threshold``, ``ensemble``
``hrd.sync``         higher-order Kuramoto: ``kuramoto``, ``sweep``, ``order_parameter``
``hrd.consensus``    nonlinear consensus: ``nonlinear``
``hrd.schelling``    segregation: ``Model``
``hrd.ews``          early-warning signals: ``signals``, ``rolling``, ``detrend``
``hrd.info``         information theory: ``entropy``, ``mi``, ``lagged_mi``, ``te``
``hrd.io`` / ``hrd.convert``  HIF/JSON I/O and interoperability

``hrd.walks`` ... ``hrd.schelling`` live in ``HyperRD.dynamics`` and ``hrd.ews``/``hrd.info`` in
``HyperRD.analysis``. The long flat names of version 0.2.0 (``hrd.simulate_sis`` ...) remain
available for backward compatibility.

The 0.1 modules (``Hgraph``, ``Halgorithm``, ``Hmetric``, ``Hrandom``,
``Hdynamic``, ``Htranslate``) remain importable for backward compatibility.
"""

import sys as _sys

from . import convert
from ._version import __version__
from .algorithms import (
    clique_expansion,
    connected_components,
    diameter,
    distance_matrix,
    is_connected,
    k_core,
    largest_connected_component,
    line_expansion,
    line_graph,
    node_connected,
    number_connected_components,
    reduced_hypergraph,
    remove_duplicate_edges,
    remove_singleton_edges,
    s_connected_components,
    s_diameter,
    s_distance,
    s_line_graph,
    star_expansion,
)
from .analysis import (
    detrend,
    early_warning_signals,
    entropy,
    lagged_mutual_information,
    mutual_information,
    rolling_indicators,
    transfer_entropy,
)
from .analysis import early_warning as ews
from .analysis import information as info
from .centrality import (
    clique_eigenvector_centrality,
    degree_centrality,
    h_eigenvector_centrality,
    nonlinear_eigenvector_centrality,
    pagerank,
)
from .core import DiHypergraph, Hypergraph, MultilayerHypergraph
from .dynamics import (
    SchellingModel,
    consensus,
    contagion,
    entropy_rate,
    epidemic_ensemble,
    higher_order_kuramoto,
    kuramoto_sweep,
    mean_field_sir,
    mean_field_sis,
    mean_first_passage_times,
    nonlinear_consensus,
    order_parameter,
    schelling,
    simulate_random_walk,
    simulate_sir,
    simulate_sis,
    sis_epidemic_threshold,
    spectral_gap,
    stationary_distribution,
    transition_matrix,
)
from .dynamics import random_walks as walks
from .dynamics import synchronization as sync
from .generators import (
    chung_lu_hypergraph,
    configuration_model,
    edge_swap,
    preferential_attachment_hypergraph,
    random_hypergraph,
    random_simplicial_complex,
    rsc_probabilities,
    stochastic_block_model,
    uniform_erdos_renyi,
    uniform_random_hypergraph,
)
from .io import from_hif, read_edgelist, read_hif, to_hif, write_edgelist, write_hif
from .linalg import (
    adjacency_matrix,
    algebraic_connectivity,
    generalized_laplacian,
    incidence_matrix,
    laplacian,
    laplacian_spectrum,
    multiorder_laplacian,
    normalized_laplacian,
)
from .metrics import (
    average_clustering,
    average_degree,
    average_edge_size,
    degree_assortativity,
    degree_distribution,
    degree_heterogeneity,
    density,
    edge_overlap,
    edge_size_distribution,
    local_clustering,
    min_edge_size,
    summary,
)

# Short module namespaces (hrd.<module>.<function>); also importable as HyperRD.<alias>.
for _alias, _mod in {"walks": walks, "contagion": contagion, "sync": sync, "consensus": consensus,
                     "schelling": schelling, "ews": ews, "info": info}.items():
    _sys.modules.setdefault(f"{__name__}.{_alias}", _mod)

__all__ = [name for name in dir() if not name.startswith("_")] + ["__version__"]
