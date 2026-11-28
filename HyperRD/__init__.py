"""HyperRD: random and dynamical hypergraph computation.

Quick start
-----------
>>> import HyperRD as hrd
>>> H = hrd.random_simplicial_complex(200, *hrd.rsc_probabilities(200, k1=20, k2=6), seed=1)
>>> res = hrd.simulate_sis(H, beta={2: 0.02, 3: 0.08}, mu=0.05, infection="collective",
...                        method="discrete", t_max=200, seed=1)

Subpackages
-----------
``HyperRD.core``        Hypergraph, DiHypergraph, MultilayerHypergraph
``HyperRD.linalg``      incidence/adjacency matrices, Laplacians, spectra
``HyperRD.algorithms``  connectivity, s-walks, distances, reductions, expansions
``HyperRD.generators``  random models and null models
``HyperRD.metrics``     descriptive statistics
``HyperRD.centrality``  spectral and nonlinear centralities
``HyperRD.dynamics``    random walks, contagion, synchronization, consensus, Schelling
``HyperRD.analysis``    information theory and early-warning signals
``HyperRD.io`` / ``HyperRD.convert``  HIF/JSON I/O and interoperability

The 0.1 modules (``Hgraph``, ``Halgorithm``, ``Hmetric``, ``Hrandom``,
``Hdynamic``, ``Htranslate``) remain importable for backward compatibility.
"""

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
    entropy_rate,
    epidemic_ensemble,
    higher_order_kuramoto,
    kuramoto_sweep,
    mean_field_sir,
    mean_field_sis,
    mean_first_passage_times,
    nonlinear_consensus,
    order_parameter,
    simulate_random_walk,
    simulate_sir,
    simulate_sis,
    sis_epidemic_threshold,
    spectral_gap,
    stationary_distribution,
    transition_matrix,
)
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

__all__ = [name for name in dir() if not name.startswith("_")] + ["__version__"]
