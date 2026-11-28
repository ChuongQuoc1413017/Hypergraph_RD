"""Legacy HyperRD 0.1 converters; see :mod:`HyperRD.convert` for the modern API.

Optional libraries are imported lazily (0.1 failed to import unless NetworkX,
HyperNetX *and* XGI were all installed). Functions accept both legacy
``Create`` objects and modern ``Hypergraph`` objects.
"""

from __future__ import annotations

from typing import Any

from . import convert as _conv
from .core import Hypergraph
from .Hgraph import Create, Create_Normal

__all__ = ["hyperrd_to_networkx", "hyperrd_to_hypernetx", "hyperrd_to_xgi"]

# 0.1 notebooks used ``nx``/``hnx``/``xgi`` after ``from HyperRD.Htranslate import *``.
import networkx as nx  # noqa: E402

__all__.append("nx")
try:  # noqa: SIM105
    import hypernetx as hnx  # noqa: E402

    __all__.append("hnx")
except ImportError:  # pragma: no cover
    pass
try:
    import xgi  # noqa: E402

    __all__.append("xgi")
except ImportError:  # pragma: no cover
    pass


def _modern(graph: Create | Hypergraph) -> Hypergraph:
    return graph if isinstance(graph, Hypergraph) else graph.to_hypergraph()


def hyperrd_to_networkx(graph: Create_Normal | Hypergraph) -> Any:
    """Convert a ``Create_Normal`` graph (or a ``Hypergraph``, via clique expansion) to NetworkX."""
    if isinstance(graph, Create_Normal):
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(graph.vertices))
        for i, nbrs in enumerate(graph.adj):
            for j in nbrs:
                G.add_edge(i, j)
        return G
    return _conv.to_networkx(_modern(graph))


def hyperrd_to_hypernetx(graph: Create | Hypergraph) -> Any:
    if isinstance(graph, Create):
        hnx = _conv.optional_import("hypernetx", "interop")
        return hnx.Hypergraph({k: list(v) for k, v in graph.dict_of_edges().items()})
    return _conv.to_hypernetx(graph)


def hyperrd_to_xgi(graph: Create | Hypergraph) -> Any:
    return _conv.to_xgi(_modern(graph))
