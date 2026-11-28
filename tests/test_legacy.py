"""The HyperRD 0.1 API (used in the Demo notebooks and the arXiv preprint) must keep working."""

import numpy as np

from HyperRD.Halgorithm import (
    components_connected,
    graph_connected,
    graph_expansion,
    simple_reduction,
    vertex_connected,
)
from HyperRD.Hdynamic import transit_prob_matrix
from HyperRD.Hgraph import Create, Create_Direct, Create_Normal, Multilayer
from HyperRD.Hmetric import average_edge_size, average_vertex_degree, density, girth
from HyperRD.Hrandom import k_uniform, simple_bipartite, simple_matrix, simple_order, simple_powersets


def demo_graph():
    g = Create()
    for e in (["a", "b", "c"], ["a", "d"], ["b", "d", "e"], ["e", "d", "b"], ["a"], ["f", "h"], ["a", "d", "a"]):
        g.add_edge(e)
    return g


def test_demo1_flow():
    g = demo_graph()
    assert len(g.edges) == 5 and g.vertices_dict[0] == "a"
    M = g.incidence_matrix()
    assert isinstance(M, np.matrix) and M.shape == (7, 5)
    assert vertex_connected(g, "a", "e") and not vertex_connected(g, "f", "e")
    assert vertex_connected(g, "f", "h") and not graph_connected(g)
    assert np.trace(g.diag_vertex()) == M.sum()
    g.remove_vertex("a")
    assert "a" not in g.vertices and frozenset() not in g.edges
    g.remove_edge(["b", "d", "e"])
    assert g.incidence_matrix().shape == (6, 3)


def test_components_and_reduction():
    comps = components_connected(demo_graph())
    assert sorted(map(sorted, comps)) == [["a", "b", "c", "d", "e"], ["f", "h"]]
    g = Create()
    for e in ([1, 2, 5], [1, 3], [3, 4, 6], [1, 2], [6, 3]):
        g.add_edge(e)
    r = simple_reduction(g)
    assert r.edges == {frozenset({1, 2, 5}), frozenset({1, 3}), frozenset({3, 4, 6})}


def test_graph_expansion_modes():
    g = Create()
    for e in ([1, 2, 5], [1, 3], [3, 4, 6]):
        g.add_edge(e)
    clique = graph_expansion(g, "clique")
    assert sum(map(len, clique.adj)) // 2 == 7
    star = graph_expansion(g, "star")
    assert star.vertices == 9 and sum(map(len, star.adj)) // 2 == 8
    line = graph_expansion(g, "line")
    assert line.vertices == 8
    assert len(clique.connected_components()) == 1


def test_create_normal_copy_fixed():
    g = Create_Normal(5)
    g.add_edge(1, 0)
    g.add_edge(3, 4)
    c = g.copy()
    c.add_edge(2, 3)
    assert g.connected_components() == [[0, 1], [2], [3, 4]]
    assert c.connected_components() == [[0, 1], [2, 3, 4]]


def test_metrics():
    g = demo_graph()
    assert density(g) == 5 / 127 and girth(g) == 1
    assert np.isclose(average_edge_size(g), 11 / 5)
    assert np.isclose(average_vertex_degree(g), 11 / 7)


def test_random_generators_seeded():
    for f, args in ((simple_matrix, (4, 8, 0.5)), (simple_bipartite, (7, 15, 8, 0.5)),
                    (simple_powersets, (4, 0.5)), (simple_order, (8, 3, 0.2)), (k_uniform, (6, 3, 0.5))):
        a, b = f(*args, seed=1), f(*args, seed=1)
        assert a.edges == b.edges
    assert all(len(e) == 3 for e in k_uniform(6, 3, 0.5, seed=0).edges)
    assert all(2 <= len(e) <= 3 for e in simple_order(8, 3, 0.3, seed=0).edges)


def test_transit_prob_matrix_matches_preprint_formula():
    g = Create()
    for e in ([1, 2, 5], [1, 3], [3, 4, 6], [1, 2], [6, 3]):
        g.add_edge(e)
    e = np.asarray(g.incidence_matrix())
    C = e.T @ e
    A = e @ e.T
    K = e @ np.diag(np.diag(C)) @ e.T
    num = K - A
    np.fill_diagonal(num, 0)
    ref = num / num.sum(1, keepdims=True)
    np.testing.assert_allclose(np.asarray(transit_prob_matrix(g)), ref)
    lazy = K / K.sum(1, keepdims=True)
    np.testing.assert_allclose(np.asarray(transit_prob_matrix(g, lazy=True)), lazy)


def test_direct_and_multilayer():
    d = Create_Direct()
    d.add_edge_direct([1, 2], [3])
    assert d.edges_direct == {(frozenset({1, 2}), frozenset({3}))}
    assert d.to_dihypergraph().num_edges == 1
    m = Multilayer()
    for i in range(3):
        m.add_graph(simple_powersets(3, 0.5, seed=i))
    m.add_interlink(0, {0: (0, 1), 1: (1, 2, 3), 3: 2})
    assert m.number_of_layers() == 3 and len(m.interlink) == 1
    assert m.to_multilayer().num_layers == 3


def test_roundtrip_modern():
    g = demo_graph()
    H = g.to_hypergraph()
    assert H.num_edges == 5 and set(H.nodes) == g.vertices
    assert Create.from_hypergraph(H).edges == g.edges
