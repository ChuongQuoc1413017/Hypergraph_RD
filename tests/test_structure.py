import networkx as nx
import numpy as np
import pytest

import HyperRD as hrd


# --------------------------------------------------------------- linalg
def test_adjacency_counts_shared_edges():
    H = hrd.Hypergraph([[0, 1, 2], [0, 1]])
    A = hrd.adjacency_matrix(H).toarray()
    assert A[0, 1] == 2 and A[0, 2] == 1 and A[0, 0] == 0
    assert hrd.adjacency_matrix(H, size=2).toarray()[0, 2] == 0


@pytest.mark.parametrize("kind", ["combinatorial", "clique", "normalized", "random_walk"])
def test_laplacians_have_null_vector(rsc, kind):
    L = hrd.laplacian(rsc, kind=kind).toarray()
    d = rsc.degree_array(weighted=True)
    v = np.sqrt(d) if kind == "normalized" else np.ones(rsc.num_nodes)
    np.testing.assert_allclose(L @ v, 0, atol=1e-10)
    if kind != "random_walk":
        np.testing.assert_allclose(L, L.T, atol=1e-12)
        assert np.linalg.eigvalsh(L).min() > -1e-10


def test_normalized_laplacian_spectrum_bounds(rsc):
    vals = hrd.laplacian_spectrum(hrd.normalized_laplacian(rsc))
    assert vals.min() > -1e-10 and vals.max() < 1 + 1e-10


def test_generalized_and_multiorder_laplacian(rsc):
    for d in (1, 2):
        L = hrd.generalized_laplacian(rsc, d).toarray()
        np.testing.assert_allclose(L.sum(1), 0, atol=1e-10)
    # pairwise generalized Laplacian equals the graph Laplacian of 2-edges
    G = nx.Graph([tuple(m) for m in rsc.edges.values() if len(m) == 2])
    G.add_nodes_from(rsc.nodes)
    ref = nx.laplacian_matrix(G, nodelist=rsc.nodes).toarray()
    np.testing.assert_allclose(hrd.generalized_laplacian(rsc, 1).toarray(), ref)
    Lm = hrd.multiorder_laplacian(rsc).toarray()
    np.testing.assert_allclose(Lm.sum(1), 0, atol=1e-10)


def test_algebraic_connectivity(toy, rsc):
    assert hrd.algebraic_connectivity(toy) == 0.0
    assert hrd.algebraic_connectivity(rsc) > 0


# ----------------------------------------------------------- algorithms
def test_components(toy):
    comps = hrd.connected_components(toy)
    assert comps[0] == {1, 2, 3, 4} and {5} in comps and {6} in comps
    assert not hrd.is_connected(toy)
    assert hrd.node_connected(toy, 1, 4) and not hrd.node_connected(toy, 1, 5)
    assert set(hrd.largest_connected_component(toy).nodes) == {1, 2, 3, 4}


def test_components_match_networkx(rsc):
    G = hrd.clique_expansion(rsc)
    assert hrd.number_connected_components(rsc) == nx.number_connected_components(G)


def test_s_walks():
    H = hrd.Hypergraph({"a": [1, 2, 3], "b": [2, 3, 4], "c": [4, 5], "d": [7, 8]})
    assert hrd.s_connected_components(H, s=1) == [{"a", "b", "c"}, {"d"}]
    assert sorted(map(sorted, hrd.s_connected_components(H, s=2))) == [["a", "b"], ["c"], ["d"]]
    assert hrd.s_distance(H, "a", "c", s=1) == 2
    assert np.isinf(hrd.s_distance(H, "a", "c", s=2))
    assert hrd.s_diameter(H, s=1) == 2


def test_distances():
    H = hrd.Hypergraph([[0, 1, 2], [2, 3], [3, 4, 5]])
    D = hrd.distance_matrix(H)
    assert D[0, 5] == 3 and D[0, 2] == 1
    assert hrd.diameter(H) == 3


def test_reductions():
    H = hrd.Hypergraph([[1, 2, 3], [1, 2], [2, 3], [1, 2, 3], [4], [4, 5]])
    R = hrd.reduced_hypergraph(H)
    assert sorted(map(sorted, R.edges.values())) == [[1, 2, 3], [4, 5]]
    assert hrd.remove_singleton_edges(H).num_edges == 5


def test_k_core():
    H = hrd.Hypergraph([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3], [3, 4]])
    K = hrd.k_core(H, 2)
    assert set(K.nodes) == {0, 1, 2, 3} and K.num_edges == 4


def test_expansions(toy):
    C = hrd.clique_expansion(toy)
    assert C.number_of_edges() == 4 and C.number_of_nodes() == 6
    S = hrd.star_expansion(toy)
    assert S.number_of_edges() == toy.num_incidences
    L = hrd.line_graph(toy)
    assert L.number_of_edges() == 1
    X = hrd.line_expansion(hrd.Hypergraph([[0, 1], [1, 2]]))
    assert X.number_of_nodes() == 4 and X.number_of_edges() == 3


# --------------------------------------------------------------- metrics
def test_metrics(toy):
    assert hrd.density(toy) == 3 / (2**6 - 1)
    assert hrd.density(toy, max_size=3) == 3 / (6 + 15 + 20)
    assert hrd.min_edge_size(toy) == 1
    assert hrd.average_edge_size(toy) == 2.0
    assert hrd.average_degree(toy) == 1.0
    np.testing.assert_allclose(hrd.degree_distribution(toy), [1 / 6, 4 / 6, 1 / 6])
    s = hrd.summary(toy)
    assert s["components"] == 3 and s["incidences"] == 6


def test_clustering_matches_networkx(rsc):
    ours = hrd.local_clustering(rsc)
    ref = nx.clustering(hrd.clique_expansion(rsc))
    np.testing.assert_allclose([ours[v] for v in rsc.nodes], [ref[v] for v in rsc.nodes])


def test_assortativity_runs(rsc):
    for kind in ("uniform", "top-2", "top-bottom"):
        r = hrd.degree_assortativity(rsc, kind=kind, seed=1)
        assert -1 <= r <= 1


# ------------------------------------------------------------ centrality
def test_centralities_star():
    # node 0 is in every edge: it must be the most central under every measure
    H = hrd.Hypergraph([[0, 1, 2], [0, 3, 4], [0, 5, 6], [0, 7, 8], [1, 3, 5]])
    for f in (hrd.clique_eigenvector_centrality, hrd.pagerank, hrd.h_eigenvector_centrality,
              hrd.degree_centrality, lambda h: hrd.nonlinear_eigenvector_centrality(h, "linear")):
        c = f(H)
        assert max(c, key=c.get) == 0
    nodes, edges = hrd.nonlinear_eigenvector_centrality(H, "linear", return_edges=True)
    assert np.isclose(sum(nodes.values()), 1) and len(edges) == 5


@pytest.mark.parametrize("preset", ["linear", "log-exp", "max"])
def test_nec_is_fixed_point(rsc, preset):
    from HyperRD.centrality import _PRESETS

    f, g, phi, psi = _PRESETS[preset]
    xd, yd = hrd.nonlinear_eigenvector_centrality(rsc, preset, return_edges=True, tol=1e-12, max_iter=5000)
    x, y = np.array(list(xd.values())), np.array(list(yd.values()))
    B = rsc.incidence_matrix()
    gx = g(B @ f(y))
    py = psi(B.T @ phi(x))
    np.testing.assert_allclose(x, gx / gx.sum(), rtol=1e-5)
    np.testing.assert_allclose(y, py / py.sum(), rtol=1e-5)


def test_hec_regular_is_uniform():
    H = hrd.Hypergraph([[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]])  # 3-regular, 3-uniform
    np.testing.assert_allclose(list(hrd.h_eigenvector_centrality(H).values()), 0.25, atol=1e-8)
    with pytest.raises(ValueError):
        hrd.h_eigenvector_centrality(hrd.Hypergraph([[0, 1], [1, 2, 3]]))
