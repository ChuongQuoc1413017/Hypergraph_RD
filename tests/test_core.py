import numpy as np
import pytest

import HyperRD as hrd


def test_basic_construction(toy):
    assert toy.num_nodes == 6 and toy.num_edges == 3
    assert toy.nodes == [6, 1, 2, 3, 4, 5]
    assert toy.degree(2) == 2 and toy.degree(6) == 0
    assert toy.isolated_nodes() == [6]
    assert toy.neighbors(2) == {1, 3, 4}
    assert toy.max_edge_size() == 3 and toy.is_uniform() is False
    assert 3 in toy and 99 not in toy


def test_incidence_matrix_alignment(toy):
    B = toy.incidence_matrix().toarray()
    assert B.shape == (6, 3)
    for eid, mem in toy.edges.items():
        col = toy.edge_index[eid]
        assert {toy.nodes[i] for i in np.flatnonzero(B[:, col])} == set(mem)
    np.testing.assert_array_equal(toy.degree_array(), B.sum(1))


def test_weights_and_cache_invalidation():
    H = hrd.Hypergraph([[0, 1], [1, 2]], weights=[2.0, 3.0])
    assert H.incidence_matrix(weighted=True).toarray()[1].tolist() == [2.0, 3.0]
    H.set_edge_weight(0, 5.0)
    assert H.incidence_matrix(weighted=True).toarray()[1].tolist() == [5.0, 3.0]
    assert H.degree(1, weighted=True) == 8.0


def test_multi_edges_and_find():
    H = hrd.Hypergraph([[0, 1], [1, 0], [0, 1, 1]])
    assert H.num_edges == 3
    assert sorted(H.find_edges([0, 1])) == [0, 1, 2]
    assert hrd.remove_duplicate_edges(H).num_edges == 1


def test_remove_node_weak_and_strong():
    H = hrd.Hypergraph([[0, 1, 2], [2], [2, 3]])
    W = H.copy()
    W.remove_node(2)
    assert sorted(map(sorted, W.edges.values())) == [[0, 1], [3]]
    S = H.copy()
    S.remove_node(2, strong=True)
    assert S.num_edges == 0 and S.nodes == [0, 1, 3]


def test_invalid_edges():
    H = hrd.Hypergraph()
    with pytest.raises(ValueError):
        H.add_edge([])
    with pytest.raises(TypeError):
        H.add_edge("abc")
    H.add_edge([1], id="a")
    with pytest.raises(KeyError):
        H.add_edge([2], id="a")


def test_dual_and_subhypergraphs(toy):
    D = toy.dual()
    assert D.num_nodes == 3 and D.num_edges == 5  # isolated node 6 dropped
    assert D.members(2) == frozenset({0, 1})
    S = toy.subhypergraph([1, 2, 3, 4])
    assert S.num_edges == 2
    E = toy.edge_subhypergraph([1])
    assert set(E.nodes) == {2, 4}


def test_from_incidence_matrix_roundtrip(toy):
    B = toy.incidence_matrix()
    H2 = hrd.Hypergraph.from_incidence_matrix(B, nodes=toy.nodes, edge_ids=toy.edge_ids)
    assert dict(H2.edges) == dict(toy.edges)


def test_copy_is_independent(toy):
    C = toy.copy()
    C.add_edge([1, 6])
    assert toy.num_edges == 3 and C.num_edges == 4


def test_dihypergraph():
    D = hrd.DiHypergraph([([0, 1], [2]), ([2], [0])])
    assert D.out_degree() == {0: 1, 1: 1, 2: 1}
    assert D.in_degree() == {0: 1, 1: 0, 2: 1}
    P = D.transition_matrix().toarray()
    np.testing.assert_allclose(P.sum(1), 1)
    assert P[0, 2] == 1 and P[2, 0] == 1
    assert D.to_undirected().num_edges == 2


def test_multilayer_supra_laplacian():
    L1 = hrd.Hypergraph([[0, 1, 2]])
    L2 = hrd.Hypergraph([[2, 3]])
    M = hrd.MultilayerHypergraph({"a": L1, "b": L2})
    S = M.supra_laplacian(omega=0.5).toarray()
    assert S.shape == (8, 8)
    np.testing.assert_allclose(S.sum(1), 0, atol=1e-12)
    np.testing.assert_allclose(S, S.T)
    assert M.aggregate().num_edges == 2
