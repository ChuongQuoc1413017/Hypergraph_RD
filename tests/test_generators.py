import math

import numpy as np
import pytest

import HyperRD as hrd


def test_reproducible():
    a = hrd.random_hypergraph(50, {2: 0.05, 3: 0.002}, seed=3)
    b = hrd.random_hypergraph(50, {2: 0.05, 3: 0.002}, seed=3)
    assert dict(a.edges) == dict(b.edges)


@pytest.mark.parametrize("n,k,p", [(30, 3, 0.05), (3000, 3, 2e-8)])  # enumerate vs sparse path
def test_uniform_er_counts(n, k, p):
    m = [hrd.uniform_erdos_renyi(n, k, p, seed=s).num_edges for s in range(20)]
    exp = math.comb(n, k) * p
    assert abs(np.mean(m) - exp) < 4 * np.sqrt(exp / 20) + 1
    H = hrd.uniform_erdos_renyi(n, k, p, seed=0)
    assert H.num_edges == 0 or H.is_uniform() == k
    assert hrd.remove_duplicate_edges(H).num_edges == H.num_edges


def test_uniform_random_exact_m():
    H = hrd.uniform_random_hypergraph(1000, 4, 250, seed=1)
    assert H.num_edges == 250 and H.is_uniform() == 4
    assert hrd.remove_duplicate_edges(H).num_edges == 250


def test_rsc_downward_closed_and_degrees():
    n = 400
    H = hrd.random_simplicial_complex(n, *hrd.rsc_probabilities(n, 20, 6), seed=1)
    tri = [m for m in H.edges.values() if len(m) == 3]
    links = {m for m in H.edges.values() if len(m) == 2}
    assert all(frozenset(f) in links for t in tri for f in [list(t)[:2], list(t)[1:], list(t)[::2]])
    k2 = 3 * len(tri) / n
    k1 = 2 * len(links) / n
    assert abs(k2 - 6) < 1.0 and abs(k1 - 20) < 2.5


def test_configuration_model_preserves_sequences():
    rng = np.random.default_rng(0)
    deg = rng.integers(1, 6, 60)
    total = int(deg.sum())
    sizes = [3] * (total // 3) + ([total % 3] if total % 3 else [])
    H = hrd.configuration_model(deg, sizes, seed=2)
    np.testing.assert_array_equal(H.degree_array(), deg)
    assert sorted(H.edge_sizes().tolist()) == sorted(sizes)


def test_edge_swap_preserves_sequences(rsc):
    S = hrd.edge_swap(rsc, 2000, seed=1)
    np.testing.assert_array_equal(S.degree_array(), rsc.degree_array())
    assert sorted(S.edge_sizes()) == sorted(rsc.edge_sizes())
    assert dict(S.edges) != dict(rsc.edges)


def test_chung_lu_expected_degrees():
    d = np.full(200, 6.0)
    s = np.full(400, 3.0)
    degs = np.mean([hrd.chung_lu_hypergraph(d, s, seed=i).degree_array().mean() for i in range(5)])
    assert abs(degs - 6) < 0.3


def test_sbm_assortative():
    H = hrd.stochastic_block_model([40, 40], {3: 2e-3}, {3: 5e-5}, seed=3)
    blocks = np.array([H.node_attrs(v)["block"] for v in H.nodes])
    homog = [len({blocks[v] for v in m}) == 1 for m in H.edges.values()]
    assert np.mean(homog) > 0.7


def test_preferential_attachment_heavy_tail():
    H = hrd.preferential_attachment_hypergraph(2000, edge_size=3, seed=1)
    k = H.degree_array()
    assert H.num_edges == 1 + (2000 - 3)
    assert k.max() > 10 * np.median(k)


def test_input_validation():
    with pytest.raises(ValueError):
        hrd.configuration_model([1, 1], [3])
    with pytest.raises(ValueError):
        hrd.rsc_probabilities(10, 50, 1)


def test_simplicial_accepts_target_degrees():
    a = hrd.generators.simplicial(300, k1=20, k2=6, seed=3)
    b = hrd.generators.simplicial(300, *hrd.generators.simplicial_probabilities(300, 20, 6), seed=3)
    assert sorted(map(sorted, a.edge_list())) == sorted(map(sorted, b.edge_list()))
    with pytest.raises(ValueError):
        hrd.generators.simplicial(300, 0.1, 0.01, k1=20, k2=6)
    with pytest.raises(ValueError):
        hrd.generators.simplicial(300, k1=20)
    with pytest.raises(ValueError):
        hrd.generators.simplicial(300)
