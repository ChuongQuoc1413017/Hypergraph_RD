"""Edge cases, input validation and less common options (added to raise branch coverage).

Each test checks a concrete expected value or the documented error, not only that the code runs.
"""

import itertools

import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp

import HyperRD as hrd
from HyperRD.dynamics._integrate import integrate


@pytest.fixture
def tri():
    return hrd.Hypergraph([(0, 1, 2), (1, 2), (2, 3), (4,)])


# ---------------------------------------------------------------- core
def test_hypergraph_dunders_and_lookups(tri):
    H = hrd.Hypergraph([(0, 1), (1, 2)], name="toy")
    assert len(H) == 3 and list(H) == [0, 1, 2]
    assert "toy" in repr(H) and "3 nodes" in repr(H)
    assert H.edge_size(0) == 2
    assert H.find_edges([7, 8]) == [] and H.find_edges([0, 2]) == []
    assert sorted(map(sorted, H.edge_list(sort=True))) == [[0, 1], [1, 2]]
    with pytest.raises(ValueError):
        hrd.Hypergraph([(0, 1)], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        H.add_edges_from([(0, 1)], weights=[1, 2])
    with pytest.raises(ValueError):
        H.add_edges_from([()])


def test_hypergraph_explicit_ids_skip_used_ids():
    H = hrd.Hypergraph()
    H.add_edge((0, 1), id=0)
    assert H.add_edge((1, 2)) == 1


def test_degree_by_size(tri):
    assert tri.degree(2, size=2) == 2
    assert tri.degree(0, size=2) == 0


def test_from_incidence_matrix_skips_empty_columns_and_reads_weights():
    B = np.array([[2, 0, 1], [2, 0, 1], [0, 0, 0]])
    H = hrd.Hypergraph.from_incidence_matrix(B)
    assert H.num_edges == 2 and H.num_nodes == 3
    assert sorted(H.edge_weights()) == [1.0, 2.0]


def test_dihypergraph_operations():
    D = hrd.DiHypergraph()
    a = D.add_edge([0], [1, 2])
    assert D.tail(a) == {0} and D.head(a) == {1, 2}
    b = D.add_edge([1], [2])
    assert a != b
    assert "2 hyperarcs" in repr(D)
    with pytest.raises(KeyError):
        D.add_edge([2], [3], id=a)
    with pytest.raises(ValueError):
        D.add_edge([], [1])
    D.remove_edge(a)
    assert D.num_edges == 1


def test_multilayer_layers_and_repr():
    M = hrd.MultilayerHypergraph()
    M.add_layer("a", hrd.Hypergraph([(0, 1)]))
    assert set(M.layers) == {"a"}
    assert "1 layers" in repr(M)
    with pytest.raises(KeyError):
        M.add_layer("a", hrd.Hypergraph([(0, 1)]))


# ---------------------------------------------------------------- linalg / algorithms
def test_linalg_aliases_and_errors(tri):
    B = hrd.linalg.incidence(tri)
    assert (B.toarray() == tri.incidence_matrix().toarray()).all()
    D = hrd.linalg.degree(tri).toarray()
    np.testing.assert_allclose(np.diag(D), tri.degree_array())
    with pytest.raises(ValueError):
        hrd.linalg.laplacian(tri, kind="nope")
    with pytest.raises(ValueError):
        hrd.linalg.generalized_laplacian(tri, 0)


def test_sparse_spectrum_matches_dense():
    H = hrd.generators.uniform(60, 3, 120, seed=1)
    L = hrd.linalg.laplacian(H)
    dense = np.linalg.eigvalsh(L.toarray())
    np.testing.assert_allclose(hrd.linalg.spectrum(L, k=3, which="LA"), dense[-3:], atol=1e-8)


def test_multiorder_laplacian_skips_absent_orders():
    H = hrd.Hypergraph([(0, 1), (1, 2)])
    L = hrd.linalg.multiorder_laplacian(H, orders=[1, 2])  # no 3-edges: order 2 is skipped
    mean_k1 = 4 / 3  # mean pairwise degree
    np.testing.assert_allclose(L.toarray(), hrd.linalg.generalized_laplacian(H, 1).toarray() / mean_k1)


def test_algorithms_edge_cases(tri):
    assert hrd.algorithms.components(hrd.Hypergraph()) == []
    with pytest.raises(ValueError):
        hrd.algorithms.is_connected(hrd.Hypergraph())
    with pytest.raises(KeyError):
        hrd.algorithms.node_connected(tri, 0, 99)
    assert hrd.algorithms.s_components(hrd.Hypergraph()) == []
    comps = hrd.algorithms.s_components(tri, s=1, return_nodes=True)
    assert comps[0] == {0, 1, 2, 3}


def test_weighted_clique_expansion_accumulates_weights():
    H = hrd.Hypergraph([(0, 1, 2), (0, 1)], weights=[1.0, 2.0])
    G = hrd.algorithms.clique(H, weighted=True)
    assert G[0][1]["weight"] == pytest.approx(3.0)
    assert G[1][2]["weight"] == pytest.approx(1.0)


# ---------------------------------------------------------------- generators
def test_generator_validation_and_small_cases():
    with pytest.raises(ValueError):
        hrd.generators.uniform(4, 3, 5)  # only 4 distinct 3-edges exist
    H = hrd.generators.uniform(5, 2, 10, seed=1)  # complete graph, enumerated path
    assert H.num_edges == 10
    assert hrd.generators.erdos_renyi(10, 3, 0.0, seed=1).num_edges == 0
    assert hrd.generators.erdos_renyi(5, 3, 1.0, seed=1).num_edges == 10
    with pytest.raises(ValueError):
        hrd.generators.chung_lu([1, 1], [3], seed=1)
    with pytest.raises(ValueError):
        hrd.generators.configuration([1, 1], [0, 2], seed=1)
    with pytest.raises(ValueError):
        hrd.generators.preferential_attachment(2, edge_size=3, seed=1)


def test_edge_swap_trivial_and_preserving():
    H = hrd.Hypergraph([(0, 1, 2)])
    assert hrd.generators.edge_swap(H, 10, seed=1).num_edges == 1
    H = hrd.Hypergraph([(0, 1), (0, 1)])  # identical edges: nothing to redistribute
    S = hrd.generators.edge_swap(H, 10, seed=1)
    assert sorted(map(sorted, S.edge_list())) == [[0, 1], [0, 1]]


def test_binomial_limits():
    from HyperRD.generators import _binomial

    rng = np.random.default_rng(0)
    assert _binomial(100, 0.0, rng) == 0
    assert _binomial(100, 1.0, rng) == 100
    huge = 10**40
    assert abs(_binomial(huge, 1e-38, rng) - 100) < 60  # Poisson limit
    assert _binomial(huge, 1e-10, rng) == round(huge * 1e-10)  # deterministic limit


# ---------------------------------------------------------------- metrics / centrality
def test_metrics_edge_cases():
    E = hrd.Hypergraph(nodes=[0, 1])
    assert hrd.metrics.density(hrd.Hypergraph()) == 0.0
    assert hrd.metrics.edge_overlap(E) == 0.0
    assert hrd.metrics.average_clustering(hrd.Hypergraph()) == 0.0
    assert np.isnan(hrd.metrics.degree_heterogeneity(E))
    np.testing.assert_allclose(hrd.metrics.edge_size_distribution(hrd.Hypergraph([(0, 1), (0, 1, 2)])),
                               [0, 0, 0.5, 0.5])
    assert np.isnan(hrd.metrics.degree_assortativity(hrd.Hypergraph([(0,)])))
    H = hrd.generators.uniform(50, 3, 80, seed=2)
    with pytest.raises(ValueError):
        hrd.metrics.degree_assortativity(H, kind="nope")
    r = hrd.metrics.degree_assortativity(H, samples=200, seed=1)
    assert -1.0 <= r <= 1.0


def test_clique_eigenvector_empty_and_large():
    assert hrd.centrality.clique_eigenvector(hrd.Hypergraph()) == {}
    H = hrd.generators.uniform(400, 3, 1200, seed=3)
    c = hrd.centrality.clique_eigenvector(H)
    A = hrd.linalg.adjacency(H).toarray()
    v = np.array([c[n] for n in H.nodes])
    lam = v @ A @ v / (v @ v)
    np.testing.assert_allclose(A @ v, lam * v, atol=1e-6 * lam)


# ---------------------------------------------------------------- dynamics
def test_epidemic_result_helpers_and_validation(tri):
    r = hrd.contagion.sir(tri, 0.5, 0.2, initial_infected=[0], t_max=5, seed=1)
    assert r.final_size == pytest.approx(r.R[-1] / r.n)
    d = r.to_dict()
    assert set(d) == {"t", "S", "I", "R"} and len(d["t"]) == r.t.size
    with pytest.raises(ValueError):
        hrd.contagion.sis(tri, -0.1, 1.0, seed=1)
    with pytest.raises(ValueError):
        hrd.contagion.sis(tri, 2.0, 0.5, method="discrete", seed=1)
    with pytest.raises(ValueError):
        hrd.contagion.sis(tri, 0.1, 1.0, method="euler", seed=1)
    with pytest.raises(ValueError):
        hrd.contagion.sis(tri, 0.1, 1.0, initial_infected=1.5, seed=1)
    with pytest.raises(ValueError):
        hrd.contagion.sis(tri, 0.1, 1.0, infection="quadratic", seed=1)


def test_custom_and_nonlinear_kernels_agree():
    H = hrd.generators.uniform(80, 3, 200, seed=4)
    a = hrd.contagion.sis(H, 0.3, 0.5, infection="nonlinear", nu=2.0, method="discrete", t_max=20, seed=5)
    b = hrd.contagion.sis(H, 0.3, 0.5, infection=lambda n, k: n**2.0, method="discrete", t_max=20, seed=5)
    np.testing.assert_array_equal(a.I, b.I)


def test_discrete_history_and_mean_field_vector_rho0():
    H = hrd.Hypergraph([(0, 1, 2), (2, 3)])
    r = hrd.contagion.sis(H, 0.5, 0.1, method="discrete", t_max=3, seed=1, record_states=True)
    assert r.states.shape == (r.t.size, 4)
    _, rho = hrd.contagion.mean_field_sis(H, 0.5, 0.1, rho0=np.array([1.0, 0, 0, 0]), t_max=1.0)
    assert rho[0].tolist() == [1.0, 0, 0, 0] and rho[-1, 1] > 0


def test_integrator_noise_and_projection():
    rng = np.random.default_rng(0)
    t, X = integrate(lambda t, x: -x, np.ones(3), 1.0, 0.01, noise=0.0, post=lambda x: np.clip(x, 0.5, 1))
    assert (X >= 0.5).all() and X[-1] == pytest.approx(np.full(3, np.exp(-1)).clip(0.5), abs=1e-6)
    _, Y = integrate(lambda t, x: 0 * x, np.zeros(2000), 1.0, 0.01, noise=1.0, rng=rng)
    assert Y[-1].std() == pytest.approx(1.0, rel=0.1)  # Brownian motion at t = 1


def test_random_walk_edge_cases():
    H = hrd.Hypergraph([(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        hrd.walks.transition_matrix(H, kind="levy")
    P = np.array([[0.0, 1.0], [1.0, 0.0]])  # periodic: power iteration does not converge
    np.testing.assert_allclose(hrd.walks.stationary(P, max_iter=50), [0.5, 0.5])
    assert hrd.walks.relaxation_time(np.eye(2)) == float("inf")
    P = hrd.walks.transition_matrix(hrd.Hypergraph([(0, 1, 2)]))
    gap = hrd.walks.spectral_gap(P)
    assert hrd.walks.relaxation_time(P) == pytest.approx(1 / gap)


def test_schelling_validation_and_convergence():
    H = hrd.Hypergraph([(0, 1), (1, 2), (2, 3)], nodes=[4])
    with pytest.raises(ValueError):
        hrd.schelling.Model(H, [2, 2], 1.5)
    with pytest.raises(ValueError):
        hrd.schelling.Model(H, [3, 2], 0.5)
    m = hrd.schelling.Model(H, [1, 1], 0.0, seed=1)
    assert np.isnan(m.coefficient(H.node_index[4]))  # node 4 belongs to no edge of size > 1
    res = m.run(100)
    assert res.converged and res.moves == 0  # tolerance 0: everybody is satisfied at once
    m = hrd.schelling.Model(hrd.Hypergraph([(0, 1), (1, 2), (2, 3), (3, 0)]), [2], 0.5, seed=2)  # two friends meet
    res = m.run(5000, record_every=1)
    assert res.converged and res.unhappy_fraction[-1] == 0


# ---------------------------------------------------------------- analysis
def test_detrending_methods():
    x = np.arange(10.0) ** 2
    r, tr = hrd.ews.detrend(x, "first_difference")
    np.testing.assert_allclose(r + tr, x)
    r, tr = hrd.ews.detrend(x, "none")
    np.testing.assert_allclose(r, x) and np.testing.assert_allclose(tr, 0)
    with pytest.raises(ValueError):
        hrd.ews.detrend(x, "spline")


def test_rolling_cv_and_unknown_indicator():
    x = np.random.default_rng(1).normal(5, 1, 200)
    cv = hrd.ews.rolling(x, 50, indicators=("cv",))["cv"]
    W = np.lib.stride_tricks.sliding_window_view(x, 50)
    np.testing.assert_allclose(cv[~np.isnan(cv)], W.std(axis=1, ddof=1) / W.mean(axis=1))
    with pytest.raises(ValueError):
        hrd.ews.rolling(x, 50, indicators=("entropy",))


@pytest.mark.parametrize("surrogate", ["shuffle", "phase"])
def test_surrogates_preserve_their_invariants(surrogate):
    from HyperRD.analysis.early_warning import _surrogate

    rng = np.random.default_rng(3)
    x = np.cumsum(rng.normal(size=256))
    s = _surrogate(x, surrogate, rng)
    if surrogate == "shuffle":
        np.testing.assert_allclose(np.sort(s), np.sort(x))
    else:  # same power spectrum and mean
        np.testing.assert_allclose(np.abs(np.fft.rfft(s - s.mean()))[1:-1], np.abs(np.fft.rfft(x - x.mean()))[1:-1],
                                   rtol=1e-8)
        assert s.mean() == pytest.approx(x.mean())
    with pytest.raises(ValueError):
        _surrogate(x, "iaaft", rng)


def test_ews_summary_and_constant_series():
    x = np.r_[np.random.default_rng(0).normal(size=100)]
    res = hrd.ews.signals(x, window=0.5, n_surrogates=19, seed=1)
    s = res.summary()
    assert set(s) == set(res.kendall_tau) and all("p" in v for v in s.values())
    res = hrd.ews.signals(np.ones(100), window=0.5, detrending="none", indicators=("variance",))
    assert np.isnan(res.kendall_tau["variance"])


def test_information_edge_cases():
    c = np.ones(50)
    assert (hrd.info.discretize(c, 5).max(), hrd.info.discretize(c, 5, "quantile").max()) == (0, 0)
    with pytest.raises(ValueError):
        hrd.info.discretize(c, 5, "kmeans")
    with pytest.raises(ValueError):
        hrd.info.mi(np.arange(5), np.arange(6))
    with pytest.raises(ValueError):
        hrd.info.mi(np.arange(5), np.arange(5), method="binning")
    rng = np.random.default_rng(2)
    x = rng.normal(size=3000)
    y = np.r_[0.0, x[:-1]] + 0.1 * rng.normal(size=3000)  # y_t = x_{t-1} + noise
    lag = hrd.info.lagged_mi(x, y, max_lag=2, k=4)
    assert lag.argmax() == 1 and lag[1] > 1.0


# ---------------------------------------------------------------- io / convert / utils
def test_io_dict_roundtrip_and_empty_edges():
    H = hrd.Hypergraph([(0, 1), (1, 2, 3)])
    G = hrd.io.from_dict(hrd.io.to_dict(H))
    assert sorted(map(sorted, G.edge_list())) == [[0, 1], [1, 2, 3]]
    data = hrd.io.to_hif(H)
    data["edges"].append({"edge": "empty"})
    assert hrd.io.from_hif(data).num_edges == 2


def test_convert_options(tri):
    assert nx.is_isomorphic(hrd.convert.to_networkx(tri), hrd.algorithms.clique(tri))
    with pytest.raises(ValueError):
        hrd.convert.to_networkx(tri, kind="line")
    with pytest.raises(ValueError):
        hrd.convert.from_networkx(nx.path_graph(3), kind="motifs")


def test_utils_type_errors():
    with pytest.raises(TypeError):
        hrd.utils.check_rng("seed")
    with pytest.raises(TypeError):
        hrd.utils.per_size_values("0.1", np.array([2, 3]))


# ---------------------------------------------------------------- legacy 0.1 API
def test_legacy_create_methods():
    from HyperRD.Hgraph import Create, Create_Normal

    g = Create()
    g.add_vertex("x")
    g.add_vertex(1)  # mixed, non-sortable labels
    g.add_edge(["x", 1])
    g.add_edge([1, 2])
    assert g.degree_vertex(1) == 2 and g.degree_vertex(99) == 0.0
    assert g.degree_edge([1, 2]) == 2 and g.degree_edge([7, 8]) == 0.0
    assert np.diag(g.diag_edge()).tolist() == [2.0, 2.0]
    c = g.copy()
    assert c.edges == g.edges and c is not g
    H = g.to_hypergraph()
    assert H.num_edges == 2 and H.num_nodes == 3
    n = Create_Normal(3)
    n.add_edge(0, 1)
    n.add_edge(1, 2)
    assert nx.is_isomorphic(n.to_networkx(), nx.path_graph(3))


def test_legacy_algorithm_branches():
    from HyperRD.Halgorithm import graph_connected, graph_expansion, vertex_connected
    from HyperRD.Hgraph import Create

    g = Create()
    for e in ([0, 1], [2, 3]):
        g.add_edge(e)
    assert vertex_connected(g, 0, 0) is True
    assert vertex_connected(g, 0, 9) is False
    assert graph_connected(Create()) is True
    with pytest.raises(ValueError):
        graph_expansion(g, "dual")


def test_legacy_translate():
    from HyperRD import Htranslate as T
    from HyperRD.Hgraph import Create, Create_Normal

    g = Create()
    g.add_edge([0, 1, 2])
    g.add_edge([2, 3])
    n = Create_Normal(3)
    n.add_edge(0, 1)
    assert T.hyperrd_to_networkx(n).number_of_edges() == 1
    assert T.hyperrd_to_networkx(g).number_of_edges() == 4
    assert T.hyperrd_to_networkx(g.to_hypergraph()).number_of_edges() == 4
    pytest.importorskip("hypernetx")
    assert len(T.hyperrd_to_hypernetx(g).edges) == 2
    assert len(T.hyperrd_to_hypernetx(g.to_hypergraph()).edges) == 2
    pytest.importorskip("xgi")
    assert T.hyperrd_to_xgi(g).num_edges == 2


def test_legacy_multilayer_interlink_list_form():
    from HyperRD.Hgraph import Create, Multilayer

    m = Multilayer()
    for _ in range(2):
        g = Create()
        g.add_edge([0, 1])
        m.add_graph(g)
    m.add_interlink(0, [[0, 0], (1, 1)])
    assert len(m.interlink) == 1
    assert itertools.chain is not None and sp is not None
