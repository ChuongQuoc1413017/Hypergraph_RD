import importlib.util

import numpy as np
import pytest

import HyperRD as hrd

# ------------------------------------------------------------- information


@pytest.mark.parametrize("rho", [0.0, 0.6, 0.9])
def test_ksg_gaussian(rho):
    rng = np.random.default_rng(1)
    x = rng.standard_normal(4000)
    y = rho * x + np.sqrt(1 - rho**2) * rng.standard_normal(4000)
    exact = -0.5 * np.log(1 - rho**2)
    assert abs(hrd.mutual_information(x, y, base=np.e) - exact) < 0.04


def test_histogram_mi_bounds():
    rng = np.random.default_rng(0)
    x = rng.integers(0, 4, 20000).astype(float)
    assert np.isclose(hrd.mutual_information(x, x, method="histogram", bins=4), hrd.entropy(x, bins=4))
    y = rng.integers(0, 4, 20000).astype(float)
    assert hrd.mutual_information(x, y, method="histogram", bins=4) < 0.01
    # invariant to rescaling, unlike the density-based 0.1 notebook formula
    a = hrd.mutual_information(x, x + y, method="histogram")
    b = hrd.mutual_information(1000 * x, 1000 * (x + y), method="histogram")
    assert np.isclose(a, b)


def test_transfer_entropy_direction():
    rng = np.random.default_rng(2)
    n = 5000
    x = rng.standard_normal(n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + 0.8 * x[t - 1] + 0.2 * rng.standard_normal()
    assert hrd.transfer_entropy(x, y) > 5 * hrd.transfer_entropy(y, x)


def test_entropy_uniform():
    x = np.repeat(np.arange(8), 100).astype(float)
    assert np.isclose(hrd.entropy(x, bins=8), 3.0)


# ---------------------------------------------------------- early warning
def _ar1_approaching_tipping(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    a = np.linspace(0.1, 0.95, n)  # slowing down: AR coefficient -> 1
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = a[t] * x[t - 1] + rng.standard_normal()
    return x


def test_ews_detects_critical_slowing_down():
    res = hrd.early_warning_signals(_ar1_approaching_tipping(), window=0.4, n_surrogates=99, seed=1)
    assert res.kendall_tau["ac1"] > 0.7 and res.kendall_tau["variance"] > 0.7
    assert res.p_values["ac1"] < 0.05


def test_ews_null_series_not_significant():
    x = np.random.default_rng(3).standard_normal(800)
    res = hrd.early_warning_signals(x, window=0.5, n_surrogates=49, seed=2, indicators=("ac1",))
    assert res.p_values["ac1"] > 0.01


def test_detrend_methods():
    t = np.linspace(0, 1, 200)
    x = 3 * t + 1
    for m in ("linear", "gaussian"):
        r, trend = hrd.detrend(x, m)
        np.testing.assert_allclose(r + trend, x)
    assert np.allclose(hrd.detrend(x, "linear")[0], 0, atol=1e-10)
    with pytest.raises(ValueError):
        hrd.rolling_indicators(x, window=2)


# -------------------------------------------------------------------- io
def test_hif_roundtrip(tmp_path, toy):
    toy.set_edge_weight(0, 2.5)
    toy.add_node(1, label="x")
    path = tmp_path / "h.json"
    hrd.write_hif(toy, path)
    H = hrd.read_hif(path)
    assert dict(H.edges) == dict(toy.edges) and H.nodes == toy.nodes
    assert H.edge_weight(0) == 2.5 and H.node_attrs(1)["label"] == "x"


def test_hif_directed_roundtrip():
    D = hrd.DiHypergraph([([0, 1], [2])])
    D2 = hrd.from_hif(hrd.to_hif(D))
    assert D2.edges == D.edges


def test_edgelist_roundtrip(tmp_path):
    H = hrd.Hypergraph([[1, 2, 3], [3, 4]])
    p = tmp_path / "e.txt"
    hrd.write_edgelist(H, p)
    H2 = hrd.read_edgelist(p, nodetype=int)
    assert sorted(map(sorted, H2.edges.values())) == [[1, 2, 3], [3, 4]]


# --------------------------------------------------------------- convert
def test_networkx_conversion():
    import networkx as nx

    from HyperRD import convert

    G = nx.karate_club_graph()
    assert convert.from_networkx(G).num_edges == G.number_of_edges()
    H = convert.from_networkx(G, kind="cliques")
    assert H.max_edge_size() == 5
    F = convert.from_networkx(G, kind="flag", max_size=3)
    assert F.max_edge_size() == 3
    B = convert.to_networkx(H, kind="bipartite")
    assert nx.is_bipartite(B)


@pytest.mark.parametrize("lib", ["xgi", "hypernetx", "hypergraphx"])
def test_external_roundtrip(lib, toy):
    if importlib.util.find_spec(lib) is None:
        pytest.skip(f"{lib} not installed")
    from HyperRD import convert

    to = {"xgi": convert.to_xgi, "hypernetx": convert.to_hypernetx, "hypergraphx": convert.to_hypergraphx}[lib]
    back = {"xgi": convert.from_xgi, "hypernetx": convert.from_hypernetx,
            "hypergraphx": convert.from_hypergraphx}[lib]
    H2 = back(to(toy))
    assert sorted(map(sorted, H2.edges.values())) == sorted(map(sorted, toy.edges.values()))
