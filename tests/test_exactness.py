"""Exact (closed-form) checks added after mutation testing exposed gaps in the suite.

Monte Carlo checks use fixed seeds and tolerances of 4 standard errors.
"""

import numpy as np
import pytest
import scipy.sparse as sp

import HyperRD as hrd


def _absorption(H, initial, kernel, beta, mu, runs=4000, seed=0):
    """Fraction of SIR runs in which node 0 is ever infected, and mean time of the first event."""
    rng = np.random.default_rng(seed)
    hits, first = 0, []
    for _ in range(runs):
        r = hrd.contagion.sir(H, beta, mu, infection=kernel, initial_infected=initial, t_max=1e9, seed=rng)
        hits += r.final_states[H.node_index[0]] == 2
        first.append(r.t[1])
    return hits / runs, float(np.mean(first))


def _within(p_hat, p, runs):
    return abs(p_hat - p) < 4 * np.sqrt(p * (1 - p) / runs)


def test_gillespie_pairwise_race():
    """Edge {0, 1}, node 1 infected: P(0 ever infected) = beta / (beta + mu), E[first event] = 1/(beta + mu)."""
    beta, mu, runs = 0.7, 0.5, 4000
    p, t1 = _absorption(hrd.Hypergraph([[0, 1]]), [1], "linear", beta, mu, runs)
    assert _within(p, beta / (beta + mu), runs)
    assert t1 == pytest.approx(1 / (beta + mu), rel=4 / np.sqrt(runs))


def test_gillespie_collective_race():
    """Triangle, nodes 1 and 2 infected, collective kernel: node 0 is infected only while both others are,
    so P(0 ever infected) = beta / (beta + 2 mu); after a recovery the edge stays inactive."""
    beta, mu, runs = 0.8, 0.3, 4000
    p, t1 = _absorption(hrd.Hypergraph([[0, 1, 2]]), [1, 2], "collective", beta, mu, runs, seed=1)
    assert _within(p, beta / (beta + 2 * mu), runs)
    assert t1 == pytest.approx(1 / (beta + 2 * mu), rel=4 / np.sqrt(runs))


def test_gillespie_threshold_kernel_bookkeeping():
    """Edge of size 4 with threshold 0.5 (>= 2 of 3 others infected): starting from nodes 1, 2, 3 infected,
    node 0 is infected unless two recoveries happen first:
    P = beta/(beta + 3mu) + 3mu/(beta + 3mu) * beta/(beta + 2mu)."""
    beta, mu, runs = 0.6, 0.4, 4000
    p, _ = _absorption(hrd.Hypergraph([[0, 1, 2, 3]]), [1, 2, 3], "threshold", beta, mu, runs, seed=2)
    exact = beta / (beta + 3 * mu) + 3 * mu / (beta + 3 * mu) * beta / (beta + 2 * mu)
    assert _within(p, exact, runs)


def test_prevalence_and_default_state_recording():
    H = hrd.generators.uniform(50, 3, 80, seed=1)
    r = hrd.contagion.sis(H, 0.5, 0.3, initial_infected=0.2, t_max=5, seed=1)
    np.testing.assert_allclose(r.prevalence, r.I / 50)
    assert r.states is None


def _brute_mf_rhs(H, beta, mu, rho, kind):
    out = -mu * rho.copy()
    idx = H.node_index
    lam = np.zeros_like(rho)
    for mem in H.edges.values():
        mem = [idx[v] for v in mem]
        for i in mem:
            others = [j for j in mem if j != i]
            if kind == "collective":
                lam[i] += beta * np.prod(rho[others]) if others else 0.0
            else:
                lam[i] += beta * rho[others].sum()
    return out + (1 - rho) * lam


@pytest.mark.parametrize("kind", ["linear", "collective"])
def test_mean_field_rhs_against_bruteforce(kind):
    H = hrd.Hypergraph([[0, 1], [0, 1, 2], [1, 2, 3], [3, 4]])
    rho = np.array([0.1, 0.5, 0.3, 0.8, 0.2])
    dt = 1e-6
    _, r = hrd.contagion.mean_field_sis(H, 0.7, 0.4, infection=kind, rho0=rho, t_max=dt, t_eval=[0, dt])
    np.testing.assert_allclose((r[1] - r[0]) / dt, _brute_mf_rhs(H, 0.7, 0.4, rho, kind), rtol=1e-4, atol=1e-6)
    _, s, i, _ = hrd.contagion.mean_field_sir(H, 0.7, 0.4, infection=kind, rho0=rho, t_max=dt, t_eval=[0, dt])
    lam = _brute_mf_rhs(H, 0.7, 0.0, rho, kind) / (1 - rho)  # infection pressure alone
    np.testing.assert_allclose((s[1] - s[0]) / dt, -(1 - rho) * lam, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose((i[1] - i[0]) / dt, (1 - rho) * lam - 0.4 * rho, rtol=1e-4, atol=1e-6)


def test_ensemble_single_run_has_zero_spread():
    H = hrd.generators.uniform(30, 3, 40, seed=1)
    ens = hrd.contagion.ensemble(H, "SIS", n_runs=1, beta=0.5, mu=0.5, t_max=2, seed=1,
                                 t_grid=np.linspace(0, 2, 5))
    np.testing.assert_array_equal(ens["std"], 0)


# ---------------------------------------------------------------- default arguments and exact values
@pytest.fixture
def weighted():
    return hrd.Hypergraph([[0, 1, 2], [1, 2], [2, 3]], weights=[2.0, 0.5, 3.0], nodes=[4])


def test_linalg_defaults(weighted):
    H = weighted
    ix = [H.node_index[v] for v in range(5)]
    assert set(np.unique(hrd.linalg.incidence(H).toarray())) == {0.0, 1.0}  # unweighted by default
    assert hrd.linalg.adjacency(H).toarray()[ix[1], ix[2]] == 2  # edge counts by default
    np.testing.assert_allclose(np.diag(hrd.linalg.degree(H).toarray())[ix], [1, 2, 3, 1, 0])
    Ln = hrd.linalg.normalized_laplacian(H).toarray()  # weighted by default
    np.testing.assert_allclose(Ln, hrd.linalg.normalized_laplacian(H, weighted=True).toarray())
    assert not np.allclose(Ln, hrd.linalg.normalized_laplacian(H, weighted=False).toarray())
    assert np.isfinite(Ln).all() and Ln[ix[4], ix[4]] == 1.0  # isolated node: identity row
    L = hrd.linalg.laplacian(H).toarray()  # Bolla: L_ii = d_i - sum_{e ni i} w_e / |e|, weighted by default
    np.testing.assert_allclose(np.diag(L)[ix], [2 - 2 / 3, 2.5 - 2 / 3 - 0.25, 5.5 - 2 / 3 - 0.25 - 1.5, 1.5, 0])
    assert not np.allclose(L, hrd.linalg.laplacian(H, weighted=False).toarray())


def test_multiorder_default_orders(weighted):
    H = weighted
    np.testing.assert_allclose(hrd.linalg.multiorder_laplacian(H).toarray(),
                               hrd.linalg.multiorder_laplacian(H, orders=[1, 2]).toarray())


def test_algebraic_connectivity_two_nodes():
    H = hrd.Hypergraph([[0, 1]])
    assert hrd.linalg.algebraic_connectivity(H, kind="combinatorial") == pytest.approx(1.0)  # Bolla: L_G / 2


def test_sparse_spectrum_path_large():
    n = 2100  # above the dense threshold: Lanczos path
    H = hrd.Hypergraph([[i, i + 1] for i in range(n - 1)])  # path graph
    vals = hrd.linalg.spectrum(hrd.linalg.laplacian(H), k=2, which="LA")
    exact = (2 - 2 * np.cos(np.pi * np.arange(n - 2, n) / n)) / 2  # Bolla Laplacian of 2-edges = L_G / 2
    np.testing.assert_allclose(vals, exact, rtol=1e-6)


def test_random_walk_default_is_weighted():
    H = hrd.Hypergraph([[0, 1], [0, 2]], weights=[3.0, 1.0])
    P = hrd.walks.transition_matrix(H).toarray()
    assert P[0, 1] == pytest.approx(3 * P[0, 2])
    assert sp.issparse(hrd.walks.transition_matrix(H, weighted=False))


# ---------------------------------------------------------------- centralities against independent references
def test_hec_satisfies_eigen_equation_on_irregular_hypergraph():
    H = hrd.generators.uniform(40, 3, 90, seed=4)
    H = H.subhypergraph(hrd.algorithms.largest_component(H).nodes)
    x = hrd.centrality.h_eigenvector(H, tol=1e-13, max_iter=20000)
    xv = np.array([x[v] for v in H.nodes])
    idx = H.node_index
    lhs = np.zeros_like(xv)
    for mem in H.edges.values():
        m = [idx[v] for v in mem]
        for i in m:
            lhs[i] += np.prod([xv[j] for j in m if j != i])
    lam = lhs / xv**2  # sum_{e ni i} prod_{j in e\\i} x_j = lambda x_i^{k-1}, k = 3
    assert np.ptp(lam) < 1e-6 * lam.mean()
    assert np.ptp(xv) > 0.1 * xv.mean()  # irregular: not the trivial uniform vector


def test_pagerank_matches_linear_solution():
    """PageRank is the solution of x = alpha P^T x + (1 - alpha)/n (Zhou walk, which is lazy on 2-edges)."""
    H = hrd.generators.random(60, {2: 0.08, 3: 0.003}, seed=3)
    H = H.subhypergraph(hrd.algorithms.largest_component(H).nodes)
    P = hrd.walks.transition_matrix(H).toarray()
    n = P.shape[0]
    ref = np.linalg.solve(np.eye(n) - 0.85 * P.T, np.full(n, 0.15 / n))
    pr = hrd.centrality.pagerank(H, alpha=0.85)
    np.testing.assert_allclose([pr[v] for v in H.nodes], ref / ref.sum(), atol=1e-10)


def test_degree_and_clique_eigenvector_values():
    H = hrd.Hypergraph([[0, 1, 2], [0, 1], [0, 3]], weights=[1.0, 4.0, 1.0])
    d = hrd.centrality.degree(H)
    assert [d[v] for v in range(4)] == [1.0, 2 / 3, 1 / 3, 1 / 3]
    A = hrd.linalg.adjacency(H, weighted=True).toarray()  # weighted by default
    w, V = np.linalg.eigh(A)
    v = np.abs(V[:, -1]) / np.abs(V[:, -1]).sum()
    c = hrd.centrality.clique_eigenvector(H)
    np.testing.assert_allclose([c[u] for u in H.nodes], v, atol=1e-12)


# ---------------------------------------------------------------- generators
def test_simplicial_probabilities_formula():
    n, k1, k2 = 500, 20.0, 6.0
    p1, p2 = hrd.generators.simplicial_probabilities(n, k1, k2)
    assert p2 == pytest.approx(2 * k2 / ((n - 1) * (n - 2)))
    assert p1 == pytest.approx((k1 - 2 * k2) / (n - 1 - 2 * k2))
    # expected degrees of the model with these probabilities
    assert p2 * (n - 1) * (n - 2) / 2 == pytest.approx(k2)
    assert p1 * (n - 1 - 2 * k2) + 2 * k2 == pytest.approx(k1)


def test_sbm_edge_counts():
    sizes, pin, pout = [30, 30], {3: 0.02}, {3: 0.01}
    H = hrd.generators.sbm(sizes, pin, pout, seed=5)
    blocks = np.array([H.node_attrs(v)["block"] for v in H.nodes])
    homog = np.array([len({blocks[H.node_index[v]] for v in m}) == 1 for m in H.edges.values()])
    from math import comb

    e_in, e_out = 2 * comb(30, 3) * 0.02, (comb(60, 3) - 2 * comb(30, 3)) * 0.01
    assert abs(homog.sum() - e_in) < 4 * np.sqrt(e_in)
    assert abs((~homog).sum() - e_out) < 4 * np.sqrt(e_out)
    assert all(len(m) == 3 for m in H.edges.values())


def test_preferential_attachment_structure():
    H = hrd.generators.preferential_attachment(300, edge_size=[2, 4], edges_per_step=2, seed=2)
    assert H.num_edges == 1 + 2 * (300 - 4)
    assert all(len(m) in (2, 4) for m in H.edges.values())
    assert all(len(m) == len(set(m)) for m in H.edge_list())
    H = hrd.generators.preferential_attachment(5, edge_size=4, seed=1)  # node 4 joins 3 of nodes 0-3
    assert H.num_edges == 2 and all(len(m) == 4 for m in H.edges.values())


# ---------------------------------------------------------------- random walks
def test_mfpt_matches_linear_system_on_random_walk():
    H = hrd.generators.uniform(25, 3, 60, seed=6)
    H = H.subhypergraph(hrd.algorithms.largest_component(H).nodes)
    P = hrd.walks.transition_matrix(H, "zhou").toarray()
    T = hrd.walks.mfpt(P)
    n = P.shape[0]
    for j in (0, n // 2):  # hitting times to j solve (I - P_{-j}) h = 1
        keep = [i for i in range(n) if i != j]
        h = np.linalg.solve(np.eye(n - 1) - P[np.ix_(keep, keep)], np.ones(n - 1))
        np.testing.assert_allclose(T[keep, j], h, rtol=1e-9)
    pi = hrd.walks.stationary(P)
    np.testing.assert_allclose(np.diag(T), 1 / pi, rtol=1e-9)
    ev = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    assert hrd.walks.spectral_gap(P) == pytest.approx(1 - ev[1])
    assert hrd.walks.relaxation_time(P) == pytest.approx(1 / (1 - ev[1]))
    h = -(pi[:, None] * np.where(P > 0, P * np.log2(np.where(P > 0, P, 1)), 0)).sum()
    assert hrd.walks.entropy_rate(P) == pytest.approx(h)


def test_random_walk_transition_frequencies():
    H = hrd.Hypergraph([[0, 1], [0, 2], [0, 1, 2]], weights=[3.0, 1.0, 2.0])
    P = hrd.walks.transition_matrix(H).toarray()
    path = hrd.walks.simulate(H, 0, 40000, seed=3)
    idx = [H.node_index[v] for v in path]
    from_0 = [b for a, b in zip(idx[:-1], idx[1:]) if a == H.node_index[0]]
    freq = np.bincount(from_0, minlength=3) / len(from_0)
    np.testing.assert_allclose(freq, P[H.node_index[0]], atol=4 * np.sqrt(0.25 / len(from_0)))


# ---------------------------------------------------------------- synchronization
def test_order_parameter_harmonics_and_mean_order():
    th = np.array([0.0, np.pi])
    assert hrd.sync.order_parameter(th) == pytest.approx(0.0, abs=1e-12)
    assert hrd.sync.order_parameter(th, harmonic=2) == pytest.approx(1.0)
    from HyperRD.dynamics.synchronization import SyncResult

    r = SyncResult(t=np.arange(10.0), theta=np.zeros((10, 2)), R=np.arange(10.0))
    assert r.mean_order(0.3) == pytest.approx(8.0)  # mean of the last 3 values


def test_kuramoto_default_normalization():
    H = hrd.Hypergraph([[0, 1], [0, 1, 2], [1, 2, 3]])
    th = np.array([0.1, 0.7, -0.4, 1.3])
    dt = 1e-6
    a = hrd.sync.kuramoto(H, 0.0, {2: 1.0, 3: 1.0}, theta0=th, t_max=dt, dt=dt, record_every=1)
    b = hrd.sync.kuramoto(H, 0.0, {2: 1.0, 3: 1.0}, theta0=th, t_max=dt, dt=dt, record_every=1, normalize=False)
    sizes = H.edge_sizes()
    mean_k = {k: (hrd.linalg.incidence(H).toarray()[:, sizes == k].sum(1)).mean() for k in (2, 3)}
    # with one size class per term, normalization divides each class by <K_k>
    va, vb = (a.theta[1] - th) / dt, (b.theta[1] - th) / dt
    pair = hrd.sync.kuramoto(H, 0.0, {2: 1.0, 3: 0.0}, theta0=th, t_max=dt, dt=dt, record_every=1, normalize=False)
    vp = (pair.theta[1] - th) / dt
    np.testing.assert_allclose(va, vp / mean_k[2] + (vb - vp) / mean_k[3], rtol=1e-4, atol=1e-6)


def test_sweep_measures_last_window():
    H = hrd.generators.simplicial(60, k1=8, k2=2, seed=1)
    R = hrd.sync.sweep(H, 0.0, [{2: 0.0}], theta0=np.zeros(60), t_transient=1, t_measure=1, dt=0.1, seed=0)
    assert R[0] == pytest.approx(1.0)  # identical oscillators started in phase stay synchronized


# ---------------------------------------------------------------- analysis
def test_ar1_surrogate_reproduces_autocorrelation_and_variance():
    from HyperRD.analysis.early_warning import _surrogate

    rng = np.random.default_rng(0)
    x = np.zeros(20000)
    for t in range(1, x.size):
        x[t] = 0.8 * x[t - 1] + rng.standard_normal()
    s = _surrogate(x, "ar1", np.random.default_rng(1))
    assert np.corrcoef(s[:-1], s[1:])[0, 1] == pytest.approx(0.8, abs=0.02)
    assert s.std() == pytest.approx(x.std(), rel=0.05)
    assert s.mean() == pytest.approx(x.mean(), abs=0.1)


def test_skewness_and_kurtosis_indicators_are_unbiased_estimates():
    from scipy import stats

    x = np.random.default_rng(2).gamma(2.0, size=300)
    ind = hrd.ews.rolling(x, 100, indicators=("skewness", "kurtosis"))
    W = np.lib.stride_tricks.sliding_window_view(x, 100)
    ok = ~np.isnan(ind["skewness"])
    np.testing.assert_allclose(ind["skewness"][ok], stats.skew(W, axis=1, bias=False))
    np.testing.assert_allclose(ind["kurtosis"][ok], stats.kurtosis(W, axis=1, bias=False))


def test_information_units_and_estimators():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(3000)
    y = 0.8 * x + 0.6 * rng.standard_normal(3000)
    assert hrd.info.mi(x, y, base=2) == pytest.approx(hrd.info.mi(x, y, base=np.e) / np.log(2))
    exact = -0.5 * np.log(1 - 0.8**2)
    assert hrd.info.mi(x, y, base=np.e, k=4) == pytest.approx(exact, abs=0.04)
    q = hrd.info.discretize(np.arange(100.0), 4, "quantile")
    assert np.bincount(q).tolist() == [25, 25, 25, 25]
    s = rng.integers(0, 2, 5000)  # y copies x with lag 1: T_{X->Y} = 1 bit, T_{Y->X} = 0
    t = np.r_[0, s[:-1]]
    assert hrd.info.te(s, t, bins=2, base=2, strategy="uniform") == pytest.approx(1.0, abs=0.01)
    assert hrd.info.te(t, s, bins=2, base=2, strategy="uniform") < 0.01
