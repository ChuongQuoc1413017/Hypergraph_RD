import itertools

import numpy as np
import pytest

import HyperRD as hrd


# ---------------------------------------------------------------- walks
@pytest.mark.parametrize("kind", ["zhou", "carletti", "size", "clique"])
def test_transition_matrices_stochastic(toy, kind):
    P = hrd.transition_matrix(toy, kind=kind).toarray()
    np.testing.assert_allclose(P.sum(1), 1)
    assert (P >= 0).all()
    assert P[toy.node_index[6], toy.node_index[6]] == 1  # isolated node -> self loop


def test_zhou_stationary_is_degree(rsc):
    P = hrd.transition_matrix(rsc, "zhou")
    pi = hrd.stationary_distribution(P)
    d = rsc.degree_array()
    np.testing.assert_allclose(pi, d / d.sum(), atol=1e-8)


def test_mfpt_complete_graph():
    n = 6
    H = hrd.Hypergraph([list(range(n))])
    M = hrd.mean_first_passage_times(hrd.transition_matrix(H, "carletti"))
    off = M[~np.eye(n, dtype=bool)]
    np.testing.assert_allclose(off, n - 1)  # geometric with success prob 1/(n-1)
    np.testing.assert_allclose(np.diag(M), n)


def test_entropy_rate_and_gap():
    H = hrd.Hypergraph([list(range(4))])
    P = hrd.transition_matrix(H, "carletti")
    assert np.isclose(hrd.entropy_rate(P), np.log2(3))
    assert 0 < hrd.spectral_gap(P) <= 2


def test_random_walk_visits_follow_stationary(rsc):
    path = hrd.simulate_random_walk(rsc, 0, 200_000, seed=1)
    counts = np.bincount([rsc.node_index[v] for v in path], minlength=rsc.num_nodes)
    d = rsc.degree_array()
    assert np.corrcoef(counts, d)[0, 1] > 0.9


# ------------------------------------------------------------- contagion
def test_sir_conservation_and_monotonicity(rsc):
    for method in ("gillespie", "discrete"):
        beta = 0.05 if method == "gillespie" else 0.05
        r = hrd.simulate_sir(rsc, beta, 0.2, method=method, t_max=200, seed=1, initial_infected=5)
        np.testing.assert_array_equal(r.S + r.I + r.R, rsc.num_nodes)
        assert (np.diff(r.S) <= 0).all() and (np.diff(r.R) >= 0).all()
        assert r.I[-1] == 0


def test_seed_reproducibility(rsc):
    a = hrd.simulate_sis(rsc, 0.05, 1.0, t_max=10, seed=4)
    b = hrd.simulate_sis(rsc, 0.05, 1.0, t_max=10, seed=4)
    np.testing.assert_array_equal(a.I, b.I)


def test_initial_infected_specifications(rsc):
    r = hrd.simulate_sis(rsc, 0.0, 0.0, method="discrete", t_max=1, initial_infected=[0, 1, 2], seed=0)
    assert r.I[0] == 3
    r = hrd.simulate_sis(rsc, 0.0, 0.0, method="discrete", t_max=1, initial_infected=0.1, seed=0)
    assert r.I[0] == 30


def test_discrete_preprint_probability():
    # One susceptible node in an edge with 2 infected: P = 1 - (1 - beta)^2
    H = hrd.Hypergraph([[0, 1, 2]])
    beta = 0.3
    hits = 0
    rng = np.random.default_rng(0)
    for _ in range(4000):
        r = hrd.simulate_sir(H, beta, 0.0, method="discrete", t_max=1, initial_infected=[1, 2], seed=rng)
        hits += r.final_states[H.node_index[0]] == 1
    assert abs(hits / 4000 - (1 - (1 - beta) ** 2)) < 0.025


def test_collective_kernel_requires_all_others():
    H = hrd.Hypergraph([[0, 1, 2]])
    r = hrd.simulate_sis(H, {3: 1.0}, 0.0, infection="collective", method="discrete", t_max=5,
                         initial_infected=[1], seed=0)
    assert r.I[-1] == 1  # one infected neighbour is not enough
    r = hrd.simulate_sis(H, {3: 1.0}, 0.0, infection="collective", method="discrete", t_max=1,
                         initial_infected=[1, 2], seed=0)
    assert r.I[-1] == 3


def test_threshold_kernel():
    H = hrd.Hypergraph([[0, 1, 2, 3, 4]])  # |e|-1 = 4; theta=0.5 -> need 2 infected
    r1 = hrd.simulate_sis(H, 1.0, 0.0, infection="threshold", threshold=0.5, method="discrete",
                          t_max=3, initial_infected=[0], seed=0)
    r2 = hrd.simulate_sis(H, 1.0, 0.0, infection="threshold", threshold=0.5, method="discrete",
                          t_max=1, initial_infected=[0, 1], seed=0)
    assert r1.I[-1] == 1 and r2.I[-1] == 5


@pytest.mark.slow
def test_gillespie_matches_mean_field_endemic_state():
    # dense random hypergraph: quenched mean field is accurate
    H = hrd.random_hypergraph(200, {2: 0.15, 3: 0.004}, seed=2)
    beta, mu = 0.02, 0.5
    ens = hrd.epidemic_ensemble(H, "SIS", n_runs=8, beta=beta, mu=mu, t_max=30.0,
                                initial_infected=0.3, seed=5, t_grid=np.linspace(0, 30, 61))
    sim = ens["mean"][-20:].mean()
    _, rho = hrd.mean_field_sis(H, beta, mu, rho0=0.3, t_max=30.0)
    mf = rho[-1].mean()
    assert sim > 0.2 and abs(sim - mf) < 0.08 * max(1, mf / 0.5) + 0.05


def test_mean_field_threshold(rsc):
    tau_c = hrd.sis_epidemic_threshold(rsc)
    for factor, endemic in ((0.5, False), (2.0, True)):
        _, rho = hrd.mean_field_sis(rsc, factor * tau_c, 1.0, rho0=0.1, t_max=200)
        assert (rho[-1].mean() > 1e-3) == endemic


def test_mean_field_sir_conserves(rsc):
    _, s, i, r = hrd.mean_field_sir(rsc, {2: 0.05, 3: 0.2}, 0.1, infection="collective", rho0=0.05)
    np.testing.assert_allclose(s + i + r, 1)
    assert (np.diff(s.mean(1)) <= 1e-12).all()


def test_simplicial_bistability(rsc):
    """Iacopini et al. (2019): with strong triadic infection the endemic state is
    reached from a large seed but not from a small one (bistability)."""
    sizes = rsc.edge_sizes()
    n = rsc.num_nodes
    k1, k2 = 2 * (sizes == 2).sum() / n, 3 * (sizes == 3).sum() / n
    mu = 0.05
    beta = {2: 0.8 * mu / k1, 3: 2.5 * mu / k2}  # lambda = 0.8 < 1 (pairwise threshold), lambda_D = 2.5
    low = hrd.simulate_sis(rsc, beta, mu, infection="collective", method="discrete", t_max=600,
                           initial_infected=0.01, seed=1)
    high = hrd.simulate_sis(rsc, beta, mu, infection="collective", method="discrete", t_max=600,
                            initial_infected=0.4, seed=1)
    assert low.I[-1] == 0
    assert high.t[-1] == 600 and high.prevalence[-100:].mean() > 0.3


# --------------------------------------------------------- synchronization
def test_kuramoto_pairwise_syncs_and_triadic_preserves_incoherence(rsc):
    rng = np.random.default_rng(0)
    omega = rng.normal(0, 0.1, rsc.num_nodes)
    strong = hrd.higher_order_kuramoto(rsc, omega, {2: 2.0}, t_max=20, dt=0.02, seed=1)
    assert strong.mean_order(0.3) > 0.9
    none = hrd.higher_order_kuramoto(rsc, 0.0, 0.0, t_max=1, dt=0.1, seed=1)
    np.testing.assert_allclose(none.theta[0], none.theta[-1])


def test_kuramoto_rhs_against_bruteforce():
    H = hrd.Hypergraph([[0, 1], [0, 1, 2], [1, 2, 3]])
    th = np.array([0.1, 0.7, -0.4, 1.3])
    res = hrd.higher_order_kuramoto(H, 0.0, {2: 1.0, 3: 1.0}, theta0=th, t_max=1e-4, dt=1e-4,
                                    normalize=False, record_every=1)
    expected = np.zeros(4)
    for e in H.edges.values():
        e = list(e)
        for i in e:
            expected[i] += np.sin(sum(th[j] for j in e if j != i) - (len(e) - 1) * th[i])
    np.testing.assert_allclose((res.theta[1] - th) / 1e-4, expected, rtol=1e-3, atol=1e-6)


def test_kuramoto_sweep_shapes(rsc):
    R = hrd.kuramoto_sweep(rsc, 0.0, [{2: 0.0}, {2: 1.0}], t_transient=2, t_measure=2, dt=0.05, seed=0)
    assert R.shape == (2,) and R[1] > R[0]


def test_order_parameter():
    assert np.isclose(hrd.order_parameter(np.zeros(10)), 1)
    assert hrd.order_parameter(np.linspace(0, 2 * np.pi, 100, endpoint=False)) < 1e-10


# ---------------------------------------------------------------- consensus
def test_linear_consensus_preserves_mean():
    H = hrd.Hypergraph([[0, 1], [1, 2], [2, 3], [3, 0]])
    x0 = np.array([0.0, 1.0, 2.0, 5.0])
    res = hrd.nonlinear_consensus(H, x0, t_max=20)
    np.testing.assert_allclose(res.final, x0.mean(), atol=1e-6)
    assert res.spread[-1] < 1e-6


def test_nonlinear_consensus_shifts_mean():
    H = hrd.Hypergraph([[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1], [0, 2, 4]])
    x0 = np.array([0.0, 0.1, 0.2, 1.0, 3.0])
    lin = hrd.nonlinear_consensus(H, x0, lam=0.0, t_max=30).final
    non = hrd.nonlinear_consensus(H, x0, lam=-3.0, t_max=60).final
    assert np.ptp(lin) < 1e-5 and np.ptp(non) < 1e-3
    assert not np.isclose(non.mean(), lin.mean(), atol=1e-3)


# ---------------------------------------------------------------- Schelling
def test_schelling_reduces_unhappiness():
    H = hrd.uniform_erdos_renyi(60, 3, 0.01, seed=1)
    model = hrd.SchellingModel(H, [15, 15, 15], tolerance=0.5, seed=1)
    res = model.run(3000, record_every=100)
    assert res.unhappy_fraction[-1] <= res.unhappy_fraction[0]
    assert (res.labels >= 0).sum() == 45
    for v in range(H.num_nodes):
        g = model.coefficient(v)
        assert np.isnan(g) or 0 <= g <= 1


def test_schelling_fraction_rule_equals_projection():
    """For uniform edge sizes the fraction rule depends only on the projected multigraph."""
    H = hrd.Hypergraph([(0, 1, 2), (0, 3, 4), (1, 3, 5), (2, 4, 5), (0, 5, 6)])
    P = hrd.Hypergraph()
    P.add_nodes_from(H.nodes)
    P.add_edges_from([p for e in H.edges.values() for p in itertools.combinations(sorted(e), 2)])
    a = hrd.SchellingModel(H, [3, 3], 0.5, seed=4)
    b = hrd.SchellingModel(P, [3, 3], 0.5, seed=4)
    b.labels = a.labels.copy()
    np.testing.assert_allclose(a.coefficients(), b.coefficients(), equal_nan=True)


def test_schelling_majority_rule():
    H = hrd.Hypergraph([(0, 1, 2), (0, 3, 4)])
    m = hrd.SchellingModel(H, [3, 1], 0.5, seed=0, rule="majority")
    m.labels = np.array([0, 0, 1, 1, 1])
    assert m.coefficient(0) == 0.5          # edge (0,1,2): 1 of 2 same -> favourable; (0,3,4): 0 of 2
    f = hrd.SchellingModel(H, [3, 1], 0.5, seed=0)
    f.labels = m.labels.copy()
    assert f.coefficient(0) == 0.25
    with pytest.raises(ValueError):
        hrd.SchellingModel(H, [3, 1], 0.5, rule="median")


@pytest.mark.parametrize("n", [1, 2, 7, 1000])
def test_sum_tree_matches_cumulative_search(n):
    from HyperRD.dynamics.contagion import _SumTree

    rng = np.random.default_rng(n)
    rates = rng.random(n) * (rng.random(n) < 0.7)
    rates[0] = 0.5
    tree = _SumTree(rates)
    for _ in range(20):  # random batched updates, including zeros and repeated indices
        idx = rng.integers(n, size=rng.integers(1, 6))
        vals = rng.random(idx.size) * (rng.random(idx.size) < 0.8)
        tree.update(idx, vals)
        rates[idx] = vals
        if rates.sum() == 0:
            rates[0] = 1.0
            tree.update(np.array([0]), np.array([1.0]))
        assert tree.total == pytest.approx(rates.sum(), rel=1e-12)
        cum = np.cumsum(rates)
        for u in rng.random(50) * rates.sum():
            j = int(np.searchsorted(cum, u, side="right"))
            assert tree.sample(u) == min(j, n - 1)


def test_gillespie_counts_match_states():
    H = hrd.generators.uniform(300, 3, 600, seed=2)
    r = hrd.contagion.sir(H, 0.8, 0.5, initial_infected=0.1, t_max=50, seed=3, record_states=True)
    for k in (0, r.t.size // 2, r.t.size - 1):
        st = r.states[k]
        assert (r.S[k], r.I[k], r.R[k]) == ((st == 0).sum(), (st == 1).sum(), (st == 2).sum())


def test_linear_and_tree_selection_give_identical_trajectories(monkeypatch):
    import HyperRD.dynamics.contagion as C

    H = hrd.generators.uniform(400, 3, 900, seed=1)
    runs = []
    for thr in (10**9, 0):  # force the cumulative-sum search, then the sum tree
        monkeypatch.setattr(C, "TREE_THRESHOLD", thr)
        runs.append(hrd.contagion.sis(H, {3: 0.4}, 1.0, infection="collective", initial_infected=0.3, t_max=5,
                                      seed=4))
    a, b = runs
    np.testing.assert_array_equal(a.I, b.I)
    np.testing.assert_allclose(a.t, b.t, rtol=1e-12)
