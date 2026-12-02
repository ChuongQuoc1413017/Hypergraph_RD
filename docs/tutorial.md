# Tutorial

## Building hypergraphs

```python
import HyperRD as hrd

H = hrd.Hypergraph([["a", "b", "c"], ["b", "d"], ["d", "e", "f", "g"]], weights=[1.0, 2.0, 0.5])
H.add_node("z")                      # isolated node
H.add_edge(["a", "z"], id="extra", label="friends")
print(H)                              # <Hypergraph with 8 nodes, 4 edges, max edge size 4>
B = H.incidence_matrix()              # scipy.sparse (rows: H.nodes, cols: H.edge_ids)
H.degree("b"), H.neighbors("d")
```

Node and edge order is insertion order. `H.node_index` and `H.edge_index` map labels to matrix rows and
columns.

## Structure

```python
hrd.algorithms.components(H)
hrd.algorithms.s_components(H, s=2)            # Aksoy et al. (2020) s-walks
L = hrd.linalg.laplacian(H, kind="normalized")       # Zhou et al. (2006)
Lm = hrd.linalg.multiorder_laplacian(H)              # Lucas et al. (2020)
hrd.centrality.nonlinear_eigenvector(H)       # Tudisco & Higham (2021)
hrd.metrics.summary(H)
```

## Random models and null models

```python
H = hrd.generators.simplicial(300, k1=20, k2=6, seed=1)
C = hrd.generators.configuration(H.degree_array().astype(int), H.edge_sizes(), seed=2)
N = hrd.generators.edge_swap(H, n_swaps=10 * H.num_edges, seed=3)   # degree- and size-preserving rewiring
S = hrd.generators.sbm([50, 50], p_in={3: 1e-3}, p_out={3: 1e-5}, seed=4)
```

## Dynamics

```python
# exact continuous-time contagion with critical-mass (threshold) group infection
res = hrd.contagion.sis(H, beta={2: 0.02, 3: 0.1}, mu=1.0, infection="threshold", threshold=0.5,
                        method="gillespie", t_max=10, seed=1)
t, rho = hrd.contagion.mean_field_sis(H, beta={2: 0.02, 3: 0.1}, mu=1.0, infection="threshold", t_max=10)
ens = hrd.contagion.ensemble(H, "SIS", n_runs=10, beta=0.02, mu=1.0, t_max=10, seed=1)

# higher-order Kuramoto with adiabatic sweep
import numpy as np
omega = np.random.default_rng(0).standard_cauchy(H.num_nodes) * 0.5
R = hrd.sync.sweep(H, omega, [{2: s, 3: 8.0} for s in np.linspace(0, 3, 7)],
                    t_transient=20, t_measure=10, dt=0.05, seed=1)

# random walks
P = hrd.walks.transition_matrix(H, kind="carletti")
pi = hrd.walks.stationary(P)
```

## Time-series analysis

```python
hrd.info.mi(res.S, res.I, method="ksg")
hrd.info.te(source, target, lag=1)
ews = hrd.ews.signals(series, window=0.5, n_surrogates=199, seed=0)
ews.summary()   # Kendall tau and surrogate p-value per indicator
```

## Interoperability

```python
from HyperRD import convert
X = convert.to_xgi(H)            # or to_hypernetx / to_hypergraphx / to_networkx
H2 = convert.from_xgi(X)
hrd.io.write_hif(H, "h.json")       # Hypergraph Interchange Format
```
