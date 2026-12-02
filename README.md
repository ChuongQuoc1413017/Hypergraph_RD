# HyperRD — Random and Dynamical Hypergraph Computation

HyperRD is a Python library for **stochastic and deterministic dynamics on higher-order networks**.
It combines a fast sparse hypergraph core with validated simulators (exact Gillespie, discrete-time and
mean-field) for group contagion, higher-order synchronization, consensus, random walks and segregation.
It also includes the time-series tools needed to analyse those dynamics: mutual information, transfer
entropy, and early-warning signals of critical transitions.

```python
import HyperRD as hrd

# Random simplicial complex of Iacopini et al. (2019): <k1> = 20 links, <kΔ> = 6 triangles per node
H = hrd.generators.simplicial(1000, k1=20, k2=6, seed=1)

# Simplicial SIS contagion: pairwise + collective triadic infection
res = hrd.contagion.sis(H, beta={2: 0.002, 3: 0.02}, mu=0.05, infection="collective",
                        method="discrete", initial_infected=0.4, t_max=500, seed=1)

# Critical-slowing-down indicators with surrogate significance tests
ews = hrd.ews.signals(res.prevalence, n_surrogates=199, seed=1)
print(ews.summary())
```

## API at a glance

Functions are called as `hrd.<module>.<function>`, so that each call names the part of the library
(and of the accompanying paper) it belongs to:

| Module | Examples |
|---|---|
| `hrd.generators` | `simplicial`, `uniform`, `erdos_renyi`, `chung_lu`, `sbm`, `configuration`, `edge_swap` |
| `hrd.linalg` | `incidence`, `adjacency`, `laplacian`, `generalized_laplacian`, `multiorder_laplacian`, `spectrum` |
| `hrd.algorithms` | `components`, `s_components`, `s_distance`, `k_core`, `clique`, `star`, `line_graph` |
| `hrd.metrics`, `hrd.centrality` | `summary`, `degree_assortativity`; `h_eigenvector`, `nonlinear_eigenvector`, `pagerank` |
| `hrd.walks` | `transition_matrix`, `stationary`, `mfpt`, `entropy_rate`, `simulate` |
| `hrd.contagion` | `sis`, `sir`, `mean_field_sis`, `mean_field_sir`, `threshold`, `ensemble` |
| `hrd.sync`, `hrd.consensus` | `kuramoto`, `sweep`, `order_parameter`; `nonlinear` |
| `hrd.schelling` | `Model` |
| `hrd.ews`, `hrd.info` | `signals`, `rolling`, `detrend`; `entropy`, `mi`, `lagged_mi`, `te` |
| `hrd.io`, `hrd.convert` | `read_hif`, `write_hif`; `to_xgi`, `to_hypernetx`, `to_hypergraphx`, `to_networkx` |

The long flat names of version 0.2.0 (`hrd.simulate_sis`, `hrd.random_simplicial_complex`, ...) are
kept as aliases of the same functions.

## Installation

```bash
pip install -e .                 # core: numpy, scipy, networkx
pip install -e ".[interop,plot]" # + XGI, HyperNetX, Hypergraphx, matplotlib
pip install -e ".[dev]"          # + tests, docs, linters
```

Python ≥ 3.10.

## What's inside

| Module | Highlights |
|---|---|
| `core` | `Hypergraph` (weighted, multi-edges, attributes, cached sparse incidence), `DiHypergraph`, `MultilayerHypergraph` with supra-Laplacian |
| `linalg` | clique adjacency; Zhou normalized, Bolla, random-walk and clique Laplacians; generalized order-*d* and **multiorder Laplacians** (Lucas et al. 2020); spectra |
| `algorithms` | connected components, **s-walks / s-components / s-distance** (Aksoy et al. 2020), distances, Sperner reduction, k-core, clique / star / **line expansion** (Yang et al. 2022) |
| `generators` | Erdős–Rényi (uniform/non-uniform, sparse sampling), **random simplicial complex** (Iacopini et al. 2019), **Chung–Lu**, **configuration model + degree/size-preserving MCMC** (Chodrow 2020), hypergraph **SBM**, preferential attachment |
| `metrics` / `centrality` | density, degree/size distributions, assortativity (Chodrow 2020), clustering, edge overlap; clique / **H-eigenvector** (Benson 2019) / **nonlinear eigenvector** (Tudisco & Higham 2021) centralities, PageRank |
| `dynamics` | random walks (Zhou, Carletti et al. 2020), stationary distributions, mean first-passage times, entropy rate; **SIS/SIR with linear, collective (simplicial), threshold and nonlinear group infection**, exact Gillespie and discrete-time solvers, individual-based mean field, epidemic thresholds, seeded ensembles; **higher-order Kuramoto** (Skardal & Arenas 2020) with adiabatic sweeps; **nonlinear consensus** (Neuhäuser et al. 2020); generalized **Schelling** segregation (Nguyen & Le 2024) |
| `analysis` | KSG and histogram **mutual information**, lagged MI, **transfer entropy**; **early-warning signals** (variance, AC1, CV, skewness, kurtosis, Kendall τ, AR(1)/phase/shuffle surrogate tests) |
| `io` / `convert` | **HIF** (Hypergraph Interchange Format) JSON, edge lists; NetworkX, XGI, HyperNetX, Hypergraphx |

Every stochastic function takes a `seed` (`int`, `SeedSequence` or `numpy.random.Generator`), so all results
are exactly reproducible.

## Validation and reproducibility

`tests/` (177 tests, 99% line coverage) checks the library against analytical results and published findings:

* Laplacian null spaces, spectra and row sums; Zhou-walk stationary distribution `π ∝ d`;
  mean first-passage times on complete hypergraphs; clustering and components versus NetworkX.
* KSG mutual information against the Gaussian closed form `−½ log(1−ρ²)`; transfer-entropy directionality.
* Exact Gillespie SIS against the quenched mean-field endemic state, and the mean-field epidemic threshold `1/λ_max(A)`.
* Bistability of simplicial contagion (Iacopini et al. 2019).
* Detection of critical slowing down in AR(1) processes approaching a tipping point.

The `examples/` scripts regenerate the figures in `paper/figures/`:

| Script | Reproduces |
|---|---|
| `01_simplicial_contagion_bistability.py` | discontinuous transition and bistability of simplicial contagion (Iacopini et al., *Nat. Commun.* 2019) |
| `02_explosive_synchronization.py` | abrupt synchronization and hysteresis with triadic coupling (Skardal & Arenas, *Commun. Phys.* 2020) |
| `03_early_warning_explosive_collapse.py` | early-warning indicators before the explosive collapse of higher-order contagion (new application) |
| `04_ews_ensemble_roc.py` | ensemble ROC test of the early-warning indicators (30 ramps vs 30 controls) |
| `05_schelling_group_size.py` | group size and satisfaction rule in the hypergraph Schelling model, with pairwise-projection controls |
| `benchmarks/bench_core.py` | runtime comparison with XGI and Hypergraphx |

## Backward compatibility

The HyperRD 0.1 API used in the [arXiv:2401.03917](https://arxiv.org/abs/2401.03917) preprint and the `Demo/`
notebooks still works (`HyperRD.Hgraph.Create`, `Halgorithm`, `Hmetric`, `Hrandom`, `Hdynamic`,
`Htranslate`). Several 0.1 bugs are fixed (see `CHANGELOG.md`). Convert legacy objects with
`graph.to_hypergraph()`.

## Citing

See `CITATION.cff`. If you use HyperRD, please cite:

> Q. C. Nguyen and T. K. Le, *Toward a comprehensive simulation framework for hypergraphs: a Python-based
> approach*, arXiv:2401.03917 (2024).

## License

MIT. See `LICENSE`.
