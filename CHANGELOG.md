# Changelog

## 0.2.0 (unreleased)

A ground-up modernization of the library. The 0.1 API remains available.

### Added
- Namespaced API `hrd.<module>.<function>` with short names (`hrd.contagion.sis`, `hrd.generators.simplicial`,
  `hrd.walks.mfpt`, `hrd.ews.signals`, `hrd.info.mi`, ...); module aliases `walks`, `contagion`, `sync`,
  `consensus`, `schelling`, `ews`, `info`. The long flat names remain as aliases of the same functions.
- `generators.simplicial(n, k1=..., k2=...)` accepts target mean degrees directly.
- Gillespie solver: O(log N) event selection with a binary sum tree and incremental compartment counts
  (previously an O(N) cumulative-sum search per event).
- Edge-case and exactness test modules (coverage 99%; exact absorption probabilities for the Gillespie solver,
  brute-force mean-field right-hand sides), `benchmarks/mutation_test.py` (dependency-free mutation testing),
  `benchmarks/validation_report.py` (measured residuals of the analytical checks) and
  `benchmarks/bench_agreement.py` (element-wise agreement and runtime against XGI, Hypergraphx, HyperNetX).
- `Hypergraph` core with sparse (`scipy.sparse`) cached incidence matrices, edge weights, multi-edges,
  node/edge attributes, dual, induced and edge sub-hypergraphs; `DiHypergraph`; `MultilayerHypergraph`
  with supra-Laplacian.
- `linalg`: Zhou, Bolla, random-walk and clique Laplacians; generalized and multiorder Laplacians; spectra.
- `algorithms`: s-line graphs, s-components, s-distance/diameter; distances; Sperner reduction; k-core;
  line expansion.
- `generators`: sparse Erdős–Rényi sampling, random simplicial complex, Chung–Lu, configuration model with
  pairwise-reshuffle MCMC, hypergraph SBM, preferential attachment.
- `metrics`/`centrality`: assortativity, clustering, edge overlap, summary table; CEC, HEC, NEC, PageRank.
- `dynamics`: hypergraph random walks with stationary distribution, MFPT, spectral gap and entropy rate;
  SIS/SIR with linear/collective/threshold/nonlinear group infection (Gillespie, discrete, mean field),
  epidemic threshold, reproducible ensembles; higher-order Kuramoto with adiabatic sweeps; nonlinear
  consensus; generalized Schelling model as library code, with `rule="fraction"` (default) and a
  group-level `rule="majority"`.
- `analysis`: KSG/histogram mutual information, lagged MI, transfer entropy; early-warning signals with
  surrogate significance tests.
- `io`: HIF JSON (undirected and directed), edge lists. `convert`: NetworkX, XGI, HyperNetX, Hypergraphx.
- `pyproject.toml` packaging, test suite (97 tests), CI workflow, reproduction examples, benchmarks.

### Fixed
- Nodes are registered in the order in which they first appear in the edge lists; previously the order
  inside a new edge followed `frozenset` iteration, which for string labels depends on the per-process hash
  seed, so matrix rows could differ between Python sessions.

### Fixed (0.1 API)
- `Create_Normal.copy()` crashed (called the constructor without arguments and `int.copy()`).
- `Create.remove_vertex()` could leave an empty hyperedge.
- `Create_Direct.add_edge_direct()` checked the tail twice and never validated the head.
- `Multilayer.add_interlink()` ignored the layer index and raised `TypeError` for list/dict input.
- Random generators quantized probabilities to multiples of 1e-3 (`randint(1000)/1000 < p`); draws are
  now exact Bernoulli and every generator accepts `seed`.
- `transit_prob_matrix()` produced NaN rows for isolated vertices.
- `Htranslate` failed to import unless NetworkX, HyperNetX *and* XGI were all installed.
- `graph_connected()` ran O(n²) BFS searches; it is now linear-time.
- Vertex ordering failed for mixed, non-sortable vertex labels.
- `graph_expansion(mode="line")` is implemented.
- The histogram mutual information in the demo notebooks combined `density=True` histograms without bin
  widths, which is not a valid estimator. Use `HyperRD.mutual_information`.

### Deprecated
- `Hmetric.girth` (it returns the minimum edge size, but hypergraph *girth* means the shortest Berge cycle).
  Use `metrics.min_edge_size`.

## 0.1.0 (2023–2024)
Initial release accompanying arXiv:2401.03917.
