# Changelog

## 0.2.0 (unreleased)

A ground-up modernization of the library. The 0.1 API remains available.

### Added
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
